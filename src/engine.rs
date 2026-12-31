//! The mining engine shared by the command-line miner and the desktop app. It picks the backend for
//! the coin's algorithm (RandomX, QPoW, ProgPoW family on the GPU) and keeps live stats.

use crate::stratum::Event;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

pub const POOL_HOST: &str = "theminershaven.org";

/// Where log lines go (stdout for the CLI, the log panel for the app).
pub type Log = Arc<dyn Fn(&str) + Send + Sync>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Algo {
    RandomX,
    QPow,
    KawPow,
    EvrProgPow,
    FiroPow,
    ProgPowZ,
    /// Pearl proof of useful work (matrix multiplication)
    Pearl,
    /// DigiByte Skein: SHA-256 of Skein-512
    Skein,
    /// DigiByte Qubit: Luffa, CubeHash, SHAvite-3, SIMD, ECHO
    Qubit,
    /// Ergo: Autolykos v2 (memory-hard; the table is rebuilt every block)
    Autolykos,
    /// Bitcoin Knots Cash (XBTC): BLAKE2b header v2, Sia-style stratum
    Blake2b,
    /// TrueNorth (NORTH): RandomX v2 with TrueNorth's salt over Bitcoin-style stratum, CPU
    RandomNorth,
    /// Scash (SCASH): RandomX with Scash's salt and commitment over Bitcoin-style stratum, CPU
    RandomXScash,
    /// Verus (VRSC): VerusHash 2.2 over Equihash-style stratum, CPU
    VerusHash,
    /// BitcoinIII (BC3): BC3Hash over Bitcoin-style stratum, graphics card and CPU
    Bc3Hash,
    /// ExchangeCoin (EXCC): Equihash (144,5) over the coin's Decred-style stratum, NVIDIA cards
    Equihash1445,
    /// Ethereum Classic (ETC): Etchash (ethash with 60000-block epochs), graphics card
    Etchash,
    /// Mercatura (MCA): MercaHash V2 (16 MiB scratchpad per hash), graphics cards and CPU
    MercaHash,
    /// Havenite (HAVN), CPU side: Yespower 1.0 (N=2048, r=32, "Havenite/Yespower/v1") over Bitcoin-style stratum
    Yespower,
    /// NEB: nebhash (a small training step on the network's models) over the neb-pool/1 protocol, CPU
    NebHash,
    /// Epic Cash (EPIC), CPU side: standard RandomX over Epic's own stratum (pre_pow header, big-endian nonce)
    EpicRandomX,
    /// Epic Cash (EPIC), graphics card side: ProgPoW 0.9.2 (Parity's version) over Epic's stratum
    EpicProgPow,
    /// Epic Cash on both: the processor mines the RandomX blocks and the graphics cards the ProgPoW blocks,
    /// each waiting while the block belongs to the other (see epicboth.rs)
    EpicBoth,
    /// BitcoinZ (BTCZ): Equihash (144,5) with the "BitcoinZ" personalization ("Zhash") over
    /// Zcash-style stratum, NVIDIA cards
    Zhash,
    /// Ycash (YEC): Equihash (192,7) over Zcash-style stratum, NVIDIA cards
    Equihash1927,
    /// Veil (VEIL): ProgPoW 0.9.4 with Veil's DAG (2 GB first epoch) and a 10-block period, graphics card
    VeilProgPow,
    /// Nember (NEMB): EmberPow, KawPoW with Nember's padding and seed chain and a fixed 2.5 GB DAG, graphics card
    EmberPow,
    /// Q512 (Q512): RandomX with Q512's fixed key over its 121-byte block header, nonce at 80 ("rx/q512"), CPU
    RxQ512,
    /// Qubitcoin (QTC on exchanges; QBTC here, Quantus already has QTC): qhash over Bitcoin-style stratum, graphics card
    QHash,
}

impl Algo {
    pub fn name(self) -> &'static str {
        match self {
            Algo::RandomX => "RandomX",
            Algo::QPow => "QPoW (Poseidon2)",
            Algo::KawPow => "KawPoW",
            Algo::EvrProgPow => "EvrProgPoW",
            Algo::FiroPow => "FiroPoW",
            Algo::ProgPowZ => "ProgPowZ",
            Algo::Pearl => "pearlhash",
            Algo::Skein => "Skein",
            Algo::Qubit => "Qubit",
            Algo::Autolykos => "Autolykos2",
            Algo::Blake2b => "BLAKE2b",
            Algo::RandomNorth => "RandomNorth",
            Algo::RandomXScash => "RandomX (Scash)",
            Algo::VerusHash => "VerusHash",
            Algo::Bc3Hash => "BC3Hash",
            Algo::Equihash1445 => "Equihash 144,5",
            Algo::Etchash => "Etchash",
            Algo::MercaHash => "MercaHash V2",
            Algo::Yespower => "Yespower",
            Algo::NebHash => "nebhash",
            Algo::EpicRandomX => "RandomX (Epic)",
            Algo::EpicProgPow => "ProgPoW (Epic)",
            Algo::EpicBoth => "RandomX + ProgPoW (Epic)",
            Algo::Zhash => "Equihash 144,5 (Zhash)",
            Algo::Equihash1927 => "Equihash 192,7",
            Algo::VeilProgPow => "ProgPoW (Veil)",
            Algo::EmberPow => "EmberPow",
            Algo::RxQ512 => "RandomX (Q512)",
            Algo::QHash => "qhash",
        }
    }
    /// GPU only (no CPU mining)
    pub fn gpu(self) -> bool {
        matches!(self, Algo::KawPow | Algo::EvrProgPow | Algo::FiroPow | Algo::ProgPowZ | Algo::EpicProgPow | Algo::Skein | Algo::Qubit | Algo::Autolykos | Algo::Blake2b | Algo::Equihash1445 | Algo::Etchash | Algo::Zhash | Algo::Equihash1927 | Algo::VeilProgPow | Algo::EmberPow | Algo::QHash)
    }
    /// can use graphics cards
    pub fn gpu_capable(self) -> bool {
        self.gpu() || self == Algo::QPow || self == Algo::Pearl || self == Algo::Bc3Hash || self == Algo::MercaHash || self == Algo::EpicBoth || self == Algo::NebHash
    }
}

/// A coin the Miners Haven pools run.
#[derive(Clone, Copy, Debug)]
pub struct Coin {
    pub id: &'static str,
    pub symbol: &'static str,
    pub name: &'static str,
    pub algo: Algo,
    /// PPLNS port; SOLO is +10, the high-difficulty port +1
    pub port: u16,
    /// also running on the US server
    pub us: bool,
    /// Miners Haven runs a pool for it (false: the algorithm is kept for other pools only)
    pub mh: bool,
}

pub const COINS: &[Coin] = &[
    Coin { id: "qrl", symbol: "QRL", name: "QRL", algo: Algo::RandomX, port: 3181, us: true, mh: true },
    Coin { id: "qtc", symbol: "QTC", name: "Quantus", algo: Algo::QPow, port: 3101, us: true, mh: true },
    Coin { id: "abrs", symbol: "ABRS", name: "Aurora Borealis", algo: Algo::KawPow, port: 3161, us: true, mh: true },
    Coin { id: "fpow", symbol: "FPOW", name: "FiloPOW", algo: Algo::KawPow, port: 3361, us: true, mh: true },
    Coin { id: "slnt", symbol: "SLNT", name: "SealNet", algo: Algo::KawPow, port: 3771, us: true, mh: true },
    Coin { id: "firo", symbol: "FIRO", name: "Firo", algo: Algo::FiroPow, port: 3121, us: true, mh: true },
    Coin { id: "evr", symbol: "EVR", name: "Evrmore", algo: Algo::EvrProgPow, port: 3381, us: true, mh: true },
    Coin { id: "zano", symbol: "ZANO", name: "Zano", algo: Algo::ProgPowZ, port: 3061, us: true, mh: true },
    Coin { id: "prl", symbol: "PRL", name: "Pearl", algo: Algo::Pearl, port: 3001, us: true, mh: true },
    Coin { id: "dgb-skein", symbol: "DGB", name: "DigiByte (Skein)", algo: Algo::Skein, port: 3301, us: true, mh: false },
    Coin { id: "dgb-qubit", symbol: "DGB", name: "DigiByte (Qubit)", algo: Algo::Qubit, port: 3321, us: true, mh: false },
    Coin { id: "erg", symbol: "ERG", name: "Ergo", algo: Algo::Autolykos, port: 3141, us: true, mh: true },
    Coin { id: "xbtc", symbol: "XBTC", name: "Bitcoin Knots Cash", algo: Algo::Blake2b, port: 3441, us: true, mh: true },
    Coin { id: "north", symbol: "NORTH", name: "TrueNorth", algo: Algo::RandomNorth, port: 3321, us: true, mh: true },
    Coin { id: "scash", symbol: "SCASH", name: "Scash", algo: Algo::RandomXScash, port: 4011, us: true, mh: true },
    Coin { id: "vrsc", symbol: "VRSC", name: "Verus", algo: Algo::VerusHash, port: 3531, us: true, mh: true },
    Coin { id: "bc3", symbol: "BC3", name: "BitcoinIII", algo: Algo::Bc3Hash, port: 3611, us: true, mh: true },
    Coin { id: "excc", symbol: "EXCC", name: "ExchangeCoin", algo: Algo::Equihash1445, port: 3631, us: true, mh: true },
    Coin { id: "etc", symbol: "ETC", name: "Ethereum Classic", algo: Algo::Etchash, port: 3691, us: true, mh: true },
    Coin { id: "mca", symbol: "MCA", name: "Mercatura", algo: Algo::MercaHash, port: 3711, us: true, mh: true },
    // Havenite mines with two algorithms: KawPoW on graphics cards, Yespower on processors
    Coin { id: "havn", symbol: "HAVN", name: "Havenite (KawPoW)", algo: Algo::KawPow, port: 3731, us: true, mh: true },
    Coin { id: "havn-yespower", symbol: "HAVN", name: "Havenite (Yespower)", algo: Algo::Yespower, port: 3751, us: true, mh: true },
    // NEB: NVIDIA cards and the processor (EU server only)
    Coin { id: "neb", symbol: "NEB", name: "NEB", algo: Algo::NebHash, port: 3971, us: false, mh: true },
    // Epic Cash mines with two algorithms too: RandomX on processors, ProgPoW on graphics cards (EU server only)
    Coin { id: "epic", symbol: "EPIC", name: "Epic Cash (RandomX)", algo: Algo::EpicRandomX, port: 3791, us: false, mh: true },
    Coin { id: "epic-progpow", symbol: "EPIC", name: "Epic Cash (ProgPoW)", algo: Algo::EpicProgPow, port: 3811, us: false, mh: true },
    // both of the above in one: the processor and the cards take turns, block by block
    Coin { id: "epic-both", symbol: "EPIC", name: "Epic Cash (CPU + GPU)", algo: Algo::EpicBoth, port: 3791, us: false, mh: true },
    Coin { id: "btcz", symbol: "BTCZ", name: "BitcoinZ", algo: Algo::Zhash, port: 3671, us: true, mh: true },
    Coin { id: "yec", symbol: "YEC", name: "Ycash", algo: Algo::Equihash1927, port: 4031, us: true, mh: true },
    // Veil runs on the EU server only for now
    Coin { id: "veil", symbol: "VEIL", name: "Veil", algo: Algo::VeilProgPow, port: 3851, us: false, mh: true },
    Coin { id: "nemb", symbol: "NEMB", name: "Nember", algo: Algo::EmberPow, port: 3891, us: true, mh: true },
    Coin { id: "q512", symbol: "Q512", name: "Q512", algo: Algo::RxQ512, port: 3911, us: true, mh: true },
    Coin { id: "qbtc", symbol: "QBTC", name: "Qubitcoin", algo: Algo::QHash, port: 3951, us: true, mh: true },
];

/// The login for `wallet` and a worker name. Epic Cash logins are Epicbox addresses that may carry
/// an @domain: the Miners Haven pool takes the worker after '#' there, since a '.' would read as part
/// of the domain.
pub fn worker_login(algo: Algo, wallet: &str, worker: &str) -> String {
    if worker.is_empty() {
        wallet.to_string()
    } else if matches!(algo, Algo::EpicRandomX | Algo::EpicProgPow | Algo::EpicBoth) && wallet.contains('@') {
        format!("{wallet}#{worker}")
    } else {
        format!("{wallet}.{worker}")
    }
}

pub fn coin(id: &str) -> Option<&'static Coin> {
    let id = id.to_lowercase();
    COINS.iter().find(|c| c.id == id || c.symbol.eq_ignore_ascii_case(&id) || c.id.strip_prefix("dgb-") == Some(id.as_str()))
}

/// Miners Haven pool for a coin: PPLNS or SOLO, normal or "large / rental" port.
pub fn default_pool(coin_id: &str, solo: bool, large: bool) -> Option<String> {
    let c = coin(coin_id).filter(|c| c.mh)?;
    // BLAKE2b pools keep their main port for ASICs; graphics cards get a low-difficulty port (+2)
    let gpu_port = if c.algo == Algo::Blake2b && !large { 2 } else { 0 };
    Some(format!("{POOL_HOST}:{}", c.port + if solo { 10 } else { 0 } + if large { 1 } else { 0 } + gpu_port))
}

/// Where to mine. Both servers share one database, so balances and stats are the same either way.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Region {
    /// whichever answers fastest
    Auto,
    Eu,
    Us,
}

pub const HOST_EU: &str = "theminershaven.org";
pub const HOST_US: &str = "us.theminershaven.org";

impl Region {
    pub fn parse(s: &str) -> Region {
        match s.to_lowercase().as_str() {
            "eu" | "europe" | "de" => Region::Eu,
            "us" | "usa" | "na" => Region::Us,
            _ => Region::Auto,
        }
    }
    pub fn id(self) -> &'static str {
        match self {
            Region::Auto => "auto",
            Region::Eu => "eu",
            Region::Us => "us",
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            Region::Auto => "Auto (fastest)",
            Region::Eu => "EU - Germany",
            Region::Us => "US - St. Louis",
        }
    }
}

/// Round trip of a TCP connect to host:port, in milliseconds.
pub fn ping(host: &str, port: u16) -> Option<u32> {
    use std::net::{TcpStream, ToSocketAddrs};
    let addr = (host, port).to_socket_addrs().ok()?.next()?;
    let t = Instant::now();
    TcpStream::connect_timeout(&addr, Duration::from_secs(3)).ok()?;
    Some(t.elapsed().as_millis() as u32)
}

/// (EU ms, US ms) to this coin's pool port; None where it isn't reachable or doesn't run.
pub fn ping_regions(coin_id: &str) -> (Option<u32>, Option<u32>) {
    let Some(c) = coin(coin_id).filter(|c| c.mh) else { return (None, None) };
    let us = if c.us { std::thread::spawn({ let p = c.port; move || ping(HOST_US, p) }) } else { std::thread::spawn(|| None) };
    let eu = ping(HOST_EU, c.port);
    (eu, us.join().unwrap_or(None))
}

/// Miners Haven pools to use, best first: the chosen location, then the other one as a backup.
/// `pings` lets the caller pass measurements it already has (for Auto).
pub fn pool_list(coin_id: &str, solo: bool, large: bool, region: Region, pings: Option<(Option<u32>, Option<u32>)>) -> Vec<String> {
    let Some(c) = coin(coin_id).filter(|c| c.mh) else { return vec![] };
    let solo_off = if solo { 10 } else { 0 };
    let gpu_port = if c.algo == Algo::Blake2b && !large { 2 } else { 0 };
    // BC3 on a graphics card is hundreds of times faster than on a processor: start on the port with
    // the higher difficulty (the same one --large picks) instead of flooding the pool with small shares
    let large = large || (c.algo == Algo::Bc3Hash && !crate::gpu::list_gpus().is_empty());
    // EXCC: a card finds a difficulty-1 share every few hundredths of a second, so it starts on the higher port too
    let large = large || c.algo == Algo::Equihash1445;
    // Epic on a card: the normal GPU port starts at difficulty 200,000, a few dozen shares a second for
    // one card, and the pool closes connections that send faster than it can check shares
    let large = large || c.algo == Algo::EpicProgPow;
    // BitcoinZ: the same Equihash 144,5 speed as EXCC, so the higher-difficulty port too
    let large = large || c.algo == Algo::Zhash;
    let port = c.port + solo_off + if large { 1 } else { 0 } + gpu_port;
    let eu = format!("{HOST_EU}:{port}");
    let us = format!("{HOST_US}:{port}");
    if !c.us {
        return vec![eu];
    }
    let us_first = match region {
        Region::Eu => false,
        Region::Us => true,
        Region::Auto => match pings.unwrap_or_else(|| ping_regions(coin_id)) {
            (Some(e), Some(u)) => u < e,
            (None, Some(_)) => true,
            _ => false,
        },
    };
    if us_first { vec![us, eu] } else { vec![eu, us] }
}

/// Pool id on theminershaven.org (for the stats page link).
pub fn pool_id(coin_id: &str, solo: bool) -> String {
    let c = coin(coin_id).map(|c| c.id).unwrap_or(coin_id);
    // the pool names on the site differ from a few of the miner's coin ids
    let c = match c { "prl" => "pearl", "erg" => "ergo", "north" => "truenorth", "epic" | "epic-both" => "epic-randomx", other => other };
    format!("{c}-{}", if solo { "solo" } else { "pplns" })
}

#[cfg(test)]
mod pool_id_tests {
    #[test]
    fn site_pool_names() {
        assert_eq!(super::pool_id("erg", true), "ergo-solo");
        assert_eq!(super::pool_id("erg", false), "ergo-pplns");
        assert_eq!(super::pool_id("north", true), "truenorth-solo");
        assert_eq!(super::pool_id("prl", false), "pearl-pplns");
        assert_eq!(super::pool_id("abrs", true), "abrs-solo");
        assert_eq!(super::pool_id("epic", false), "epic-randomx-pplns");
        assert_eq!(super::pool_id("epic-progpow", true), "epic-progpow-solo");
    }
}

pub fn default_threads() -> usize {
    let cores = num_cpus::get();
    (if cores > 4 { cores - 1 } else { cores }).max(1)
}

#[derive(Clone, Debug)]
pub struct Config {
    pub algo: Algo,
    pub pools: Vec<String>,
    pub login: String,
    pub pass: String,
    pub threads: usize,
    pub light: bool,
    /// GPU indexes to use (empty = all)
    pub gpus: Vec<usize>,
}

/// Live numbers for display. Everything is safe to read from any thread.
pub struct Stats {
    pub accepted: AtomicU64,
    pub rejected: AtomicU64,
    pub height: AtomicU64,
    pub difficulty: AtomicU64,
    pub connected: AtomicBool,
    pub huge_pages: AtomicBool,
    pub pool: Mutex<String>,
    pub status: Mutex<String>,
    /// hashes per second over the last ~10 s
    pub hashrate: Mutex<f64>,
    /// one hashrate sample every 5 s, newest last (up to 30 minutes)
    pub history: Mutex<VecDeque<f64>>,
    /// per-device lines for the GPU backend, e.g. "GPU0 RTX 5060 Ti  31.2 MH/s  61C"
    pub devices: Mutex<Vec<String>>,
    /// share difficulty as the pool states it (set by backends whose difficulty isn't a whole number)
    pub diff_text: Mutex<String>,
    /// hottest GPU in °C (0 = unknown / not a GPU coin)
    pub gpu_temp: AtomicU64,
    /// processor temperature in °C (0 = not reported by this computer)
    pub cpu_temp: AtomicU64,
    /// A dev fee slice is running: shares and connections belong to the developer, not the user.
    pub fee: AtomicBool,
    /// When the connection last moved between the user's pool and the dev fee destination.
    pub switched: Mutex<Instant>,
    pub started: Instant,
}

impl Stats {
    pub fn new() -> Stats {
        Stats {
            accepted: AtomicU64::new(0),
            rejected: AtomicU64::new(0),
            height: AtomicU64::new(0),
            difficulty: AtomicU64::new(0),
            connected: AtomicBool::new(false),
            huge_pages: AtomicBool::new(false),
            pool: Mutex::new(String::new()),
            status: Mutex::new("connecting".into()),
            hashrate: Mutex::new(0.0),
            history: Mutex::new(VecDeque::new()),
            devices: Mutex::new(Vec::new()),
            diff_text: Mutex::new(String::new()),
            gpu_temp: AtomicU64::new(0),
            cpu_temp: AtomicU64::new(0),
            fee: AtomicBool::new(false),
            switched: Mutex::new(Instant::now() - Duration::from_secs(3600)),
            started: Instant::now(),
        }
    }

    pub fn set_status(&self, s: &str) {
        *self.status.lock().unwrap() = s.to_string();
    }

    /// Common handling of connection and share events.
    pub fn pool_event(&self, ev: Event, log: &Log) {
        match ev {
            Event::Connected(p) => {
                self.connected.store(true, Ordering::SeqCst);
                if self.fee.load(Ordering::SeqCst) {
                    log(&format!("dev fee: connected to {p}"));
                } else {
                    *self.pool.lock().unwrap() = p.clone();
                    log(&format!("connected to {p}"));
                }
            }
            // shares found during a dev fee slice are the developer's: keep them out of the user's totals
            // a share found just before a switch belongs to the previous connection; its rejection is not the user's
            Event::Rejected(_) if self.switched.lock().unwrap().elapsed() < Duration::from_secs(8) => {}
            Event::Accepted if self.fee.load(Ordering::SeqCst) => log("dev fee: share accepted"),
            Event::Rejected(e) if self.fee.load(Ordering::SeqCst) => log(&format!("dev fee: share rejected: {e}")),
            Event::Disconnected(e) => {
                self.connected.store(false, Ordering::SeqCst);
                self.set_status("reconnecting");
                log(&format!("connection lost ({e}), retrying in 5s"));
            }
            Event::Accepted => {
                let a = self.accepted.fetch_add(1, Ordering::Relaxed) + 1;
                let r = self.rejected.load(Ordering::Relaxed);
                log(&format!("share accepted  ({a}/{})", a + r));
            }
            Event::Rejected(e) => {
                self.rejected.fetch_add(1, Ordering::Relaxed);
                log(&format!("share rejected: {e}"));
            }
            Event::NewJob(_) => {}
        }
    }
}

/// A running algorithm backend.
pub trait Backend: Send {
    fn stop(&mut self);
}

/// Measure the hashrate from a hash counter every 0.5 s until `stop` is set.
pub fn spawn_meter(stats: Arc<Stats>, stop: Arc<AtomicBool>, total: Arc<dyn Fn() -> u64 + Send + Sync>) -> JoinHandle<()> {
    std::thread::spawn(move || {
        let mut window: VecDeque<(Instant, u64)> = VecDeque::new();
        let mut last_sample = Instant::now();
        while !stop.load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(500));
            let now = Instant::now();
            let t = total();
            window.push_back((now, t));
            while window.len() > 2 && now.duration_since(window[0].0) > Duration::from_secs(10) {
                window.pop_front();
            }
            let (t0, h0) = window[0];
            let dt = now.duration_since(t0).as_secs_f64();
            let rate = if dt > 0.5 { t.saturating_sub(h0) as f64 / dt } else { 0.0 };
            *stats.hashrate.lock().unwrap() = rate;
            if last_sample.elapsed() >= Duration::from_secs(5) {
                last_sample = now;
                let mut h = stats.history.lock().unwrap();
                h.push_back(rate);
                while h.len() > 360 {
                    h.pop_front();
                }
            }
        }
    })
}

/// A running miner. Call `stop()` (or drop it) to shut everything down and free memory.
pub struct Engine {
    backend: Option<Box<dyn Backend>>,
    pub stats: Arc<Stats>,
    report: Arc<AtomicBool>,
}

impl Engine {
    pub fn start(cfg: Config, log: Log) -> Engine {
        let stats = Arc::new(Stats::new());
        SOLUTIONS.store(matches!(cfg.algo, Algo::Equihash1445 | Algo::Zhash | Algo::Equihash1927), Ordering::Relaxed);
        let route = crate::fee::Route::new(&cfg);
        log(&crate::fee::notice(&cfg));
        let backend = match cfg.algo {
            Algo::RandomX | Algo::RxQ512 => crate::rxminer::start(&cfg, route.clone(), stats.clone(), log.clone()),
            Algo::QPow => crate::qtcminer::start(&cfg, route.clone(), stats.clone(), log.clone()),
            Algo::KawPow | Algo::EvrProgPow | Algo::FiroPow | Algo::ProgPowZ | Algo::Etchash | Algo::EpicProgPow | Algo::VeilProgPow | Algo::EmberPow => crate::gpu::start(&cfg, route.clone(), stats.clone(), log.clone()),
            Algo::Pearl => crate::pearlminer::start(&cfg, route.clone(), stats.clone(), log.clone()),
            Algo::Skein | Algo::Qubit => crate::dgbminer::start(&cfg, route.clone(), stats.clone(), log.clone()),
            Algo::Autolykos => crate::ergominer::start(&cfg, route.clone(), stats.clone(), log.clone()),
            Algo::Blake2b => crate::blake2bminer::start(&cfg, route.clone(), stats.clone(), log.clone()),
            Algo::QHash => crate::qhashminer::start(&cfg, route.clone(), stats.clone(), log.clone()),
            Algo::RandomNorth => crate::northminer::start(&cfg, route.clone(), stats.clone(), log.clone()),
            Algo::RandomXScash => crate::scashminer::start(&cfg, route.clone(), stats.clone(), log.clone()),
            Algo::VerusHash => crate::verusminer::start(&cfg, route.clone(), stats.clone(), log.clone()),
            Algo::Bc3Hash => crate::bc3miner::start(&cfg, route.clone(), stats.clone(), log.clone()),
            Algo::MercaHash => crate::mcaminer::start(&cfg, route.clone(), stats.clone(), log.clone()),
            Algo::Yespower => crate::yespowerminer::start(&cfg, route.clone(), stats.clone(), log.clone()),
            Algo::NebHash => crate::nebminer::start(&cfg, route.clone(), stats.clone(), log.clone()),
            Algo::Equihash1445 => crate::exccminer::start(&cfg, route.clone(), stats.clone(), log.clone()),
            Algo::EpicRandomX => crate::epicminer::start(&cfg, route.clone(), stats.clone(), log.clone()),
            Algo::EpicBoth => crate::epicboth::start(&cfg, stats.clone(), log.clone()),
            Algo::Equihash1927 => crate::btczminer::start(&crate::btczminer::YEC, &cfg, route.clone(), stats.clone(), log.clone()),
            Algo::Zhash => crate::btczminer::start(&crate::btczminer::BTCZ, &cfg, route.clone(), stats.clone(), log.clone()),
        };
        // a speed line in the log once a minute
        let report = Arc::new(AtomicBool::new(false));
        {
            let (st, stop, lg) = (stats.clone(), report.clone(), log.clone());
            std::thread::spawn(move || {
                let mut n = 0;
                let mut hot = false;
                while !stop.load(Ordering::SeqCst) {
                    std::thread::sleep(Duration::from_secs(1));
                    n += 1;
                    if n % 3 == 1 {
                        let c = crate::cputemp::read().map(|c| c.round() as u64).unwrap_or(0);
                        st.cpu_temp.store(c, Ordering::Relaxed);
                        if c >= 95 && !hot {
                            lg(&format!("the processor is running hot ({c}C) - check its cooler"));
                        }
                        hot = c >= 90;
                    }
                    if n % 60 == 0 {
                        let mut temps = String::new();
                        let (c, g) = (st.cpu_temp.load(Ordering::Relaxed), st.gpu_temp.load(Ordering::Relaxed));
                        if c > 0 {
                            temps += &format!("  CPU {c}C");
                        }
                        if g > 0 {
                            temps += &format!("  GPU {g}C");
                        }
                        lg(&format!("speed {}  accepted {}  rejected {}{temps}", hr(*st.hashrate.lock().unwrap()),
                            st.accepted.load(Ordering::Relaxed), st.rejected.load(Ordering::Relaxed)));
                        for d in st.devices.lock().unwrap().iter() {
                            lg(&format!("  {d}"));
                        }
                    }
                }
            });
        }
        crate::fee::spawn(route, stats.clone(), report.clone(), log.clone());
        Engine { backend: Some(backend), stats, report }
    }

    /// Stop mining, disconnect and release memory.
    pub fn stop(&mut self) {
        self.report.store(true, Ordering::SeqCst);
        if let Some(mut b) = self.backend.take() {
            b.stop();
        }
        self.stats.connected.store(false, Ordering::SeqCst);
        *self.stats.hashrate.lock().unwrap() = 0.0;
        self.stats.set_status("stopped");
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        if self.backend.is_some() {
            self.stop();
        }
    }
}

/// Equihash speeds are counted in solutions, not hashes: set while an Equihash coin is running.
pub static SOLUTIONS: AtomicBool = AtomicBool::new(false);

pub fn hr(h: f64) -> String {
    if SOLUTIONS.load(Ordering::Relaxed) {
        return if h >= 1000.0 { format!("{:.2} kSol/s", h / 1000.0) } else { format!("{h:.1} Sol/s") };
    }
    if h >= 1e15 {
        format!("{:.2} PH/s", h / 1e15)
    } else if h >= 1e12 {
        format!("{:.2} TH/s", h / 1e12)
    } else if h >= 1e9 {
        format!("{:.2} GH/s", h / 1e9)
    } else if h >= 1e6 {
        format!("{:.2} MH/s", h / 1e6)
    } else if h >= 1000.0 {
        format!("{:.2} kH/s", h / 1000.0)
    } else {
        format!("{h:.1} H/s")
    }
}

pub fn timestamp() -> String {
    chrono::Local::now().format("%H:%M:%S").to_string()
}

#[cfg(test)]
mod port_tests {
    use super::*;

    /// The ports the Miners Haven servers listen on (PPLNS; SOLO is +10, high difficulty +1).
    #[test]
    fn ports_match_the_pools() {
        let want = [("qrl", 3181), ("qtc", 3101), ("abrs", 3161), ("fpow", 3361), ("vrsc", 3531), ("firo", 3121), ("zano", 3061), ("prl", 3001),
            ("erg", 3141), ("xbtc", 3441), ("north", 3321), ("bc3", 3611), ("excc", 3631), ("etc", 3691), ("mca", 3711),
            ("havn", 3731), ("havn-yespower", 3751), ("slnt", 3771), ("epic", 3791), ("epic-progpow", 3811), ("nemb", 3891), ("q512", 3911), ("qbtc", 3951), ("neb", 3971), ("scash", 4011), ("btcz", 3671), ("yec", 4031)];
        for (id, port) in want {
            assert_eq!(coin(id).unwrap().port, port, "{id}");
        }
    }

    #[test]
    fn no_two_pools_share_a_port() {
        let mut seen = std::collections::HashMap::new();
        // "epic-both" is the two Epic entries together and uses their ports
        for c in COINS.iter().filter(|c| c.mh && c.algo != Algo::EpicBoth) {
            for p in [c.port, c.port + 1, c.port + 10, c.port + 11] {
                if let Some(other) = seen.insert(p, c.id) {
                    panic!("port {p} used by both {other} and {}", c.id);
                }
            }
        }
    }
}
