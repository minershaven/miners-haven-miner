//! Profit switching: mine whichever Miners Haven coin pays the most for this computer's hardware.
//!
//! - What a hash per second earns per day for each coin comes from theminershaven.org/profit.json (worked out on the
//!   server from block reward, price and network difficulty, refreshed every 2 minutes).
//! - What this computer does on each algorithm comes from a short benchmark the first time (saved in bench.json next
//!   to the app settings) and is refined from the real hashrate while mining.
//! - Each "slot" picks its own coin: the processor and every graphics card separately ("devices" mode), or the whole
//!   computer together ("rig" mode). A slot only mines coins it can be paid for: a wallet address for the coin, or an
//!   exchange account ("btc:bc1...") on pools that pay those.
//! - Every 5 minutes the slot moves to the best coin if it pays at least 5% more and the current one has run for 10
//!   minutes.

use crate::engine::{self, hr, Algo, Coin, Config, Engine, Log, Region, Stats};
use std::collections::{BTreeMap, HashMap};
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

pub const PROFIT_URL_HOST: &str = "theminershaven.org";
pub const PROFIT_URL_PATH: &str = "/profit.json";
pub const CHECK_EVERY: Duration = Duration::from_secs(300);
pub const MIN_GAIN: f64 = 1.05;
pub const MIN_STAY: Duration = Duration::from_secs(600);
const BENCH_SECS: u64 = 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// processor and each graphics card choose their own coin
    Devices,
    /// one coin for the whole computer
    Rig,
}

impl Mode {
    pub fn parse(s: &str) -> Mode {
        if s.eq_ignore_ascii_case("rig") { Mode::Rig } else { Mode::Devices }
    }
}

#[derive(Clone, Debug)]
pub struct SwitchConfig {
    pub mode: Mode,
    /// coin id -> wallet address
    pub wallets: BTreeMap<String, String>,
    /// "ticker:address" paid through ChangeNOW, used for coins without an address on pools that support it
    pub exchange: Option<String>,
    pub worker: String,
    pub solo: bool,
    pub large: bool,
    pub region: Region,
    /// CPU threads (0 = leave the processor out)
    pub threads: usize,
    pub light: bool,
    /// graphics cards to use (empty = all, [usize::MAX] = none)
    pub gpus: Vec<usize>,
}

/// One coin's line in profit.json.
#[derive(Clone, Debug, Default)]
pub struct Profit {
    pub symbol: String,
    pub usd_per_hash_day: Option<f64>,
    pub exchange_payouts: bool,
    pub excluded: Option<String>,
}

/// Fetch profit.json (coin id -> profit).
pub fn fetch_profit() -> Result<HashMap<String, Profit>, String> {
    let body = https_get(PROFIT_URL_HOST, PROFIT_URL_PATH)?;
    let v: serde_json::Value = serde_json::from_str(&body).map_err(|e| format!("profit.json: {e}"))?;
    let coins = v.get("coins").and_then(|c| c.as_object()).ok_or("profit.json has no coins")?;
    Ok(coins.iter().map(|(id, c)| {
        (id.clone(), Profit {
            symbol: c.get("symbol").and_then(|x| x.as_str()).unwrap_or(id).to_string(),
            usd_per_hash_day: c.get("usd_per_hash_day").and_then(|x| x.as_f64()).filter(|x| x.is_finite() && *x > 0.0),
            exchange_payouts: c.get("exchange_payouts").and_then(|x| x.as_bool()).unwrap_or(false),
            excluded: c.get("excluded").and_then(|x| x.as_str()).map(String::from),
        })
    }).collect())
}

/// Minimal HTTPS GET with certificate checking (webpki roots).
fn https_get(host: &str, path: &str) -> Result<String, String> {
    static CFG: std::sync::OnceLock<Arc<rustls::ClientConfig>> = std::sync::OnceLock::new();
    let cfg = CFG.get_or_init(|| {
        let mut roots = rustls::RootCertStore::empty();
        roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
        // extra roots for networks that inspect HTTPS (company proxies): the usual SSL_CERT_FILE variable
        if let Ok(f) = std::env::var("SSL_CERT_FILE") {
            use rustls::pki_types::pem::PemObject;
            if let Ok(certs) = rustls::pki_types::CertificateDer::pem_file_iter(f) {
                for c in certs.flatten() {
                    let _ = roots.add(c);
                }
            }
        }
        let provider = Arc::new(rustls::crypto::ring::default_provider());
        Arc::new(rustls::ClientConfig::builder_with_provider(provider).with_safe_default_protocol_versions().expect("tls versions")
            .with_root_certificates(roots).with_no_client_auth())
    }).clone();
    let addr = (host, 443).to_socket_addrs().map_err(|e| format!("can't resolve {host}: {e}"))?.next().ok_or("no address")?;
    let tcp = TcpStream::connect_timeout(&addr, Duration::from_secs(10)).map_err(|e| e.to_string())?;
    tcp.set_read_timeout(Some(Duration::from_secs(20))).ok();
    let name = rustls::pki_types::ServerName::try_from(host.to_string()).map_err(|e| e.to_string())?;
    let conn = rustls::ClientConnection::new(cfg, name).map_err(|e| e.to_string())?;
    let mut tls = rustls::StreamOwned::new(conn, tcp);
    write!(tls, "GET {path} HTTP/1.1\r\nHost: {host}\r\nUser-Agent: MinersHavenMiner/{}\r\nAccept: application/json\r\nConnection: close\r\n\r\n",
        env!("CARGO_PKG_VERSION")).map_err(|e| e.to_string())?;
    let mut raw = Vec::new();
    // servers often close without a TLS close_notify; whatever arrived is the response
    let _ = tls.read_to_end(&mut raw);
    let text = String::from_utf8_lossy(&raw).to_string();
    let (head, body) = text.split_once("\r\n\r\n").ok_or("bad HTTP response")?;
    if !head.starts_with("HTTP/1.1 200") && !head.starts_with("HTTP/1.0 200") {
        return Err(head.lines().next().unwrap_or("HTTP error").to_string());
    }
    if head.to_ascii_lowercase().contains("transfer-encoding: chunked") {
        return Ok(dechunk(body));
    }
    Ok(body.to_string())
}

fn dechunk(mut s: &str) -> String {
    let mut out = String::new();
    while let Some((size, rest)) = s.split_once("\r\n") {
        let n = usize::from_str_radix(size.trim(), 16).unwrap_or(0);
        if n == 0 || rest.len() < n {
            break;
        }
        out.push_str(&rest[..n]);
        s = rest[n..].trim_start_matches("\r\n");
    }
    out
}

// ---------------------------------------------------------------- devices and benchmarks

/// What a slot mines with.
#[derive(Clone, Debug, PartialEq)]
pub enum Device {
    Cpu { threads: usize },
    Gpu { index: usize, name: String },
}

impl Device {
    fn key(&self, algo: Algo, light: bool) -> String {
        match self {
            Device::Cpu { threads } => format!("cpu/{threads}/{}/{}", if light { "light" } else { "fast" }, algo.name()),
            Device::Gpu { index, name } => format!("gpu/{index}/{name}/{}", algo.name()),
        }
    }
    pub fn label(&self) -> String {
        match self {
            Device::Cpu { threads } => format!("CPU ({threads} threads)"),
            Device::Gpu { index, name } => format!("GPU{index} {name}"),
        }
    }
    /// can this device mine the algorithm on its own
    fn can(&self, algo: Algo, pearl_cards: &[usize]) -> bool {
        match self {
            // QPoW and Pearl run on the processor too, but far slower than on a card: kept for cards
            Device::Cpu { .. } => matches!(algo, Algo::RandomX | Algo::RxQ512 | Algo::RandomNorth | Algo::RandomXScash | Algo::VerusHash | Algo::Bc3Hash | Algo::MercaHash),
            Device::Gpu { index, .. } => match algo {
                Algo::Pearl => pearl_cards.contains(index),
                // EXCC is not part of profit switching (its speed is in solutions, not hashes)
                Algo::Equihash1445 | Algo::Zhash | Algo::Equihash1927 => false,
                a => a.gpu() || a == Algo::QPow || a == Algo::Bc3Hash || a == Algo::MercaHash,
            },
        }
    }
}

fn bench_path() -> std::path::PathBuf {
    let base = std::env::var("APPDATA")
        .map(std::path::PathBuf::from)
        .or_else(|_| std::env::var("HOME").map(|h| std::path::Path::new(&h).join(".config")))
        .unwrap_or_else(|_| std::path::PathBuf::from("."));
    base.join("MinersHavenMiner").join("bench.json")
}

/// Saved hashrates per device and algorithm (H/s).
#[derive(Default)]
pub struct Benchmarks(BTreeMap<String, f64>);

impl Benchmarks {
    pub fn load() -> Benchmarks {
        Benchmarks(std::fs::read_to_string(bench_path()).ok().and_then(|s| serde_json::from_str(&s).ok()).unwrap_or_default())
    }
    fn save(&self) {
        let p = bench_path();
        if let Some(d) = p.parent() {
            let _ = std::fs::create_dir_all(d);
        }
        if let Ok(s) = serde_json::to_string_pretty(&self.0) {
            let _ = std::fs::write(p, s);
        }
    }
    fn get(&self, dev: &Device, algo: Algo, light: bool) -> Option<f64> {
        self.0.get(&dev.key(algo, light)).copied()
    }
    fn set(&mut self, dev: &Device, algo: Algo, light: bool, rate: f64) {
        self.0.insert(dev.key(algo, light), rate);
        self.save();
    }
    /// Blend in a hashrate measured while mining (it includes real-world effects a short benchmark misses).
    fn learn(&mut self, dev: &Device, algo: Algo, light: bool, rate: f64) {
        if rate <= 0.0 {
            return;
        }
        let v = match self.get(dev, algo, light) {
            Some(old) if old > 0.0 => 0.5 * old + 0.5 * rate,
            _ => rate,
        };
        self.set(dev, algo, light, v);
    }
}

fn run_bench(dev: &Device, algo: Algo, light: bool, log: &Log) -> f64 {
    let secs = BENCH_SECS;
    let quiet: Log = Arc::new(|_: &str| {});
    match (dev, algo) {
        (Device::Cpu { threads }, Algo::RandomX) => crate::rxminer::bench(*threads, light, secs, quiet),
        (Device::Cpu { threads }, Algo::RxQ512) => crate::rxminer::bench_algo(Algo::RxQ512, *threads, light, secs, quiet),
        (Device::Cpu { threads }, Algo::RandomNorth) => crate::northminer::bench(*threads, light, secs, quiet),
        (Device::Cpu { threads }, Algo::RandomXScash) => crate::scashminer::bench(*threads, light, secs, quiet),
        (Device::Cpu { threads }, Algo::VerusHash) => crate::verusminer::bench(*threads, secs, quiet),
        (Device::Cpu { threads }, Algo::Bc3Hash) => crate::bc3miner::bench(*threads, secs, quiet),
        (Device::Cpu { threads }, Algo::MercaHash) => crate::mcaminer::bench(*threads, secs, quiet),
        (Device::Gpu { index, .. }, Algo::MercaHash) => crate::mcaminer::bench_gpu(&[*index], secs, quiet),
        (Device::Gpu { index, .. }, Algo::QPow) => crate::gpu::bench_qpow(&[*index], secs, quiet),
        (Device::Gpu { index, .. }, Algo::Bc3Hash) => crate::bc3miner::bench_gpu(&[*index], secs, quiet),
        (Device::Gpu { index, .. }, Algo::Autolykos) => crate::ergominer::bench(&[*index], secs, quiet),
        (Device::Gpu { index, .. }, Algo::Blake2b) => crate::blake2bminer::bench(&[*index], secs, quiet),
        (Device::Gpu { index, .. }, Algo::QHash) => crate::qhashminer::bench(&[*index], secs, quiet),
        (Device::Gpu { index, .. }, Algo::Pearl) => crate::pearlminer::bench_gpu(*index, secs, log).unwrap_or(0.0),
        (Device::Gpu { index, .. }, a @ (Algo::KawPow | Algo::EvrProgPow | Algo::FiroPow | Algo::ProgPowZ | Algo::Etchash | Algo::EpicProgPow | Algo::VeilProgPow | Algo::EmberPow)) => crate::gpu::bench(a, &[*index], secs, quiet),
        _ => 0.0,
    }
}

// ---------------------------------------------------------------- slots

/// A group of devices that mines one coin at a time.
#[derive(Clone, Debug)]
pub struct Slot {
    pub name: String,
    pub devices: Vec<Device>,
}

/// Live state of a slot for display.
#[derive(Clone)]
pub struct SlotStatus {
    pub name: String,
    pub coin: Option<String>,
    pub symbol: String,
    pub usd_day: f64,
    pub stats: Option<Arc<Stats>>,
    /// every candidate coin and what this slot would earn on it (USD/day), best first
    pub table: Vec<(String, f64)>,
}

#[derive(Clone, Default)]
pub struct Status {
    pub slots: Vec<SlotStatus>,
    pub phase: String,
    pub last_check: Option<Instant>,
}

struct Running {
    coin: &'static Coin,
    usd_day: f64,
    since: Instant,
    engine: Engine,
}

/// The running profit switcher. Drop it or call `stop()` to end mining.
pub struct Switcher {
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
    pub status: Arc<Mutex<Status>>,
}

impl Switcher {
    pub fn start(cfg: SwitchConfig, log: Log) -> Switcher {
        let stop = Arc::new(AtomicBool::new(false));
        let status = Arc::new(Mutex::new(Status { phase: "starting".into(), ..Default::default() }));
        let handle = {
            let (stop, status) = (stop.clone(), status.clone());
            std::thread::spawn(move || run(cfg, log, stop, status))
        };
        Switcher { stop, handle: Some(handle), status }
    }

    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        self.status.lock().unwrap().phase = "stopped".into();
    }
}

impl Drop for Switcher {
    fn drop(&mut self) {
        self.stop();
    }
}

fn slots(cfg: &SwitchConfig) -> Vec<Slot> {
    let gpus: Vec<Device> = if cfg.gpus == vec![usize::MAX] {
        vec![]
    } else {
        crate::gpu::list_gpus().into_iter()
            .filter(|g| cfg.gpus.is_empty() || cfg.gpus.contains(&g.index))
            .map(|g| Device::Gpu { index: g.index, name: g.name })
            .collect()
    };
    let cpu = (cfg.threads > 0).then(|| Device::Cpu { threads: cfg.threads });
    match cfg.mode {
        Mode::Rig => {
            let mut d: Vec<Device> = cpu.into_iter().collect();
            d.extend(gpus);
            vec![Slot { name: "rig".into(), devices: d }]
        }
        Mode::Devices => {
            let mut v: Vec<Slot> = cpu.into_iter().map(|d| Slot { name: "cpu".into(), devices: vec![d] }).collect();
            v.extend(gpus.into_iter().map(|d| {
                let name = match &d { Device::Gpu { index, .. } => format!("gpu{index}"), _ => unreachable!() };
                Slot { name, devices: vec![d] }
            }));
            v
        }
    }
}

/// Coins this miner can be paid for, from Miners Haven's list.
fn payable(cfg: &SwitchConfig, profit: &HashMap<String, Profit>) -> Vec<(&'static Coin, String)> {
    engine::COINS.iter().filter(|c| c.mh).filter_map(|c| {
        let w = cfg.wallets.get(c.id).map(|w| w.trim().to_string()).filter(|w| !w.is_empty());
        let login = w.or_else(|| {
            let ex = profit.get(c.id).map(|p| p.exchange_payouts).unwrap_or(false);
            cfg.exchange.clone().filter(|_| ex)
        })?;
        Some((c, login))
    }).collect()
}

fn slot_value(slot: &Slot, algo: Algo, light: bool, bench: &Benchmarks, pearl_cards: &[usize]) -> Option<f64> {
    let mut total = 0.0;
    let mut any = false;
    for d in &slot.devices {
        if d.can(algo, pearl_cards) {
            if let Some(r) = bench.get(d, algo, light) {
                total += r;
                any = true;
            }
        }
    }
    any.then_some(total)
}

fn engine_config(slot: &Slot, coin: &Coin, login: &str, cfg: &SwitchConfig, pings: &mut HashMap<String, (Option<u32>, Option<u32>)>) -> Config {
    let pearl = crate::pearlminer::cards().into_iter().filter_map(|(_, g)| g.map(|g| g.index)).collect::<Vec<_>>();
    let mut threads = 0;
    let mut gpus = Vec::new();
    for d in &slot.devices {
        if !d.can(coin.algo, &pearl) {
            continue;
        }
        match d {
            Device::Cpu { threads: t } => threads = *t,
            Device::Gpu { index, .. } => gpus.push(*index),
        }
    }
    // no card for this coin in the slot: keep the cards out
    if gpus.is_empty() {
        gpus = vec![usize::MAX];
    }
    let p = *pings.entry(coin.id.to_string()).or_insert_with(|| engine::ping_regions(coin.id));
    let pools = engine::pool_list(coin.id, cfg.solo, cfg.large, cfg.region, Some(p));
    let worker = {
        let w = cfg.worker.trim().replace(['.', ' '], "-");
        let w = if w.is_empty() { "rig".to_string() } else { w };
        if slot.name == "rig" { w } else { format!("{w}-{}", slot.name) }
    };
    Config { algo: coin.algo, pools, login: format!("{login}.{worker}"), pass: "x".into(), threads, light: cfg.light, gpus }
}

fn sleep_unless(stop: &AtomicBool, d: Duration) -> bool {
    let end = Instant::now() + d;
    while Instant::now() < end {
        if stop.load(Ordering::SeqCst) {
            return false;
        }
        std::thread::sleep(Duration::from_millis(250));
    }
    !stop.load(Ordering::SeqCst)
}

fn usd(v: f64) -> String {
    if v >= 1.0 { format!("${v:.2}") } else if v >= 0.01 { format!("${v:.3}") } else { format!("${v:.4}") }
}

fn run(cfg: SwitchConfig, log: Log, stop: Arc<AtomicBool>, status: Arc<Mutex<Status>>) {
    let slots = slots(&cfg);
    if slots.is_empty() || slots.iter().all(|s| s.devices.is_empty()) {
        log("profit switching: no processor threads or graphics cards selected");
        status.lock().unwrap().phase = "nothing to mine with".into();
        return;
    }
    let pearl_cards: Vec<usize> = crate::pearlminer::cards().into_iter().filter_map(|(_, g)| g.map(|g| g.index)).collect();
    let mut bench = Benchmarks::load();
    let mut running: Vec<Option<Running>> = slots.iter().map(|_| None).collect();
    let mut pings = HashMap::new();
    let mut profit: HashMap<String, Profit> = HashMap::new();
    let mut first = true;

    loop {
        status.lock().unwrap().phase = "checking prices".into();
        match fetch_profit() {
            Ok(p) => profit = p,
            Err(e) => {
                log(&format!("profit switching: could not load prices ({e}); keeping the current coins"));
                if profit.is_empty() && !sleep_unless(&stop, Duration::from_secs(30)) {
                    break;
                }
                if profit.is_empty() {
                    continue;
                }
            }
        }
        let coins = payable(&cfg, &profit);
        let priced: Vec<(&'static Coin, String, f64)> = coins.iter()
            .filter_map(|(c, l)| profit.get(c.id).and_then(|p| p.usd_per_hash_day).map(|v| (*c, l.clone(), v)))
            .collect();
        if first {
            let have: Vec<&str> = coins.iter().map(|(c, _)| c.symbol).collect();
            log(&format!("profit switching ({}) between: {}", if cfg.mode == Mode::Rig { "whole rig" } else { "each device on its own" },
                if have.is_empty() { "nothing yet".to_string() } else { have.join(", ") }));
            for (c, _) in &coins {
                if let Some(why) = profit.get(c.id).and_then(|p| p.excluded.clone()) {
                    log(&format!("  {} is left out: {why}", c.symbol));
                }
            }
            if priced.is_empty() {
                log("profit switching: add a wallet address for at least one priced coin (QRL, Verus, Zano, Firo, Ergo, Quantus)");
                status.lock().unwrap().phase = "no payable coin".into();
                break;
            }
        }

        // benchmark what's missing, slot by slot
        for slot in &slots {
            for d in &slot.devices {
                for (c, _, _) in &priced {
                    if !d.can(c.algo, &pearl_cards) || bench.get(d, c.algo, cfg.light).is_some() {
                        continue;
                    }
                    if stop.load(Ordering::SeqCst) {
                        break;
                    }
                    // a benchmark needs the device to itself
                    if let Some(i) = slots.iter().position(|s| s.name == slot.name) {
                        if let Some(r) = running[i].take() {
                            let mut e = r.engine;
                            e.stop();
                        }
                    }
                    status.lock().unwrap().phase = format!("benchmarking {} on {}", c.algo.name(), d.label());
                    log(&format!("benchmarking {} on {} ({BENCH_SECS} s)...", c.algo.name(), d.label()));
                    let r = run_bench(d, c.algo, cfg.light, &log);
                    log(&format!("  {} on {}: {}", c.algo.name(), d.label(), hr(r)));
                    bench.set(d, c.algo, cfg.light, r);
                }
            }
        }
        if stop.load(Ordering::SeqCst) {
            break;
        }

        // choose per slot
        let mut slot_status = Vec::new();
        for (i, slot) in slots.iter().enumerate() {
            let mut table: Vec<(&'static Coin, String, f64)> = priced.iter()
                .filter_map(|(c, l, v)| slot_value(slot, c.algo, cfg.light, &bench, &pearl_cards).map(|rate| (*c, l.clone(), rate * v)))
                .filter(|x| x.2 > 0.0)
                .collect();
            table.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));

            // learn the real hashrate of what ran (at least 5 minutes in)
            if let Some(r) = &running[i] {
                if r.since.elapsed() >= Duration::from_secs(300) {
                    let h: Vec<f64> = r.engine.stats.history.lock().unwrap().iter().rev().take(60).copied().collect();
                    if !h.is_empty() && slot.devices.len() == 1 {
                        let avg = h.iter().sum::<f64>() / h.len() as f64;
                        bench.learn(&slot.devices[0], r.coin.algo, cfg.light, avg);
                    }
                }
            }

            let best = table.first().cloned();
            let current = running[i].as_ref().map(|r| (r.coin.id, r.since));
            let cur_value = current.and_then(|(id, _)| table.iter().find(|x| x.0.id == id).map(|x| x.2)).unwrap_or(0.0);
            let switch = match (&best, current) {
                (None, _) => false,
                (Some(_), None) => true,
                (Some(b), Some((id, since))) => b.0.id != id && b.2 >= cur_value * MIN_GAIN && since.elapsed() >= MIN_STAY,
            };
            if switch {
                let (coin, login, value) = best.clone().unwrap();
                if let Some(r) = running[i].take() {
                    log(&format!("[{}] switching {} -> {} ({} -> {} a day)", slot.name, r.coin.symbol, coin.symbol, usd(cur_value), usd(value)));
                    let mut e = r.engine;
                    e.stop();
                } else {
                    log(&format!("[{}] mining {} ({}, about {} a day)", slot.name, coin.symbol, coin.algo.name(), usd(value)));
                }
                let ec = engine_config(slot, coin, &login, &cfg, &mut pings);
                log(&format!("[{}] {} on {}", slot.name, coin.symbol, ec.pools.join(", ")));
                // the engine's own lines carry the slot name, so "share accepted" says which device found it
                let slot_log: Log = if slots.len() > 1 {
                    let (inner, tag) = (log.clone(), format!("[{}] ", slot.name));
                    Arc::new(move |m: &str| inner(&format!("{tag}{m}")))
                } else {
                    log.clone()
                };
                running[i] = Some(Running { coin, usd_day: value, since: Instant::now(), engine: Engine::start(ec, slot_log) });
            } else if let Some(r) = running[i].as_mut() {
                r.usd_day = cur_value;
            }
            let r = running[i].as_ref();
            slot_status.push(SlotStatus {
                name: slot.name.clone(),
                coin: r.map(|r| r.coin.id.to_string()),
                symbol: r.map(|r| r.coin.symbol.to_string()).unwrap_or_default(),
                usd_day: r.map(|r| r.usd_day).unwrap_or(0.0),
                stats: r.map(|r| r.engine.stats.clone()),
                table: table.iter().map(|x| (x.0.symbol.to_string(), x.2)).collect(),
            });
        }
        {
            let mut st = status.lock().unwrap();
            st.slots = slot_status;
            st.phase = "mining".into();
            st.last_check = Some(Instant::now());
        }
        first = false;
        if !sleep_unless(&stop, CHECK_EVERY) {
            break;
        }
    }
    for r in running.iter_mut().filter_map(|r| r.take()) {
        let mut e = r.engine;
        e.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// needs the network: cargo test --release --lib switcher -- --ignored
    #[test]
    #[ignore]
    fn live_profit_json() {
        let p = fetch_profit().expect("profit.json");
        assert!(p.get("qrl").and_then(|x| x.usd_per_hash_day).is_some(), "{p:?}");
    }

    #[test]
    fn dechunks() {
        assert_eq!(dechunk("4\r\nWiki\r\n5\r\npedia\r\n0\r\n\r\n"), "Wikipedia");
    }

    #[test]
    fn payable_uses_wallets_then_exchange() {
        let mut wallets = BTreeMap::new();
        wallets.insert("qrl".to_string(), "Q0123".to_string());
        let cfg = SwitchConfig { mode: Mode::Devices, wallets, exchange: Some("btc:bc1qxyz".into()), worker: "w".into(), solo: false,
            large: false, region: Region::parse("auto"), threads: 4, light: false, gpus: vec![] };
        let mut p = HashMap::new();
        p.insert("vrsc".to_string(), Profit { exchange_payouts: true, ..Default::default() });
        p.insert("zano".to_string(), Profit { exchange_payouts: false, ..Default::default() });
        let got: Vec<(&str, String)> = payable(&cfg, &p).into_iter().map(|(c, l)| (c.id, l)).collect();
        assert!(got.contains(&("qrl", "Q0123".to_string())));
        assert!(got.contains(&("vrsc", "btc:bc1qxyz".to_string())));
        assert!(!got.iter().any(|x| x.0 == "zano"));
    }
}
