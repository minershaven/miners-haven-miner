//! BitcoinZ (BTCZ) and Ycash (YEC) on NVIDIA graphics cards: Equihash (144,5) with the "BitcoinZ"
//! personalization ("Zhash") and Equihash (192,7), over Zcash-style stratum.
//!
//! The 140-byte header is version, previous block hash, merkle root, reserved hash, time, bits and a
//! 32-byte nonce; the pool fixes the nonce's first bytes (extranonce1), the miner picks the rest. A
//! share counts when the double SHA-256 of header, solution length (100 or 400) and solution, read as
//! a little-endian number, is at or below the pool's target (mining.set_target, big-endian hex).
//!
//! notify: [job, version, previous hash, merkle root, reserved, time, bits, clean, "144_5", "BitcoinZ"]
//! submit: [login, job, time, nonce minus extranonce1, solution with its length byte]
//!
//! The (144,5) kernels are the ExchangeCoin project's Equihash (144,5) solver (GPLv3), taught
//! to start from a 140-byte header; see cuda::excc_gpu. The (192,7) ones are our own; see cuda::eq1927_gpu.

use crate::cuda::eq1927_gpu::Eq1927;
use crate::cuda::excc_gpu::{ExccCuda, ZHEADER_LEN};
use crate::dgbminer::short_diff;
use crate::engine::{spawn_meter, Backend, Config, Log, Stats};
use crate::gpu::cl::GpuInfo;
use crate::stratum::{open, parse_pool, Event, AGENT};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::io::ErrorKind;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex, RwLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

pub const PERSON: &[u8; 8] = b"BitcoinZ";

/// A Zcash-style coin this miner knows: which Equihash it uses and how its blocks spell it.
pub struct Zcoin {
    pub name: &'static str,
    /// Equihash parameters as people write them
    pub params: &'static str,
    person: &'static [u8; 8],
    /// length of the packed solution as it stands in a block, before the solution itself
    prefix: &'static [u8],
    memory_gb: u32,
}

pub static BTCZ: Zcoin = Zcoin { name: "BitcoinZ", params: "144,5", person: PERSON, prefix: &[100], memory_gb: 3 };
pub static YEC: Zcoin = Zcoin { name: "Ycash", params: "192,7", person: b"ZcashPoW", prefix: &[0xfd, 0x90, 0x01], memory_gb: 4 };

/// The solver of one card.
enum Solver {
    Eq1445(ExccCuda),
    Eq1927(Eq1927),
}

impl Solver {
    /// Packed solutions of a header; every one has passed the CPU check.
    fn solve(&mut self, coin: &Zcoin, header: &[u8; ZHEADER_LEN]) -> Result<Vec<Vec<u8>>, String> {
        match self {
            Solver::Eq1445(g) => Ok(g.solve_zcash(coin.person, header)?.into_iter().map(|s| s.to_vec()).collect()),
            Solver::Eq1927(g) => g.solve(coin.person, header),
        }
    }
}
/// difficulty 1 for BitcoinZ: 0x0007ffff... (the pool's diff1)
const DIFF1: [u8; 32] = {
    let mut t = [0xffu8; 32];
    t[0] = 0x00;
    t[1] = 0x07;
    t
};
const NONCE_AT: usize = 108;

#[derive(Clone, Debug)]
pub struct Work {
    pub id: String,
    /// the header with the nonce still zero
    header: [u8; ZHEADER_LEN],
    /// the time field as the pool sent it (it goes back unchanged)
    ntime: String,
    extranonce1: Vec<u8>,
}

impl Work {
    /// Header for one card: the pool's extranonce1, then `tag` (8 bytes that no other card or
    /// session uses), then 4 bytes the card counts up.
    fn header(&self, tag: &[u8; 8], count: u32) -> [u8; ZHEADER_LEN] {
        let mut h = self.header;
        let n = self.extranonce1.len().min(16);
        h[NONCE_AT..NONCE_AT + n].copy_from_slice(&self.extranonce1[..n]);
        h[NONCE_AT + n..NONCE_AT + n + 8].copy_from_slice(tag);
        h[NONCE_AT + n + 8..NONCE_AT + n + 12].copy_from_slice(&count.to_le_bytes());
        h
    }

    /// The part of the nonce after extranonce1, as the pool wants it back.
    fn nonce2(&self, header: &[u8; ZHEADER_LEN]) -> String {
        let n = self.extranonce1.len().min(16);
        hex::encode(&header[NONCE_AT + n..ZHEADER_LEN])
    }
}

/// mining.notify parameters into work.
pub(crate) fn parse_notify(p: &Value) -> Option<Work> {
    let id = p.get(0)?.as_str().map(String::from).unwrap_or_else(|| p[0].to_string());
    let field = |i: usize, len: usize| -> Option<Vec<u8>> {
        let b = hex::decode(p.get(i)?.as_str()?).ok()?;
        (b.len() == len).then_some(b)
    };
    let version = field(1, 4)?;
    let prev = field(2, 32)?;
    let merkle = field(3, 32)?;
    let reserved = field(4, 32)?;
    let time = field(5, 4)?;
    let bits = field(6, 4)?;
    let mut header = [0u8; ZHEADER_LEN];
    header[..4].copy_from_slice(&version);
    header[4..36].copy_from_slice(&prev);
    header[36..68].copy_from_slice(&merkle);
    header[68..100].copy_from_slice(&reserved);
    header[100..104].copy_from_slice(&time);
    header[104..108].copy_from_slice(&bits);
    Some(Work { id, header, ntime: p[5].as_str()?.to_string(), extranonce1: vec![] })
}

/// Double SHA-256 of header, solution length and solution, most significant byte first.
fn pow_hash(coin: &Zcoin, header: &[u8; ZHEADER_LEN], sol: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(header);
    h.update(coin.prefix);
    h.update(sol);
    let first: [u8; 32] = h.finalize().into();
    let mut d: [u8; 32] = Sha256::digest(first).into();
    d.reverse();
    d
}

fn meets(coin: &Zcoin, header: &[u8; ZHEADER_LEN], sol: &[u8], target: &[u8; 32]) -> bool {
    pow_hash(coin, header, sol) <= *target
}

/// The pool's target for a difficulty (diff1 / difficulty), big-endian.
pub fn target_for(diff: f64) -> [u8; 32] {
    // diff1 is 0x0007ff..ff: 2^243 - 1. Work in f64 on the leading 8 bytes, the rest stays ff.
    let d = diff.max(1e-12);
    let lead = u64::from_be_bytes(DIFF1[..8].try_into().unwrap()) as f64 / d;
    let mut t = [0xffu8; 32];
    if lead >= u64::MAX as f64 {
        return t;
    }
    t[..8].copy_from_slice(&(lead as u64).to_be_bytes());
    t
}

/// Difficulty from a target: diff1 / target, on the leading 8 bytes.
fn diff_of(target: &[u8; 32]) -> f64 {
    let t = u64::from_be_bytes(target[..8].try_into().unwrap()).max(1) as f64;
    u64::from_be_bytes(DIFF1[..8].try_into().unwrap()) as f64 / t
}

/// The difficulty the pool really checks shares against. Miningcore builds the target from
/// whole 255ths of the difficulty, rounded down (difficulty 0.05 is sent as 12/255, a target 6%
/// easier than the 0.05 it checks shares at), so a target of k/255 means a difficulty below
/// (k+1)/255: aim for that and no share the pool counts as too easy gets sent.
fn pool_diff(target: &[u8; 32]) -> f64 {
    let d = diff_of(target);
    let k = d * 255.0;
    if k >= 0.5 && (k - k.round()).abs() < 1e-3 * k.max(1.0) {
        (k.round() + 1.0) / 255.0
    } else {
        d
    }
}

enum Msg {
    Ev(Event),
    Job(Work, bool),
    Target([u8; 32]),
}

#[derive(Clone)]
struct Client {
    out: Arc<Mutex<Option<Sender<String>>>>,
    stopped: Arc<AtomicBool>,
    next_id: Arc<AtomicU64>,
    worker: Arc<Mutex<String>>,
}

impl Client {
    fn new() -> Client {
        Client { out: Arc::new(Mutex::new(None)), stopped: Arc::new(AtomicBool::new(false)), next_id: Arc::new(AtomicU64::new(100)), worker: Arc::new(Mutex::new(String::new())) }
    }

    fn stop(&self) {
        self.stopped.store(true, Ordering::SeqCst);
        *self.out.lock().unwrap() = None;
    }

    fn submit(&self, coin: &Zcoin, work: &Work, header: &[u8; ZHEADER_LEN], sol: &[u8]) -> bool {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let w = self.worker.lock().unwrap().clone();
        let msg = json!({"id": id, "method": "mining.submit", "params": [w, work.id, work.ntime, work.nonce2(header), format!("{}{}", hex::encode(coin.prefix), hex::encode(sol))]});
        match self.out.lock().unwrap().as_ref() {
            Some(o) => o.send(msg.to_string()).is_ok(),
            None => false,
        }
    }

    fn run(&self, route: Arc<crate::fee::Route>, tx: Sender<Msg>) {
        let mut idx = 0;
        while !self.stopped.load(Ordering::SeqCst) {
            let (generation, dest) = route.current();
            *self.worker.lock().unwrap() = dest.login.clone();
            let pool = &dest.pools[idx % dest.pools.len()];
            if let Err(e) = self.session(pool, &dest.login, &dest.pass, &tx, &route, generation) {
                let _ = tx.send(Msg::Ev(Event::Disconnected(format!("{pool}: {e}"))));
            }
            *self.out.lock().unwrap() = None;
            if route.generation() != generation {
                idx = 0;
                continue;
            }
            idx += 1;
            for _ in 0..50 {
                if self.stopped.load(Ordering::SeqCst) || route.generation() != generation {
                    break;
                }
                std::thread::sleep(Duration::from_millis(100));
            }
        }
    }

    fn session(&self, pool_s: &str, login: &str, pass: &str, tx: &Sender<Msg>, route: &crate::fee::Route, generation: u64) -> Result<(), String> {
        let pool = parse_pool(pool_s)?;
        let mut stream = open(&pool)?;
        let (out_tx, out_rx): (Sender<String>, Receiver<String>) = mpsc::channel();
        let write = |s: &mut Box<dyn crate::stratum::Duplex>, v: &str| -> Result<(), String> {
            s.write_all(v.as_bytes()).map_err(|e| e.to_string())?;
            s.write_all(b"\n").map_err(|e| e.to_string())?;
            s.flush().map_err(|e| e.to_string())
        };
        write(&mut stream, &json!({"id": 1, "method": "mining.subscribe", "params": [AGENT]}).to_string())?;
        write(&mut stream, &json!({"id": 2, "method": "mining.authorize", "params": [login, pass]}).to_string())?;
        *self.out.lock().unwrap() = Some(out_tx);

        let mut en1: Vec<u8> = Vec::new();
        let mut buf: Vec<u8> = Vec::new();
        let mut chunk = [0u8; 8192];
        let mut last_rx = Instant::now();
        loop {
            if self.stopped.load(Ordering::SeqCst) || route.generation() != generation {
                return Ok(());
            }
            while let Ok(line) = out_rx.try_recv() {
                write(&mut stream, &line)?;
            }
            if last_rx.elapsed() > Duration::from_secs(300) {
                return Err("no data from the pool for 5 minutes".into());
            }
            match stream.read(&mut chunk) {
                Ok(0) => return Err("pool closed the connection".into()),
                Ok(n) => {
                    last_rx = Instant::now();
                    buf.extend_from_slice(&chunk[..n]);
                    if buf.len() > 1 << 20 {
                        return Err("pool sent an oversized message".into());
                    }
                }
                Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted) => continue,
                Err(e) => return Err(e.to_string()),
            }
            while let Some(pos) = buf.iter().position(|&b| b == b'\n') {
                let line: Vec<u8> = buf.drain(..=pos).collect();
                let Ok(v) = serde_json::from_slice::<Value>(&line) else { continue };
                let id = v.get("id").and_then(|i| i.as_u64()).unwrap_or(0);
                let err = v.get("error").filter(|e| !e.is_null()).map(|e| {
                    e.get("message").and_then(|m| m.as_str()).map(String::from)
                        .or_else(|| e.as_array().and_then(|a| a.get(1)).and_then(|m| m.as_str()).map(String::from))
                        .unwrap_or_else(|| e.to_string())
                });
                match v.get("method").and_then(|m| m.as_str()).unwrap_or("") {
                    "mining.notify" => {
                        if let Some(mut w) = parse_notify(&v["params"]) {
                            w.extranonce1 = en1.clone();
                            let clean = v["params"].get(7).and_then(|c| c.as_bool()).unwrap_or(true);
                            let _ = tx.send(Msg::Job(w, clean));
                        }
                    }
                    "mining.set_target" => {
                        if let Some(t) = v["params"].get(0).and_then(|d| d.as_str()).and_then(|s| hex::decode(s).ok()) {
                            if t.len() == 32 {
                                let _ = tx.send(Msg::Target(t.try_into().unwrap()));
                            }
                        }
                    }
                    "mining.set_difficulty" => {
                        if let Some(d) = v["params"].get(0).and_then(|d| d.as_f64()) {
                            let _ = tx.send(Msg::Target(target_for(d)));
                        }
                    }
                    "mining.set_extranonce" => {
                        if let Some(e) = v["params"].get(0).and_then(|x| x.as_str()) {
                            en1 = hex::decode(e).unwrap_or_default();
                        }
                    }
                    _ if id == 1 => {
                        if let Some(e) = err {
                            return Err(format!("subscribe refused: {e}"));
                        }
                        en1 = v["result"].get(1).and_then(|x| x.as_str()).and_then(|s| hex::decode(s).ok()).unwrap_or_default();
                        if en1.len() > 16 {
                            return Err("the pool's extranonce is too long for this miner".into());
                        }
                    }
                    _ if id == 2 => {
                        if let Some(e) = err {
                            return Err(format!("login refused: {e}"));
                        }
                        if v.get("result") == Some(&Value::Bool(false)) {
                            return Err("login refused (check the wallet address)".into());
                        }
                        let tls = if pool.tls { " (TLS)" } else { "" };
                        let _ = tx.send(Msg::Ev(Event::Connected(format!("{pool_s}{tls}"))));
                    }
                    _ if id >= 100 => {
                        let ok = err.is_none() && v.get("result") != Some(&Value::Bool(false));
                        let _ = tx.send(Msg::Ev(if ok { Event::Accepted } else { Event::Rejected(err.unwrap_or_else(|| "rejected".into())) }));
                    }
                    _ => {}
                }
            }
        }
    }
}

struct Shared {
    work: RwLock<Option<Arc<Work>>>,
    work_gen: AtomicU64,
    target: RwLock<[u8; 32]>,
    stop: Arc<AtomicBool>,
    /// solutions found, one counter per card
    sols: Vec<AtomicU64>,
    rates: Vec<Mutex<f64>>,
}

pub struct BtczMiner {
    shared: Arc<Shared>,
    client: Client,
    handles: Vec<JoinHandle<()>>,
}

impl Backend for BtczMiner {
    fn stop(&mut self) {
        self.shared.stop.store(true, Ordering::SeqCst);
        self.client.stop();
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
        *self.shared.work.write().unwrap() = None;
    }
}

/// NVIDIA cards of the ones selected.
fn cards(cfg_gpus: &[usize]) -> Vec<GpuInfo> {
    crate::gpu::list_gpus().into_iter().filter(|g| g.nvidia && (cfg_gpus.is_empty() || cfg_gpus.contains(&g.index))).collect()
}

/// The CUDA number of an OpenCL-listed NVIDIA card: matched by PCI bus, else by position.
fn cuda_index(info: &GpuInfo) -> Option<usize> {
    let cards = crate::cuda::devices();
    if let Some(bus) = info.pci_bus {
        if let Some(d) = cards.iter().find(|d| d.pci_bus == Some(bus)) {
            return Some(d.index);
        }
    }
    cards.get(info.nvidia_index).map(|d| d.index)
}

/// Load the kernels on a card and check a few solves against the CPU.
fn open_gpu(coin: &Zcoin, info: &GpuInfo) -> Result<Solver, String> {
    let index = cuda_index(info).ok_or("the NVIDIA driver's CUDA interface is not available")?;
    if coin.params == "192,7" {
        let mut g = Eq1927::open(index)?;
        let (raw, good) = g.check(coin.person, 8)?;
        // about two solutions per header on average
        if good < 4 || raw != good {
            return Err(format!("the card's solutions failed the CPU check ({good} good of {raw} in 8 solves)"));
        }
        return Ok(Solver::Eq1927(g));
    }
    let mut g = ExccCuda::open(index).map_err(|e| e.replace("EXCC", "BitcoinZ"))?;
    let (found, bad) = g.check_zcash(PERSON, 4)?;
    if bad > 0 || found == 0 {
        return Err(format!("the card's solutions failed the CPU check ({bad} of {found} wrong)"));
    }
    Ok(Solver::Eq1445(g))
}

pub fn start(coin: &'static Zcoin, cfg: &Config, route: Arc<crate::fee::Route>, stats: Arc<Stats>, log: Log) -> Box<dyn Backend> {
    let gpus = cards(&cfg.gpus);
    let shared = Arc::new(Shared {
        work: RwLock::new(None),
        work_gen: AtomicU64::new(0),
        target: RwLock::new(DIFF1),
        stop: Arc::new(AtomicBool::new(false)),
        sols: (0..gpus.len()).map(|_| AtomicU64::new(0)).collect(),
        rates: (0..gpus.len()).map(|_| Mutex::new(0.0)).collect(),
    });
    let client = Client::new();
    let mut handles = Vec::new();
    if gpus.is_empty() {
        log(&format!("{} needs an NVIDIA graphics card (RTX 20 / GTX 16 series or newer, {} GB or more): none found.", coin.name, coin.memory_gb));
        stats.set_status("no NVIDIA graphics card");
        return Box::new(BtczMiner { shared, client, handles });
    }
    for g in &gpus {
        log(&format!("GPU{} {}", g.index, g.name));
    }
    let (tx, rx) = mpsc::channel::<Msg>();
    {
        let (c, r) = (client.clone(), route.clone());
        std::thread::spawn(move || c.run(r, tx));
    }
    for (i, g) in gpus.iter().cloned().enumerate() {
        let (sh, c, lg) = (shared.clone(), client.clone(), log.clone());
        handles.push(std::thread::spawn(move || gpu_worker(coin, i, g, sh, c, lg)));
    }
    {
        let (sh, st, lg, gs) = (shared.clone(), stats.clone(), log.clone(), gpus.clone());
        handles.push(std::thread::spawn(move || {
            let sensors = crate::gpu::sensors::Sensors::new();
            let mut hot = Instant::now() - Duration::from_secs(600);
            while !sh.stop.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_secs(2));
                let mut lines = Vec::new();
                let mut hottest = 0u32;
                for (i, g) in gs.iter().enumerate() {
                    let rd = sensors.read(g.nvidia, g.pci_bus, g.nvidia_index);
                    hottest = hottest.max(rd.temp_c.unwrap_or(0));
                    lines.push(format!("GPU{} {}   {:>11}   {}", g.index, g.name, crate::engine::hr(*sh.rates[i].lock().unwrap()), rd.text()));
                    if rd.temp_c.unwrap_or(0) >= 85 && hot.elapsed() > Duration::from_secs(300) {
                        hot = Instant::now();
                        lg(&format!("GPU{} is running hot ({}C) - check its fans and airflow", g.index, rd.temp_c.unwrap()));
                    }
                }
                st.gpu_temp.store(hottest as u64, Ordering::Relaxed);
                *st.devices.lock().unwrap() = lines;
            }
        }));
    }
    {
        let sh = shared.clone();
        handles.push(spawn_meter(stats.clone(), shared.stop.clone(), Arc::new(move || sh.sols.iter().map(|s| s.load(Ordering::Relaxed)).sum())));
    }
    {
        let (sh, st, lg) = (shared.clone(), stats.clone(), log.clone());
        handles.push(std::thread::spawn(move || {
            while !sh.stop.load(Ordering::SeqCst) {
                match rx.recv_timeout(Duration::from_millis(500)) {
                    Ok(Msg::Target(t)) => {
                        let d = pool_diff(&t);
                        *sh.target.write().unwrap() = target_for(d);
                        *st.diff_text.lock().unwrap() = short_diff(d);
                        st.difficulty.store(d as u64, Ordering::Relaxed);
                    }
                    Ok(Msg::Job(w, clean)) => {
                        if clean {
                            lg(&format!("new job  diff {}", short_diff(diff_of(&sh.target.read().unwrap()))));
                        }
                        st.set_status("mining");
                        *sh.work.write().unwrap() = Some(Arc::new(w));
                        sh.work_gen.fetch_add(1, Ordering::SeqCst);
                    }
                    Ok(Msg::Ev(e)) => st.pool_event(e, &lg),
                    Err(mpsc::RecvTimeoutError::Timeout) => {}
                    Err(mpsc::RecvTimeoutError::Disconnected) => break,
                }
            }
        }));
    }
    Box::new(BtczMiner { shared, client, handles })
}

/// Eight bytes no other card or session will use: time, process and card.
fn session_tag(gi: usize) -> [u8; 8] {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0);
    let mut h = Sha256::new();
    h.update(t.to_le_bytes());
    h.update(std::process::id().to_le_bytes());
    h.update((gi as u64).to_le_bytes());
    let d: [u8; 32] = h.finalize().into();
    d[..8].try_into().unwrap()
}

fn gpu_worker(coin: &'static Zcoin, gi: usize, info: GpuInfo, sh: Arc<Shared>, client: Client, log: Log) {
    let name = format!("GPU{}", info.index);
    log(&format!("{name}: preparing the Equihash {} kernels (this can take a minute the first time)", coin.params));
    let mut gpu = match open_gpu(coin, &info) {
        Ok(g) => g,
        Err(e) => { log(&format!("{name}: could not start: {e}")); return; }
    };
    log(&format!("{name}: Equihash {} ({}) kernels ready (checked against the CPU)", coin.params, coin.name));
    let tag = session_tag(gi);
    let mut count: u32 = 0;
    let mut rate = 0.0f64;
    while !sh.stop.load(Ordering::Relaxed) {
        let seen = sh.work_gen.load(Ordering::SeqCst);
        let Some(work) = sh.work.read().unwrap().clone() else {
            std::thread::sleep(Duration::from_millis(200));
            continue;
        };
        while sh.work_gen.load(Ordering::Relaxed) == seen && !sh.stop.load(Ordering::Relaxed) {
            count = count.wrapping_add(1);
            let header = work.header(&tag, count);
            let t0 = Instant::now();
            let found = match gpu.solve(coin, &header) {
                Ok(f) => f,
                Err(e) => { log(&format!("{name}: {e}")); std::thread::sleep(Duration::from_secs(5)); break; }
            };
            let dt = t0.elapsed().as_secs_f64().max(1e-6);
            sh.sols[gi].fetch_add(found.len() as u64, Ordering::Relaxed);
            let now = found.len() as f64 / dt;
            rate = if rate == 0.0 { now } else { rate * 0.9 + now * 0.1 };
            *sh.rates[gi].lock().unwrap() = rate;
            let target = *sh.target.read().unwrap();
            for sol in &found {
                // solve already checked every solution on the CPU
                if meets(coin, &header, sol, &target) {
                    client.submit(coin, &work, &header, sol);
                }
            }
        }
    }
}

/// GPU benchmark: solutions per second of the selected cards over `secs` seconds.
pub fn bench_gpu(coin: &Zcoin, gpus: &[usize], secs: u64, log: Log) -> f64 {
    let infos = cards(gpus);
    if infos.is_empty() {
        log(&format!("{} needs an NVIDIA graphics card: none found", coin.name));
    }
    let mut total = 0.0;
    for info in infos {
        let t = Instant::now();
        let mut g = match open_gpu(coin, &info) {
            Ok(g) => g,
            Err(e) => { log(&format!("GPU{}: {e}", info.index)); continue; }
        };
        log(&format!("GPU{} {}: kernels ready and checked against the CPU in {:.1}s", info.index, info.name, t.elapsed().as_secs_f64()));
        let mut header = [7u8; ZHEADER_LEN];
        let (mut sols, mut solves) = (0u64, 0u64);
        let t0 = Instant::now();
        let mut nonce = 0u32;
        while t0.elapsed().as_secs() < secs {
            nonce += 1;
            header[NONCE_AT..NONCE_AT + 4].copy_from_slice(&nonce.to_le_bytes());
            match g.solve(coin, &header) {
                Ok(found) => {
                    solves += 1;
                    sols += found.len() as u64;
                }
                Err(e) => { log(&format!("GPU{}: {e}", info.index)); break; }
            }
        }
        let dt = t0.elapsed().as_secs_f64();
        let r = sols as f64 / dt;
        if let Solver::Eq1927(g) = &g {
            if let Some(t) = &g.timing {
                log(&format!("ms per stage: {}", t.iter().map(|s| format!("{:.1}", s * 1000.0 / (solves + 8) as f64)).collect::<Vec<_>>().join(" ")));
                log(&format!("entries and fullest bucket, last two tables: {:?}", g.table_counts()));
            }
        }
        log(&format!("GPU{} {}: {r:.1} Sol/s  ({solves} solves, {:.1} ms each, {sols} solutions)", info.index, info.name, dt * 1000.0 / solves.max(1) as f64));
        total += r;
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda::excc_gpu::Solution;

    /// A job as Miningcore sends it for BitcoinZ turns into the 140-byte header.
    #[test]
    fn notify_builds_the_header() {
        let p = json!(["1a", "04000000", "11".repeat(32), "22".repeat(32), "33".repeat(32), "5c6a6967", "f1d2071d", true, "144_5", "BitcoinZ"]);
        let mut w = parse_notify(&p).unwrap();
        w.extranonce1 = vec![0xaa, 0xbb, 0xcc, 0xdd];
        let h = w.header(&[1, 2, 3, 4, 5, 6, 7, 8], 9);
        assert_eq!(&h[..4], &[4, 0, 0, 0]);
        assert_eq!(&h[4..36], &[0x11; 32]);
        assert_eq!(&h[36..68], &[0x22; 32]);
        assert_eq!(&h[68..100], &[0x33; 32]);
        assert_eq!(&h[100..104], &[0x5c, 0x6a, 0x69, 0x67]);
        assert_eq!(&h[104..108], &[0xf1, 0xd2, 0x07, 0x1d]);
        assert_eq!(&h[108..124], &[0xaa, 0xbb, 0xcc, 0xdd, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 0, 0]);
        assert_eq!(&h[124..140], &[0; 16]);
        // the nonce goes back without the pool's part: 28 bytes
        assert_eq!(w.nonce2(&h).len(), 56);
        assert_eq!(w.ntime, "5c6a6967");
    }

    /// Miningcore's set_target for difficulty 0.05 (12/255 of diff1): the miner aims a little above 0.05.
    #[test]
    fn pool_target_rounding() {
        let t = target_for(12.0 / 255.0);
        let d = pool_diff(&t);
        assert!(d >= 0.05 && d < 0.052, "{d}");
        // difficulty 1 (255/255) becomes 256/255
        let d1 = pool_diff(&target_for(1.0));
        assert!((d1 - 256.0 / 255.0).abs() < 1e-9);
    }

    #[test]
    fn target_and_difficulty_agree() {
        assert_eq!(target_for(1.0)[..8], DIFF1[..8]);
        let t = target_for(0.05);
        assert!((diff_of(&t) - 0.05).abs() < 1e-9);
        let t = target_for(4.0);
        assert!((diff_of(&t) - 4.0).abs() < 1e-9);
    }

    /// The BitcoinZ personalization changes the hashes: a CPU solution search on a tiny header would
    /// take too long here, so this checks that a solution for the ExchangeCoin header does not pass
    /// as a BitcoinZ one (the personalization really is used).
    #[test]
    fn personalization_is_used() {
        let mut header = [0u8; ZHEADER_LEN];
        for (i, b) in header.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(7).wrapping_add(3);
        }
        let sol: Solution = hex::decode("0073e2d5634da27eafb4be99720977cdf74a1f81fb43ca892d0f72bd68c880186619dc1ef5c2d8ab4b20b5bd275d15b49b95050575ad1cf9dc8506d6ab90f29268a6979fad51abfb3e813e1eed4552f6a2d4c2ae8e368b852d701f348535e035176d2049").unwrap().try_into().unwrap();
        assert!(!crate::cuda::excc_gpu::verify_zcash(PERSON, &header, &sol));
    }

    /// BitcoinZ block 1,893,549 as the node returns it: the solution passes the CPU check with the
    /// BitcoinZ personalization, and the double SHA-256 is the block's hash.
    #[test]
    fn real_block_verifies() {
        let header: [u8; ZHEADER_LEN] = hex::decode("0400000005098e1843c4ba9abd72f30d1c1807205fe2bfc2db1e76702640f3be5c060000790af326b7634a87cf2ad8fc907e2964d401ce1f53317a47a2677deaf8800513272285c1110cb29487908abef70ecad6e6515ab4b281c7da5ae473ffd11c75447757276bf56d0c1e8000be97f3e1dc00000000000000000000000000000000000000000038e58b00").unwrap().try_into().unwrap();
        let mut sol: Solution = hex::decode("00fe9811e9f1cd75bfab920bb76431164556d21acc3d2f1d7f2a29b2510f969df9447f57065616fe464535a9c90b24f0b9b3364123d46b85d9dd9cf298a70411775a86f389163f9ed72a2c469a754aeaf692d73e932018f6173dc36fd319eef015637c25").unwrap().try_into().unwrap();
        assert!(crate::cuda::excc_gpu::verify_zcash(PERSON, &header, &sol));
        assert_eq!(hex::encode(pow_hash(&BTCZ, &header, &sol)), "000006abbdeb2e858680e858418a1a4241aa7bd80dab71871d9e31c8bf3b32f2");
        assert!(meets(&BTCZ, &header, &sol, &target_for(1.0)));
        sol[50] ^= 1;
        assert!(!crate::cuda::excc_gpu::verify_zcash(PERSON, &header, &sol));
    }

    /// Real Ycash blocks (3,154,000; 3,100,000; 570,001, the first after the fork) as the node returns them: the
    /// solution passes the CPU check, the double SHA-256 is the block's hash, and one changed bit fails.
    #[test]
    fn real_ycash_blocks_verify() {
        let blocks = [
            ("0000067f3cdeda526d4107f2be1efdb24eceede077d6576b93a640332f65172a", "040000008d8186a4ce01d1f5586ad4ab28cdf4da9a59986b7266e8646fde0bbc6b0800006c706a5511693709f9d7411ce3b665539298756d49097d1b1f658adb72e5a5c08a4b8b66da4ae5fed3f6b4af3942aa9ca57225d4b74e3cea228b2a793db1451a582d356bbe83081eaaaab3654f551de90d35724febb4f21be3ed1c5d00000000000000008d770153fd9001023a6fb21ebeaf573d1b1eecc3d9240b2cb2ad677e79a10fc202ec3b5968d16b12b696701b02d36af707c56612d473a012521a4068dbe3259ea28318fb1391d657a56c59490bd69f53c60324e2471cb38fb517983e966784f9baf6bce33a4b3645407b430e4aac7f0d08de82543c0426275cd5bcbcddae8efe87fbab4c31b686f395fa55f038b2f4aab5c61ecc235126061ed5c44a9d173b1bf7ce67daccc2d6ab25d569171c808ea6035a2b0cd0fd59932f525f9d2d52b5599ab4775b82aec6fbc5d987350fb16303a9a741d8ab451ff46e072bd6a7994d3742afaff637e3a09d206679ddcac858fb96b8c9b6353319666bdfb671c6b7d09d6c0add6648da13129e914b9a2d43e627e7ea0ce93265d55e1d1d2c251c218ddbea7ac0980eee23c473c3f495d3a89e73f46a750d2319ad524825fe571548b2f110b4d8b76e609091454e7f56557c8fc7f800a5d0eb19fb9688a6e4ae76a36a977c61d6aac6162aa1f03a6a154c3cfee2a1b67763d6524d4624c725369b031d95bc3db9bdc8b6742f332f22e9461f896b8ea244af877354"),
            ("000001ec0adac9c2d99d6713dec53515f4084887aca1eeb434689ed1a6479fac", "0400000037f1d35b8aa5b13fb8dd161bbfbabe67f7e2a382f0f2bfa52b69fde49500000068e28c4cef172e4d19a8ab616fd571511e05b2bf403777be8d8ba7f17827e8e2ad381a04a1fb533600b2b5cf465ceb0fda8bf8a0953486becda3def1cc7dbad0bc0ef76a2de2041e8000510b000000000000000000000000000000000000000000000000db670000fd9001094ba6432ee6052861a95f49127dc02679dbcdeab3530d964f227a06424275b71f175dbd5aa5f28707c1c5536c2f99c84ed01e138adf6c099952b5b29170731a107ddaec7ebe0df5e67b603d2960e569519208cc9b415199228fee553f2671aaa74f9bda0d2b830fbf989774757efa792335ab8df2a452b139c993fa961a87de999f20ae5f365b6793835febfbeb411d09ff609584aa378cfc73c92a10070d6c10e5f3fb0636af4e3781bcbbddf84954254bae26965e0c15db4ed5b6a17d5e41457f096bc7e2254c0df8840a17ec84ea483365db938a6f2bc7f39a68f88562df9514bae4161698d071a6ec31c3b6701a6b44b87644a109a4ac0210b5324f535fcec7064e76e6255ff5aee2df7202dd8160868452693acd28d15e7118715cc9b9341a85488c729473939de2ff11a0a15c72b7d32758d9718192c4bcee070150f0e3d0e5963812755b5aae476bf7ab9cbe66c43d658db7a15d6f770be4c27c2ad74928193125b6e9dc0a3028741e7e186a5a4c88d793d0b3356e74682b1497aa3771a25913bbc87b983a06130e0d8921ba"),
            ("00000050eaff1a1019cb0634ee8c082580a287a591ef333874d2f877ca179059", "04000000c57ec75057af87a590a4a33a44326bd888f5fa3633cfca8bba1759bc4f010000876347d7c3a4bf73d2cca182460a795fd64dfa6a304c17879258505144ef8eb5663d333a4655ca02499a6a3becf7d9a6a3c2ce425e51b83511e38b559360e41c392d315de5f8751d0a0000a65f0000000000000000000000000000000000000000000000ca930100fd900100c1c49831f6028a9826e8b840c975a382abf44245944cf2b8131ea8f567e2543b7df5d18011d30df656af05daa449d9e3c0163ace27adb81becfcd5bfd7c20cf9799611a1e48a2711d1517082d1fa6cdde75507baa816f9c1275f7b337ee0dee3b2fd0213744173a2f9979074f9525f372bd3766a638617a6a141c4ae26728eb0c91d24b51ef91ff7a68945fe239c11e3df158ac72d33d89e1f6562ddb22839b615b4ee55c4ead0a544a363fd037665b6b7746d6a6294949155a056990be6e321e6cd637b9cb6d7014d599146d55d35305377aa87f13ee5f25e16963b6fa86a690749381995c30de85e947e035209fa86f78665917a7af3970a09a14bda67a31a88a638928871fab706849bee19a2e70e18c412eddbbb0853d0437e4b0f44c1bebbd94e9fb9da7979b37b830706aa9d01a3221fa9b5b46b53e4bcc2b8df79722e858707f655ca1dda4743f79dc57d48cd163fd274acf57def95bdfe48fd102fa71fcd7799d82af5f071ba22974d136c72e513d1737f4f2cbc84e7159f8dc14471f817f3a89cd3c13dc2250921e28823"),
        ];
        for (hash, raw) in blocks {
            let raw = hex::decode(raw).unwrap();
            assert_eq!(&raw[140..143], YEC.prefix);
            let mut header: [u8; ZHEADER_LEN] = raw[..140].try_into().unwrap();
            let mut sol = raw[143..].to_vec();
            let check = crate::cuda::eq1927_gpu::verify;
            assert!(check(YEC.person, &header, &sol));
            assert_eq!(hex::encode(pow_hash(&YEC, &header, &sol)), hash);
            assert!(meets(&YEC, &header, &sol, &target_for(1.0)));
            assert!(!check(PERSON, &header, &sol));
            for at in [0, 199, 399] {
                sol[at] ^= 1;
                assert!(!check(YEC.person, &header, &sol));
                sol[at] ^= 1;
            }
            header[139] ^= 1;
            assert!(!check(YEC.person, &header, &sol));
        }
    }
}
