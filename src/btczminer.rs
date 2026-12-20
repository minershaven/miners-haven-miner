//! BitcoinZ (BTCZ) on NVIDIA graphics cards: Equihash (144,5) with the "BitcoinZ" personalization
//! ("Zhash") over Zcash-style stratum.
//!
//! The 140-byte header is version, previous block hash, merkle root, reserved hash, time, bits and a
//! 32-byte nonce; the pool fixes the nonce's first bytes (extranonce1), the miner picks the rest. A
//! share counts when the double SHA-256 of header, solution length byte (100) and solution, read as
//! a little-endian number, is at or below the pool's target (mining.set_target, big-endian hex).
//!
//! notify: [job, version, previous hash, merkle root, reserved, time, bits, clean, "144_5", "BitcoinZ"]
//! submit: [login, job, time, nonce minus extranonce1, solution with its length byte]
//!
//! The graphics-card kernels are the ExchangeCoin project's Equihash (144,5) solver (GPLv3), taught
//! to start from a 140-byte header; see cuda::excc_gpu.

use crate::cuda::excc_gpu::{ExccCuda, Solution, ZHEADER_LEN};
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

/// Double SHA-256 of header, length byte and solution, most significant byte first.
fn pow_hash(header: &[u8; ZHEADER_LEN], sol: &Solution) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(header);
    h.update([100u8]);
    h.update(sol);
    let first: [u8; 32] = h.finalize().into();
    let mut d: [u8; 32] = Sha256::digest(first).into();
    d.reverse();
    d
}

fn meets(header: &[u8; ZHEADER_LEN], sol: &Solution, target: &[u8; 32]) -> bool {
    pow_hash(header, sol) <= *target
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

    fn submit(&self, work: &Work, header: &[u8; ZHEADER_LEN], sol: &Solution) -> bool {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let w = self.worker.lock().unwrap().clone();
        let msg = json!({"id": id, "method": "mining.submit", "params": [w, work.id, work.ntime, work.nonce2(header), format!("64{}", hex::encode(sol))]});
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

/// Load the kernels on a card and check a few BitcoinZ solves against the CPU.
fn open_gpu(info: &GpuInfo) -> Result<ExccCuda, String> {
    let index = cuda_index(info).ok_or("the NVIDIA driver's CUDA interface is not available")?;
    let mut g = ExccCuda::open(index).map_err(|e| e.replace("EXCC", "BitcoinZ"))?;
    let (found, bad) = g.check_zcash(PERSON, 4)?;
    if bad > 0 || found == 0 {
        return Err(format!("the card's solutions failed the CPU check ({bad} of {found} wrong)"));
    }
    Ok(g)
}

pub fn start(cfg: &Config, route: Arc<crate::fee::Route>, stats: Arc<Stats>, log: Log) -> Box<dyn Backend> {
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
        log("BitcoinZ needs an NVIDIA graphics card (RTX 20 / GTX 16 series or newer, 3 GB or more): none found.");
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
        handles.push(std::thread::spawn(move || gpu_worker(i, g, sh, c, lg)));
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

fn gpu_worker(gi: usize, info: GpuInfo, sh: Arc<Shared>, client: Client, log: Log) {
    let name = format!("GPU{}", info.index);
    log(&format!("{name}: preparing the Equihash 144,5 kernels (this can take a minute the first time)"));
    let mut gpu = match open_gpu(&info) {
        Ok(g) => g,
        Err(e) => { log(&format!("{name}: could not start: {e}")); return; }
    };
    log(&format!("{name}: Equihash 144,5 (BitcoinZ) kernels ready (checked against the CPU)"));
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
            let found = match gpu.solve_zcash(PERSON, &header) {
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
                // solve_zcash already checked every solution on the CPU
                if meets(&header, sol, &target) {
                    client.submit(&work, &header, sol);
                }
            }
        }
    }
}

/// GPU benchmark: solutions per second of the selected cards over `secs` seconds.
pub fn bench_gpu(gpus: &[usize], secs: u64, log: Log) -> f64 {
    let infos = cards(gpus);
    if infos.is_empty() {
        log("BitcoinZ needs an NVIDIA graphics card: none found");
    }
    let mut total = 0.0;
    for info in infos {
        let t = Instant::now();
        let mut g = match open_gpu(&info) {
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
            match g.solve_zcash(PERSON, &header) {
                Ok(found) => {
                    solves += 1;
                    sols += found.len() as u64;
                }
                Err(e) => { log(&format!("GPU{}: {e}", info.index)); break; }
            }
        }
        let dt = t0.elapsed().as_secs_f64();
        let r = sols as f64 / dt;
        log(&format!("GPU{} {}: {r:.1} Sol/s  ({solves} solves, {:.1} ms each, {sols} solutions)", info.index, info.name, dt * 1000.0 / solves.max(1) as f64));
        total += r;
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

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
        assert_eq!(hex::encode(pow_hash(&header, &sol)), "000006abbdeb2e858680e858418a1a4241aa7bd80dab71871d9e31c8bf3b32f2");
        assert!(meets(&header, &sol, &target_for(1.0)));
        sol[50] ^= 1;
        assert!(!crate::cuda::excc_gpu::verify_zcash(PERSON, &header, &sol));
    }
}
