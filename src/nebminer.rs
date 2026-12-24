//! NEB on the processor, over the neb-pool/1 protocol (spec/pool.md of the NEB project).
//!
//! An attempt is an 80-byte block header; its BLAKE3 hash is the key of a small training step on the
//! network's models, and the result of that step (the "ticket", a 256-bit little-endian number) must
//! be at or under the pool's target. The step itself is the NEB project's own code (Apache-2.0),
//! linked in through its crates: the C reference decides every share before it is sent.
//!
//! The pool sends, in this order: `mining.set_target` (the share target), `mining.set_model` (the
//! weights of each model of the block) and `mining.notify` (the job). The miner needs the network's
//! dataset file (`neb-datasets.bin`); its BLAKE3 hash must be the one the pool names at subscribe.

use crate::engine::{spawn_meter, Backend, Config, Log, Stats};
use crate::stratum::{open, parse_pool, Event, AGENT};
use neb_block::{Header, Target};
use neb_engines::{combined_attempt, Engine, EngineKind, Prepared};
use crate::cuda::neb_gpu::{NebGpu, Rows};
use neb_pow::shares::{combined_ticket, load_datasets, Arch, Model, ShareBuffers, SharedDataset, MAX_SLOTS};
use serde_json::{json, Value};
use std::collections::{HashMap, VecDeque};
use std::io::{ErrorKind, Read, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub const DATASET_FILE: &str = "neb-datasets.bin";
/// Models of earlier blocks kept in case a job names them again.
const KEEP_MODELS: usize = 8;
/// A line of the pool can carry the weights of a model in hex.
const MAX_LINE: usize = 16 << 20;
/// Hits of one scan of a card that are checked and sent.
const MAX_HITS_PER_SCAN: usize = 8;
/// Attempts between two looks at the job.
const BATCH: u32 = 8;

static DATASET_PATH: OnceLock<PathBuf> = OnceLock::new();
static ENGINE_KIND: OnceLock<EngineKind> = OnceLock::new();

/// `--neb-dataset FILE`: where the dataset file is, when it is not next to the program.
pub fn set_dataset_path(p: PathBuf) {
    let _ = DATASET_PATH.set(p);
}

/// `--neb-engine NAME` (reference, table, avx512): for tests; the default is the table engine.
pub fn set_engine(name: &str) -> Result<(), String> {
    let _ = ENGINE_KIND.set(EngineKind::parse(name)?);
    Ok(())
}

/// The dataset file: the one given on the command line, else next to the program, else in the
/// current folder.
pub fn find_dataset() -> Option<PathBuf> {
    if let Some(p) = DATASET_PATH.get() {
        return p.is_file().then(|| p.clone());
    }
    let beside = std::env::current_exe().ok().and_then(|e| e.parent().map(|d| d.join(DATASET_FILE)));
    beside.into_iter().chain([PathBuf::from(DATASET_FILE)]).find(|p| p.is_file())
}

/// The datasets of the network in slot order, with the BLAKE3 hash of the file.
pub struct Datasets {
    pub sets: Vec<SharedDataset>,
    pub hash: [u8; 32],
}

pub fn load(path: &std::path::Path) -> Result<Datasets, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let hash = *blake3::hash(&bytes).as_bytes();
    drop(bytes);
    let sets = load_datasets(path, Some(&hash))?;
    if sets.is_empty() {
        return Err("the dataset file holds no dataset".into());
    }
    Ok(Datasets { sets, hash })
}

fn h(tag: &[u8], parts: &[&[u8]]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(tag);
    for p in parts {
        hasher.update(p);
    }
    *hasher.finalize().as_bytes()
}

/// A job of `mining.notify`, with the models it is mined on.
pub struct Job {
    pub id: String,
    pub height: u64,
    version: u32,
    parent: [u8; 32],
    time_start: u32,
    time_window: u32,
    bits: u32,
    block_target: Target,
    coinbase_prefix: Vec<u8>,
    coinbase_suffix: Vec<u8>,
    branch: Vec<[u8; 32]>,
    tx_count: u32,
    shares_root: [u8; 32],
    /// Unix seconds after which the pool refuses shares of this job (0: none stated).
    expiry: u64,
    extranonce1: Vec<u8>,
    extranonce2_size: usize,
    /// The pool's share target when the job arrived.
    share_target: Target,
    /// (dataset index, model) of each slot of the ticket.
    models: Vec<(usize, Arc<Model>)>,
    prepared: OnceLock<Vec<(usize, Arc<Prepared>)>>,
    /// The tables of the models for the graphics cards, built once per job by the first card to ask.
    gpu_rows: OnceLock<Result<Vec<Arc<Rows>>, String>>,
}

fn hex32(v: &Value) -> Option<[u8; 32]> {
    hex::decode(v.as_str()?).ok()?.try_into().ok()
}

impl Job {
    /// The body root of spec/node.md section 4: the coinbase is `prefix || extranonce || suffix`, the
    /// leaf at position 0 of the transaction tree.
    pub fn body_root(&self, extranonce2: &[u8]) -> [u8; 32] {
        let mut coinbase = Vec::with_capacity(self.coinbase_prefix.len() + 32 + self.coinbase_suffix.len());
        coinbase.extend_from_slice(&self.coinbase_prefix);
        coinbase.extend_from_slice(&self.extranonce1);
        coinbase.extend_from_slice(extranonce2);
        coinbase.extend_from_slice(&self.coinbase_suffix);
        let mut acc = h(b"leaf", &[blake3::hash(&coinbase).as_bytes()]);
        for sibling in &self.branch {
            acc = h(b"node", &[&acc, sibling]);
        }
        h(b"body", &[&self.tx_count.to_le_bytes(), &acc, &self.shares_root])
    }

    pub fn header(&self, extranonce2: &[u8], time: u32, nonce: u32) -> [u8; 80] {
        Header { version: self.version, parent: self.parent, body_root: self.body_root(extranonce2), time, bits: self.bits, nonce }.encode()
    }

    /// The header time of an attempt made now: the clock, held inside the job's window.
    fn time_now(&self) -> u32 {
        let now = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
        (now.min(u32::MAX as u64) as u32).clamp(self.time_start, self.time_start.saturating_add(self.time_window))
    }

    fn expired(&self) -> bool {
        self.expiry != 0 && SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs() >= self.expiry).unwrap_or(false)
    }

    /// The fields of a `mining.notify` job object. `None` when one is missing or malformed, or when
    /// the job names a model the pool has not sent.
    fn parse(j: &Value, models: &Models, session: &Session, share_target: Target) -> Result<Job, String> {
        let u = |k: &str| j.get(k).and_then(|v| v.as_u64()).ok_or_else(|| format!("job without {k}"));
        let b = |k: &str| j.get(k).and_then(|v| v.as_str()).and_then(|s| hex::decode(s).ok()).ok_or_else(|| format!("job without {k}"));
        let b32 = |k: &str| j.get(k).and_then(hex32).ok_or_else(|| format!("job without {k}"));
        let id = match j.get("job_id") {
            Some(Value::String(s)) => s.clone(),
            Some(Value::Number(n)) => n.to_string(),
            _ => return Err("job without job_id".into()),
        };
        let hashes: Vec<[u8; 32]> = match j.get("weights_hashes").and_then(|v| v.as_array()) {
            Some(a) => a.iter().map(hex32).collect::<Option<Vec<_>>>().ok_or("bad weights_hashes")?,
            None => vec![b32("weights_hash")?],
        };
        if hashes.is_empty() || hashes.len() > MAX_SLOTS {
            return Err("job with an impossible number of models".into());
        }
        let mut parts = Vec::with_capacity(hashes.len());
        for wh in &hashes {
            let (index, model) = models.get(wh).ok_or("the job names a model the pool has not sent")?;
            parts.push((index, model));
        }
        let branch = j.get("branch").and_then(|v| v.as_array()).ok_or("job without branch")?
            .iter().map(hex32).collect::<Option<Vec<_>>>().ok_or("bad branch")?;
        Ok(Job {
            id,
            height: u("height")?,
            version: u("version")? as u32,
            parent: b32("parent")?,
            time_start: u("time_start")? as u32,
            time_window: u("time_window")? as u32,
            bits: u("bits")? as u32,
            block_target: Target(b32("target")?),
            coinbase_prefix: b("coinbase_prefix")?,
            coinbase_suffix: b("coinbase_suffix")?,
            branch,
            tx_count: u("tx_count")? as u32,
            shares_root: b32("shares_root")?,
            expiry: j.get("expiry").and_then(|v| v.as_u64()).unwrap_or(0),
            extranonce1: session.extranonce1.clone(),
            extranonce2_size: session.extranonce2_size,
            share_target,
            models: parts,
            prepared: OnceLock::new(),
            gpu_rows: OnceLock::new(),
        })
    }
}

/// What `mining.subscribe` answered.
#[derive(Clone, Default)]
struct Session {
    extranonce1: Vec<u8>,
    extranonce2_size: usize,
}

/// The models the pool sent, by weights hash.
#[derive(Default)]
struct Models {
    by_hash: HashMap<[u8; 32], (usize, Arc<Model>)>,
    order: VecDeque<[u8; 32]>,
}

impl Models {
    fn get(&self, wh: &[u8; 32]) -> Option<(usize, Arc<Model>)> {
        self.by_hash.get(wh).cloned()
    }

    /// Keeps the model of a `mining.set_model`: `[dataset index, weights hash, packed weights]`.
    fn keep(&mut self, p: &Value, datasets: &[SharedDataset]) -> Result<(), String> {
        let index = p.get(0).and_then(|v| v.as_u64()).ok_or("set_model without a dataset index")? as usize;
        let want = p.get(1).and_then(hex32).ok_or("set_model without a weights hash")?;
        let weights = p.get(2).and_then(|v| v.as_str()).and_then(|s| hex::decode(s).ok()).ok_or("set_model without weights")?;
        let ds = datasets.get(index).ok_or_else(|| format!("the pool names dataset {index}, which the dataset file does not hold"))?;
        let arch: Arch = ds.arch();
        if arch.packed_bytes() != weights.len() {
            return Err(format!("the model of dataset {index} has {} bytes of weights, not {}", weights.len(), arch.packed_bytes()));
        }
        let model = Model::from_packed(arch, &weights)?;
        if model.weights_hash() != want {
            return Err("the weights of a model do not match their hash".into());
        }
        if self.by_hash.insert(want, (index, Arc::new(model))).is_none() {
            self.order.push_back(want);
            while self.order.len() > KEEP_MODELS {
                if let Some(old) = self.order.pop_front() {
                    self.by_hash.remove(&old);
                }
            }
        }
        Ok(())
    }
}

/// Attempts per share at a target: `2^256 / (target + 1)`, as a float.
pub fn target_difficulty(t: &[u8; 32]) -> f64 {
    let mut v = 0f64;
    for b in t.iter().rev() {
        v = v * 256.0 + *b as f64;
    }
    2f64.powi(256) / (v + 1.0)
}

fn short(d: f64) -> String {
    match d {
        d if d >= 1e9 => format!("{:.2}G", d / 1e9),
        d if d >= 1e6 => format!("{:.2}M", d / 1e6),
        d if d >= 1e3 => format!("{:.2}k", d / 1e3),
        d => format!("{d:.0}"),
    }
}

enum Msg {
    Ev(Event),
    Target(f64),
    Job(Arc<Job>, bool),
}

/// A share on its way to the pool.
struct Found {
    job: String,
    extranonce2: Vec<u8>,
    time: u32,
    nonce: u32,
    ticket: [u8; 32],
    /// Meets the block target: sent whatever the pool target has become.
    block: bool,
}

struct Shared {
    job: RwLock<Option<Arc<Job>>>,
    generation: AtomicU64,
    stop: Arc<AtomicBool>,
    /// Attempts of each processor thread, then of each card.
    attempts: Vec<AtomicU64>,
    gpu_rates: Vec<Mutex<f64>>,
    fast_cache: FastCache,
    /// The processor threads' lookup tables for the current model state.
    cpu_fast: Mutex<Option<Arc<CpuFast>>>,
    /// Set when the processor lookup failed a check against the reference.
    cpu_fast_off: AtomicBool,
    /// The note about a processor too slow for the pair tables has been logged.
    cpu_pair_note: AtomicBool,
    /// The NEB project's engines for full evaluation, made when first needed.
    engines: OnceLock<Arc<[Arc<Engine>]>>,
    out: Mutex<Option<Sender<Found>>>,
}

impl Shared {
    fn total(&self) -> u64 {
        self.attempts.iter().map(|a| a.load(Ordering::Relaxed)).sum()
    }
}

pub struct NebMiner {
    shared: Arc<Shared>,
    handles: Vec<JoinHandle<()>>,
}

impl Backend for NebMiner {
    fn stop(&mut self) {
        self.shared.stop.store(true, Ordering::SeqCst);
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
        *self.shared.job.write().unwrap() = None;
    }
}

fn engines_for(sets: &[SharedDataset], log: &Log) -> Arc<[Arc<Engine>]> {
    let kind = ENGINE_KIND.get().copied().unwrap_or(EngineKind::Table);
    let engines: Vec<Arc<Engine>> = sets.iter().map(|d| Engine::new(kind, d.clone())).collect();
    for (i, e) in engines.iter().enumerate() {
        for m in e.messages() {
            log(&format!("NEB engine, dataset {i}: {m}"));
        }
    }
    engines.into()
}

pub fn start(cfg: &Config, route: Arc<crate::fee::Route>, stats: Arc<Stats>, log: Log) -> Box<dyn Backend> {
    let cards = cards(&cfg.gpus);
    let threads = if cards.is_empty() { cfg.threads.max(1) } else { cfg.threads };
    let shared = Arc::new(Shared {
        job: RwLock::new(None),
        generation: AtomicU64::new(0),
        stop: Arc::new(AtomicBool::new(false)),
        attempts: (0..threads + cards.len()).map(|_| AtomicU64::new(0)).collect(),
        gpu_rates: cards.iter().map(|_| Mutex::new(0.0)).collect(),
        fast_cache: Mutex::new(None),
        cpu_fast: Mutex::new(None),
        cpu_fast_off: AtomicBool::new(false),
        cpu_pair_note: AtomicBool::new(false),
        engines: OnceLock::new(),
        out: Mutex::new(None),
    });
    let mut handles = Vec::new();
    let data = match find_dataset().ok_or_else(|| format!("{DATASET_FILE} was not found next to the program (or give its place with --neb-dataset)")).and_then(|p| load(&p)) {
        Ok(d) => d,
        Err(e) => {
            log(&format!("NEB: {e}. Not mining."));
            stats.set_status("NEB dataset file missing");
            return Box::new(NebMiner { shared, handles });
        }
    };
    log(&format!("NEB: dataset file loaded ({} datasets, hash {}...)", data.sets.len(), &hex::encode(data.hash)[..12]));
    for c in &cards {
        log(&format!("GPU{} {}", c.info.index, c.info.name));
    }
    if threads > 0 {
        log(&format!("CPU: {threads} threads"));
    }
    let (tx, rx) = mpsc::channel::<Msg>();
    {
        let (sh, sets, hash, r) = (shared.clone(), data.sets.clone(), data.hash, route.clone());
        handles.push(std::thread::spawn(move || run(sh, r, sets, hash, tx)));
    }
    for t in 0..threads {
        let (sh, sets, lg) = (shared.clone(), data.sets.clone(), log.clone());
        handles.push(std::thread::spawn(move || worker(t, threads, sh, sets, lg)));
    }
    for (slot, card) in cards.iter().cloned().enumerate() {
        let (sh, sets, lg) = (shared.clone(), data.sets.clone(), log.clone());
        handles.push(std::thread::spawn(move || gpu_worker(slot, threads + slot, card, sh, sets, lg)));
    }
    if !cards.is_empty() {
        let (sh, st, lg, cs) = (shared.clone(), stats.clone(), log.clone(), cards.clone());
        handles.push(std::thread::spawn(move || {
            let sensors = crate::gpu::sensors::Sensors::new();
            let mut hot = Instant::now() - Duration::from_secs(600);
            while !sh.stop.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_secs(2));
                let mut lines = Vec::new();
                let mut hottest = 0u32;
                for (i, c) in cs.iter().enumerate() {
                    let g = &c.info;
                    let rd = sensors.read(g.nvidia, g.pci_bus, g.nvidia_index);
                    hottest = hottest.max(rd.temp_c.unwrap_or(0));
                    lines.push(format!("GPU{} {}   {:>11}   {}", g.index, g.name, crate::engine::hr(*sh.gpu_rates[i].lock().unwrap()), rd.text()));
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
        handles.push(spawn_meter(stats.clone(), shared.stop.clone(), Arc::new(move || sh.total())));
    }
    {
        let (sh, st, lg) = (shared.clone(), stats.clone(), log.clone());
        handles.push(std::thread::spawn(move || {
            while !sh.stop.load(Ordering::SeqCst) {
                match rx.recv_timeout(Duration::from_millis(500)) {
                    Ok(Msg::Target(d)) => {
                        *st.diff_text.lock().unwrap() = short(d);
                        st.difficulty.store(d.max(0.0) as u64, Ordering::Relaxed);
                    }
                    Ok(Msg::Job(job, clean)) => {
                        if clean {
                            lg(&format!("new job  height {}  diff {}  models {}", job.height, short(target_difficulty(&job.share_target.0)), job.models.len()));
                        }
                        st.height.store(job.height, Ordering::Relaxed);
                        st.set_status("mining");
                        *sh.job.write().unwrap() = Some(job);
                        sh.generation.fetch_add(1, Ordering::SeqCst);
                    }
                    Ok(Msg::Ev(e)) => {
                        if matches!(e, Event::Disconnected(_)) {
                            *sh.job.write().unwrap() = None;
                            sh.generation.fetch_add(1, Ordering::SeqCst);
                        }
                        st.pool_event(e, &lg)
                    }
                    Err(mpsc::RecvTimeoutError::Timeout) => {}
                    Err(mpsc::RecvTimeoutError::Disconnected) => break,
                }
            }
        }));
    }
    Box::new(NebMiner { shared, handles })
}

/// Connects, logs in and reads messages for as long as the miner runs, moving to the next pool of
/// the list (and back) on errors.
fn run(sh: Arc<Shared>, route: Arc<crate::fee::Route>, sets: Vec<SharedDataset>, hash: [u8; 32], tx: Sender<Msg>) {
    let mut idx = 0usize;
    while !sh.stop.load(Ordering::SeqCst) {
        let (generation, dest) = route.current();
        let pool = dest.pools[idx % dest.pools.len()].clone();
        let res = session(&sh, &pool, &dest.login, &dest.pass, &sets, &hash, &tx, &route, generation);
        *sh.out.lock().unwrap() = None;
        if let Err(e) = res {
            let _ = tx.send(Msg::Ev(Event::Disconnected(format!("{pool}: {e}"))));
        }
        if route.generation() != generation {
            idx = 0;
            continue;
        }
        idx += 1;
        for _ in 0..50 {
            if sh.stop.load(Ordering::SeqCst) || route.generation() != generation {
                break;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }
}

/// The text of an error of the pool: `[code, "message"]`.
fn error_text(e: &Value) -> String {
    match e.as_array() {
        Some(a) => match (a.first().and_then(|c| c.as_i64()), a.get(1).and_then(|m| m.as_str())) {
            (Some(c), Some(m)) => format!("{m} (code {c})"),
            _ => e.to_string(),
        },
        None => e.get("message").and_then(|m| m.as_str()).map(String::from).unwrap_or_else(|| e.to_string()),
    }
}

#[allow(clippy::too_many_arguments)]
fn session(sh: &Shared, pool_s: &str, login: &str, pass: &str, sets: &[SharedDataset], hash: &[u8; 32], tx: &Sender<Msg>,
    route: &crate::fee::Route, generation: u64) -> Result<(), String> {
    let pool = parse_pool(pool_s)?;
    let mut stream = open(&pool)?;
    let write = |s: &mut Box<dyn crate::stratum::Duplex>, v: Value| -> Result<(), String> {
        s.write_all(v.to_string().as_bytes()).map_err(|e| e.to_string())?;
        s.write_all(b"\n").map_err(|e| e.to_string())?;
        s.flush().map_err(|e| e.to_string())
    };
    write(&mut stream, json!({"id": 1, "method": "mining.subscribe", "params": [AGENT, "neb-pool/1"]}))?;
    let (out_tx, out_rx): (Sender<Found>, Receiver<Found>) = mpsc::channel();
    let mut session = Session::default();
    let mut models = Models::default();
    let mut target: Option<Target> = None;
    let mut authorized = false;
    let mut last_job = String::new();
    let mut next_id = 10u64;
    let mut pending: HashMap<u64, Instant> = HashMap::new();
    let mut buf: Vec<u8> = Vec::new();
    let mut chunk = vec![0u8; 64 << 10];
    let mut last_rx = Instant::now();
    loop {
        if sh.stop.load(Ordering::SeqCst) || route.generation() != generation {
            return Ok(());
        }
        while let Ok(f) = out_rx.try_recv() {
            // found just before the pool sent this job again behind a harder target: the pool would refuse it
            if !f.block && last_job == f.job && target.map(|t| !t.admits(&f.ticket)).unwrap_or(false) {
                continue;
            }
            next_id += 1;
            pending.insert(next_id, Instant::now());
            write(&mut stream, json!({"id": next_id, "method": "mining.submit", "params": [login, f.job, hex::encode(&f.extranonce2), f.time, f.nonce]}))?;
        }
        pending.retain(|_, t| t.elapsed() < Duration::from_secs(120));
        if last_rx.elapsed() > Duration::from_secs(300) {
            return Err("no data from the pool for 5 minutes".into());
        }
        match stream.read(&mut chunk) {
            Ok(0) => return Err("pool closed the connection".into()),
            Ok(n) => {
                last_rx = Instant::now();
                buf.extend_from_slice(&chunk[..n]);
                if buf.len() > MAX_LINE {
                    return Err("pool sent an oversized message".into());
                }
            }
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted) => continue,
            Err(e) => return Err(e.to_string()),
        }
        while let Some(pos) = buf.iter().position(|&b| b == b'\n') {
            let line: Vec<u8> = buf.drain(..=pos).collect();
            let Ok(v) = serde_json::from_slice::<Value>(&line) else { continue };
            let err = v.get("error").filter(|e| !e.is_null());
            match v.get("method").and_then(|m| m.as_str()) {
                Some("mining.set_target") => {
                    let t = v["params"].get(0).and_then(hex32).ok_or("set_target without a target")?;
                    let _ = tx.send(Msg::Target(target_difficulty(&t)));
                    target = Some(Target(t));
                }
                Some("mining.set_model") => models.keep(&v["params"], sets)?,
                Some("mining.notify") => {
                    let t = target.ok_or("the pool sent a job before a target")?;
                    let j = v["params"].get(0).ok_or("notify without a job")?;
                    let job = Job::parse(j, &models, &session, t)?;
                    last_job = job.id.clone();
                    let clean = j.get("clean").and_then(|c| c.as_bool()).unwrap_or(true);
                    let _ = tx.send(Msg::Job(Arc::new(job), clean));
                }
                Some(_) => {}
                None => match v.get("id").and_then(|i| i.as_u64()) {
                    Some(1) => {
                        if let Some(e) = err {
                            return Err(format!("subscribe refused: {}", error_text(e)));
                        }
                        let r = &v["result"];
                        let theirs = r.get("dataset_hash").and_then(hex32).ok_or("subscribe answer without dataset_hash")?;
                        if &theirs != hash {
                            return Err(format!("the pool uses another dataset file (hash {}...): get the current {DATASET_FILE}", &hex::encode(theirs)[..12]));
                        }
                        session.extranonce1 = r.get("extranonce1").and_then(|x| x.as_str()).and_then(|s| hex::decode(s).ok()).ok_or("subscribe answer without extranonce1")?;
                        session.extranonce2_size = r.get("extranonce2_size").and_then(|x| x.as_u64()).ok_or("subscribe answer without extranonce2_size")? as usize;
                        if session.extranonce2_size < 4 || session.extranonce1.len() + session.extranonce2_size > 32 {
                            return Err("the pool gives an extranonce this miner cannot use".into());
                        }
                        write(&mut stream, json!({"id": 2, "method": "mining.authorize", "params": [login, pass]}))?;
                    }
                    Some(2) => {
                        if let Some(e) = err {
                            return Err(format!("login refused: {}", error_text(e)));
                        }
                        if v.get("result").and_then(|r| r.as_bool()) != Some(true) {
                            return Err("login refused".into());
                        }
                        authorized = true;
                        *sh.out.lock().unwrap() = Some(out_tx.clone());
                        let _ = tx.send(Msg::Ev(Event::Connected(pool_s.to_string())));
                    }
                    Some(id) if pending.remove(&id).is_some() => {
                        let ev = match err {
                            None if v.get("result").and_then(|r| r.as_bool()) == Some(true) => Event::Accepted,
                            None => Event::Rejected("refused".into()),
                            Some(e) => Event::Rejected(error_text(e)),
                        };
                        let _ = tx.send(Msg::Ev(ev));
                    }
                    _ => {}
                },
            }
        }
        let _ = authorized;
    }
}

/// The models of a job, prepared for the engines once per job (the first thread to arrive does it).
fn prepared<'a>(job: &'a Job, engines: &[Arc<Engine>]) -> &'a [(usize, Arc<Prepared>)] {
    job.prepared.get_or_init(|| job.models.iter().map(|(d, m)| (*d, engines[*d].prepare(m))).collect())
}

/// The lookup tables of one model state for the processor threads: the tables of cuda::neb_fast_gpu::Tables plus
/// the pair digests, which the threads build together, row by row, before they mine.
struct CpuFast {
    hashes: Vec<[u8; 32]>,
    tables: Vec<Arc<crate::cuda::neb_fast_gpu::Tables>>,
    pairs: Vec<PairRows>,
}

struct PairRows {
    /// Whether the pair table of this slot is built (it is not when building it would take most of a block).
    wanted: bool,
    data: Vec<std::sync::atomic::AtomicU32>,
    done: Vec<AtomicBool>,
    next: std::sync::atomic::AtomicU32,
    /// Set when the first rows show that the whole table would take about as long as a block: the rows built so
    /// far stay in use, no more are built.
    abandon: AtomicBool,
}

fn pair_row_start(a: usize, live: usize) -> usize {
    a * live - a * a.saturating_sub(1) / 2
}

impl CpuFast {
    fn new(hashes: Vec<[u8; 32]>, tables: Vec<Arc<crate::cuda::neb_fast_gpu::Tables>>, threads: usize) -> CpuFast {
        use std::sync::atomic::AtomicU32;
        let pairs = tables.iter().map(|t| {
            // about 4 ns per entry of a pair on a desktop core; a block lasts about a minute
            let cost = t.pairs() as f64 * (t.ent_idx.len() as f64 / t.live.max(1) as f64) * 4e-9 / threads.max(1) as f64;
            let wanted = t.with_pairs() && cost < 120.0;
            PairRows {
                wanted,
                data: if wanted { (0..8 * t.pairs()).map(|_| AtomicU32::new(0)).collect() } else { Vec::new() },
                done: if wanted { (0..t.live).map(|_| AtomicBool::new(false)).collect() } else { Vec::new() },
                next: AtomicU32::new(0),
                abandon: AtomicBool::new(false),
            }
        }).collect();
        CpuFast { hashes, tables, pairs }
    }

    /// Builds pair row `a` of slot `s`: the digest of (a, b) is the digest of a alone, changed at b's entries.
    fn build_row(&self, s: usize, a: usize, dense: &mut [i32]) {
        let (t, pr) = (&self.tables[s], &self.pairs[s]);
        let clip = |v: i32| v.clamp(-256, 256) as u32;
        let row = |r: usize| t.row_off[r] as usize..t.row_off[r + 1] as usize;
        for e in row(a) {
            dense[t.ent_idx[e] as usize] = t.ent_val[e];
        }
        let base: [u32; 8] = t.single[8 * a..8 * a + 8].try_into().unwrap();
        let start = pair_row_start(a, t.live);
        for b in a..t.live {
            let mut d = base;
            for e in row(b) {
                let f = t.ent_idx[e] as usize;
                let (c, ga) = (t.cst[f], dense[f]);
                let k = t.lane[f] as usize;
                d[k] = d[k].wrapping_add((clip(ga + t.ent_val[e]) ^ c).wrapping_sub(clip(ga) ^ c));
            }
            let at = 8 * (start + b - a);
            for (i, w) in d.iter().enumerate() {
                pr.data[at + i].store(*w, Ordering::Relaxed);
            }
        }
        for e in row(a) {
            dense[t.ent_idx[e] as usize] = 0;
        }
        pr.done[a].store(true, Ordering::Release);
    }

    /// The digest of the attempt `key` on slot `s`, or `None` when it is not one the tables answer.
    fn digest(&self, s: usize, key: &[u8; 32]) -> Option<[u8; 32]> {
        let (t, pr) = (&self.tables[s], &self.pairs[s]);
        let (mut a, mut b, mut count) = (0usize, 0usize, 0);
        for i in neb_pow::shares::slot_indices(key, s, t.n) {
            let l = t.live_of[i as usize];
            if l != 0xFFFF {
                match count {
                    0 => a = l as usize,
                    1 => b = l as usize,
                    _ => return None,
                }
                count += 1;
            }
        }
        let mut out = [0u8; 32];
        match count {
            0 | 1 => {
                let at = 8 * if count == 0 { t.live } else { a };
                for k in 0..8 {
                    out[4 * k..4 * k + 4].copy_from_slice(&t.single[at + k].to_le_bytes());
                }
            }
            _ => {
                let (lo, hi) = (a.min(b), a.max(b));
                if !pr.wanted || !pr.done[lo].load(Ordering::Acquire) {
                    return None;
                }
                let at = 8 * (pair_row_start(lo, t.live) + hi - lo);
                for k in 0..8 {
                    out[4 * k..4 * k + 4].copy_from_slice(&pr.data[at + k].load(Ordering::Relaxed).to_le_bytes());
                }
            }
        }
        Some(out)
    }

    /// The ticket of the attempt `key`, or `None` when it is skipped.
    fn ticket(&self, key: &[u8; 32]) -> Option<[u8; 32]> {
        if self.tables.len() == 1 {
            let d = self.digest(0, key)?;
            let mut h = blake3::Hasher::new();
            h.update(&d);
            h.update(key);
            return Some(*h.finalize().as_bytes());
        }
        let d0 = self.digest(0, key)?;
        let d1 = self.digest(1, key)?;
        Some(combined_ticket(&[d0, d1], key))
    }
}

/// The lookup tables for a job's models, or `None` when the processor threads mine it by full evaluation (the
/// lookup failed its check earlier, the job has more than two models, or the models are untrained).
fn cpu_fast(sh: &Shared, job: &Job, sets: &[SharedDataset], threads: usize) -> Option<Arc<CpuFast>> {
    if sh.cpu_fast_off.load(Ordering::Relaxed) || job.models.len() > 2 {
        return None;
    }
    let hashes: Vec<[u8; 32]> = job.models.iter().map(|(_, m)| m.weights_hash()).collect();
    let mut slot = sh.cpu_fast.lock().unwrap();
    if let Some(f) = slot.as_ref() {
        if f.hashes == hashes {
            return f.tables.iter().all(|t| t.with_pairs()).then(|| f.clone());
        }
    }
    *slot = None; // free the old tables before the new ones are made
    let tables = fast_tables(&sh.fast_cache, job, sets).ok()?;
    let fast = Arc::new(CpuFast::new(hashes, tables, threads));
    *slot = Some(fast.clone());
    fast.tables.iter().all(|t| t.with_pairs()).then_some(fast)
}

fn worker(tid: usize, threads: usize, sh: Arc<Shared>, sets: Vec<SharedDataset>, log: Log) {
    // extranonce2: the thread number, bytes of the clock, then a counter: no two threads repeat work
    let salt = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0) ^ ((tid as u64) << 56) ^ std::process::id() as u64;
    let mut counter = 0u32;
    let mut reported = false;
    let mut checked = false;
    let mut engine_workers = None;
    let mut bufs = ShareBuffers::new();
    let mut dense: Vec<i32> = Vec::new();
    while !sh.stop.load(Ordering::Relaxed) {
        let seen = sh.generation.load(Ordering::SeqCst);
        let Some(job) = sh.job.read().unwrap().clone() else {
            std::thread::sleep(Duration::from_millis(100));
            continue;
        };
        let changed = |sh: &Shared| sh.stop.load(Ordering::Relaxed) || sh.generation.load(Ordering::SeqCst) != seen;
        let mut en2 = vec![0u8; job.extranonce2_size];
        let n = en2.len();
        en2[0] = tid as u8;
        let fill = (n - 4).saturating_sub(1).min(8);
        en2[1..1 + fill].copy_from_slice(&salt.to_le_bytes()[..fill]);
        en2[n - 4..].copy_from_slice(&counter.to_le_bytes());
        counter = counter.wrapping_add(1);
        if let Some(fast) = cpu_fast(&sh, &job, &sets, threads) {
            // 1. the pair tables, built by all threads together
            let mut built_any = false;
            for (s, pr) in fast.pairs.iter().enumerate().filter(|(_, p)| p.wanted) {
                dense.resize(fast.tables[s].weights as usize, 0);
                loop {
                    if pr.abandon.load(Ordering::Relaxed) {
                        break;
                    }
                    let a = pr.next.fetch_add(1, Ordering::Relaxed) as usize;
                    let live = fast.tables[s].live;
                    if a >= live || changed(&sh) {
                        break;
                    }
                    let t0 = Instant::now();
                    fast.build_row(s, a, &mut dense);
                    built_any = true;
                    // row a holds live - a pairs of the live * (live + 1) / 2: what the whole table will take
                    if a < 32 {
                        let whole = t0.elapsed().as_secs_f64() * (live as f64 + 1.0) * live as f64 / 2.0 / (live - a) as f64 / threads.max(1) as f64;
                        if whole > 60.0 && !pr.abandon.swap(true, Ordering::Relaxed) && !sh.cpu_pair_note.swap(true, Ordering::Relaxed) {
                            log(&format!("NEB: this processor would need about {whole:.0} s per block for the pair tables: mining without them (slower)"));
                        }
                    }
                }
            }
            if changed(&sh) {
                continue;
            }
            if built_any && tid == 0 && !reported {
                reported = true;
                log(&format!("NEB: processor lookup tables ready ({} + {} live samples, {} MB)", fast.tables[0].live, fast.tables.get(1).map(|t| t.live).unwrap_or(0),
                    fast.pairs.iter().map(|p| p.data.len() * 4).sum::<usize>() >> 20));
            }
            let time = job.time_now();
            let mut header = job.header(&en2, time, 0);
            // 2. once per thread: the lookups must give the reference's tickets
            if !checked {
                let (mut seen_ok, mut nonce) = (0, 0u32);
                while seen_ok < 4 && nonce < 100_000 {
                    header[76..80].copy_from_slice(&nonce.to_le_bytes());
                    let key = *blake3::hash(&header).as_bytes();
                    if let Some(t) = fast.ticket(&key) {
                        if t != reference_ticket(&mut bufs, &job.models, &sets, &key) {
                            if !sh.cpu_fast_off.swap(true, Ordering::SeqCst) {
                                log("NEB: the processor lookup disagreed with the reference and was switched off; mining by full evaluation");
                            }
                            break;
                        }
                        seen_ok += 1;
                    }
                    nonce += 1;
                }
                if sh.cpu_fast_off.load(Ordering::Relaxed) {
                    continue;
                }
                checked = true;
            }
            // 3. screen nonces; the ones the tables answer are the attempts
            let (mut nonce, mut evaluated) = (0u32, 0u64);
            loop {
                header[76..80].copy_from_slice(&nonce.to_le_bytes());
                let key = *blake3::hash(&header).as_bytes();
                if let Some(ticket) = fast.ticket(&key) {
                    evaluated += 1;
                    if job.share_target.admits(&ticket) || job.block_target.admits(&ticket) {
                        // the reference decides, as for the cards
                        let sure = reference_ticket(&mut bufs, &job.models, &sets, &key);
                        if sure == ticket {
                            if let Some(out) = sh.out.lock().unwrap().as_ref() {
                                let _ = out.send(Found { job: job.id.clone(), extranonce2: en2.clone(), time, nonce, ticket, block: job.block_target.admits(&ticket) });
                            }
                        } else if !sh.cpu_fast_off.swap(true, Ordering::SeqCst) {
                            log("NEB: the processor lookup disagreed with the reference and was switched off; mining by full evaluation");
                        }
                    }
                }
                nonce = nonce.wrapping_add(1);
                if nonce & 0x3ff == 0 {
                    sh.attempts[tid].fetch_add(evaluated, Ordering::Relaxed);
                    evaluated = 0;
                    if nonce == 0 || changed(&sh) || sh.cpu_fast_off.load(Ordering::Relaxed) || job.expired() || job.time_now() > time.saturating_add(60) {
                        break;
                    }
                }
            }
            if job.expired() && sh.generation.load(Ordering::SeqCst) == seen {
                std::thread::sleep(Duration::from_millis(100));
            }
            continue;
        }
        // full evaluation with the NEB project's engines
        let engines = sh.engines.get_or_init(|| engines_for(&sets, &log));
        if job.models.iter().any(|(d, _)| *d >= engines.len()) {
            std::thread::sleep(Duration::from_millis(200));
            continue;
        }
        let workers = engine_workers.get_or_insert_with(|| engines.iter().map(|e| e.worker()).collect::<Vec<_>>());
        let parts = prepared(&job, engines);
        let time = job.time_now();
        let mut header = job.header(&en2, time, 0);
        let mut nonce = 0u32;
        'job: loop {
            for _ in 0..BATCH {
                header[76..80].copy_from_slice(&nonce.to_le_bytes());
                let key = *blake3::hash(&header).as_bytes();
                let a = match parts {
                    [(w, one)] => workers[*w].attempt(one, &key, &job.share_target, &job.block_target),
                    _ => combined_attempt(workers, parts, &key, &job.share_target, &job.block_target),
                };
                if a.share || a.block {
                    if let Some(out) = sh.out.lock().unwrap().as_ref() {
                        let _ = out.send(Found { job: job.id.clone(), extranonce2: en2.clone(), time, nonce, ticket: a.ticket, block: a.block });
                    }
                }
                nonce = nonce.wrapping_add(1);
                if nonce == 0 {
                    break 'job;
                }
            }
            sh.attempts[tid].fetch_add(BATCH as u64, Ordering::Relaxed);
            if changed(&sh) || job.expired() {
                break;
            }
            // a header time that is a minute old: take the clock again (and a new extranonce with it)
            if job.time_now() > time.saturating_add(60) {
                break;
            }
        }
        if job.expired() && sh.generation.load(Ordering::SeqCst) == seen {
            std::thread::sleep(Duration::from_millis(100));
        }
    }
}

/// A card NEB can mine on: an NVIDIA card of compute capability 7.5 or later (RTX 20, GTX 16 and newer).
#[derive(Clone)]
pub struct Card {
    /// The card as the rest of the miner lists it (its number there is the one `--gpu` takes).
    pub info: crate::gpu::cl::GpuInfo,
    /// Its number in the NVIDIA driver's own list.
    cuda: usize,
}

/// The cards NEB can use (`wanted` empty: all of them).
pub fn cards(wanted: &[usize]) -> Vec<Card> {
    let driver = crate::cuda::devices();
    crate::gpu::list_gpus().into_iter().filter(|g| g.nvidia && (wanted.is_empty() || wanted.contains(&g.index))).filter_map(|g| {
        let d = g.pci_bus.and_then(|bus| driver.iter().find(|d| d.pci_bus == Some(bus))).or_else(|| driver.get(g.nvidia_index))?;
        (d.capability >= (7, 5)).then(|| Card { cuda: d.index, info: g })
    }).collect()
}

/// The ticket of an attempt by the C reference: what the network itself computes.
fn reference_ticket(bufs: &mut ShareBuffers, models: &[(usize, Arc<Model>)], sets: &[SharedDataset], key: &[u8; 32]) -> [u8; 32] {
    if let [(d, m)] = models {
        return bufs.ticket(m, &*sets[*d], key);
    }
    let digests: Vec<[u8; 32]> = models.iter().enumerate().map(|(s, (d, m))| bufs.slot_digest(m, &*sets[*d], key, s)).collect();
    combined_ticket(&digests, key)
}

/// The nonces `0 .. count` of `header` whose reference ticket is at or under `bound`, on all threads.
fn reference_hits(models: &[(usize, Arc<Model>)], sets: &[SharedDataset], header: &[u8; 80], count: u32, bound: &Target) -> Vec<u32> {
    let threads = num_cpus::get().clamp(1, 16) as u32;
    let mut hits: Vec<u32> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads).map(|t| scope.spawn(move || {
            let mut bufs = ShareBuffers::new();
            let mut header = *header;
            let mut mine = Vec::new();
            for nonce in (t..count).step_by(threads as usize) {
                header[76..80].copy_from_slice(&nonce.to_le_bytes());
                if bound.admits(&reference_ticket(&mut bufs, models, sets, blake3::hash(&header).as_bytes())) {
                    mine.push(nonce);
                }
            }
            mine
        })).collect();
        handles.into_iter().flat_map(|h| h.join().unwrap_or_default()).collect()
    });
    hits.sort_unstable();
    hits
}

/// Checks a card against the reference on the models loaded in it: over `count` nonces and two easy
/// bounds (one ticket in 8, one in 64) the card must report exactly the reference's hits.
fn gpu_check(gpu: &NebGpu, models: &[(usize, Arc<Model>)], sets: &[SharedDataset], header: &[u8; 80], count: u32) -> Result<usize, String> {
    let mut total = 0;
    for top in [0x1fu8, 0x03] {
        let mut b = [0xffu8; 32];
        b[31] = top;
        let mut got = gpu.scan(header, 0, count, &b)?;
        got.sort_unstable();
        let want = reference_hits(models, sets, header, count, &Target(b));
        if got != want {
            return Err(format!("the card found {} hits where the reference finds {} (bound 1 in {})", got.len(), want.len(), 256 / (top as u32 + 1)));
        }
        total += want.len();
    }
    Ok(total)
}

/// The tables of a job's models for the cards (the first card to ask builds them, on all threads).
fn gpu_rows<'a>(job: &'a Job, sets: &[SharedDataset]) -> &'a Result<Vec<Arc<Rows>>, String> {
    job.gpu_rows.get_or_init(|| {
        job.models.iter().map(|(d, m)| {
            let ds = sets.get(*d).ok_or("the job names a dataset this miner does not have")?;
            Rows::build(m, &**ds, num_cpus::get()).map(Arc::new)
        }).collect()
    })
}

/// The lookup tables of a job's models (see cuda::neb_fast_gpu), built once per model state and shared by the cards.
type FastCache = Mutex<Option<(Vec<[u8; 32]>, Vec<Arc<crate::cuda::neb_fast_gpu::Tables>>)>>;

fn fast_tables(cache: &FastCache, job: &Job, sets: &[SharedDataset]) -> Result<Vec<Arc<crate::cuda::neb_fast_gpu::Tables>>, String> {
    let hashes: Vec<[u8; 32]> = job.models.iter().map(|(_, m)| m.weights_hash()).collect();
    let mut cache = cache.lock().unwrap();
    if let Some((h, t)) = cache.as_ref() {
        if *h == hashes {
            return Ok(t.clone());
        }
    }
    let tables = job.models.iter().map(|(d, m)| {
        let ds = sets.get(*d).ok_or("the job names a dataset this miner does not have")?;
        crate::cuda::neb_fast_gpu::Tables::build(m, &**ds, num_cpus::get()).map(Arc::new)
    }).collect::<Result<Vec<_>, String>>()?;
    *cache = Some((hashes, tables.clone()));
    Ok(tables)
}

/// How many of the nonces `0 .. probe` of `header` the lookup kernel should evaluate, by the processor: those with
/// at most one live sample in every slot (two where `pairs` and the slot has a pair table).
fn qualifying(tables: &[Arc<crate::cuda::neb_fast_gpu::Tables>], header: &[u8; 80], probe: u32, pairs: bool) -> u32 {
    use neb_pow::shares::slot_indices;
    let threads = num_cpus::get().clamp(1, 32) as u32;
    std::thread::scope(|scope| {
        let hs: Vec<_> = (0..threads).map(|t| scope.spawn(move || {
            let mut h = *header;
            (t..probe).step_by(threads as usize).filter(|nonce| {
                h[76..80].copy_from_slice(&nonce.to_le_bytes());
                let key = *blake3::hash(&h).as_bytes();
                tables.iter().enumerate().all(|(s, t)| {
                    let live = slot_indices(&key, s, t.n).iter().filter(|i| t.live_of[**i as usize] != 0xFFFF).count();
                    live <= if pairs && t.with_pairs() { 2 } else { 1 }
                })
            }).count() as u32
        })).collect();
        hs.into_iter().map(|h| h.join().unwrap_or(0)).sum()
    })
}

/// A card mines with the lookup kernels; when they cannot be used (their check fails, or the models are so
/// untrained that hardly any attempt qualifies) it mines with the NEB project's table kernel instead.
fn gpu_worker(slot: usize, counter_at: usize, card: Card, sh: Arc<Shared>, sets: Vec<SharedDataset>, log: Log) {
    let name = format!("GPU{}", card.info.index);
    match gpu_worker_fast(slot, counter_at, &card, &sh, &sets, &log) {
        Ok(()) => {}
        Err(why) => {
            log(&format!("{name}: {why}; using the slower table kernel"));
            gpu_worker_table(slot, counter_at, card, sh, sets, log)
        }
    }
}

/// Mining with the lookup kernels. `Err` means: use the table kernel instead.
fn gpu_worker_fast(slot: usize, counter_at: usize, card: &Card, sh: &Arc<Shared>, sets: &[SharedDataset], log: &Log) -> Result<(), String> {
    use crate::cuda::neb_fast_gpu::NebFastGpu;
    const PER_THREAD: u32 = 64;
    const MAX_THREADS: u32 = 1 << 20;
    let name = format!("GPU{}", card.info.index);
    let mut gpu = NebFastGpu::open(card.cuda).map_err(|e| format!("the lookup kernel could not start ({e})"))?;
    let salt = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0) ^ std::process::id() as u64;
    let (mut counter, mut checked, mut wrong, mut total) = (0u32, false, 0u32, 0u64);
    let mut threads = 1u32 << 16;
    let mut bufs = ShareBuffers::new();
    let mut window: VecDeque<(Instant, u64)> = VecDeque::new();
    let mut said_built: Option<Vec<[u8; 32]>> = None;
    while !sh.stop.load(Ordering::Relaxed) {
        let seen = sh.generation.load(Ordering::SeqCst);
        let Some(job) = sh.job.read().unwrap().clone() else {
            *sh.gpu_rates[slot].lock().unwrap() = 0.0;
            window.clear();
            std::thread::sleep(Duration::from_millis(100));
            continue;
        };
        if job.models.len() > 2 {
            return Err("the lookup kernel mines jobs of one or two models".into());
        }
        let t0 = Instant::now();
        let tables = match fast_tables(&sh.fast_cache, &job, sets) {
            Ok(t) => t,
            Err(e) => { log(&format!("{name}: {e}")); std::thread::sleep(Duration::from_secs(2)); continue; }
        };
        if tables.iter().any(|t| !t.with_pairs()) {
            return Err("the models are too untrained for the lookup kernel".into());
        }
        if let Err(e) = gpu.set_models(&tables) {
            return Err(format!("the lookup tables could not be loaded ({e})"));
        }
        let mut en2 = vec![0u8; job.extranonce2_size];
        let n = en2.len();
        en2[0] = 0x80 | slot as u8; // the processor threads count from 0
        let fill = (n - 4).saturating_sub(1).min(8);
        en2[1..1 + fill].copy_from_slice(&salt.to_le_bytes()[..fill]);
        en2[n - 4..].copy_from_slice(&counter.to_le_bytes());
        counter = counter.wrapping_add(1);
        let time = job.time_now();
        let header = job.header(&en2, time, 0);
        if !checked {
            // the card must evaluate exactly the attempts the processor says qualify
            let probe = 1u32 << 18;
            let pairs = gpu.pair_rows_left() == 0;
            let want = qualifying(&tables, &header, probe, pairs);
            let (_, got, _) = gpu.scan(&header, 0, probe / PER_THREAD, PER_THREAD, &[0u8; 32]).map_err(|e| format!("the lookup kernel failed ({e})"))?;
            if got != want {
                return Err(format!("the lookup kernel failed its check (it evaluated {got} of {probe} attempts, the processor says {want})"));
            }
            log(&format!("{name}: NEB lookup kernel ready, checked against the processor ({} + {} live samples; tables prepared in {:.1} s)",
                tables[0].live, tables.get(1).map(|t| t.live).unwrap_or(0), t0.elapsed().as_secs_f64()));
            checked = true;
        }
        let mut start = 0u64;
        loop {
            if gpu.pair_rows_left() > 0 {
                match gpu.build_pairs(1) {
                    Ok(0) => {
                        let hashes: Vec<[u8; 32]> = tables.iter().map(|t| t.weights_hash).collect();
                        if said_built.as_ref() != Some(&hashes) && said_built.is_none() {
                            log(&format!("{name}: pair tables built ({} MB)", tables.iter().map(|t| t.pairs() * 32).sum::<usize>() >> 20));
                        }
                        said_built = Some(hashes);
                    }
                    Ok(_) => {}
                    Err(e) => return Err(format!("the pair tables could not be built ({e})")),
                }
            }
            let left = (1u64 << 32) - start;
            let th = (threads as u64).min(left / PER_THREAD as u64) as u32 & !255;
            if th == 0 {
                break; // this extranonce is used up: take the next
            }
            let t = Instant::now();
            let (hits, evaluated, screened) = match gpu.scan(&header, start as u32, th, PER_THREAD, &job.share_target.0) {
                Ok(r) => r,
                Err(e) => { log(&format!("{name}: {e}")); std::thread::sleep(Duration::from_secs(5)); break; }
            };
            let took = t.elapsed().as_secs_f64();
            // many hits in one scan: the pool's target is still far too easy for this card (see the table kernel)
            let flood = hits.len() > MAX_HITS_PER_SCAN;
            for nonce in hits.into_iter().take(MAX_HITS_PER_SCAN) {
                let mut hd = header;
                hd[76..80].copy_from_slice(&nonce.to_le_bytes());
                let ticket = reference_ticket(&mut bufs, &job.models, sets, blake3::hash(&hd).as_bytes());
                if job.share_target.admits(&ticket) || job.block_target.admits(&ticket) {
                    if let Some(out) = sh.out.lock().unwrap().as_ref() {
                        let _ = out.send(Found { job: job.id.clone(), extranonce2: en2.clone(), time, nonce, ticket, block: job.block_target.admits(&ticket) });
                    }
                } else {
                    wrong += 1;
                    log(&format!("{name}: a hit of the card is not one by the reference ({wrong})"));
                    if wrong >= 3 {
                        return Err("the lookup kernel gave wrong hits".into());
                    }
                }
            }
            sh.attempts[counter_at].fetch_add(evaluated as u64, Ordering::Relaxed);
            total += evaluated as u64;
            let now = Instant::now();
            window.push_back((now, total));
            while window.len() > 2 && now.duration_since(window[0].0) > Duration::from_secs(10) {
                window.pop_front();
            }
            if let (Some(first), true) = (window.front(), window.len() > 1) {
                let dt = now.duration_since(first.0).as_secs_f64();
                if dt > 0.0 {
                    *sh.gpu_rates[slot].lock().unwrap() = (total - first.1) as f64 / dt;
                }
            }
            if flood {
                threads = (threads / 4).max(1 << 12);
            } else if took < 0.1 && threads < MAX_THREADS {
                threads = (threads * 2).min(MAX_THREADS);
            } else if took > 0.4 && threads > 1 << 12 {
                threads /= 2;
            }
            start += screened;
            if sh.stop.load(Ordering::Relaxed) || sh.generation.load(Ordering::SeqCst) != seen || job.expired() || job.time_now() > time.saturating_add(60) {
                break;
            }
        }
        if job.expired() && sh.generation.load(Ordering::SeqCst) == seen {
            std::thread::sleep(Duration::from_millis(100));
        }
    }
    Ok(())
}

/// Mining with the NEB project's table kernel (every attempt is evaluated in full).
fn gpu_worker_table(slot: usize, counter_at: usize, card: Card, sh: Arc<Shared>, sets: Vec<SharedDataset>, log: Log) {
    let name = format!("GPU{}", card.info.index);
    let mut capacity = 1u32 << 18;
    let mut gpu = match NebGpu::open(card.cuda, 1 << 20) {
        Ok(g) => g,
        Err(e) => { log(&format!("{name}: could not start: {e}")); return; }
    };
    let salt = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0) ^ std::process::id() as u64;
    let mut counter = 0u32;
    let mut checked = false;
    let mut wrong = 0u32;
    let mut bufs = ShareBuffers::new();
    let mut window: VecDeque<(Instant, u64)> = VecDeque::new();
    let mut total = 0u64;
    while !sh.stop.load(Ordering::Relaxed) {
        let seen = sh.generation.load(Ordering::SeqCst);
        let Some(job) = sh.job.read().unwrap().clone() else {
            *sh.gpu_rates[slot].lock().unwrap() = 0.0;
            window.clear();
            std::thread::sleep(Duration::from_millis(100));
            continue;
        };
        let t0 = Instant::now();
        let rows = match gpu_rows(&job, &sets) {
            Ok(r) => r,
            Err(e) => { log(&format!("{name}: {e}")); std::thread::sleep(Duration::from_secs(2)); continue; }
        };
        if let Err(e) = gpu.set_models(rows) {
            log(&format!("{name}: {e}"));
            std::thread::sleep(Duration::from_secs(5));
            continue;
        }
        let mut en2 = vec![0u8; job.extranonce2_size];
        let n = en2.len();
        en2[0] = 0x80 | slot as u8; // the processor threads count from 0
        let fill = (n - 4).saturating_sub(1).min(8);
        en2[1..1 + fill].copy_from_slice(&salt.to_le_bytes()[..fill]);
        en2[n - 4..].copy_from_slice(&counter.to_le_bytes());
        counter = counter.wrapping_add(1);
        let time = job.time_now();
        let header = job.header(&en2, time, 0);
        if !checked {
            match gpu_check(&gpu, &job.models, &sets, &header, 256) {
                Ok(hits) => log(&format!("{name}: NEB table kernel ready, checked against the reference ({hits} hits over 512 attempts; tables {} MB, built in {:.1} s)",
                    rows.iter().map(|r| r.bytes.len()).sum::<usize>() >> 20, t0.elapsed().as_secs_f64())),
                Err(e) => { log(&format!("{name}: check failed, not mining on this card: {e}")); return; }
            }
            checked = true;
        }
        let mut start = 0u32;
        loop {
            let count = capacity.min(u32::MAX - start);
            let t = Instant::now();
            let hits = match gpu.scan(&header, start, count, &job.share_target.0) {
                Ok(h) => h,
                Err(e) => { log(&format!("{name}: {e}")); std::thread::sleep(Duration::from_secs(5)); break; }
            };
            let took = t.elapsed().as_secs_f64();
            // A scan with many hits means the pool's target is still far too easy for this card (a new
            // connection starts easy). Checking and sending them all would take longer than the scan and
            // only run into the pool's submit limit: send a few and scan less until the target moves.
            let flood = hits.len() > MAX_HITS_PER_SCAN;
            for nonce in hits.into_iter().take(MAX_HITS_PER_SCAN) {
                let mut hd = header;
                hd[76..80].copy_from_slice(&nonce.to_le_bytes());
                let ticket = reference_ticket(&mut bufs, &job.models, &sets, blake3::hash(&hd).as_bytes());
                if job.share_target.admits(&ticket) || job.block_target.admits(&ticket) {
                    if let Some(out) = sh.out.lock().unwrap().as_ref() {
                        let _ = out.send(Found { job: job.id.clone(), extranonce2: en2.clone(), time, nonce, ticket, block: job.block_target.admits(&ticket) });
                    }
                } else {
                    wrong += 1;
                    log(&format!("{name}: a hit of the card is not one by the reference ({wrong})"));
                    if wrong >= 3 {
                        log(&format!("{name}: stopping this card: its results are not reliable"));
                        *sh.gpu_rates[slot].lock().unwrap() = 0.0;
                        return;
                    }
                }
            }
            sh.attempts[counter_at].fetch_add(count as u64, Ordering::Relaxed);
            total += count as u64;
            let now = Instant::now();
            window.push_back((now, total));
            while window.len() > 2 && now.duration_since(window[0].0) > Duration::from_secs(10) {
                window.pop_front();
            }
            if let (Some(first), true) = (window.front(), window.len() > 1) {
                let dt = now.duration_since(first.0).as_secs_f64();
                if dt > 0.0 {
                    *sh.gpu_rates[slot].lock().unwrap() = (total - first.1) as f64 / dt;
                }
            }
            // scans of about a fifth of a second: short enough to follow a new job quickly
            if flood {
                capacity = (capacity / 4).max(1 << 12);
            } else if took < 0.1 && capacity < gpu.capacity {
                capacity = (capacity * 2).min(gpu.capacity);
            } else if took > 0.4 && capacity > 1 << 12 {
                capacity /= 2;
            }
            start = match start.checked_add(count) {
                Some(s) if s < u32::MAX => s,
                _ => break,
            };
            if sh.stop.load(Ordering::Relaxed) || sh.generation.load(Ordering::SeqCst) != seen || job.expired() || job.time_now() > time.saturating_add(60) {
                break;
            }
        }
        if job.expired() && sh.generation.load(Ordering::SeqCst) == seen {
            std::thread::sleep(Duration::from_millis(100));
        }
    }
}

/// Attempts per second on `threads` threads over `secs` seconds, on models made from a fixed seed.
pub fn bench(threads: usize, secs: u64, log: Log) -> Result<f64, String> {
    let data = load(&find_dataset().ok_or_else(|| format!("{DATASET_FILE} was not found next to the program (or give its place with --neb-dataset)"))?)?;
    let engines = engines_for(&data.sets, &log);
    let models: Vec<(usize, Arc<Model>)> = data.sets.iter().enumerate().map(|(i, d)| (i, Arc::new(Model::from_seed_arch(d.arch(), &[7u8; 32])))).collect();
    let t0 = Instant::now();
    let parts: Arc<Vec<(usize, Arc<Prepared>)>> = Arc::new(models.iter().map(|(d, m)| (*d, engines[*d].prepare(m))).collect());
    log(&format!("models prepared in {:.1} s ({} engine)", t0.elapsed().as_secs_f64(), engines[0].active().name()));
    let stop = Arc::new(AtomicBool::new(false));
    let total = Arc::new(AtomicU64::new(0));
    let handles: Vec<_> = (0..threads.max(1)).map(|t| {
        let (engines, parts, stop, total) = (engines.clone(), parts.clone(), stop.clone(), total.clone());
        std::thread::spawn(move || {
            let mut workers: Vec<_> = engines.iter().map(|e| e.worker()).collect();
            let none = Target([0u8; 32]);
            let mut header = [0u8; 80];
            header[0] = t as u8;
            let mut nonce = 0u32;
            while !stop.load(Ordering::Relaxed) {
                header[76..80].copy_from_slice(&nonce.to_le_bytes());
                let key = *blake3::hash(&header).as_bytes();
                match parts.as_slice() {
                    [(w, one)] => workers[*w].attempt(one, &key, &none, &none),
                    p => combined_attempt(&mut workers, p, &key, &none, &none),
                };
                nonce = nonce.wrapping_add(1);
                total.fetch_add(1, Ordering::Relaxed);
            }
        })
    }).collect();
    let t0 = Instant::now();
    std::thread::sleep(Duration::from_secs(secs.max(1)));
    stop.store(true, Ordering::SeqCst);
    let el = t0.elapsed().as_secs_f64();
    for h in handles {
        let _ = h.join();
    }
    Ok(total.load(Ordering::Relaxed) as f64 / el)
}

/// Checks each card against the reference and measures it for `secs` seconds on models made from a fixed
/// seed. Returns the attempts per second of all cards together.
pub fn bench_gpu(wanted: &[usize], secs: u64, log: Log) -> Result<f64, String> {
    let data = load(&find_dataset().ok_or_else(|| format!("{DATASET_FILE} was not found next to the program (or give its place with --neb-dataset)"))?)?;
    let models: Vec<(usize, Arc<Model>)> = data.sets.iter().enumerate().map(|(i, d)| (i, Arc::new(Model::from_seed_arch(d.arch(), &[7u8; 32])))).collect();
    let t0 = Instant::now();
    let rows: Vec<Arc<Rows>> = models.iter().map(|(d, m)| Rows::build(m, &*data.sets[*d], num_cpus::get()).map(Arc::new)).collect::<Result<_, _>>()?;
    log(&format!("tables of {} models built in {:.1} s ({} MB)", rows.len(), t0.elapsed().as_secs_f64(), rows.iter().map(|r| r.bytes.len()).sum::<usize>() >> 20));
    let mut header = [0u8; 80];
    header[4] = 0x5a;
    let mut sum = 0.0;
    for card in cards(wanted) {
        let name = format!("GPU{} {}", card.info.index, card.info.name);
        let mut gpu = match NebGpu::open(card.cuda, 1 << 20) {
            Ok(g) => g,
            Err(e) => { log(&format!("{name}: could not start: {e}")); continue; }
        };
        let t0 = Instant::now();
        if let Err(e) = gpu.set_models(&rows) {
            log(&format!("{name}: {e}"));
            continue;
        }
        let loaded = t0.elapsed().as_secs_f64();
        match gpu_check(&gpu, &models, &data.sets, &header, 256) {
            Ok(hits) => log(&format!("{name}: check OK, the same {hits} hits as the reference over 512 attempts (tables loaded in {loaded:.2} s)")),
            Err(e) => { log(&format!("{name}: check FAILED: {e}")); continue; }
        }
        let none = [0u8; 32];
        let mut rate = 0.0f64;
        for count in [1u32 << 16, 1 << 18, 1 << 20] {
            let (t0, mut done, mut start) = (Instant::now(), 0u64, 0u32);
            while t0.elapsed() < Duration::from_secs((secs / 3).max(1)) {
                if let Err(e) = gpu.scan(&header, start, count, &none) {
                    log(&format!("{name}: {e}"));
                    break;
                }
                start = start.wrapping_add(count) & 0x7fff_ffff;
                done += count as u64;
            }
            let r = done as f64 / t0.elapsed().as_secs_f64();
            log(&format!("{name}: {} with scans of {count} attempts", crate::engine::hr(r)));
            rate = rate.max(r);
        }
        sum += rate;
    }
    Ok(sum)
}

/// Development: connects to a pool, takes the models of the current job and prints how sparse the per-sample
/// gradients are (how much of an attempt's work is adding zeros).
pub fn stats(pool_s: &str, login: &str) -> Result<(), String> {
    let data = load(&find_dataset().ok_or_else(|| format!("{DATASET_FILE} was not found"))?)?;
    let job = fetch_job(pool_s, login, &data)?;
    stats_of(&job, &data)
}

/// Connects to a pool and returns its current job with the models (development).
fn fetch_job(pool_s: &str, login: &str, data: &Datasets) -> Result<Job, String> {
    let pool = parse_pool(pool_s)?;
    let mut stream = open(&pool)?;
    let write = |s: &mut Box<dyn crate::stratum::Duplex>, v: Value| -> Result<(), String> {
        s.write_all(v.to_string().as_bytes()).map_err(|e| e.to_string())?;
        s.write_all(b"\n").map_err(|e| e.to_string())?;
        s.flush().map_err(|e| e.to_string())
    };
    write(&mut stream, json!({"id": 1, "method": "mining.subscribe", "params": [AGENT, "neb-pool/1"]}))?;
    write(&mut stream, json!({"id": 2, "method": "mining.authorize", "params": [login, "x"]}))?;
    let (mut models, mut session, mut target) = (Models::default(), Session::default(), None);
    let (mut buf, mut chunk) = (Vec::new(), vec![0u8; 64 << 10]);
    let t0 = Instant::now();
    let job = 'outer: loop {
        if t0.elapsed() > Duration::from_secs(60) {
            return Err("no job from the pool in 60 s".into());
        }
        match stream.read(&mut chunk) {
            Ok(0) => return Err("pool closed the connection".into()),
            Ok(n) => buf.extend_from_slice(&chunk[..n]),
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted) => continue,
            Err(e) => return Err(e.to_string()),
        }
        while let Some(pos) = buf.iter().position(|&b| b == b'\n') {
            let line: Vec<u8> = buf.drain(..=pos).collect();
            let Ok(v) = serde_json::from_slice::<Value>(&line) else { continue };
            match v.get("method").and_then(|m| m.as_str()) {
                Some("mining.set_target") => target = v["params"].get(0).and_then(hex32).map(Target),
                Some("mining.set_model") => models.keep(&v["params"], &data.sets)?,
                Some("mining.notify") => break 'outer Job::parse(&v["params"][0], &models, &session, target.ok_or("no target")?)?,
                Some(_) => {}
                None if v.get("id").and_then(|i| i.as_u64()) == Some(1) => {
                    let r = &v["result"];
                    session.extranonce1 = r.get("extranonce1").and_then(|x| x.as_str()).and_then(|s| hex::decode(s).ok()).unwrap_or_default();
                    session.extranonce2_size = r.get("extranonce2_size").and_then(|x| x.as_u64()).unwrap_or(12) as usize;
                }
                None => {}
            }
        }
    };
    Ok(job)
}

fn stats_of(job: &Job, data: &Datasets) -> Result<(), String> {
    use neb_pow::shares::{sample_grad, slot_indices};
    println!("job at height {}: {} models", job.height, job.models.len());
    for (slot, (d, model)) in job.models.iter().enumerate() {
        let ds = &data.sets[*d];
        let arch = model.arch();
        let layers = arch.layers();
        let (n, nw) = (ds.n() as usize, arch.weights());
        let mut x = vec![0u8; arch.nin()];
        let mut g = vec![0i32; nw];
        let mut fac = vec![0i8; arch.factor_bytes()];
        // per sample: the nonzero entries as (index, value)
        let mut rows: Vec<Vec<(u32, i32)>> = Vec::with_capacity(n);
        let mut per_layer = vec![0u64; layers.len()];
        let mut fac_nonzero = 0u64;
        for i in 0..n {
            let label = ds.sample(i as u32, &mut x);
            sample_grad(model, &x, label, &mut g, Some(&mut fac));
            let row: Vec<(u32, i32)> = g.iter().enumerate().filter(|(_, v)| **v != 0).map(|(f, v)| (f as u32, *v)).collect();
            if !row.is_empty() {
                fac_nonzero += fac.iter().filter(|v| **v != 0).count() as u64;
                for (l, layer) in layers.iter().enumerate() {
                    per_layer[l] += row.iter().filter(|(f, _)| (*f as usize) >= layer.offset && (*f as usize) < layer.offset + layer.weights).count() as u64;
                }
            }
            rows.push(row);
        }
        let live: Vec<usize> = rows.iter().map(|r| r.len()).filter(|c| *c > 0).collect();
        let p = live.len() as f64 / n as f64;
        let mut sorted = live.clone();
        sorted.sort_unstable();
        let q = |f: f64| sorted.get(((sorted.len() as f64 - 1.0) * f) as usize).copied().unwrap_or(0);
        println!("slot {slot}: dataset {d} ({:?}), {n} samples, {nw} weights, {} layers", arch, layers.len());
        println!("  live samples (non-zero gradient): {} = {:.2} %", live.len(), 100.0 * p);
        println!("  chance that all 16 samples of an attempt are dead: {:.4} %; expected live samples per attempt: {:.2}", 100.0 * (1.0 - p).powi(16), 16.0 * p);
        println!("  non-zero entries per live row: min {} / 10% {} / median {} / 90% {} / max {} / mean {:.0} of {nw}", q(0.0), q(0.1), q(0.5), q(0.9), q(1.0),
            live.iter().sum::<usize>() as f64 / live.len().max(1) as f64);
        println!("  linear-layer factor bytes per live row: {} of which non-zero on average {:.0}", arch.factor_bytes(), fac_nonzero as f64 / live.len().max(1) as f64);
        for (l, layer) in layers.iter().enumerate() {
            println!("    layer {l}: {} {}x{} weights {:>6}: non-zero per live row {:.0} ({:.1} %)", if layer.linear { "linear" } else { "conv  " }, layer.cout, layer.cin, layer.weights,
                per_layer[l] as f64 / live.len().max(1) as f64, 100.0 * per_layer[l] as f64 / (live.len().max(1) * layer.weights) as f64);
        }
        // real attempts: what the sum of 16 looks like
        let trials = 20000u32;
        let (mut touched, mut clipped, mut zero_attempts, mut live_sum) = (0u64, 0u64, 0u32, 0u64);
        let mut acc: HashMap<u32, i32> = HashMap::new();
        let mut hist = [0u32; 17];
        for t in 0..trials {
            let key = *blake3::hash(&t.to_le_bytes()).as_bytes();
            let idx = slot_indices(&key, slot, n as u32);
            acc.clear();
            let mut lives = 0;
            for i in idx {
                let r = &rows[i as usize];
                if !r.is_empty() {
                    lives += 1;
                }
                for (f, v) in r {
                    *acc.entry(*f).or_insert(0) += *v;
                }
            }
            hist[lives] += 1;
            live_sum += lives as u64;
            let nz = acc.values().filter(|v| **v != 0).count() as u64;
            touched += nz;
            clipped += acc.values().filter(|v| v.abs() > 256).count() as u64;
            if nz == 0 {
                zero_attempts += 1;
            }
        }
        println!("  over {trials} attempts: live samples per attempt {:.2}; non-zero entries of the summed gradient {:.0} of {nw} ({:.2} %); clipped entries {:.1}; attempts with an all-zero gradient {:.3} %",
            live_sum as f64 / trials as f64, touched as f64 / trials as f64, 100.0 * touched as f64 / trials as f64 / nw as f64, clipped as f64 / trials as f64, 100.0 * zero_attempts as f64 / trials as f64);
        println!("  live samples per attempt, share of attempts: {}", hist.iter().enumerate().filter(|(_, c)| **c > 0).map(|(k, c)| format!("{k}:{:.1}%", 100.0 * *c as f64 / trials as f64)).collect::<Vec<_>>().join(" "));
    }
    Ok(())
}

/// "Screen and look up" for one model slot: the digest of an attempt depends only on which of its 16 samples have
/// a non-zero gradient ("live"), so the digests of attempts with no, one or two live samples are worked out once
/// per model state and an attempt of that kind costs a lookup.
pub struct FastSlot {
    n: u32,
    /// Position of a sample among the live ones, or u32::MAX.
    live_of: Vec<u32>,
    pub live: usize,
    base: [u32; 8],
    single: Vec<[u32; 8]>,
    /// Pairs a <= b of live samples, row by row.
    pair: Vec<[u32; 8]>,
}

impl FastSlot {
    pub fn build(model: &Model, ds: &dyn neb_pow::shares::Dataset, threads: usize) -> FastSlot {
        use neb_pow::shares::sample_grad;
        let arch = model.arch();
        let layers = arch.layers();
        let (n, nw) = (ds.n() as usize, arch.weights());
        // the constant c of every entry: f + 7919 * (layer + 1), f counted inside the layer
        let mut cst = vec![0u32; nw];
        let mut lane = vec![0u8; nw];
        let mut base = [0u32; 8];
        for (l, layer) in layers.iter().enumerate() {
            for f in 0..layer.weights {
                let c = (f as u32).wrapping_add(7919u32.wrapping_mul(l as u32 + 1));
                cst[layer.offset + f] = c;
                lane[layer.offset + f] = (f & 7) as u8;
                base[f & 7] = base[f & 7].wrapping_add(c);
            }
        }
        let clip = |v: i32| v.clamp(-256, 256) as u32;
        let mut x = vec![0u8; arch.nin()];
        let mut g = vec![0i32; nw];
        let mut live_of = vec![u32::MAX; n];
        let mut rows: Vec<Vec<(u32, i32)>> = Vec::new();
        for i in 0..n {
            let label = ds.sample(i as u32, &mut x);
            sample_grad(model, &x, label, &mut g, None);
            let row: Vec<(u32, i32)> = g.iter().enumerate().filter(|(_, v)| **v != 0).map(|(f, v)| (f as u32, *v)).collect();
            if !row.is_empty() {
                live_of[i] = rows.len() as u32;
                rows.push(row);
            }
        }
        let live = rows.len();
        let single: Vec<[u32; 8]> = rows.iter().map(|r| {
            let mut d = base;
            for (f, v) in r {
                let (f, c) = (*f as usize, cst[*f as usize]);
                d[lane[f] as usize] = d[lane[f] as usize].wrapping_add((clip(*v) ^ c).wrapping_sub(c));
            }
            d
        }).collect();
        let start = |a: usize| a * live - a * a.saturating_sub(1) / 2;
        // an untrained model has nearly every sample live: no pair table then (it would not fit, nor pay)
        let with_pairs = start(live) <= 12_000_000;
        let mut pair = vec![[0u32; 8]; if with_pairs { start(live) } else { 0 }];
        {
        let (rows, single, cst, lane) = (&rows, &single, &cst, &lane);
        std::thread::scope(|scope| {
            let mut rest: &mut [[u32; 8]] = &mut pair;
            let mut chunks: Vec<(usize, &mut [[u32; 8]])> = Vec::new();
            for a in 0..if with_pairs { live } else { 0 } {
                let (head, tail) = rest.split_at_mut(live - a);
                chunks.push((a, head));
                rest = tail;
            }
            let per = chunks.len().div_ceil(threads.max(1)).max(1);
            let mut groups: Vec<Vec<(usize, &mut [[u32; 8]])>> = (0..threads.max(1)).map(|_| Vec::new()).collect();
            for (i, c) in chunks.into_iter().enumerate() {
                groups[(i / per).min(threads.max(1) - 1)].push(c);
            }
            // rows near the start are longer: deal them out round-robin instead
            let mut all: Vec<(usize, &mut [[u32; 8]])> = groups.into_iter().flatten().collect();
            let mut dealt: Vec<Vec<(usize, &mut [[u32; 8]])>> = (0..threads.max(1)).map(|_| Vec::new()).collect();
            for (i, c) in all.drain(..).enumerate() {
                dealt[i % threads.max(1)].push(c);
            }
            for group in dealt {
                scope.spawn(move || {
                    let mut dense = vec![0i32; nw];
                    for (a, out) in group {
                        for (f, v) in &rows[a] {
                            dense[*f as usize] = *v;
                        }
                        for (k, slot) in out.iter_mut().enumerate() {
                            let mut d = single[a];
                            for (f, v) in &rows[a + k] {
                                let (f, c) = (*f as usize, cst[*f as usize]);
                                let ga = dense[f];
                                let delta = (clip(ga + *v) ^ c).wrapping_sub(clip(ga) ^ c);
                                d[lane[f] as usize] = d[lane[f] as usize].wrapping_add(delta);
                            }
                            *slot = d;
                        }
                        for (f, _) in &rows[a] {
                            dense[*f as usize] = 0;
                        }
                    }
                });
            }
        });
        }
        FastSlot { n: n as u32, live_of, live, base, single, pair }
    }

    /// The digest of the attempt `key` on this slot when at most two of its samples are live.
    pub fn digest(&self, key: &[u8; 32], slot: usize) -> Option<[u8; 32]> {
        let (mut a, mut b, mut count) = (0usize, 0usize, 0);
        for i in neb_pow::shares::slot_indices(key, slot, self.n) {
            let l = self.live_of[i as usize];
            if l != u32::MAX {
                match count {
                    0 => a = l as usize,
                    1 => b = l as usize,
                    _ => return None,
                }
                count += 1;
            }
        }
        let d = match count {
            0 => &self.base,
            1 => &self.single[a],
            _ if self.pair.is_empty() => return None,
            _ => {
                let (a, b) = (a.min(b), a.max(b));
                &self.pair[a * self.live - a * a.saturating_sub(1) / 2 + (b - a)]
            }
        };
        let mut out = [0u8; 32];
        for (k, w) in d.iter().enumerate() {
            out[4 * k..4 * k + 4].copy_from_slice(&w.to_le_bytes());
        }
        Some(out)
    }
}

/// Development: builds the lookup tables for the models (the pool's current ones, or untrained ones from a seed
/// when no pool is given), checks the looked-up tickets against the reference and measures the rates.
pub fn fastcheck(pool_s: Option<&str>, login: &str, threads: usize, checks: usize) -> Result<(), String> {
    let data = load(&find_dataset().ok_or_else(|| format!("{DATASET_FILE} was not found"))?)?;
    let models: Vec<(usize, Arc<Model>)> = match pool_s {
        Some(p) => {
            let job = fetch_job(p, login, &data)?;
            println!("models of the pool's job at height {}", job.height);
            job.models.clone()
        }
        None => data.sets.iter().enumerate().map(|(i, d)| (i, Arc::new(Model::from_seed_arch(d.arch(), &[7u8; 32])))).collect(),
    };
    let t0 = Instant::now();
    let slots: Vec<FastSlot> = models.iter().map(|(d, m)| FastSlot::build(m, &*data.sets[*d], threads)).collect();
    println!("tables built in {:.1} s on {threads} threads: {}", t0.elapsed().as_secs_f64(),
        slots.iter().enumerate().map(|(s, f)| format!("slot {s}: {} live, {} pairs, {} MB", f.live, f.pair.len(), (f.pair.len() * 32) >> 20)).collect::<Vec<_>>().join("; "));
    let fast = |key: &[u8; 32]| -> Option<[u8; 32]> {
        let mut digests = Vec::with_capacity(slots.len());
        for (s, f) in slots.iter().enumerate() {
            digests.push(f.digest(key, s)?);
        }
        Some(if digests.len() == 1 { *blake3::hash(&[&digests[0][..], &key[..]].concat()).as_bytes() } else { combined_ticket(&digests, key) })
    };
    // 1. correctness on qualifying nonces
    let mut header = [0u8; 80];
    header[7] = 0x33;
    let mut bufs = ShareBuffers::new();
    let (mut checked, mut wrong, mut nonce) = (0usize, 0usize, 0u32);
    while checked < checks && nonce < 50_000_000 {
        header[76..80].copy_from_slice(&nonce.to_le_bytes());
        let key = *blake3::hash(&header).as_bytes();
        if let Some(t) = fast(&key) {
            if t != reference_ticket(&mut bufs, &models, &data.sets, &key) {
                wrong += 1;
            }
            checked += 1;
        }
        nonce += 1;
    }
    println!("check: {checked} qualifying attempts among {nonce} nonces, {wrong} differ from the reference{}", if wrong == 0 && checked > 0 { " -> identical" } else { "" });
    // 2. rate
    let t0 = Instant::now();
    let (mut screened, mut evaluated, mut low) = (0u64, 0u64, [0xffu8; 32]);
    while t0.elapsed() < Duration::from_secs(5) {
        for _ in 0..4096 {
            header[76..80].copy_from_slice(&nonce.to_le_bytes());
            nonce = nonce.wrapping_add(1);
            let key = *blake3::hash(&header).as_bytes();
            screened += 1;
            if let Some(t) = fast(&key) {
                evaluated += 1;
                if t.iter().rev().lt(low.iter().rev()) {
                    low = t;
                }
            }
        }
    }
    let el = t0.elapsed().as_secs_f64();
    println!("one thread: screened {:.0} nonces/s, qualifying {:.2} %, effective {:.0} attempts/s (best ticket starts {})",
        screened as f64 / el, 100.0 * evaluated as f64 / screened as f64, evaluated as f64 / el, hex::encode(&low[28..32]));
    Ok(())
}

/// Development: the lookup kernels on the cards, on the pool's current models: builds the tables, checks the card
/// against the processor (the same attempts evaluated, hits confirmed by the reference) and measures it.
pub fn fastbench_gpu(pool_s: &str, login: &str, wanted: &[usize], secs: u64) -> Result<(), String> {
    use crate::cuda::neb_fast_gpu::{NebFastGpu, Tables};
    use neb_pow::shares::slot_indices;
    let data = load(&find_dataset().ok_or_else(|| format!("{DATASET_FILE} was not found"))?)?;
    let job = fetch_job(pool_s, login, &data)?;
    let models = job.models.clone();
    println!("models of the pool's job at height {}", job.height);
    let t0 = Instant::now();
    let tables: Vec<Arc<Tables>> = models.iter().map(|(d, m)| Tables::build(m, &*data.sets[*d], num_cpus::get()).map(Arc::new)).collect::<Result<_, _>>()?;
    println!("processor part in {:.2} s: {}", t0.elapsed().as_secs_f64(),
        tables.iter().enumerate().map(|(s, t)| format!("slot {s}: {} live of {}, {} entries, {} pairs ({} MB)", t.live, t.n, t.ent_idx.len(), t.pairs(), (t.pairs() * 32) >> 20)).collect::<Vec<_>>().join("; "));
    let mut header = [0u8; 80];
    header[9] = 0x77;
    // which of the first nonces qualify, by the processor
    let probe = 1u32 << 20;
    let qualifies = |nonce: u32, pairs: bool| -> bool {
        let mut h = header;
        h[76..80].copy_from_slice(&nonce.to_le_bytes());
        let key = *blake3::hash(&h).as_bytes();
        tables.iter().enumerate().all(|(s, t)| {
            let live = slot_indices(&key, s, t.n).iter().filter(|i| t.live_of[**i as usize] != 0xFFFF).count();
            live <= if pairs && t.with_pairs() { 2 } else { 1 }
        })
    };
    let count_cpu = |pairs: bool| -> u32 {
        let threads = num_cpus::get().clamp(1, 32) as u32;
        std::thread::scope(|scope| {
            let hs: Vec<_> = (0..threads).map(|t| { let q = &qualifies; scope.spawn(move || (t..probe).step_by(threads as usize).filter(|n| q(*n, pairs)).count() as u32) }).collect();
            hs.into_iter().map(|h| h.join().unwrap_or(0)).sum()
        })
    };
    let (want_single, want_pair) = (count_cpu(false), count_cpu(true));
    println!("of the first {probe} nonces the processor says {want_single} qualify without pair tables and {want_pair} with them ({:.2} %)", 100.0 * want_pair as f64 / probe as f64);
    for card in cards(wanted) {
        let name = format!("GPU{} {}", card.info.index, card.info.name);
        let mut gpu = match NebFastGpu::open(card.cuda) {
            Ok(g) => g,
            Err(e) => { println!("{name}: could not start: {e}"); continue; }
        };
        let t0 = Instant::now();
        if let Err(e) = gpu.set_models(&tables) {
            println!("{name}: {e}");
            continue;
        }
        let loaded = t0.elapsed().as_secs_f64();
        let none = [0u8; 32];
        match gpu.scan(&header, 0, probe / 256, 256, &none) {
            Ok((_, ev, _)) => println!("{name}: tables loaded in {loaded:.2} s; before the pair tables the card evaluated {ev} of the first {probe} nonces ({})", if ev == want_single { "the same as the processor" } else { "DIFFERENT from the processor" }),
            Err(e) => { println!("{name}: {e}"); continue; }
        }
        let t0 = Instant::now();
        loop {
            match gpu.build_pairs(4) {
                Ok(0) => break,
                Ok(_) => {}
                Err(e) => { println!("{name}: {e}"); break; }
            }
        }
        let built = t0.elapsed().as_secs_f64();
        let mut easy = [0xffu8; 32];
        easy[31] = 0x03;
        let (hits, ev, _) = match gpu.scan(&header, 0, probe / 256, 256, &easy) {
            Ok(r) => r,
            Err(e) => { println!("{name}: {e}"); continue; }
        };
        println!("{name}: pair tables built in {built:.2} s; the card evaluated {ev} of the first {probe} nonces ({}); {} hits at 1 in 64",
            if ev == want_pair { "the same as the processor" } else { "DIFFERENT from the processor" }, hits.len());
        // the reference decides a sample of the hits
        let sample: Vec<u32> = hits.iter().copied().take(64).collect();
        let threads = num_cpus::get().clamp(1, 16);
        let bad: usize = std::thread::scope(|scope| {
            let hs: Vec<_> = (0..threads).map(|t| { let (sample, models, sets) = (&sample, &models, &data.sets); scope.spawn(move || {
                let mut bufs = ShareBuffers::new();
                sample.iter().skip(t).step_by(threads).filter(|n| {
                    let mut h = header;
                    h[76..80].copy_from_slice(&n.to_le_bytes());
                    !Target(easy).admits(&reference_ticket(&mut bufs, models, sets, blake3::hash(&h).as_bytes()))
                }).count()
            }) }).collect();
            hs.into_iter().map(|h| h.join().unwrap_or(1)).sum()
        });
        println!("{name}: {} of {} sampled hits confirmed by the reference{}", sample.len() - bad, sample.len(), if bad == 0 && !sample.is_empty() { "" } else { "  <-- CHECK FAILED" });
        for (threads, per) in [(1u32 << 16, 256u32), (1 << 18, 128), (1 << 18, 256), (1 << 20, 64)] {
            let (t0, mut screened, mut evaluated, mut start) = (Instant::now(), 0u64, 0u64, 0u32);
            while t0.elapsed() < Duration::from_secs((secs / 4).max(1)) {
                match gpu.scan(&header, start, threads, per, &none) {
                    Ok((_, ev, n)) => { screened += n; evaluated += ev as u64; start = start.wrapping_add(n as u32) & 0x7fff_ffff; }
                    Err(e) => { println!("{name}: {e}"); break; }
                }
            }
            let el = t0.elapsed().as_secs_f64();
            println!("{name}: {} threads x {per}: screened {}, evaluated {} ({:.2} %)", threads, crate::engine::hr(screened as f64 / el), crate::engine::hr(evaluated as f64 / el), 100.0 * evaluated as f64 / screened.max(1) as f64);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn difficulty_of_targets() {
        assert!((target_difficulty(&[0xff; 32]) - 1.0).abs() < 1e-9);
        let mut t = [0xffu8; 32];
        t[31] = 0;
        assert!((target_difficulty(&t) - 256.0).abs() < 1e-6);
    }

    #[test]
    fn pool_errors_read_as_text() {
        assert_eq!(error_text(&json!([23, "low difficulty share"])), "low difficulty share (code 23)");
        assert_eq!(error_text(&json!({"message": "x"})), "x");
    }
}
