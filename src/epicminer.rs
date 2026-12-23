//! Epic Cash on processors: Epic's RandomX variant (see erx.rs) over Epic's (Grin-style) stratum.
//!
//! A job carries the header without its nonce (`pre_pow`), the share difficulty per algorithm and
//! the RandomX seed for each epoch. The hash input is `pre_pow` followed by the nonce as a big-endian
//! u64, and a share is worth `(2^256 - 1) / hash` with the hash read as a big-endian number.

use crate::engine::{spawn_meter, Backend, Config, Log, Stats};
use crate::erx as rx;
use crate::stratum::{Client, Event};
use primitive_types::U256;
use serde_json::{json, Value};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, RwLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// One Epic Cash job for a given algorithm ("randomx" or "progpow").
#[derive(Clone, Debug)]
pub struct EpicJob {
    pub id: u64,
    pub height: u64,
    pub pre_pow: Vec<u8>,
    /// share difficulty for this algorithm
    pub difficulty: u64,
    /// RandomX seed for this height (unused for ProgPoW)
    pub seed: [u8; 32],
    /// The algorithm the next block must be mined with ("randomx", "progpow" or "cuckoo"); empty when the pool
    /// does not say. Epic gives every block to one algorithm, so the others cannot find it.
    pub algorithm: String,
}

impl EpicJob {
    pub fn parse(v: &Value, algo: &str) -> Result<EpicJob, String> {
        let num = |k: &str| v.get(k).and_then(|x| x.as_u64().or_else(|| x.as_str().and_then(|s| s.parse().ok())));
        let id = num("job_id").ok_or("job without job_id")?;
        let height = num("height").ok_or("job without height")?;
        let pre_pow = hex::decode(v.get("pre_pow").and_then(|x| x.as_str()).ok_or("job without pre_pow")?).map_err(|e| format!("bad pre_pow: {e}"))?;
        let difficulty = v.get("difficulty").and_then(|d| d.as_array())
            .and_then(|a| a.iter().find(|p| p.get(0).and_then(|n| n.as_str()) == Some(algo)))
            .and_then(|p| p.get(1)).and_then(|d| d.as_u64())
            .ok_or_else(|| format!("job without a {algo} difficulty"))?
            .max(1);
        let mut seed = [0u8; 32];
        if let Some(epochs) = v.get("epochs").and_then(|e| e.as_array()) {
            let pick = epochs.iter().find(|e| {
                let (s, t) = (e.get(0).and_then(|x| x.as_u64()).unwrap_or(0), e.get(1).and_then(|x| x.as_u64()).unwrap_or(0));
                s <= height && height < t
            }).or(epochs.last());
            if let Some(bytes) = pick.and_then(|e| e.get(2)).and_then(|b| b.as_array()) {
                for (i, b) in bytes.iter().take(32).enumerate() {
                    seed[i] = b.as_u64().unwrap_or(0) as u8;
                }
            }
        }
        let algorithm = v.get("algorithm").and_then(|a| a.as_str()).unwrap_or("").to_ascii_lowercase();
        Ok(EpicJob { id, height, pre_pow, difficulty, seed, algorithm })
    }

    /// Whether the next block can be mined with `algo`. A pool that does not name the algorithm gets work
    /// all the time, as before.
    pub fn turn_of(&self, algo: &str) -> bool {
        self.algorithm.is_empty() || self.algorithm == algo
    }

    /// The algorithm of the next block as shown to the user.
    pub fn turn_name(&self) -> &'static str {
        match self.algorithm.as_str() {
            "randomx" => "RandomX",
            "progpow" => "ProgPoW",
            "cuckoo" => "Cuckoo",
            _ => "another algorithm",
        }
    }

    /// Largest hash (big-endian) that still meets the share difficulty.
    pub fn target(&self) -> U256 {
        U256::MAX / U256::from(self.difficulty)
    }
}

/// The value of a hash: (2^256 - 1) / hash, as the Epic node computes it.
pub fn share_value(hash: &[u8; 32]) -> u64 {
    let h = U256::from_big_endian(hash);
    if h.is_zero() {
        return u64::MAX;
    }
    let d = U256::MAX / h;
    if d > U256::from(u64::MAX) { u64::MAX } else { d.as_u64() }
}

/// The submit parameters for a share. `proof` is "RandomX" or "ProgPow".
pub fn submit_params(job: &EpicJob, nonce: u64, proof: &str, bytes: &[u8; 32]) -> Value {
    json!({"height": job.height, "job_id": job.id, "nonce": nonce, "pow": {proof: bytes.to_vec()}})
}

/// Nonces stay below 2^63 (see `worker`).
const NONCE_MASK: u64 = i64::MAX as u64;

struct Shared {
    job: RwLock<Option<Arc<EpicJob>>>,
    job_gen: AtomicU64,
    seed: RwLock<Option<Arc<rx::Seed>>>,
    building: AtomicBool,
    /// the next block belongs to another algorithm: no work until a RandomX block comes
    waiting: AtomicBool,
    stop: Arc<AtomicBool>,
    hashes: Vec<AtomicU64>,
}

/// Status while the next block is not a RandomX block.
pub const WAITING: &str = "waiting for a RandomX block";

impl Shared {
    fn total(&self) -> u64 {
        self.hashes.iter().map(|h| h.load(Ordering::Relaxed)).sum()
    }
}

pub struct EpicMiner {
    shared: Arc<Shared>,
    client: Client,
    handles: Vec<JoinHandle<()>>,
}

impl Backend for EpicMiner {
    fn stop(&mut self) {
        self.shared.stop.store(true, Ordering::SeqCst);
        self.client.stop();
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
        *self.shared.job.write().unwrap() = None;
        *self.shared.seed.write().unwrap() = None;
    }
}

pub fn start(cfg: &Config, route: Arc<crate::fee::Route>, stats: Arc<Stats>, log: Log) -> Box<dyn Backend> {
    let flags = rx::cpu_flags();
    let threads = cfg.threads.max(1);
    let shared = Arc::new(Shared {
        job: RwLock::new(None),
        job_gen: AtomicU64::new(0),
        seed: RwLock::new(None),
        building: AtomicBool::new(false),
        waiting: AtomicBool::new(false),
        stop: Arc::new(AtomicBool::new(false)),
        hashes: (0..threads).map(|_| AtomicU64::new(0)).collect(),
    });
    let client = Client::new_epic();
    let (ev_tx, ev_rx) = mpsc::channel::<Event>();
    let (share_tx, share_rx) = mpsc::channel::<(Arc<EpicJob>, u64, [u8; 32])>();
    let mut handles = Vec::new();
    {
        let c = client.clone();
        std::thread::spawn(move || c.run(route, vec![], ev_tx));
    }
    {
        let c = client.clone();
        std::thread::spawn(move || {
            for (job, nonce, hash) in share_rx {
                c.submit(submit_params(&job, nonce, "RandomX", &hash));
            }
        });
    }
    let base = random_u64();
    for t in 0..threads {
        let (sh, tx, lg) = (shared.clone(), share_tx.clone(), log.clone());
        handles.push(std::thread::spawn(move || worker(t, threads, base, flags, sh, tx, lg)));
    }
    drop(share_tx);
    {
        let sh = shared.clone();
        handles.push(spawn_meter(stats.clone(), shared.stop.clone(), Arc::new(move || sh.total())));
    }
    {
        let (sh, st, lg, light) = (shared.clone(), stats.clone(), log.clone(), cfg.light);
        handles.push(std::thread::spawn(move || {
            let turn = AtomicBool::new(true);
            let mut last_wait = 0u64;
            while !sh.stop.load(Ordering::SeqCst) {
                match ev_rx.recv_timeout(Duration::from_millis(500)) {
                    Ok(Event::NewJob(v)) => {
                        let job = match EpicJob::parse(&v, "randomx") {
                            Ok(j) => j,
                            Err(e) => { lg(&format!("unusable job: {e}")); continue; }
                        };
                        st.height.store(job.height, Ordering::Relaxed);
                        st.difficulty.store(job.difficulty, Ordering::Relaxed);
                        let ours = job.turn_of("randomx");
                        if ours {
                            lg(&format!("new job  height {}  diff {}", job.height, job.difficulty));
                        } else if turn.swap(false, Ordering::SeqCst) || last_wait != job.height {
                            lg(&format!("block {} is a {} block: the processor waits for the next RandomX block", job.height, job.turn_name()));
                        }
                        last_wait = job.height;
                        turn.store(ours, Ordering::SeqCst);
                        let need_seed = sh.seed.read().unwrap().as_ref().map(|s| s.seed != job.seed).unwrap_or(true);
                        if need_seed && !sh.building.swap(true, Ordering::SeqCst) {
                            st.set_status("preparing RandomX dataset");
                            let (sh2, st2, lg2, seed) = (sh.clone(), st.clone(), lg.clone(), job.seed.to_vec());
                            std::thread::spawn(move || build_seed(sh2, st2, seed, flags, light, threads, lg2));
                        } else if !sh.building.load(Ordering::SeqCst) {
                            st.set_status(if ours { "mining" } else { WAITING });
                        }
                        // the seed is prepared either way, so the first hash of our next block starts at once
                        sh.waiting.store(!ours, Ordering::SeqCst);
                        *sh.job.write().unwrap() = if ours { Some(Arc::new(job)) } else { None };
                        sh.job_gen.fetch_add(1, Ordering::SeqCst);
                    }
                    Ok(other) => st.pool_event(other, &lg),
                    Err(mpsc::RecvTimeoutError::Timeout) => {}
                    Err(mpsc::RecvTimeoutError::Disconnected) => break,
                }
            }
        }));
    }
    Box::new(EpicMiner { shared, client, handles })
}

fn build_seed(sh: Arc<Shared>, st: Arc<Stats>, seed: Vec<u8>, flags: u32, light: bool, threads: usize, log: Log) {
    let t0 = Instant::now();
    log("preparing RandomX for a new seed...");
    let Some(cache) = rx::Cache::new(flags, &seed).map(Arc::new) else {
        log("could not allocate the RandomX cache (256 MB of RAM needed)");
        sh.building.store(false, Ordering::SeqCst);
        return;
    };
    let mut huge = cache.large_pages;
    let dataset = if light {
        None
    } else {
        match rx::Dataset::new(&cache, num_cpus::get().max(threads)) {
            Some(d) => {
                huge = d.large_pages;
                log(&format!("dataset ready in {:.1}s", t0.elapsed().as_secs_f64()));
                Some(Arc::new(d))
            }
            None => {
                log("not enough memory for the 2 GB dataset, falling back to light mode");
                None
            }
        }
    };
    if !sh.stop.load(Ordering::SeqCst) {
        *sh.seed.write().unwrap() = Some(Arc::new(rx::Seed { seed, cache, dataset }));
        st.huge_pages.store(huge, Ordering::SeqCst);
        st.set_status(if sh.waiting.load(Ordering::SeqCst) { WAITING } else { "mining" });
    }
    sh.building.store(false, Ordering::SeqCst);
}

fn worker(tid: usize, threads: usize, base: u64, flags: u32, sh: Arc<Shared>, shares: mpsc::Sender<(Arc<EpicJob>, u64, [u8; 32])>, log: Log) {
    let mut vm: Option<(rx::Vm, Vec<u8>)> = None;
    // the Miners Haven pool reads the nonce as a signed 64-bit number: stay below 2^63
    let span = (i64::MAX as u64) / threads as u64;
    let mut out = [0u8; 32];
    let mut nonce = (base % span).wrapping_add(span.wrapping_mul(tid as u64)) & NONCE_MASK;
    while !sh.stop.load(Ordering::Relaxed) {
        let seen = sh.job_gen.load(Ordering::SeqCst);
        let Some(job) = sh.job.read().unwrap().clone() else {
            std::thread::sleep(Duration::from_millis(if sh.waiting.load(Ordering::Relaxed) { 20 } else { 200 }));
            continue;
        };
        let seed = match sh.seed.read().unwrap().clone() {
            Some(s) if s.seed == job.seed => s,
            _ => { vm = None; std::thread::sleep(Duration::from_millis(200)); continue; }
        };
        if vm.as_ref().map(|(_, s)| *s != seed.seed).unwrap_or(true) {
            drop(vm.take());
            vm = rx::Vm::new(flags, seed.clone()).map(|v| (v, seed.seed.clone()));
            if vm.is_none() {
                log("could not create a RandomX VM");
                std::thread::sleep(Duration::from_secs(5));
                continue;
            }
        }
        drop(seed);
        let v = &mut vm.as_mut().unwrap().0;
        let n = job.pre_pow.len();
        let mut input = job.pre_pow.clone();
        input.extend_from_slice(&[0u8; 8]);
        let target = job.target();
        let counter = &sh.hashes[tid];
        loop {
            for _ in 0..64 {
                input[n..].copy_from_slice(&nonce.to_be_bytes());
                v.hash(&input, &mut out);
                if U256::from_big_endian(&out) <= target {
                    let _ = shares.send((job.clone(), nonce, out));
                }
                nonce = nonce.wrapping_add(1) & NONCE_MASK;
            }
            counter.fetch_add(64, Ordering::Relaxed);
            if sh.job_gen.load(Ordering::Relaxed) != seen || sh.stop.load(Ordering::Relaxed) {
                break;
            }
        }
    }
}

/// Epic Cash's own test vectors: its RandomX (EpicCash/randomx-rust) and its ProgPoW at block 0
/// (EpicCash/progpow-rust). Returns (name, passed) per case.
pub fn selftest() -> Vec<(String, bool)> {
    let flags = rx::cpu_flags();
    let rx_ok = rx::Cache::new(flags, &[0u8; 32]).map(Arc::new).and_then(|cache| {
        let mut vm = rx::Vm::new(flags, Arc::new(rx::Seed { seed: vec![0; 32], cache, dataset: None }))?;
        let mut out = [0u8; 32];
        vm.hash(&[0u8; 128], &mut out);
        Some(hex::encode(out) == "3adb57cd3a05db9dd2139472dbbf647a3133e04353b8324969ff3ae62314e8f4")
    }).unwrap_or(false);
    use crate::gpu::progpow::{hash, Light, PROGPOW_EPIC};
    let (fin, mix) = hash(&Light::new(PROGPOW_EPIC, 0), 0, &[0u8; 32], 0);
    let pp_ok = hex::encode(fin) == "63155f732f2bf556967f906155b510c917e48e99685ead76ea83f4eca03ab12b"
        && hex::encode(mix) == "faeb1be51075b03a4ff44b335067951ead07a3b078539ace76fd56fc410557a3";
    vec![("Epic RandomX zero vector".into(), rx_ok), ("Epic ProgPoW block 0".into(), pp_ok)]
}

fn random_u64() -> u64 {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos() as u64;
    let mut x = t ^ 0x9E3779B97F4A7C15 ^ ((std::process::id() as u64) << 40);
    x ^= x >> 31;
    x = x.wrapping_mul(0xBF58476D1CE4E5B9);
    x ^ (x >> 29)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A job exactly as the Miners Haven pool sent it (port 3791, 2026-12-19).
    const JOB: &str = r#"{"algorithm":"randomx","block_difficulty":[["cuckoo",1600726710],["randomx",1660893138],["progpow",1761015923285]],"difficulty":[["cuckoo",3],["randomx",4000],["progpow",200000]],"epochs":[[3848060,3849060,[175,106,89,11,159,187,166,245,27,16,233,218,138,51,192,23,41,31,214,252,80,161,85,162,243,62,191,59,52,152,93,174]]],"height":3848476,"job_id":3,"pre_pow":"0006000000000000"}"#;

    #[test]
    fn parses_the_pool_job() {
        let v: Value = serde_json::from_str(JOB).unwrap();
        let j = EpicJob::parse(&v, "randomx").unwrap();
        assert_eq!((j.id, j.height, j.difficulty), (3, 3848476, 4000));
        assert_eq!(&j.seed[..4], &[175, 106, 89, 11]);
        assert_eq!(EpicJob::parse(&v, "progpow").unwrap().difficulty, 200000);
    }

    /// Epic gives each block to one algorithm: a job says which, and the others wait.
    #[test]
    fn knows_whose_block_it_is() {
        let v: Value = serde_json::from_str(JOB).unwrap();
        let j = EpicJob::parse(&v, "randomx").unwrap();
        assert_eq!(j.algorithm, "randomx");
        assert!(j.turn_of("randomx") && !j.turn_of("progpow"));
        let mut p = v.clone();
        p["algorithm"] = json!("ProgPow");
        let j = EpicJob::parse(&p, "progpow").unwrap();
        assert!(j.turn_of("progpow") && !j.turn_of("randomx"));
        assert_eq!(j.turn_name(), "ProgPoW");
        assert!(crate::gpu::pool::epic_job(&p).unwrap().wait.is_none());
        assert_eq!(crate::gpu::pool::epic_job(&v).unwrap().wait, Some("RandomX"));
        p["algorithm"] = json!("cuckoo");
        let j = EpicJob::parse(&p, "randomx").unwrap();
        assert!(!j.turn_of("randomx") && !j.turn_of("progpow"));
        // a pool that does not name the algorithm: mine all the time, as before
        p.as_object_mut().unwrap().remove("algorithm");
        let j = EpicJob::parse(&p, "randomx").unwrap();
        assert!(j.turn_of("randomx") && j.turn_of("progpow"));
    }

    #[test]
    fn target_matches_share_value() {
        let v: Value = serde_json::from_str(JOB).unwrap();
        let j = EpicJob::parse(&v, "randomx").unwrap();
        let mut h = [0u8; 32];
        j.target().to_big_endian(&mut h);
        assert!(share_value(&h) >= 4000);
        let mut h2 = [0u8; 32];
        (j.target() + U256::from(1u64) + (U256::MAX / U256::from(4000u64 * 4000))).to_big_endian(&mut h2);
        assert!(share_value(&h2) < 4000);
    }

    #[test]
    fn submit_format() {
        let j = EpicJob { id: 7, height: 100, pre_pow: vec![], difficulty: 1, seed: [0; 32], algorithm: String::new() };
        let p = submit_params(&j, 42, "RandomX", &[1u8; 32]);
        assert_eq!(p["pow"]["RandomX"].as_array().unwrap().len(), 32);
        assert_eq!((p["job_id"].as_u64(), p["nonce"].as_u64(), p["height"].as_u64()), (Some(7), Some(42), Some(100)));
    }
}
