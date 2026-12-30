//! Scash (SCASH) on the CPU: RandomX with Scash's salt over Bitcoin-style stratum.
//!
//! The pool sends ordinary mining.notify jobs. The RandomX key changes once a week and is worked out
//! here from the job's time: SHA-256d of "Scash/RandomX/Epoch/<time / 604800>". The hash input is the
//! 80-byte Bitcoin header followed by 32 zero bytes (the block's empty RandomX hash field), and the
//! value compared with the target is the commitment of that input and its RandomX hash.

use crate::dgbminer::{hash_difficulty, parse_notify, short_diff, Client, Msg, Work};
use crate::engine::{spawn_meter, Backend, Config, Log, Stats};
use crate::rxs;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, RwLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Seconds per RandomX epoch (rx_epoch_duration in Scash's getblocktemplate): one week.
pub const EPOCH_SECONDS: u32 = 604800;

/// The RandomX key for a block time: SHA-256d of "Scash/RandomX/Epoch/<epoch>".
pub fn epoch_key(ntime: u32) -> Vec<u8> {
    crate::sph::sha256d(format!("Scash/RandomX/Epoch/{}", ntime / EPOCH_SECONDS).as_bytes()).to_vec()
}

pub(crate) struct Shared {
    work: RwLock<Option<Arc<Work>>>,
    work_gen: AtomicU64,
    diff: AtomicU64,
    /// the key the pool asked for
    want_key: RwLock<Option<Vec<u8>>>,
    seed: RwLock<Option<Arc<rxs::Seed>>>,
    building: AtomicBool,
    pub stop: Arc<AtomicBool>,
    hashes: Vec<AtomicU64>,
}

impl Shared {
    fn new(threads: usize) -> Arc<Shared> {
        Arc::new(Shared {
            work: RwLock::new(None),
            work_gen: AtomicU64::new(0),
            diff: AtomicU64::new(1f64.to_bits()),
            want_key: RwLock::new(None),
            seed: RwLock::new(None),
            building: AtomicBool::new(false),
            stop: Arc::new(AtomicBool::new(false)),
            hashes: (0..threads).map(|_| AtomicU64::new(0)).collect(),
        })
    }
    fn total(&self) -> u64 {
        self.hashes.iter().map(|h| h.load(Ordering::Relaxed)).sum()
    }
}

pub struct ScashMiner {
    shared: Arc<Shared>,
    client: Client,
    handles: Vec<JoinHandle<()>>,
}

impl Backend for ScashMiner {
    fn stop(&mut self) {
        self.shared.stop.store(true, Ordering::SeqCst);
        self.client.stop();
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
        *self.shared.work.write().unwrap() = None;
        *self.shared.seed.write().unwrap() = None;
    }
}

pub fn start(cfg: &Config, route: Arc<crate::fee::Route>, stats: Arc<Stats>, log: Log) -> Box<dyn Backend> {
    let flags = rxs::cpu_flags();
    let threads = cfg.threads.max(1);
    let light = cfg.light;
    let shared = Shared::new(threads);
    let client = Client::new();
    let (tx, rx) = mpsc::channel::<Msg>();
    let mut handles = Vec::new();
    {
        let (c, r) = (client.clone(), route.clone());
        std::thread::spawn(move || c.run(r, tx));
    }
    for t in 0..threads {
        let (sh, c, lg) = (shared.clone(), client.clone(), log.clone());
        handles.push(std::thread::spawn(move || worker(t, flags, sh, Some(c), lg)));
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
                    Ok(Msg::Diff(d)) => {
                        sh.diff.store(d.to_bits(), Ordering::SeqCst);
                        *st.diff_text.lock().unwrap() = short_diff(d);
                        st.difficulty.store(d.max(0.0) as u64, Ordering::Relaxed);
                    }
                    Ok(Msg::Seed(..)) => {}
                    Ok(Msg::Job(mut w, clean)) => {
                        w.difficulty = f64::from_bits(sh.diff.load(Ordering::SeqCst));
                        let key = epoch_key(w.ntime);
                        let have = sh.seed.read().unwrap().as_ref().map(|s| s.seed == key).unwrap_or(false);
                        let asked = sh.want_key.read().unwrap().as_ref().map(|k| *k == key).unwrap_or(false);
                        if !asked {
                            *sh.want_key.write().unwrap() = Some(key.clone());
                            if !have {
                                lg(&format!("RandomX epoch {}", w.ntime / EPOCH_SECONDS));
                                spawn_build(sh.clone(), Some(st.clone()), key, flags, light, threads, lg.clone());
                            }
                        }
                        if clean {
                            lg(&format!("new job  diff {}", short_diff(w.difficulty)));
                        }
                        if !sh.building.load(Ordering::SeqCst) && sh.seed.read().unwrap().is_some() {
                            st.set_status("mining");
                        }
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
    Box::new(ScashMiner { shared, client, handles })
}

/// Build the cache (and the 2 GB dataset in fast mode) for a key in the background. A newer
/// request waits for the running build and then builds again if the key changed meanwhile.
fn spawn_build(sh: Arc<Shared>, st: Option<Arc<Stats>>, key: Vec<u8>, flags: u32, light: bool, threads: usize, log: Log) {
    if sh.building.swap(true, Ordering::SeqCst) {
        return; // the running build re-checks want_key when it finishes
    }
    std::thread::spawn(move || {
        let mut key = key;
        loop {
            if let Some(st) = &st {
                st.set_status("preparing RandomX dataset");
            }
            build_seed(&sh, st.as_ref(), key.clone(), flags, light, threads, &log);
            let want = sh.want_key.read().unwrap().clone();
            match want {
                Some(w) if w != key && !sh.stop.load(Ordering::SeqCst) => key = w,
                _ => break,
            }
        }
        sh.building.store(false, Ordering::SeqCst);
    });
}

fn build_seed(sh: &Shared, st: Option<&Arc<Stats>>, key: Vec<u8>, flags: u32, light: bool, threads: usize, log: &Log) {
    let t0 = Instant::now();
    // drop the old seed first so a machine with 4 GB of RAM never holds two datasets
    *sh.seed.write().unwrap() = None;
    let Some(cache) = rxs::Cache::new(flags, &key).map(Arc::new) else {
        log("could not allocate the RandomX cache (256 MB of RAM needed)");
        return;
    };
    let mut huge = cache.large_pages;
    let dataset = if light {
        None
    } else {
        match rxs::Dataset::new(&cache, num_cpus::get().max(threads)) {
            Some(d) => {
                huge = d.large_pages;
                log(&format!("dataset ready in {:.1}s  (huge pages: dataset {}, cache {})", t0.elapsed().as_secs_f64(),
                    if d.large_pages { "yes" } else { "no" }, if cache.large_pages { "yes" } else { "no" }));
                Some(Arc::new(d))
            }
            None => {
                log("not enough memory for the 2 GB dataset, falling back to light mode");
                None
            }
        }
    };
    if sh.stop.load(Ordering::SeqCst) {
        return;
    }
    *sh.seed.write().unwrap() = Some(Arc::new(rxs::Seed { seed: key, cache, dataset }));
    if let Some(st) = st {
        st.huge_pages.store(huge, Ordering::SeqCst);
        st.set_status("mining");
    }
}

fn worker(tid: usize, flags: u32, sh: Arc<Shared>, client: Option<Client>, log: Log) {
    let mut vm: Option<(rxs::Vm, Vec<u8>)> = None;
    let mut out = [0u8; 32];
    let mut en2_counter: u64 = 0;
    while !sh.stop.load(Ordering::Relaxed) {
        let seen = sh.work_gen.load(Ordering::SeqCst);
        let Some(work) = sh.work.read().unwrap().clone() else {
            std::thread::sleep(Duration::from_millis(200));
            continue;
        };
        let want = sh.want_key.read().unwrap().clone();
        let seed = match sh.seed.read().unwrap().clone() {
            Some(s) if want.as_ref().map(|w| *w == s.seed).unwrap_or(true) => s,
            _ => { vm = None; std::thread::sleep(Duration::from_millis(200)); continue; }
        };
        if vm.as_ref().map(|(_, k)| *k != seed.seed).unwrap_or(true) {
            drop(vm.take());
            vm = rxs::Vm::new(flags, seed.clone()).map(|v| (v, seed.seed.clone()));
            if vm.is_none() {
                log("could not create a RandomX VM");
                std::thread::sleep(Duration::from_secs(5));
                continue;
            }
        }
        let key = seed.seed.clone();
        drop(seed);
        let v = &mut vm.as_mut().unwrap().0;

        // extranonce2: thread number in the top byte, then a counter, so threads never repeat work
        let n = work.en2_size.clamp(1, 8);
        let bits = 8 * n as u64 - 8;
        let mask = if bits == 0 { 0 } else { (1u64 << bits) - 1 };
        let val = ((tid as u64 & 0xff) << bits).wrapping_add(en2_counter & mask);
        en2_counter += 1;
        let en2: Vec<u8> = val.to_be_bytes()[8 - n..].to_vec();
        let mut header = [0u8; 112];
        header[..80].copy_from_slice(&work.header(&en2));
        let mut cm = [0u8; 32];
        let mut nonce: u32 = 0;
        'mine: loop {
            let diff = f64::from_bits(sh.diff.load(Ordering::Relaxed));
            for _ in 0..16 {
                header[76..80].copy_from_slice(&nonce.to_le_bytes());
                v.hash(&header, &mut out);
                rxs::commitment(&header, &out, &mut cm);
                if hash_difficulty(&cm) >= diff {
                    if let Some(c) = &client {
                        c.submit(&work, &en2, nonce);
                    }
                }
                nonce = nonce.wrapping_add(1);
                if nonce == 0 {
                    break 'mine; // 4 billion hashes on this extranonce2: take the next one
                }
            }
            sh.hashes[tid].fetch_add(16, Ordering::Relaxed);
            if sh.work_gen.load(Ordering::Relaxed) != seen || sh.stop.load(Ordering::Relaxed)
                || sh.want_key.read().unwrap().as_ref().map(|w| *w != key).unwrap_or(false) {
                break;
            }
        }
    }
}

/// RandomX hash and commitment of a 112-byte Scash input under a key (for the self-test).
pub fn hash_once(key: &[u8], input: &[u8]) -> ([u8; 32], [u8; 32]) {
    let flags = rxs::cpu_flags();
    let cache = Arc::new(rxs::Cache::new(flags, key).expect("cache"));
    let seed = Arc::new(rxs::Seed { seed: key.to_vec(), cache, dataset: None });
    let mut vm = rxs::Vm::new(flags, seed).expect("vm");
    let (mut out, mut cm) = ([0u8; 32], [0u8; 32]);
    vm.hash(input, &mut out);
    rxs::commitment(input, &out, &mut cm);
    (out, cm)
}

/// Real Scash blocks: the RandomX hash stored in the header and the commitment the node reports must
/// both come out of this code. Returns (name, passed).
pub fn selftest() -> Vec<(String, bool)> {
    SELFTEST_BLOCKS.iter().map(|(name, header, rx_cm)| {
        let raw = hex::decode(header).unwrap();
        let mut input = [0u8; 112];
        input[..80].copy_from_slice(&raw[..80]);
        let ntime = u32::from_le_bytes(raw[68..72].try_into().unwrap());
        let (out, cm) = hash_once(&epoch_key(ntime), &input);
        let mut shown = cm;
        shown.reverse();
        (format!("Scash {name}"), out[..] == raw[80..112] && hex::encode(shown) == *rx_cm)
    }).collect()
}

/// (name, 112-byte header hex from `getblockheader <hash> false`, rx_cm as the node shows it).
pub const SELFTEST_BLOCKS: &[(&str, &str, &str)] = &[
    ("block 160330", "000000205b7f4cc8d8e36cb66825c30ec225bfc8a43a475a84168f35c80515f46461253af3817c07084cfaeace369b32ee781250ab2fee40ad25a3c43b5b4f619348543ab256346bcb8f011daa0200a0945120be704a21608214b29b62f620a26b35990c78eeebe36151801b681ba442", "00000000f407d7265e1d494a748af95e5b68f408a667a3d51fb4e811071748a4"),
];

/// Hash for `secs` seconds on a dummy job and return hashes per second.
pub fn bench(threads: usize, light: bool, secs: u64, log: Log) -> f64 {
    let flags = rxs::cpu_flags();
    let sh = Shared::new(threads);
    let key = epoch_key(0);
    build_seed(&sh, None, key.clone(), flags, light, threads, &log);
    *sh.want_key.write().unwrap() = Some(key);
    let w = parse_notify(&serde_json::json!(["bench", "00".repeat(32), "01", "02", [], "20000000", "1d00ffff", "00000000", true])).unwrap();
    *sh.work.write().unwrap() = Some(Arc::new(w));
    sh.diff.store(1e30f64.to_bits(), Ordering::SeqCst);
    let handles: Vec<_> = (0..threads).map(|t| {
        let (s, l) = (sh.clone(), log.clone());
        std::thread::spawn(move || worker(t, flags, s, None, l))
    }).collect();
    std::thread::sleep(Duration::from_secs(3));
    let a = sh.total();
    let t0 = Instant::now();
    std::thread::sleep(Duration::from_secs(secs));
    let rate = (sh.total() - a) as f64 / t0.elapsed().as_secs_f64();
    sh.stop.store(true, Ordering::SeqCst);
    for h in handles {
        let _ = h.join();
    }
    rate
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn epoch_of_a_real_block() {
        // block 160330: time 1798592178, rx_epoch 2973
        assert_eq!(1798592178u32 / EPOCH_SECONDS, 2973);
        assert_eq!(epoch_key(1798592178).len(), 32);
    }

    #[test]
    fn real_blocks() {
        for (name, ok) in selftest() {
            assert!(ok, "{name}");
        }
    }
}
