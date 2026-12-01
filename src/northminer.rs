//! TrueNorth (NORTH) on the CPU: RandomNorth (RandomX v2 with TrueNorth's salt) over Bitcoin-style
//! stratum. The pool sends the RandomX seed with `mining.set_randomx_seed [seedHash, seedHeight]`
//! (the seed block hash as getblockhash shows it; the RandomX key is its bytes reversed), and the
//! hash input is the plain 80-byte Bitcoin header.

use crate::dgbminer::{hash_difficulty, parse_notify, short_diff, Client, Msg, Work};
use crate::engine::{spawn_meter, Backend, Config, Log, Stats};
use crate::rn;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, RwLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// The RandomX key for a seed hash in RPC (display) order.
pub fn seed_key(display_hex: &str) -> Option<Vec<u8>> {
    let mut b = hex::decode(display_hex.trim_start_matches("0x")).ok()?;
    if b.len() != 32 {
        return None;
    }
    b.reverse();
    Some(b)
}

pub(crate) struct Shared {
    work: RwLock<Option<Arc<Work>>>,
    work_gen: AtomicU64,
    diff: AtomicU64,
    /// the key the pool asked for
    want_key: RwLock<Option<Vec<u8>>>,
    seed: RwLock<Option<Arc<rn::Seed>>>,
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

pub struct NorthMiner {
    shared: Arc<Shared>,
    client: Client,
    handles: Vec<JoinHandle<()>>,
}

impl Backend for NorthMiner {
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
    let flags = rn::cpu_flags();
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
                    Ok(Msg::Seed(h, height)) => {
                        let Some(key) = seed_key(&h) else { lg(&format!("pool sent an unusable RandomX seed: {h}")); continue };
                        let have = sh.seed.read().unwrap().as_ref().map(|s| s.seed == key).unwrap_or(false);
                        *sh.want_key.write().unwrap() = Some(key.clone());
                        if !have {
                            lg(&format!("RandomNorth seed: block {height}"));
                            spawn_build(sh.clone(), Some(st.clone()), key, flags, light, threads, lg.clone());
                        }
                    }
                    Ok(Msg::Job(mut w, clean)) => {
                        w.difficulty = f64::from_bits(sh.diff.load(Ordering::SeqCst));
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
    Box::new(NorthMiner { shared, client, handles })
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
                st.set_status("preparing RandomNorth dataset");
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
    let Some(cache) = rn::Cache::new(flags, &key).map(Arc::new) else {
        log("could not allocate the RandomNorth cache (256 MB of RAM needed)");
        return;
    };
    let mut huge = cache.large_pages;
    let dataset = if light {
        None
    } else {
        match rn::Dataset::new(&cache, num_cpus::get().max(threads)) {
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
    *sh.seed.write().unwrap() = Some(Arc::new(rn::Seed { seed: key, cache, dataset }));
    if let Some(st) = st {
        st.huge_pages.store(huge, Ordering::SeqCst);
        st.set_status("mining");
    }
}

fn worker(tid: usize, flags: u32, sh: Arc<Shared>, client: Option<Client>, log: Log) {
    let mut vm: Option<(rn::Vm, Vec<u8>)> = None;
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
            vm = rn::Vm::new(flags, seed.clone()).map(|v| (v, seed.seed.clone()));
            if vm.is_none() {
                log("could not create a RandomNorth VM");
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
        let mut header = work.header(&en2);
        let mut nonce: u32 = 0;
        'mine: loop {
            let diff = f64::from_bits(sh.diff.load(Ordering::Relaxed));
            for _ in 0..16 {
                header[76..].copy_from_slice(&nonce.to_le_bytes());
                v.hash(&header, &mut out);
                if hash_difficulty(&out) >= diff {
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

/// RandomNorth hash of an input under a key (for the self-test).
pub fn hash_once(key: &[u8], input: &[u8]) -> [u8; 32] {
    let flags = rn::cpu_flags();
    let cache = Arc::new(rn::Cache::new(flags, key).expect("cache"));
    let seed = Arc::new(rn::Seed { seed: key.to_vec(), cache, dataset: None });
    let mut vm = rn::Vm::new(flags, seed).expect("vm");
    let mut out = [0u8; 32];
    vm.hash(input, &mut out);
    out
}

/// Real TrueNorth blocks: their RandomNorth hash must be under their target. Returns (name, passed).
pub fn selftest() -> Vec<(String, bool)> {
    SELFTEST_BLOCKS.iter().map(|(name, seed, header)| {
        let h = hex::decode(header).unwrap();
        let out = hash_once(&seed_key(seed).unwrap(), &h);
        let nbits = u32::from_le_bytes(h[72..76].try_into().unwrap());
        (format!("RandomNorth {name}"), hash_meets_bits(&out, nbits))
    }).collect()
}

/// Is a little-endian 256-bit hash at or below the compact target `nbits`?
pub fn hash_meets_bits(h: &[u8; 32], nbits: u32) -> bool {
    let exp = (nbits >> 24) as usize;
    let mant = nbits & 0x007f_ffff;
    let mut target = [0u8; 32]; // little-endian
    for i in 0..3 {
        let byte = ((mant >> (8 * i)) & 0xff) as u8;
        let pos = exp as isize - 3 + i as isize;
        if (0..32).contains(&pos) {
            target[pos as usize] = byte;
        }
    }
    for i in (0..32).rev() {
        if h[i] != target[i] {
            return h[i] < target[i];
        }
    }
    true
}

/// (name, seed block hash as RPC shows it, 80-byte header hex). Filled from the live chain.
pub const SELFTEST_BLOCKS: &[(&str, &str, &str)] = &[
    ("block 100", "0000000000000000000000000000000000000000000000000000000000000000", "000000204b1c4d991ee5caa32639ca458710b8f23dc5c44305755f8859df2631acecac39b0a9740696889f4f78119590a92ec1a46eec2fd9de9c3def3b303f07d71f9e1dee27cc6acf7b331e02f10000"),
    ("block 2112", "5a9484ea8db8bf513d95ff73cd36149fba52b6e79813b1f1c96a48be7d94f1a2", "00000020914de345561ebef912f900d112f0d56cb14b7f18a649f1d0ee45551f79a6f2f161fb377fa648d085383e94bd4c40c3b170ca4e88d4f2a20d702847300873adf87943cf6ae3c6081d288d1300"),
    ("block 4160", "6eb1ce9fdc645ee33ad8775e5e69e1ff9ab93a24cc77b08e4ee9a69f0d88cbc3", "00000020a4ba2a418514e4f0633f9f6c90e311fbd9bd34207add098431635dbaeb3d6153cbc26d2280c4d58141862e5f5b54403935298590baa705b8e64091f083552b816929d36a86c8251df8800000"),
    ("block 36282", "b8b07f146ecd5d96c9d500d4600b3cb57c08f96fa9223da599ef71dbbdea0107", "000000200a5669d0ed484bce366b950c6781dafb504e7e36f4f19b4bff128dd58aa9b1b9450940538a7f68e6b05e629c2ff5f3eba8d62ff2d5171f16e23bf21e95814c073a7e0e6bde90001e1000cc5b"),
];

/// Hash for `secs` seconds on a dummy job and return hashes per second.
pub fn bench(threads: usize, light: bool, secs: u64, log: Log) -> f64 {
    let flags = rn::cpu_flags();
    let sh = Shared::new(threads);
    let key = vec![0x4e; 32];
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
    fn seed_key_reverses() {
        let k = seed_key(&format!("01{}ff", "00".repeat(30))).unwrap();
        assert_eq!(k[0], 0xff);
        assert_eq!(k[31], 0x01);
    }

    #[test]
    fn bits_compare() {
        let mut h = [0u8; 32];
        h[27] = 0xfe; // just under 0x00000000ffff0000...
        assert!(hash_meets_bits(&h, 0x1d00ffff));
        h[28] = 0x01;
        assert!(!hash_meets_bits(&h, 0x1d00ffff));
    }

    #[test]
    fn real_blocks() {
        for (name, ok) in selftest() {
            assert!(ok, "{name}");
        }
    }
}
