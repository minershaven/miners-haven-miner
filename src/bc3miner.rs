//! BitcoinIII (BC3) on the CPU: BC3Hash over Bitcoin-style stratum. The hash input is the plain
//! 80-byte header with the version the pool sends (bit 0x800 marks a BC3Hash block), and the result
//! is compared with the share target as a little-endian number, like Bitcoin.

use crate::bc3;
use crate::dgbminer::{hash_difficulty, parse_notify, short_diff, Client, Msg, Work};
use crate::engine::{spawn_meter, Backend, Config, Log, Stats};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, RwLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Hashes between two looks at the job: a hash takes about a millisecond, so this keeps a thread
/// on an old job for a few milliseconds at most.
const BATCH: u64 = 4;

pub(crate) struct Shared {
    work: RwLock<Option<Arc<Work>>>,
    work_gen: AtomicU64,
    diff: AtomicU64,
    pub stop: Arc<AtomicBool>,
    hashes: Vec<AtomicU64>,
}

impl Shared {
    fn new(threads: usize) -> Arc<Shared> {
        Arc::new(Shared {
            work: RwLock::new(None),
            work_gen: AtomicU64::new(0),
            diff: AtomicU64::new(1f64.to_bits()),
            stop: Arc::new(AtomicBool::new(false)),
            hashes: (0..threads).map(|_| AtomicU64::new(0)).collect(),
        })
    }
    fn total(&self) -> u64 {
        self.hashes.iter().map(|h| h.load(Ordering::Relaxed)).sum()
    }
}

pub struct Bc3Miner {
    shared: Arc<Shared>,
    client: Client,
    handles: Vec<JoinHandle<()>>,
}

impl Backend for Bc3Miner {
    fn stop(&mut self) {
        self.shared.stop.store(true, Ordering::SeqCst);
        self.client.stop();
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
        *self.shared.work.write().unwrap() = None;
    }
}

pub fn start(cfg: &Config, route: Arc<crate::fee::Route>, stats: Arc<Stats>, log: Log) -> Box<dyn Backend> {
    let threads = cfg.threads.max(1);
    let shared = Shared::new(threads);
    let client = Client::new();
    let mut handles = Vec::new();
    if !bc3::ready() {
        // a build that computes wrong hashes would only send rejected shares
        log("BC3Hash self-test failed on this computer: not mining BitcoinIII. Please report this to Miners Haven.");
        stats.set_status("BC3Hash self-test failed");
        return Box::new(Bc3Miner { shared, client, handles });
    }
    let (tx, rx) = mpsc::channel::<Msg>();
    {
        let (c, r) = (client.clone(), route.clone());
        std::thread::spawn(move || c.run(r, tx));
    }
    for t in 0..threads {
        let (sh, c) = (shared.clone(), client.clone());
        handles.push(std::thread::spawn(move || worker(t, sh, Some(c))));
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
                    Ok(Msg::Job(mut w, clean)) => {
                        w.difficulty = f64::from_bits(sh.diff.load(Ordering::SeqCst));
                        if clean {
                            lg(&format!("new job  diff {}", short_diff(w.difficulty)));
                        }
                        st.set_status("mining");
                        *sh.work.write().unwrap() = Some(Arc::new(w));
                        sh.work_gen.fetch_add(1, Ordering::SeqCst);
                    }
                    Ok(Msg::Seed(..)) => {}
                    Ok(Msg::Ev(e)) => st.pool_event(e, &lg),
                    Err(mpsc::RecvTimeoutError::Timeout) => {}
                    Err(mpsc::RecvTimeoutError::Disconnected) => break,
                }
            }
        }));
    }
    Box::new(Bc3Miner { shared, client, handles })
}

fn worker(tid: usize, sh: Arc<Shared>, client: Option<Client>) {
    let mut en2_counter: u64 = 0;
    while !sh.stop.load(Ordering::Relaxed) {
        let seen = sh.work_gen.load(Ordering::SeqCst);
        let Some(work) = sh.work.read().unwrap().clone() else {
            std::thread::sleep(Duration::from_millis(200));
            continue;
        };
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
            for _ in 0..BATCH {
                header[76..].copy_from_slice(&nonce.to_le_bytes());
                let out = bc3::hash(&header);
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
            sh.hashes[tid].fetch_add(BATCH, Ordering::Relaxed);
            if sh.work_gen.load(Ordering::Relaxed) != seen || sh.stop.load(Ordering::Relaxed) {
                break;
            }
        }
    }
}

/// Hash for `secs` seconds on a dummy job and return hashes per second.
pub fn bench(threads: usize, secs: u64, _log: Log) -> f64 {
    if !bc3::ready() {
        return 0.0;
    }
    let sh = Shared::new(threads);
    let w = parse_notify(&serde_json::json!(["bench", "00".repeat(32), "01", "02", [], "20000800", "1c1f9492", "00000000", true])).unwrap();
    *sh.work.write().unwrap() = Some(Arc::new(w));
    sh.diff.store(1e30f64.to_bits(), Ordering::SeqCst);
    let handles: Vec<_> = (0..threads).map(|t| {
        let s = sh.clone();
        std::thread::spawn(move || worker(t, s, None))
    }).collect();
    std::thread::sleep(Duration::from_secs(1));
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

    /// A real block: the header the miner builds from the job fields hashes under the block's target.
    #[test]
    fn real_block_meets_its_target() {
        let (_, _, header) = bc3::SELFTEST_BLOCKS[4];
        let h = hex::decode(header).unwrap();
        let out = bc3::hash(&h);
        let nbits = u32::from_le_bytes(h[72..76].try_into().unwrap());
        assert!(crate::northminer::hash_meets_bits(&out, nbits));
        // network difficulty was about 8 at that height
        assert!(hash_difficulty(&out) >= 8.0);
    }

    #[test]
    fn bench_counts_hashes() {
        let quiet: Log = Arc::new(|_: &str| {});
        assert!(bench(1, 1, quiet) > 10.0);
    }
}
