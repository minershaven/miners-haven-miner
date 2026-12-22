//! Qubitcoin (qhash) on the GPU, over Bitcoin-style stratum (the client is shared with the DigiByte
//! miner). Every GPU result is hashed again on the CPU before it is sent.

use crate::dgbminer::{hash_difficulty, short_diff, target_hi, Client, Msg, Work};
use crate::engine::{spawn_meter, Backend, Config, Log, Stats};
use crate::gpu::cl::GpuInfo;
use crate::gpu::qhash_cl::{top64, QhashGpu};
use crate::qhash;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex, RwLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Launch length bounds, as for DigiByte: short launches keep the Windows desktop smooth.
const KERNEL_MIN_SECS: f64 = 0.02;
const KERNEL_MAX_SECS: f64 = 0.05;
const BATCH_START: usize = 1 << 18;
const BATCH_MAX: usize = 1 << 28;

struct Shared {
    work: RwLock<Option<Arc<Work>>>,
    work_gen: AtomicU64,
    /// latest pool difficulty, as f64 bits
    diff: AtomicU64,
    stop: Arc<AtomicBool>,
    hashes: Vec<AtomicU64>,
    rates: Vec<Mutex<f64>>,
}

pub struct QhashMiner {
    shared: Arc<Shared>,
    client: Client,
    handles: Vec<JoinHandle<()>>,
}

impl Backend for QhashMiner {
    fn stop(&mut self) {
        self.shared.stop.store(true, Ordering::SeqCst);
        self.client.stop();
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

pub fn start(cfg: &Config, route: Arc<crate::fee::Route>, stats: Arc<Stats>, log: Log) -> Box<dyn Backend> {
    let gpus: Vec<GpuInfo> = crate::gpu::list_gpus().into_iter().filter(|g| cfg.gpus.is_empty() || cfg.gpus.contains(&g.index)).collect();
    if gpus.is_empty() {
        log("no graphics card found: Qubitcoin needs an NVIDIA or AMD GPU with its normal driver");
        stats.set_status("no GPU");
    }
    for g in &gpus {
        log(&format!("GPU{} {}", g.index, g.name));
    }
    let shared = Arc::new(Shared {
        work: RwLock::new(None),
        work_gen: AtomicU64::new(0),
        diff: AtomicU64::new(1f64.to_bits()),
        stop: Arc::new(AtomicBool::new(false)),
        hashes: gpus.iter().map(|_| AtomicU64::new(0)).collect(),
        rates: gpus.iter().map(|_| Mutex::new(0.0)).collect(),
    });
    let client = Client::new();
    let (tx, rx) = mpsc::channel::<Msg>();
    let mut handles = Vec::new();
    {
        let (c, r) = (client.clone(), route.clone());
        std::thread::spawn(move || c.run(r, tx));
    }
    for (i, g) in gpus.iter().cloned().enumerate() {
        let (sh, c, lg) = (shared.clone(), client.clone(), log.clone());
        if let Ok(h) = std::thread::Builder::new().stack_size(64 << 20).spawn(move || gpu_worker(i, g, sh, c, lg)) {
            handles.push(h);
        }
    }
    if !gpus.is_empty() {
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
        let sh = shared.clone();
        handles.push(spawn_meter(stats.clone(), shared.stop.clone(), Arc::new(move || sh.hashes.iter().map(|h| h.load(Ordering::Relaxed)).sum())));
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
                        // jobs come every few seconds; only mention them when the difficulty changes
                        let prev = sh.work.read().unwrap().as_ref().map(|p| p.difficulty);
                        if clean && prev != Some(w.difficulty) {
                            lg(&format!("new job  diff {}", short_diff(w.difficulty)));
                        }
                        st.set_status("mining");
                        *sh.work.write().unwrap() = Some(Arc::new(w));
                        sh.work_gen.fetch_add(1, Ordering::SeqCst);
                    }
                    Ok(Msg::Ev(e)) => st.pool_event(e, &lg),
                    Ok(Msg::Seed(..)) => {}
                    Err(mpsc::RecvTimeoutError::Timeout) => {}
                    Err(mpsc::RecvTimeoutError::Disconnected) => break,
                }
            }
        }));
    }
    Box::new(QhashMiner { shared, client, handles })
}

fn gpu_worker(gi: usize, info: GpuInfo, sh: Arc<Shared>, client: Client, log: Log) {
    let name = format!("GPU{}", info.index);
    if let Err(e) = QhashGpu::self_check(&info, 256) {
        log(&format!("{name}: could not start: {e}"));
        return;
    }
    let mut gpu = match QhashGpu::open(&info, 0) {
        Ok(g) => g,
        Err(e) => { log(&format!("{name}: could not start: {e}")); return; }
    };
    log(&format!("{name}: qhash kernel ready (checked against the CPU)"));
    let mut batch: usize = BATCH_START;
    // extranonce2: GPU number in the top byte, then a counter, so cards never repeat work
    let mut en2_counter: u64 = 0;
    while !sh.stop.load(Ordering::Relaxed) {
        let seen = sh.work_gen.load(Ordering::SeqCst);
        let Some(work) = sh.work.read().unwrap().clone() else {
            std::thread::sleep(Duration::from_millis(200));
            continue;
        };
        let n = work.en2_size.clamp(1, 8);
        let v = ((gi as u64) << (8 * n as u64 - 8)).wrapping_add(en2_counter & ((1u64 << (8 * n as u64 - 8)) - 1));
        en2_counter += 1;
        let en2: Vec<u8> = v.to_be_bytes()[8 - n..].to_vec();
        let mut header = work.header(&en2);
        if let Err(e) = gpu.set_header(&header) {
            log(&format!("{name}: {e}"));
            std::thread::sleep(Duration::from_secs(5));
            continue;
        }
        let mut nonce: u64 = 0;
        while nonce < (1u64 << 32) && sh.work_gen.load(Ordering::Relaxed) == seen && !sh.stop.load(Ordering::Relaxed) {
            let diff = f64::from_bits(sh.diff.load(Ordering::Relaxed));
            let count = batch.min(((1u64 << 32) - nonce) as usize);
            let t0 = Instant::now();
            let found = match gpu.search(nonce as u32, target_hi(diff), count) {
                Ok(f) => f,
                Err(e) => { log(&format!("{name}: {e}")); std::thread::sleep(Duration::from_secs(5)); break; }
            };
            let dt = t0.elapsed().as_secs_f64();
            nonce += count as u64;
            sh.hashes[gi].fetch_add(count as u64, Ordering::Relaxed);
            *sh.rates[gi].lock().unwrap() = count as f64 / dt.max(1e-6);
            if dt < KERNEL_MIN_SECS && batch < BATCH_MAX { batch *= 2; } else if dt > KERNEL_MAX_SECS && batch > (1 << 12) { batch /= 2; }
            for nc in found {
                header[76..].copy_from_slice(&nc.to_le_bytes());
                let h = qhash::hash(&header);
                if hash_difficulty(&h) >= diff * 0.999 {
                    client.submit(&work, &en2, nc);
                } else if top64(&h) > target_hi(diff) {
                    log(&format!("{name}: a GPU result failed the CPU check (unstable overclock?)"));
                }
            }
        }
    }
}

/// GPU benchmark: total hashrate of the selected GPUs over `secs` seconds.
pub fn bench(gpus: &[usize], secs: u64, log: Log) -> f64 {
    let infos: Vec<_> = crate::gpu::list_gpus().into_iter().filter(|g| gpus.is_empty() || gpus.contains(&g.index)).collect();
    let mut total = 0.0;
    for info in infos {
        if let Err(e) = QhashGpu::self_check(&info, 256) {
            log(&format!("GPU{}: {e}", info.index));
            continue;
        }
        let mut g = match QhashGpu::open(&info, 0) { Ok(g) => g, Err(e) => { log(&e); continue; } };
        let mut hdr = [9u8; 80];
        hdr[68..72].copy_from_slice(&1_800_000_000u32.to_le_bytes());
        let _ = g.set_header(&hdr);
        let mut batch = BATCH_START;
        let mut n = 0u32;
        for _ in 0..12 {
            let t = Instant::now();
            let _ = g.search(n, 0, batch);
            n = n.wrapping_add(batch as u32);
            let dt = t.elapsed().as_secs_f64();
            if dt < KERNEL_MIN_SECS && batch < BATCH_MAX { batch *= 2; } else if dt > KERNEL_MAX_SECS && batch > (1 << 12) { batch /= 2; }
        }
        let t0 = Instant::now();
        let mut done = 0u64;
        while t0.elapsed().as_secs() < secs {
            let _ = g.search(n, 0, batch);
            n = n.wrapping_add(batch as u32);
            done += batch as u64;
        }
        let r = done as f64 / t0.elapsed().as_secs_f64();
        log(&format!("GPU{} {}: {}", info.index, info.name, crate::engine::hr(r)));
        total += r;
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dgbminer::parse_notify;
    use serde_json::json;

    /// Qubitcoin block 121875 from the stratum fields a pool would send: the previous hash in
    /// stratum's word order, version, bits and time as hex, and the miner's nonce give its block hash.
    #[test]
    fn real_block_from_stratum_fields() {
        // header: version 20000004 | prev | merkle root | time 6b2a1ee4 | bits 1a10787d | nonce
        let header = hex::decode("04000020034b38f450ded2ec5a70fa92646166dade9a1eefb2ccecb962000000000000007ba85b314a2d1db80af52b57ea90bd6d3220252926f1c9f52f2b119d62e8547de41e2a6b7d78101a29111031").unwrap();
        // stratum sends prevhash as eight 4-byte words, each byte-reversed
        let prev: Vec<u8> = header[4..36].chunks(4).flat_map(|w| w.iter().rev().copied().collect::<Vec<u8>>()).collect();
        let p = json!(["j", hex::encode(prev), "00", "00", [], "20000004", "1a10787d", "6b2a1ee4", true]);
        let w = parse_notify(&p).unwrap();
        let mut h = w.header(&[]);
        // the coinbase is not reproduced here: put the block's merkle root in directly
        h[36..68].copy_from_slice(&header[36..68]);
        h[76..].copy_from_slice(&header[76..]);
        assert_eq!(h.to_vec(), header);
        let mut id = qhash::hash(&h);
        id.reverse();
        assert_eq!(hex::encode(id), "0000000000000d125bb28f17ca23c9934366e0306bfa2dcae056e898d998caf1");
        // the network difficulty of that block was about 1.02 million
        let d = hash_difficulty(&qhash::hash(&h));
        assert!(d > 1.0e6, "{d}");
    }
}
