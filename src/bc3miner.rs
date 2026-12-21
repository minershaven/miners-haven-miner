//! BitcoinIII (BC3) on graphics cards and the CPU: BC3Hash over Bitcoin-style stratum. The hash input is the plain
//! 80-byte header with the version the pool sends (bit 0x800 marks a BC3Hash block), and the result
//! is compared with the share target as a little-endian number, like Bitcoin.

use crate::bc3;
use crate::dgbminer::{hash_difficulty, parse_notify, short_diff, Client, Msg, Work};
use crate::engine::{spawn_meter, Backend, Config, Log, Stats};
use crate::gpu::bc3_cl::{target_limbs, Bc3Gpu};
use crate::gpu::cl::GpuInfo;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex, RwLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Hashes between two looks at the job: a hash takes about a millisecond, so this keeps a thread
/// on an old job for a few milliseconds at most.
const BATCH: u64 = 4;
/// A graphics card works in calls of about this long, so it follows a new job quickly.
const KERNEL_MIN_SECS: f64 = 0.10;
const KERNEL_MAX_SECS: f64 = 0.35;

pub(crate) struct Shared {
    work: RwLock<Option<Arc<Work>>>,
    work_gen: AtomicU64,
    diff: AtomicU64,
    pub stop: Arc<AtomicBool>,
    /// one counter per CPU thread, then one per graphics card
    hashes: Vec<AtomicU64>,
    rates: Vec<Mutex<f64>>,
}

impl Shared {
    fn new(threads: usize) -> Arc<Shared> {
        Shared::with_gpus(threads, 0)
    }
    fn with_gpus(threads: usize, gpus: usize) -> Arc<Shared> {
        Arc::new(Shared {
            work: RwLock::new(None),
            work_gen: AtomicU64::new(0),
            diff: AtomicU64::new(1f64.to_bits()),
            stop: Arc::new(AtomicBool::new(false)),
            hashes: (0..threads + gpus).map(|_| AtomicU64::new(0)).collect(),
            rates: (0..gpus).map(|_| Mutex::new(0.0)).collect(),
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
    let gpus: Vec<GpuInfo> = crate::gpu::list_gpus().into_iter().filter(|g| cfg.gpus.is_empty() || cfg.gpus.contains(&g.index)).collect();
    // with a graphics card the CPU threads are optional; without one the CPU does the mining
    let threads = if gpus.is_empty() { cfg.threads.max(1) } else { cfg.threads };
    let shared = Shared::with_gpus(threads, gpus.len());
    let client = Client::new();
    let mut handles = Vec::new();
    if !bc3::ready() {
        // a build that computes wrong hashes would only send rejected shares
        log("BC3Hash self-test failed on this computer: not mining BitcoinIII. Please report this to Miners Haven.");
        stats.set_status("BC3Hash self-test failed");
        return Box::new(Bc3Miner { shared, client, handles });
    }
    for g in &gpus {
        log(&format!("GPU{} {}", g.index, g.name));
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
    for (i, g) in gpus.iter().cloned().enumerate() {
        let (sh, c, lg) = (shared.clone(), client.clone(), log.clone());
        if let Ok(h) = std::thread::Builder::new().stack_size(64 << 20).spawn(move || gpu_worker(i, threads, g, sh, c, lg)) {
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

/// A card running BC3Hash: NVIDIA cards through CUDA (faster: the kernel uses the card's carry
/// instructions), everything else, and NVIDIA cards where CUDA does not start, through OpenCL.
enum Card {
    Cl(Bc3Gpu),
    Cuda(crate::cuda::bc3_gpu::Bc3Cuda),
}

impl Card {
    fn set_header(&mut self, h: &[u8; 80]) -> Result<(), String> {
        match self { Card::Cl(g) => g.set_header(h), Card::Cuda(g) => g.set_header(h) }
    }
    fn search(&mut self, start: u32, target: &[u64; 4], count: usize) -> Result<Vec<u32>, String> {
        match self { Card::Cl(g) => g.search(start, target, count), Card::Cuda(g) => g.search(start, target, count) }
    }
    /// Searches should be a multiple of this many nonces.
    fn unit(&self) -> usize {
        match self { Card::Cl(_) => 64, Card::Cuda(g) => g.unit() }
    }
    fn path(&self) -> String {
        match self { Card::Cl(_) => "OpenCL".into(), Card::Cuda(g) => format!("CUDA ({} registers, {}/{}-bit tables)", g.registers(), g.ec_window, g.fp_window) }
    }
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

/// Open a card: load the kernel and compare its hashes with the CPU. MH_BC3_CUDA=0 forces OpenCL.
fn open_gpu(info: &GpuInfo, log: &Log) -> Result<Card, String> {
    if info.nvidia && std::env::var("MH_BC3_CUDA").map(|v| v != "0").unwrap_or(true) {
        if let Some(index) = cuda_index(info) {
            // the fast kernel first; if it does not start or fails its check on this card, the plain one
            for fast in [true, false] {
                let opened = crate::cuda::bc3_gpu::Bc3Cuda::open_with(index, info.memory, fast).and_then(|mut g| {
                    // MH_BC3_NOCHECK: skip the comparison (only for timing experimental kernels; results are still
                    // checked on the CPU before they are sent)
                    if std::env::var("MH_BC3_NOCHECK").is_err() {
                        crate::gpu::bc3_cl::check_against_cpu(64, |h| g.hash_headers(h))?;
                    }
                    Ok(g)
                });
                match opened {
                    Ok(g) => return Ok(Card::Cuda(g)),
                    Err(e) if fast => log(&format!("GPU{}: the fast BC3 kernel did not start ({e}); using the standard one", info.index)),
                    Err(e) => log(&format!("GPU{}: CUDA did not start ({e}); using OpenCL", info.index)),
                }
            }
        }
    }
    let mut g = Bc3Gpu::open(info)?;
    g.self_check(64)?;
    Ok(Card::Cl(g))
}

fn gpu_worker(gi: usize, threads: usize, info: GpuInfo, sh: Arc<Shared>, client: Client, log: Log) {
    let name = format!("GPU{}", info.index);
    log(&format!("{name}: preparing the BC3Hash kernel (this can take a minute the first time)"));
    let mut gpu = match open_gpu(&info, &log) {
        Ok(g) => g,
        Err(e) => { log(&format!("{name}: could not start: {e}")); return; }
    };
    log(&format!("{name}: BC3Hash kernel ready on {} (checked against the CPU)", gpu.path()));
    let unit = gpu.unit();
    let mut batch: usize = unit.max(1 << 10);
    // extranonce2: cards count down from 0xff in the top byte (CPU threads count up from 0)
    let mut en2_counter: u64 = 0;
    while !sh.stop.load(Ordering::Relaxed) {
        let seen = sh.work_gen.load(Ordering::SeqCst);
        let Some(work) = sh.work.read().unwrap().clone() else {
            std::thread::sleep(Duration::from_millis(200));
            continue;
        };
        let n = work.en2_size.clamp(1, 8);
        let bits = 8 * n as u64 - 8;
        let mask = if bits == 0 { 0 } else { (1u64 << bits) - 1 };
        let val = (((0xff - gi as u64) & 0xff) << bits).wrapping_add(en2_counter & mask);
        en2_counter += 1;
        let en2: Vec<u8> = val.to_be_bytes()[8 - n..].to_vec();
        let mut header = work.header(&en2);
        if let Err(e) = gpu.set_header(&header) {
            log(&format!("{name}: {e}"));
            std::thread::sleep(Duration::from_secs(5));
            continue;
        }
        let mut nonce: u64 = 0;
        while nonce < (1u64 << 32) {
            if sh.work_gen.load(Ordering::Relaxed) != seen || sh.stop.load(Ordering::Relaxed) {
                break;
            }
            let diff = f64::from_bits(sh.diff.load(Ordering::Relaxed));
            let count = batch.min(((1u64 << 32) - nonce) as usize / unit * unit);
            if count == 0 { break } // too few left to fill the card: take the next extranonce
            let t0 = Instant::now();
            let found = match gpu.search(nonce as u32, &target_limbs(diff), count) {
                Ok(f) => f,
                Err(e) => { log(&format!("{name}: {e}")); std::thread::sleep(Duration::from_secs(5)); break; }
            };
            let dt = t0.elapsed().as_secs_f64();
            nonce += count as u64;
            sh.hashes[threads + gi].fetch_add(count as u64, Ordering::Relaxed);
            *sh.rates[gi].lock().unwrap() = count as f64 / dt.max(1e-6);
            if dt < KERNEL_MIN_SECS && batch < (1 << 26) { batch *= 2; } else if dt > KERNEL_MAX_SECS && batch >= 2 * unit { batch = batch / 2 / unit * unit; }
            for nc in found {
                header[76..].copy_from_slice(&nc.to_le_bytes());
                let h = bc3::hash(&header);
                if hash_difficulty(&h) >= diff {
                    client.submit(&work, &en2, nc);
                } else if hash_difficulty(&h) < diff * 0.99 {
                    log(&format!("{name}: a GPU result failed the CPU check (unstable overclock?)"));
                }
            }
        }
    }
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

/// GPU benchmark: total hashrate of the selected graphics cards over `secs` seconds.
pub fn bench_gpu(gpus: &[usize], secs: u64, log: Log) -> f64 {
    let infos: Vec<_> = crate::gpu::list_gpus().into_iter().filter(|g| gpus.is_empty() || gpus.contains(&g.index)).collect();
    let mut total = 0.0;
    for info in infos {
        let t = Instant::now();
        let mut g = match open_gpu(&info, &log) {
            Ok(g) => g,
            Err(e) => { log(&format!("GPU{}: {e}", info.index)); continue; }
        };
        log(&format!("GPU{} {}: {} kernel ready and checked against the CPU in {:.1}s", info.index, info.name, g.path(), t.elapsed().as_secs_f64()));
        let _ = g.set_header(&[9u8; 80]);
        let none = [0u64; 4];
        let unit = g.unit();
        let mut batch = unit.max(1 << 10);
        let mut n = 0u32;
        for _ in 0..10 {
            let t = Instant::now();
            let _ = g.search(n, &none, batch);
            n = n.wrapping_add(batch as u32);
            let dt = t.elapsed().as_secs_f64();
            if dt < KERNEL_MIN_SECS && batch < (1 << 26) { batch *= 2; } else if dt > KERNEL_MAX_SECS && batch >= 2 * unit { batch = batch / 2 / unit * unit; }
        }
        let t0 = Instant::now();
        let mut done = 0u64;
        while t0.elapsed().as_secs() < secs {
            if let Err(e) = g.search(n, &none, batch) {
                log(&format!("GPU{}: {e}", info.index));
                break;
            }
            n = n.wrapping_add(batch as u32);
            done += batch as u64;
        }
        let r = done as f64 / t0.elapsed().as_secs_f64();
        log(&format!("GPU{} {}: {}  (batch {batch})", info.index, info.name, crate::engine::hr(r)));
        total += r;
    }
    total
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
