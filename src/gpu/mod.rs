//! GPU backend for the DAG coins: the ProgPoW family (KawPoW for NEOX and ABRS, FiroPoW for FIRO,
//! ProgPowZ for ZANO, Epic Cash's ProgPoW 0.9.2) and Etchash (ETC), which reads the same DAG.
//! Every GPU result is re-checked on the CPU before it is sent, so a bad overclock can't send
//! invalid shares.

pub mod bc3_cl;
pub mod bc3_tables;
pub mod blake2b_cl;
pub mod cl;
pub mod dgb_cl;
pub mod ergo_cl;
pub mod etchash;
pub mod kernel;
pub mod mca_cl;
pub mod pool;
pub mod progpow;
pub mod qhash_cl;
pub mod qpow_cl;
pub mod sensors;

use crate::engine::{hr, spawn_meter, Algo, Backend, Config, Log, Stats};
use cl::{Gpu, GpuInfo};
use pool::{GpuJob, PoolClient, PoolMsg, Proto};
use progpow::{Light, Variant};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex, RwLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

pub use cl::list_gpus;

pub fn variant(algo: Algo) -> Variant {
    match algo {
        Algo::FiroPow => progpow::FIROPOW,
        Algo::EvrProgPow => progpow::EVRPROGPOW,
        Algo::ProgPowZ => progpow::PROGPOWZ,
        Algo::EpicProgPow => progpow::PROGPOW_EPIC,
        Algo::VeilProgPow => progpow::PROGPOW_VEIL,
        Algo::EmberPow => progpow::EMBERPOW,
        Algo::Etchash => progpow::ETCHASH,
        _ => progpow::KAWPOW,
    }
}

struct Shared {
    variant: Variant,
    job: RwLock<Option<Arc<GpuJob>>>,
    job_gen: AtomicU64,
    stop: Arc<AtomicBool>,
    hashes: Vec<AtomicU64>,
    rates: Vec<Mutex<f64>>,
    light: Mutex<Option<Arc<Light>>>,
    names: Vec<String>,
    infos: Vec<GpuInfo>,
}

impl Shared {
    /// The light cache for an epoch, built once and shared by all GPUs.
    fn light(&self, epoch: u64, log: &Log) -> Arc<Light> {
        let mut g = self.light.lock().unwrap();
        if let Some(l) = g.as_ref().filter(|l| l.epoch == epoch) {
            return l.clone();
        }
        *g = None; // free the old one first
        let t0 = Instant::now();
        log(&format!("preparing epoch {epoch} (light cache)..."));
        let l = Arc::new(if is_etc(&self.variant) { etchash::light(epoch) } else { Light::new(self.variant, epoch) });
        log(&format!("light cache ready in {:.1}s - DAG will be {:.2} GB", t0.elapsed().as_secs_f64(), l.full_items as f64 * 128.0 / 1e9));
        *g = Some(l.clone());
        l
    }
}

/// Etchash shares the DAG code with ProgPoW; its variant is the only one with 60000-block epochs.
fn is_etc(v: &Variant) -> bool {
    v.epoch_length == progpow::ETCHASH.epoch_length && v.parents == progpow::ETCHASH.parents
}

struct Nothing;
impl Backend for Nothing {
    fn stop(&mut self) {}
}

pub struct GpuMiner {
    shared: Arc<Shared>,
    client: PoolClient,
    handles: Vec<JoinHandle<()>>,
}

impl Backend for GpuMiner {
    fn stop(&mut self) {
        self.shared.stop.store(true, Ordering::SeqCst);
        self.client.stop();
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

fn pick_gpus(cfg: &Config) -> Vec<GpuInfo> {
    list_gpus().into_iter().filter(|g| cfg.gpus.is_empty() || cfg.gpus.contains(&g.index)).collect()
}

pub fn start(cfg: &Config, route: Arc<crate::fee::Route>, stats: Arc<Stats>, log: Log) -> Box<dyn Backend> {
    let v = variant(cfg.algo);
    let gpus = pick_gpus(cfg);
    if gpus.is_empty() {
        stats.set_status("no GPU found");
        log("no OpenCL graphics card found - install or update the NVIDIA / AMD graphics driver");
        return Box::new(Nothing);
    }
    for g in &gpus {
        log(&format!("GPU{} {}  ({:.1} GB)", g.index, g.name, g.memory as f64 / 1073741824.0));
    }
    let shared = Arc::new(Shared {
        variant: v,
        job: RwLock::new(None),
        job_gen: AtomicU64::new(0),
        stop: Arc::new(AtomicBool::new(false)),
        hashes: gpus.iter().map(|_| AtomicU64::new(0)).collect(),
        rates: gpus.iter().map(|_| Mutex::new(0.0)).collect(),
        light: Mutex::new(None),
        names: gpus.iter().map(|g| format!("GPU{} {}", g.index, g.name)).collect(),
        infos: gpus.clone(),
    });
    let proto = match cfg.algo {
        Algo::ProgPowZ => Proto::EthProxy,
        Algo::Etchash => Proto::EthStratum,
        Algo::EpicProgPow => Proto::Epic,
        _ => Proto::Stratum,
    };
    let client = PoolClient::new(proto);
    let (tx, rx) = mpsc::channel::<PoolMsg>();
    let (share_tx, share_rx) = mpsc::channel::<(Arc<GpuJob>, u64, [u8; 32])>();
    let mut handles = Vec::new();
    {
        let c = client.clone();
        let route = route.clone();
        std::thread::spawn(move || c.run(route, tx));
    }
    {
        let c = client.clone();
        std::thread::spawn(move || {
            for (job, nonce, mix) in share_rx {
                c.submit(&job, nonce, &mix);
            }
        });
    }
    for (i, info) in gpus.into_iter().enumerate() {
        let (sh, st, lg, stx) = (shared.clone(), stats.clone(), log.clone(), share_tx.clone());
        // OpenCL compilers recurse deeply; give the thread plenty of stack
        if let Ok(h) = std::thread::Builder::new().stack_size(256 << 20).spawn(move || gpu_worker(i, info, sh, st, lg, stx)) {
            handles.push(h);
        }
    }
    drop(share_tx);
    {
        let sh = shared.clone();
        handles.push(spawn_meter(stats.clone(), shared.stop.clone(), Arc::new(move || sh.hashes.iter().map(|h| h.load(Ordering::Relaxed)).sum())));
    }
    {
        let (sh, st, lg) = (shared.clone(), stats.clone(), log.clone());
        handles.push(std::thread::spawn(move || {
            let sensors = sensors::Sensors::new();
            let mut last_dev = Instant::now();
            let mut last_hot = Instant::now() - Duration::from_secs(600);
            while !sh.stop.load(Ordering::SeqCst) {
                match rx.recv_timeout(Duration::from_millis(500)) {
                    Ok(PoolMsg::Job(job)) => {
                        let same = sh.job.read().unwrap().as_ref().map(|j| j.id == job.id && j.header == job.header && j.target == job.target && j.wait == job.wait).unwrap_or(false);
                        // a pool re-sends the same work with a new target when it changes our share difficulty
                        if same {
                            continue;
                        }
                        let d = job.difficulty(matches!(sh.variant.kind, progpow::Kind::Z | progpow::Kind::Epic));
                        let dt = if d >= 1000.0 { format!("{}", d.round() as u64) } else { format!("{d:.3}") };
                        st.height.store(job.height, Ordering::Relaxed);
                        st.difficulty.store(d.round() as u64, Ordering::Relaxed);
                        if *st.diff_text.lock().unwrap() != dt {
                            if job.height > 0 {
                                lg(&format!("new job  height {}  diff {dt}", job.height));
                            } else {
                                lg(&format!("new job  diff {dt}"));
                            }
                        }
                        *st.diff_text.lock().unwrap() = dt;
                        *sh.job.write().unwrap() = Some(Arc::new(job));
                        sh.job_gen.fetch_add(1, Ordering::SeqCst);
                    }
                    Ok(PoolMsg::Ev(e)) => st.pool_event(e, &lg),
                    Err(mpsc::RecvTimeoutError::Timeout) => {}
                    Err(mpsc::RecvTimeoutError::Disconnected) => break,
                }
                if last_dev.elapsed() > Duration::from_secs(2) {
                    last_dev = Instant::now();
                    let mut lines = Vec::new();
                    let mut hottest = 0u32;
                    for ((n, r), g) in sh.names.iter().zip(&sh.rates).zip(&sh.infos) {
                        let rd = sensors.read(g.nvidia, g.pci_bus, g.nvidia_index);
                        hottest = hottest.max(rd.temp_c.unwrap_or(0));
                        lines.push(format!("{n}   {:>11}   {}", hr(*r.lock().unwrap()), rd.text()));
                        if rd.temp_c.unwrap_or(0) >= 85 && last_hot.elapsed() > Duration::from_secs(300) {
                            last_hot = Instant::now();
                            lg(&format!("{n} is running hot ({}°C) - check its fans and airflow", rd.temp_c.unwrap()));
                        }
                    }
                    st.gpu_temp.store(hottest as u64, Ordering::Relaxed);
                    *st.devices.lock().unwrap() = lines;
                }
            }
        }));
    }
    Box::new(GpuMiner { shared, client, handles })
}

/// The DAG epoch for a job. The seed hash identifies it exactly (FIRO, for one, no longer uses
/// height / epoch length since a network upgrade shrank its DAG), so prefer it over the height.
fn job_epoch(v: &Variant, job: &GpuJob) -> u64 {
    thread_local! {
        static LAST: std::cell::RefCell<Option<([u8; 32], u64)>> = const { std::cell::RefCell::new(None) };
    }
    if let Some(e) = LAST.with(|l| l.borrow().filter(|(s, _)| *s == job.seed).map(|(_, e)| e)) {
        return e;
    }
    let e = if is_etc(v) { etchash::epoch_of_etc_seed(&job.seed) } else { progpow::epoch_of_seed_for(v.kind, &job.seed) }
        .unwrap_or(job.height / v.epoch_length);
    LAST.with(|l| *l.borrow_mut() = Some((job.seed, e)));
    e
}

fn random_u64() -> u64 {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos() as u64;
    let mut x = t ^ 0x9E3779B97F4A7C15 ^ ((std::process::id() as u64) << 40);
    x ^= x >> 31;
    x = x.wrapping_mul(0xBF58476D1CE4E5B9);
    x ^ (x >> 29)
}

fn gpu_worker(i: usize, info: GpuInfo, sh: Arc<Shared>, st: Arc<Stats>, log: Log, shares: mpsc::Sender<(Arc<GpuJob>, u64, [u8; 32])>) {
    let v = sh.variant;
    let name = format!("GPU{}", info.index);
    let mut gpu = match Gpu::open(info) {
        Ok(g) => g,
        Err(e) => {
            log(&format!("{name}: could not start: {e}"));
            return;
        }
    };
    let mut nonce = 0u64;
    let mut prefix: Option<Vec<u8>> = None;
    let mut batch: usize = 1 << 20;
    let mut bad = 0u64;
    while !sh.stop.load(Ordering::Relaxed) {
        let seen = sh.job_gen.load(Ordering::SeqCst);
        let Some(job) = sh.job.read().unwrap().clone() else {
            std::thread::sleep(Duration::from_millis(200));
            continue;
        };
        let epoch = job_epoch(&v, &job);
        let light = sh.light(epoch, &log);
        if gpu.epoch != Some(epoch) {
            st.set_status("building DAG");
            let t0 = Instant::now();
            log(&format!("{name}: building DAG for epoch {epoch}..."));
            let lg = log.clone();
            let n2 = name.clone();
            if let Err(e) = gpu.build_dag(&light, None, &move |p| if p < 100 { lg(&format!("{n2}: DAG {p}%")) }) {
                log(&format!("{name}: {e}"));
                st.set_status("GPU error");
                std::thread::sleep(Duration::from_secs(30));
                continue;
            }
            log(&format!("{name}: DAG ready in {:.1}s", t0.elapsed().as_secs_f64()));
        }
        let etc = is_etc(&v);
        let prog_seed = job.height / v.period;
        let ready = if etc { gpu.set_ethash() } else { gpu.set_period(&v, prog_seed) };
        if let Err(e) = ready {
            log(&format!("{name}: kernel build failed: {e}"));
            std::thread::sleep(Duration::from_secs(30));
            continue;
        }
        if let Some(other) = job.wait {
            // Epic Cash: this block belongs to another algorithm. The DAG and the kernel stay loaded.
            st.set_status(&format!("waiting for a ProgPoW block ({other} block now)"));
            *sh.rates[i].lock().unwrap() = 0.0;
            while sh.job_gen.load(Ordering::Relaxed) == seen && !sh.stop.load(Ordering::Relaxed) {
                std::thread::sleep(Duration::from_millis(20));
            }
            continue;
        }
        st.set_status("mining");
        // nonce = pool prefix | GPU number | random start; reset when the prefix changes
        if prefix.as_ref() != Some(&job.nonce_prefix) {
            let pl = job.nonce_prefix.len().min(4) as u32;
            let mut p = 0u64;
            for b in &job.nonce_prefix[..pl as usize] {
                p = (p << 8) | *b as u64;
            }
            let free = 64 - 8 * pl;
            let gpu_bits = (i as u64 & 0xff) << (free - 8);
            let rnd = random_u64() & ((1u64 << (free - 8)) - 1) & !0xffff_ffff; // leave room to count up
            nonce = if pl > 0 { p << free } else { 0 } | gpu_bits | rnd;
            if v.kind == progpow::Kind::Epic {
                nonce &= i64::MAX as u64; // the Epic pool reads nonces as signed 64-bit numbers
            }
            prefix = Some(job.nonce_prefix.clone());
        }
        let header = progpow::header_words(&job.header);
        let target = job.target_hi();
        while sh.job_gen.load(Ordering::Relaxed) == seen && !sh.stop.load(Ordering::Relaxed) {
            let t0 = Instant::now();
            let found = match gpu.search(&header, nonce, target, batch) {
                Ok(f) => f,
                Err(e) => {
                    log(&format!("{name}: {e}"));
                    std::thread::sleep(Duration::from_secs(5));
                    break;
                }
            };
            let dt = t0.elapsed().as_secs_f64();
            nonce = nonce.wrapping_add(batch as u64);
            sh.hashes[i].fetch_add(batch as u64, Ordering::Relaxed);
            *sh.rates[i].lock().unwrap() = batch as f64 / dt.max(1e-6);
            // aim for ~0.3 s per launch: responsive to new jobs, no driver timeouts
            if dt < 0.15 && batch < (1 << 26) {
                batch *= 2;
            } else if dt > 0.6 && batch > (1 << 16) {
                batch /= 2;
            }
            for n in found {
                let (fin, mix) = if etc { etchash::hash(&light, &job.header, n) } else { progpow::hash(&light, job.height, &job.header, n) };
                if fin <= job.target {
                    let _ = shares.send((job.clone(), n, mix));
                } else if u64::from_be_bytes(fin[..8].try_into().unwrap()) > target {
                    bad += 1;
                    log(&format!("{name}: result failed the CPU check ({bad} so far) - lower the GPU overclock if this repeats"));
                }
            }
        }
    }
}

/// Benchmark the GPUs on a recent epoch for `secs` seconds. Returns the total hashrate.
pub fn bench(algo: Algo, gpus: &[usize], secs: u64, log: Log) -> f64 {
    let v = variant(algo);
    let epoch = match algo {
        Algo::Etchash => 432,
        Algo::FiroPow => 850,
        Algo::EvrProgPow => 178,
        Algo::ProgPowZ => 100,
        Algo::EpicProgPow => 128,
        Algo::VeilProgPow => 40,
        Algo::EmberPow => 3,
        _ => 180,
    };
    let infos: Vec<GpuInfo> = list_gpus().into_iter().filter(|g| gpus.is_empty() || gpus.contains(&g.index)).collect();
    if infos.is_empty() {
        log("no OpenCL graphics card found");
        return 0.0;
    }
    let t0 = Instant::now();
    let etc = is_etc(&v);
    let light = Arc::new(if etc { etchash::light(epoch) } else { Light::new(v, epoch) });
    log(&format!("light cache for epoch {epoch} in {:.1}s", t0.elapsed().as_secs_f64()));
    let total = Arc::new(Mutex::new(0.0f64));
    let hs: Vec<_> = infos.into_iter().map(|info| {
        let (light, total, log) = (light.clone(), total.clone(), log.clone());
        std::thread::Builder::new().stack_size(256 << 20).spawn(move || {
            let name = format!("GPU{} {}", info.index, info.name);
            let mut gpu = match Gpu::open(info) { Ok(g) => g, Err(e) => { log(&format!("{name}: {e}")); return; } };
            let t0 = Instant::now();
            if let Err(e) = gpu.build_dag(&light, None, &|_| {}) { log(&format!("{name}: {e}")); return; }
            log(&format!("{name}: DAG ({:.2} GB) built in {:.1}s", light.full_items as f64 * 128.0 / 1e9, t0.elapsed().as_secs_f64()));
            let t0 = Instant::now();
            let ready = if etc { gpu.set_ethash() } else { gpu.set_period(&v, 123_456) };
            if let Err(e) = ready { log(&format!("{name}: {e}")); return; }
            log(&format!("{name}: kernel compiled in {:.1}s", t0.elapsed().as_secs_f64()));
            let header = [0x1234_5678u32; 8];
            if etc {
                // every result of an easy target must pass the CPU check, or the kernel is wrong
                let hb = progpow::words_to_bytes(&header);
                let easy = u64::MAX >> 16;
                let (mut ok, mut bad) = (0u32, 0u32);
                for round in 0..4u64 {
                    match gpu.search(&header, round << 32, easy, 1 << 20) {
                        Ok(found) => for n in found {
                            let (fin, _) = etchash::hash(&light, &hb, n);
                            if u64::from_be_bytes(fin[..8].try_into().unwrap()) <= easy { ok += 1 } else { bad += 1 }
                        },
                        Err(e) => { log(&format!("{name}: {e}")); return; }
                    }
                }
                log(&format!("{name}: GPU check - {ok} results match the CPU, {bad} wrong"));
                if bad > 0 || ok == 0 { log(&format!("{name}: GPU check FAILED")); return; }
            }
            let mut batch = 1usize << 20;
            let mut nonce = 0u64;
            // warm up and size the batch
            for _ in 0..6 {
                let t = Instant::now();
                let _ = gpu.search(&header, nonce, 0, batch);
                nonce += batch as u64;
                if t.elapsed().as_secs_f64() < 0.15 && batch < (1 << 26) { batch *= 2; }
            }
            let t0 = Instant::now();
            let mut done = 0u64;
            while t0.elapsed().as_secs() < secs {
                let _ = gpu.search(&header, nonce, 0, batch);
                nonce += batch as u64;
                done += batch as u64;
            }
            let rate = done as f64 / t0.elapsed().as_secs_f64();
            log(&format!("{name}: {}", hr(rate)));
            *total.lock().unwrap() += rate;
        }).unwrap()
    }).collect();
    for h in hs {
        let _ = h.join();
    }
    let r = *total.lock().unwrap();
    r
}

/// QPoW (Quantus) GPU benchmark.
pub fn bench_qpow(gpus: &[usize], secs: u64, log: Log) -> f64 {
    crate::qtcminer::bench_gpu(gpus, secs, log)
}
