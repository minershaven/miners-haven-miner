//! Epic Cash with the processor and the graphics cards taking turns.
//!
//! Epic gives every block to one algorithm, so at any moment only one kind of hardware can find the next block:
//! the processor on a RandomX block, the cards on a ProgPoW block, neither on a Cuckoo block. This backend runs
//! the two Epic miners side by side, each on its own pool connection. Each one already waits while the block is not
//! its own (see `EpicJob::turn_of`), so together they mine every block they can and rest on the others.

use crate::engine::{Algo, Backend, Config, Log, Stats, HOST_EU};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// The Miners Haven ProgPoW port that goes with a RandomX port: 3791/3792 (PPLNS) -> 3812, 3801/3802 (SOLO) ->
/// 3822, the ports with the higher starting difficulty a card needs. Any other pool is expected to take both
/// algorithms on the address the user gave.
pub fn progpow_pool(randomx_pool: &str) -> String {
    let Some((host, port)) = randomx_pool.rsplit_once(':') else { return randomx_pool.to_string() };
    let bare = host.rsplit("//").next().unwrap_or(host);
    if bare != HOST_EU {
        return randomx_pool.to_string();
    }
    match port {
        "3791" | "3792" => format!("{host}:3812"),
        "3801" | "3802" => format!("{host}:3822"),
        _ => randomx_pool.to_string(),
    }
}

/// What the user sees for the two sides: (status line, the side that is mining now: 1 processor, 2 cards, 0 none).
fn status_of(cpu: &str, gpu: &str) -> (String, u8) {
    let waiting = |s: &str| s.starts_with("waiting");
    match (cpu, gpu) {
        ("mining", g) if waiting(g) => ("mining a RandomX block on the processor".into(), 1),
        (c, "mining") if waiting(c) => ("mining a ProgPoW block on the graphics cards".into(), 2),
        // a pool that does not say whose block it is keeps both busy
        ("mining", "mining") => ("mining".into(), 3),
        (c, g) if waiting(c) && waiting(g) => ("waiting: the next block is for another algorithm".into(), 0),
        // one side is still getting ready (dataset, DAG, connection): say which
        ("mining", g) => (format!("processor mining; graphics cards: {g}"), 1),
        (c, "mining") => (format!("graphics cards mining; processor: {c}"), 2),
        (c, g) if waiting(g) => (format!("processor: {c}"), 0),
        (c, g) if waiting(c) => (format!("graphics cards: {g}"), 0),
        (c, g) => (format!("processor: {c}; graphics cards: {g}"), 0),
    }
}

fn rate_text(r: f64) -> String {
    if r >= 1e6 { format!("{:.2} MH/s", r / 1e6) } else if r >= 1e3 { format!("{:.2} kH/s", r / 1e3) } else { format!("{r:.0} H/s") }
}

struct Both {
    cpu: Box<dyn Backend>,
    gpu: Box<dyn Backend>,
    stop: Arc<AtomicBool>,
    merger: Option<JoinHandle<()>>,
}

impl Backend for Both {
    fn stop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        self.cpu.stop();
        self.gpu.stop();
        if let Some(h) = self.merger.take() {
            let _ = h.join();
        }
    }
}

pub fn start(cfg: &Config, stats: Arc<Stats>, log: Log) -> Box<dyn Backend> {
    let cpu_cfg = Config { algo: Algo::EpicRandomX, ..cfg.clone() };
    let gpu_cfg = Config { algo: Algo::EpicProgPow, pools: cfg.pools.iter().map(|p| progpow_pool(p)).collect(), ..cfg.clone() };
    let (cs, gs) = (Arc::new(Stats::new()), Arc::new(Stats::new()));
    let tag = |name: &'static str, log: &Log| -> Log {
        let l = log.clone();
        Arc::new(move |m: &str| l(&format!("{name}: {m}")))
    };
    log("Epic Cash on the processor and the graphics cards: each mines the blocks of its own algorithm and waits on the others");
    let cpu = crate::epicminer::start(&cpu_cfg, crate::fee::Route::new(&cpu_cfg), cs.clone(), tag("processor", &log));
    let gpu = crate::gpu::start(&gpu_cfg, crate::fee::Route::new(&gpu_cfg), gs.clone(), tag("cards", &log));
    let stop = Arc::new(AtomicBool::new(false));
    let merger = {
        let (stop, out) = (stop.clone(), stats);
        std::thread::spawn(move || {
            let mut last_sample = Instant::now();
            while !stop.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_millis(500));
                let (c_status, g_status) = (cs.status.lock().unwrap().clone(), gs.status.lock().unwrap().clone());
                let (status, active) = status_of(&c_status, &g_status);
                let (c_rate, g_rate) = (*cs.hashrate.lock().unwrap(), *gs.hashrate.lock().unwrap());
                // the two algorithms count different hashes: show the speed of the side whose block it is
                let rate = match active { 1 => c_rate, 2 => g_rate, 3 => g_rate, _ => 0.0 };
                out.set_status(&status);
                *out.hashrate.lock().unwrap() = rate;
                out.accepted.store(cs.accepted.load(Ordering::Relaxed) + gs.accepted.load(Ordering::Relaxed), Ordering::Relaxed);
                out.rejected.store(cs.rejected.load(Ordering::Relaxed) + gs.rejected.load(Ordering::Relaxed), Ordering::Relaxed);
                out.height.store(cs.height.load(Ordering::Relaxed).max(gs.height.load(Ordering::Relaxed)), Ordering::Relaxed);
                out.connected.store(cs.connected.load(Ordering::SeqCst) || gs.connected.load(Ordering::SeqCst), Ordering::SeqCst);
                out.huge_pages.store(cs.huge_pages.load(Ordering::SeqCst), Ordering::SeqCst);
                out.gpu_temp.store(gs.gpu_temp.load(Ordering::Relaxed), Ordering::Relaxed);
                out.cpu_temp.store(cs.cpu_temp.load(Ordering::Relaxed), Ordering::Relaxed);
                out.fee.store(cs.fee.load(Ordering::SeqCst) || gs.fee.load(Ordering::SeqCst), Ordering::SeqCst);
                let (src, src_status) = if active == 1 { (&cs, &c_status) } else { (&gs, &g_status) };
                let _ = src_status;
                out.difficulty.store(src.difficulty.load(Ordering::Relaxed), Ordering::Relaxed);
                *out.diff_text.lock().unwrap() = if active == 1 { String::new() } else { src.diff_text.lock().unwrap().clone() };
                let pool = cs.pool.lock().unwrap().clone();
                *out.pool.lock().unwrap() = if pool.is_empty() { gs.pool.lock().unwrap().clone() } else { pool };
                let mut lines = vec![format!("CPU RandomX  {}", if c_status == "mining" { rate_text(c_rate) } else { c_status.clone() })];
                lines.extend(gs.devices.lock().unwrap().iter().cloned());
                *out.devices.lock().unwrap() = lines;
                if last_sample.elapsed() >= Duration::from_secs(5) {
                    last_sample = Instant::now();
                    let mut h = out.history.lock().unwrap();
                    h.push_back(rate);
                    while h.len() > 360 {
                        h.pop_front();
                    }
                }
            }
        })
    };
    Box::new(Both { cpu, gpu, stop, merger: Some(merger) })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn progpow_ports() {
        assert_eq!(progpow_pool("theminershaven.org:3791"), "theminershaven.org:3812");
        assert_eq!(progpow_pool("theminershaven.org:3792"), "theminershaven.org:3812");
        assert_eq!(progpow_pool("theminershaven.org:3801"), "theminershaven.org:3822");
        assert_eq!(progpow_pool("stratum+tcp://theminershaven.org:3802"), "stratum+tcp://theminershaven.org:3822");
        // another pool, or an unknown port of ours: unchanged
        assert_eq!(progpow_pool("pool.example.com:3791"), "pool.example.com:3791");
        assert_eq!(progpow_pool("theminershaven.org:3333"), "theminershaven.org:3333");
    }

    #[test]
    fn status_lines() {
        let w_c = crate::epicminer::WAITING;
        let w_g = "waiting for a ProgPoW block (RandomX block now)";
        assert_eq!(status_of("mining", w_g).1, 1);
        assert_eq!(status_of(w_c, "mining").1, 2);
        assert_eq!(status_of(w_c, w_g).1, 0);
        assert_eq!(status_of("mining", "mining").1, 3);
        assert_eq!(status_of("preparing RandomX dataset", w_g), ("processor: preparing RandomX dataset".to_string(), 0));
        assert_eq!(status_of("mining", "connecting").1, 1);
    }
}
