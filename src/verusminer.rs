//! Verus (VRSC) on the CPU: VerusHash 2.2 over Equihash-style stratum.
//!
//! Stratum (as Miningcore's Verus pool speaks it): `mining.subscribe` answers `[session, extranonce1]`
//! (4 bytes), `mining.set_target [target]` gives the share target as 64 hex digits (big-endian), and
//! `mining.notify` sends `[job, version, prevhash, merkleroot, finalsaplingroot, ntime, nbits, clean,
//! solution]` with the header fields already in header byte order and the solution template from the
//! node (trailing zeros cut). A share is `mining.submit [worker, job, ntime, extranonce2, solution]`:
//! extranonce1 + extranonce2 make the 32-byte header nonce, and the solution is the 3-byte length
//! prefix `fd4005` and 1344 bytes.
//!
//! Since PBaaS (solution version 7 and up) the node, not the miner, owns the header nonce, and the
//! miner's search space is the last 15 bytes of the solution, which must contain extranonce1. When
//! the solution carries PBaaS headers, VerusHash is taken over the header with the chain-specific
//! fields cleared (previous block, merkle root, sapling root, bits, nonce) and the two MMR roots in the
//! solution cleared; the pool checks the solution's pre-header commitment against the real fields and
//! then hashes the cleared form too. So the miner hashes the cleared input, with everything except the
//! last 15 bytes hashed once per job, and submits the solution with the MMR roots as the node sent them.

use crate::dgbminer::short_diff;
use crate::engine::{spawn_meter, Backend, Config, Log, Stats};
use crate::stratum::{open, parse_pool, Event, AGENT};
use crate::verus::Hasher;
use serde_json::{json, Value};
use std::io::{ErrorKind, Read, Write};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex, RwLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

pub const HEADER_LEN: usize = 140;
pub const SOLUTION_LEN: usize = 1344;
const PREAMBLE: [u8; 3] = [0xfd, 0x40, 0x05];
/// header + preamble + solution
pub const INPUT_LEN: usize = HEADER_LEN + 3 + SOLUTION_LEN;
/// the miner's bytes at the end of the solution
pub const TAIL_LEN: usize = 15;
const PREFIX_LEN: usize = INPUT_LEN - TAIL_LEN;

/// Verus share difficulty 1 (the pool's diff1, 0x00000f0f0f...), as an f64.
fn diff1() -> f64 {
    let mut v = 0f64;
    for i in 0..32 {
        v = v * 256.0 + if i < 2 { 0.0 } else if i == 2 { 0x0f as f64 } else { 0x0f as f64 };
    }
    v
}

/// A big-endian 256-bit number as an f64.
fn be_value(t: &[u8; 32]) -> f64 {
    t.iter().fold(0f64, |v, b| v * 256.0 + *b as f64)
}

/// Is the little-endian hash at or below the big-endian target?
pub fn meets(hash: &[u8; 32], target_be: &[u8; 32]) -> bool {
    for i in 0..32 {
        let (h, t) = (hash[31 - i], target_be[i]);
        if h != t {
            return h < t;
        }
    }
    true
}

#[derive(Clone, Debug)]
pub struct Work {
    pub id: String,
    pub ntime_hex: String,
    /// the header with a zero nonce, fields in header order
    pub header: [u8; HEADER_LEN],
    /// the node's solution template, zero-filled to full length
    pub solution: Vec<u8>,
    pub extranonce1: Vec<u8>,
    /// extranonce2 size so that extranonce1 + extranonce2 is the 32-byte nonce
    pub en2_size: usize,
    pub target: [u8; 32],
}

impl Work {
    pub fn solution_version(&self) -> u32 {
        u32::from_le_bytes(self.solution[0..4].try_into().unwrap())
    }
    pub fn pbaas_headers(&self) -> u8 {
        self.solution[5]
    }
    /// Can this job be mined? After PBaaS only with PBaaS headers in the solution (otherwise the
    /// hash would cover the node's own header nonce, which the pool does not send).
    pub fn mineable(&self) -> Result<(), String> {
        let v = self.solution_version();
        if v > 6 && self.pbaas_headers() == 0 {
            return Err(format!("solution version {v} without PBaaS headers is not supported"));
        }
        if v <= 6 {
            return Err(format!("pre-PBaaS solution version {v} is not supported"));
        }
        if self.extranonce1.len() + 1 > TAIL_LEN {
            return Err(format!("extranonce1 of {} bytes does not fit the solution tail", self.extranonce1.len()));
        }
        Ok(())
    }
    /// The input the miner hashes: chain fields and MMR roots cleared, tail zero.
    pub fn hash_input(&self) -> Vec<u8> {
        let mut h = [0u8; HEADER_LEN];
        h[0..4].copy_from_slice(&self.header[0..4]); // version
        h[100..104].copy_from_slice(&self.header[100..104]); // nTime
        let mut s = self.solution.clone();
        s[8..72].fill(0); // hashPrevMMRRoot, hashBlockMMRRoot
        s[SOLUTION_LEN - TAIL_LEN..].fill(0);
        let mut v = Vec::with_capacity(INPUT_LEN);
        v.extend_from_slice(&h);
        v.extend_from_slice(&PREAMBLE);
        v.extend_from_slice(&s);
        v
    }
    /// The solution to submit for a tail: the node's template (MMR roots intact) with the tail.
    pub fn submit_solution(&self, tail: &[u8; TAIL_LEN]) -> String {
        let mut s = self.solution.clone();
        s[SOLUTION_LEN - TAIL_LEN..].copy_from_slice(tail);
        let mut v = PREAMBLE.to_vec();
        v.extend_from_slice(&s);
        hex::encode(v)
    }
    pub fn difficulty(&self) -> f64 {
        diff1() / be_value(&self.target).max(1.0)
    }
}

fn hex_fixed<const N: usize>(v: &Value) -> Option<[u8; N]> {
    hex::decode(v.as_str()?).ok()?.try_into().ok()
}

/// Parse mining.notify params (without extranonce and target, filled in by the session).
pub fn parse_notify(p: &Value) -> Option<(Work, bool)> {
    let id = p.get(0)?.as_str().map(String::from).unwrap_or_else(|| p[0].to_string());
    let version: [u8; 4] = hex_fixed(p.get(1)?)?;
    let prev: [u8; 32] = hex_fixed(p.get(2)?)?;
    let merkle: [u8; 32] = hex_fixed(p.get(3)?)?;
    let reserved: [u8; 32] = hex_fixed(p.get(4)?)?;
    let ntime_hex = p.get(5)?.as_str()?.to_string();
    let ntime: [u8; 4] = hex_fixed(p.get(5)?)?;
    let bits: [u8; 4] = hex_fixed(p.get(6)?)?;
    let clean = p.get(7).and_then(|c| c.as_bool()).unwrap_or(true);
    let mut sol_hex = p.get(8).and_then(|s| s.as_str()).unwrap_or("").to_string();
    if sol_hex.len() % 2 == 1 {
        sol_hex.push('0');
    }
    let mut solution = hex::decode(&sol_hex).ok()?;
    if solution.len() > SOLUTION_LEN || solution.len() < 4 {
        return None;
    }
    solution.resize(SOLUTION_LEN, 0);
    let mut header = [0u8; HEADER_LEN];
    header[0..4].copy_from_slice(&version);
    header[4..36].copy_from_slice(&prev);
    header[36..68].copy_from_slice(&merkle);
    header[68..100].copy_from_slice(&reserved);
    header[100..104].copy_from_slice(&ntime);
    header[104..108].copy_from_slice(&bits);
    Some((Work { id, ntime_hex, header, solution, extranonce1: vec![], en2_size: 28, target: [0xff; 32] }, clean))
}

/// The 15 bytes the miner writes at the end of the solution: extranonce1, the thread, then a counter.
pub fn tail_for(en1: &[u8], tid: u8, salt: u16, counter: u64) -> [u8; TAIL_LEN] {
    let mut t = [0u8; TAIL_LEN];
    let n = en1.len().min(TAIL_LEN - 1);
    t[..n].copy_from_slice(&en1[..n]);
    let mut rest = Vec::with_capacity(TAIL_LEN);
    rest.push(tid);
    rest.extend_from_slice(&salt.to_le_bytes());
    rest.extend_from_slice(&counter.to_le_bytes());
    let room = TAIL_LEN - n;
    t[n..].copy_from_slice(&rest[..room]);
    t
}

pub(crate) enum Msg {
    Ev(Event),
    Job(Work, bool),
    Target([u8; 32]),
}

#[derive(Clone)]
pub(crate) struct Client {
    out: Arc<Mutex<Option<Sender<String>>>>,
    stopped: Arc<AtomicBool>,
    next_id: Arc<AtomicU64>,
    worker: Arc<Mutex<String>>,
}

impl Client {
    pub(crate) fn new() -> Client {
        Client { out: Arc::new(Mutex::new(None)), stopped: Arc::new(AtomicBool::new(false)), next_id: Arc::new(AtomicU64::new(100)), worker: Arc::new(Mutex::new(String::new())) }
    }

    pub(crate) fn stop(&self) {
        self.stopped.store(true, Ordering::SeqCst);
        *self.out.lock().unwrap() = None;
    }

    pub(crate) fn submit(&self, work: &Work, en2: &[u8], solution_hex: String) -> bool {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let w = self.worker.lock().unwrap().clone();
        let msg = json!({"id": id, "method": "mining.submit", "params": [w, work.id, work.ntime_hex, hex::encode(en2), solution_hex]});
        match self.out.lock().unwrap().as_ref() {
            Some(o) => o.send(msg.to_string()).is_ok(),
            None => false,
        }
    }

    pub(crate) fn run(&self, route: Arc<crate::fee::Route>, tx: Sender<Msg>) {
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
                        if let Some((mut w, clean)) = parse_notify(&v["params"]) {
                            w.extranonce1 = en1.clone();
                            w.en2_size = 32usize.saturating_sub(en1.len());
                            let _ = tx.send(Msg::Job(w, clean));
                        }
                    }
                    "mining.set_target" => {
                        if let Some(t) = v["params"].get(0).and_then(|t| hex_fixed::<32>(t)) {
                            let _ = tx.send(Msg::Target(t));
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
                        en1 = v["result"].get(1).and_then(|x| x.as_str()).and_then(|s| hex::decode(s).ok()).ok_or("subscribe reply without extranonce")?;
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

pub(crate) struct Shared {
    work: RwLock<Option<Arc<Work>>>,
    work_gen: AtomicU64,
    target: RwLock<[u8; 32]>,
    pub stop: Arc<AtomicBool>,
    hashes: Vec<AtomicU64>,
}

impl Shared {
    fn new(threads: usize) -> Arc<Shared> {
        Arc::new(Shared {
            work: RwLock::new(None),
            work_gen: AtomicU64::new(0),
            target: RwLock::new([0xff; 32]),
            stop: Arc::new(AtomicBool::new(false)),
            hashes: (0..threads).map(|_| AtomicU64::new(0)).collect(),
        })
    }
    fn total(&self) -> u64 {
        self.hashes.iter().map(|h| h.load(Ordering::Relaxed)).sum()
    }
}

pub struct VerusMiner {
    shared: Arc<Shared>,
    client: Client,
    handles: Vec<JoinHandle<()>>,
}

impl Backend for VerusMiner {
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
    if !crate::verus::optimized() {
        log("this CPU has no AES-NI/AVX: VerusHash runs on the portable (much slower) code");
    }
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
        handles.push(std::thread::spawn(move || worker(t, sh, Some(c), lg)));
    }
    {
        let sh = shared.clone();
        handles.push(spawn_meter(stats.clone(), shared.stop.clone(), Arc::new(move || sh.total())));
    }
    {
        let (sh, st, lg) = (shared.clone(), stats.clone(), log.clone());
        handles.push(std::thread::spawn(move || {
            let mut warned = String::new();
            while !sh.stop.load(Ordering::SeqCst) {
                match rx.recv_timeout(Duration::from_millis(500)) {
                    Ok(Msg::Target(t)) => {
                        *sh.target.write().unwrap() = t;
                        let d = diff1() / be_value(&t).max(1.0);
                        *st.diff_text.lock().unwrap() = short_diff(d);
                        st.difficulty.store(d.max(0.0) as u64, Ordering::Relaxed);
                    }
                    Ok(Msg::Job(mut w, clean)) => {
                        w.target = *sh.target.read().unwrap();
                        if let Err(e) = w.mineable() {
                            if warned != e {
                                lg(&format!("cannot mine this job: {e}"));
                                warned = e;
                            }
                            *sh.work.write().unwrap() = None;
                            sh.work_gen.fetch_add(1, Ordering::SeqCst);
                            continue;
                        }
                        if clean {
                            lg(&format!("new job  diff {}", short_diff(w.difficulty())));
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
    Box::new(VerusMiner { shared, client, handles })
}

fn worker(tid: usize, sh: Arc<Shared>, client: Option<Client>, log: Log) {
    // the hash variant follows the job's solution version (9+ = VerusHash 2.3), so the hasher is
    // made for the first job and remade only when a job asks for the other variant
    let mut hasher: Option<(bool, Hasher)> = None;
    let mut salt: u16 = 0;
    while !sh.stop.load(Ordering::Relaxed) {
        let seen = sh.work_gen.load(Ordering::SeqCst);
        let Some(work) = sh.work.read().unwrap().clone() else {
            std::thread::sleep(Duration::from_millis(200));
            continue;
        };
        let v23 = work.solution_version() >= 9;
        if hasher.as_ref().map(|(v, _)| *v != v23).unwrap_or(true) {
            match Hasher::new(work.solution_version()) {
                Some(h) => hasher = Some((v23, h)),
                None => {
                    log("could not allocate the VerusHash key buffer");
                    return;
                }
            }
        }
        let hasher = &mut hasher.as_mut().unwrap().1;
        let input = work.hash_input();
        hasher.prefix(&input[..PREFIX_LEN]);
        // a new salt per job pass, so a thread never repeats a tail on the same job
        salt = salt.wrapping_add(1);
        let mut counter: u64 = 0;
        'mine: loop {
            let target = *sh.target.read().unwrap();
            for _ in 0..256 {
                let tail = tail_for(&work.extranonce1, tid as u8, salt, counter);
                let h = hasher.tail(&tail);
                if meets(&h, &target) {
                    if let Some(c) = &client {
                        let mut en2 = vec![0u8; work.en2_size];
                        let tag = [&[tid as u8][..], &salt.to_le_bytes(), &counter.to_le_bytes()].concat();
                        let n = tag.len().min(en2.len());
                        en2[..n].copy_from_slice(&tag[..n]);
                        c.submit(&work, &en2, work.submit_solution(&tail));
                    }
                }
                counter = counter.wrapping_add(1);
                if counter == 0 {
                    break 'mine;
                }
            }
            sh.hashes[tid].fetch_add(256, Ordering::Relaxed);
            if sh.work_gen.load(Ordering::Relaxed) != seen || sh.stop.load(Ordering::Relaxed) {
                break;
            }
        }
    }
}

/// Hash for `secs` seconds on a dummy PBaaS job and return hashes per second.
pub fn bench(threads: usize, secs: u64, log: Log) -> f64 {
    let sh = Shared::new(threads);
    let mut sol = format!("07000000{}", "00".repeat(4));
    sol.replace_range(10..12, "01"); // one PBaaS header
    let (mut w, _) = parse_notify(&json!(["bench", "04000000", "00".repeat(32), "00".repeat(32), "00".repeat(32), "00000000", "1d00ffff", true, sol])).unwrap();
    w.extranonce1 = vec![1, 2, 3, 4];
    w.en2_size = 28;
    *sh.target.write().unwrap() = [0u8; 32];
    *sh.work.write().unwrap() = Some(Arc::new(w));
    let handles: Vec<_> = (0..threads).map(|t| {
        let (s, l) = (sh.clone(), log.clone());
        std::thread::spawn(move || worker(t, s, None, l))
    }).collect();
    std::thread::sleep(Duration::from_secs(2));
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

    fn job(sol_hex: &str) -> Work {
        let (mut w, clean) = parse_notify(&json!(["1a", "04000000", "11".repeat(32), "22".repeat(32), "33".repeat(32), "5d8c3a6a", "1b0dd4f2", true, sol_hex])).unwrap();
        assert!(clean);
        w.extranonce1 = vec![0xa1, 0xb2, 0xc3, 0xd4];
        w.en2_size = 28;
        w
    }

    #[test]
    fn notify_fields_land_in_header_order() {
        let w = job("07000000000100");
        assert_eq!(&w.header[0..4], &[4, 0, 0, 0]);
        assert_eq!(w.header[4], 0x11);
        assert_eq!(w.header[36], 0x22);
        assert_eq!(w.header[68], 0x33);
        assert_eq!(&w.header[100..104], &hex::decode("5d8c3a6a").unwrap()[..]);
        assert_eq!(&w.header[104..108], &hex::decode("1b0dd4f2").unwrap()[..]);
        assert_eq!(&w.header[108..], &[0u8; 32]);
        assert_eq!(w.solution.len(), SOLUTION_LEN);
        assert_eq!(w.solution_version(), 7);
        assert_eq!(w.pbaas_headers(), 1);
        assert!(w.mineable().is_ok());
        // trailing-zero-trimmed odd hex is padded like the pool does
        assert_eq!(job("0700000000010").pbaas_headers(), 1);
    }

    #[test]
    fn refuses_jobs_it_cannot_hash() {
        assert!(job("07000000000000").mineable().is_err()); // PBaaS version, no PBaaS headers
        assert!(job("06000000000100").mineable().is_err()); // pre-PBaaS
    }

    #[test]
    fn hash_input_clears_chain_fields_and_submission_keeps_them() {
        // version 7, descr 0, one PBaaS header, extra space 15, MMR roots (ab..), PBaaS header (cd..)
        let sol = "07000000".to_string() + "00" + "01" + "0f00" + &"ab".repeat(64) + &"cd".repeat(52);
        let w = job(&sol);
        let inp = w.hash_input();
        assert_eq!(inp.len(), INPUT_LEN);
        assert_eq!(&inp[0..4], &[4, 0, 0, 0]);
        assert!(inp[4..100].iter().all(|b| *b == 0));
        assert_eq!(&inp[100..104], &w.header[100..104]);
        assert!(inp[104..140].iter().all(|b| *b == 0));
        assert_eq!(&inp[140..143], &PREAMBLE);
        assert!(inp[143 + 8..143 + 72].iter().all(|b| *b == 0));
        assert_eq!(inp[143 + 72], 0xcd);
        let tail = tail_for(&w.extranonce1, 3, 9, 0x0102);
        let sub = w.submit_solution(&tail);
        assert_eq!(sub.len(), (SOLUTION_LEN + 3) * 2);
        assert!(sub.starts_with("fd4005070000000001"));
        assert!(sub[6 + 16..6 + 16 + 128].chars().all(|c| c == 'a' || c == 'b')); // MMR roots kept
        // the pool looks for extranonce1 in the last 30 hex digits
        assert!(sub[sub.len() - 30..].contains("a1b2c3d4"));
        assert_eq!(sub[sub.len() - 30..], hex::encode(tail));
    }

    #[test]
    fn tails_differ_by_thread_salt_and_counter() {
        let e = [1u8, 2, 3, 4];
        let a = tail_for(&e, 0, 0, 0);
        assert_ne!(a, tail_for(&e, 1, 0, 0));
        assert_ne!(a, tail_for(&e, 0, 1, 0));
        assert_ne!(a, tail_for(&e, 0, 0, 1));
        assert_eq!(&a[..4], &e);
    }

    #[test]
    fn target_compare_is_little_endian_hash_vs_big_endian_target() {
        let mut t = [0u8; 32];
        t[3] = 0x10; // 0x00000010...
        let mut h = [0u8; 32];
        h[28] = 0x0f; // 0x0000000f... in little-endian
        assert!(meets(&h, &t));
        h[28] = 0x11;
        assert!(!meets(&h, &t));
        h[28] = 0x10;
        assert!(meets(&h, &t));
    }

    #[test]
    fn mining_finds_shares_that_the_pool_hash_confirms() {
        // an easy target; every share the worker would submit must hash under it from scratch
        let w = job(&("07000000000100".to_string() + &"5a".repeat(80)));
        let mut target = [0u8; 32];
        target[0] = 0x00;
        target[1] = 0x7f;
        let input = w.hash_input();
        let mut h = Hasher::new(w.solution_version()).unwrap();
        h.prefix(&input[..PREFIX_LEN]);
        let mut found = 0;
        for c in 0..20000u64 {
            let tail = tail_for(&w.extranonce1, 0, 1, c);
            let fast = h.tail(&tail);
            if meets(&fast, &target) {
                let mut full = input.clone();
                full[PREFIX_LEN..].copy_from_slice(&tail);
                let mut h2 = Hasher::new(w.solution_version()).unwrap();
                assert_eq!(h2.full(&full), fast);
                found += 1;
            }
        }
        assert!(found > 0, "no share at an easy target");
    }
}
