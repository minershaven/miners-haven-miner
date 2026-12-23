//! Pool connection for the GPU coins: KawPoW-style stratum (NEOX, ABRS, FIRO), EthProxy (ZANO) and
//! NiceHash's EthereumStratum/1.0.0 (ETC) and Epic Cash's own stratum.

use crate::stratum::{open, parse_pool, Event, AGENT};
use serde_json::{json, Value};
use std::io::{ErrorKind, Read, Write};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Proto {
    /// mining.subscribe / mining.authorize / mining.notify / mining.set_target / mining.submit
    Stratum,
    /// eth_submitLogin / eth_getWork / eth_submitWork, work pushed as {"id":0,"result":[...]}
    EthProxy,
    /// EthereumStratum/1.0.0 (NiceHash): extranonce from mining.subscribe, mining.set_difficulty,
    /// mining.notify [job, seed, header, clean], mining.submit [worker, job, nonce without the extranonce]
    EthStratum,
    /// Epic Cash (Grin-style): login -> "ok", method "job" {job_id, height, pre_pow, difficulty, epochs},
    /// submit {"height", "job_id", "nonce", "pow": {"ProgPow": [mix bytes]}}, keepalive
    Epic,
}

/// Share target for an EthereumStratum difficulty: 2^256 / (difficulty * 2^32), big-endian.
pub fn eth_target(diff: f64) -> [u8; 32] {
    use primitive_types::U256;
    let mut out = [0u8; 32];
    if !(diff > 0.0) || !diff.is_finite() {
        out[0] = 0;
        out[1..].fill(0xff);
        return out;
    }
    // 2^224 / diff, with diff scaled by 2^20 so fractional difficulties keep their precision
    let scaled = (diff * 1048576.0).round().max(1.0);
    let t = if scaled < 1.8e19 {
        (U256::one() << 244) / U256::from(scaled as u64)
    } else {
        U256::from(1u64) << 32
    };
    t.to_big_endian(&mut out);
    out
}

#[derive(Clone, Debug)]
pub struct GpuJob {
    pub id: String,
    pub header: [u8; 32],
    pub seed: [u8; 32],
    pub height: u64,
    /// 256-bit share target, big-endian
    pub target: [u8; 32],
    /// bytes every nonce must start with (the pool's extranonce), may be empty
    pub nonce_prefix: Vec<u8>,
    /// Not to be mined: the next block belongs to another algorithm (Epic Cash). The cards keep their DAG
    /// and wait for the next job. Carries the name of that algorithm for the status line.
    pub wait: Option<&'static str>,
}

impl GpuJob {
    pub fn target_hi(&self) -> u64 {
        u64::from_be_bytes(self.target[..8].try_into().unwrap())
    }
    /// Pool share difficulty implied by the target. KawPoW/FiroPoW pools count difficulty 1 as
    /// 2^32 hashes; Zano counts 1 hash.
    pub fn difficulty(&self, per_hash: bool) -> f64 {
        let t = self.target_hi() as f64 + 1.0;
        let d = u64::MAX as f64 / t;
        if per_hash { d } else { d / 4294967296.0 }
    }
}

pub enum PoolMsg {
    Ev(Event),
    Job(GpuJob),
}

#[derive(Clone)]
pub struct PoolClient {
    out: Arc<Mutex<Option<Sender<String>>>>,
    stopped: Arc<AtomicBool>,
    next_id: Arc<AtomicU64>,
    worker: Arc<Mutex<String>>,
    proto: Proto,
    /// Epic: the jobs announced on the current connection (job ids are per connection) and the
    /// newest height, so shares for an old connection or an old block are not sent at all
    epic_jobs: Arc<Mutex<(Vec<String>, u64)>>,
}

fn hex32(s: &str) -> Option<[u8; 32]> {
    let s = s.trim_start_matches("0x");
    let b = hex::decode(format!("{s:0>64}")).ok()?;
    b.try_into().ok()
}

fn num(v: &Value) -> u64 {
    match v {
        Value::Number(n) => n.as_u64().unwrap_or(0),
        Value::String(s) => u64::from_str_radix(s.trim_start_matches("0x"), if s.starts_with("0x") { 16 } else { 10 })
            .or_else(|_| u64::from_str_radix(s.trim_start_matches("0x"), 16))
            .unwrap_or(0),
        _ => 0,
    }
}

/// An Epic Cash job as a GPU job: the header the ProgPoW hash takes is Keccak-256 of `pre_pow`
/// (the header without its nonce), the DAG epoch follows the height (ethash's 30000 blocks) and the
/// share target is (2^256 - 1) / difficulty.
pub fn epic_job(v: &Value) -> Option<GpuJob> {
    use sha3::{Digest, Keccak256};
    let j = crate::epicminer::EpicJob::parse(v, "progpow").ok()?;
    let header: [u8; 32] = Keccak256::digest(&j.pre_pow).into();
    let mut target = [0u8; 32];
    j.target().to_big_endian(&mut target);
    Some(GpuJob { id: j.id.to_string(), header, seed: super::progpow::seed_hash(j.height / super::progpow::PROGPOW_EPIC.epoch_length),
        height: j.height, target, nonce_prefix: vec![], wait: if j.turn_of("progpow") { None } else { Some(j.turn_name()) } })
}

impl PoolClient {
    pub fn new(proto: Proto) -> PoolClient {
        PoolClient {
            out: Arc::new(Mutex::new(None)),
            stopped: Arc::new(AtomicBool::new(false)),
            next_id: Arc::new(AtomicU64::new(100)),
            worker: Arc::new(Mutex::new(String::new())),
            proto,
            epic_jobs: Arc::new(Mutex::new((Vec::new(), 0))),
        }
    }

    /// Remember an Epic job of this connection (the last 32).
    fn epic_seen(&self, job: &GpuJob) {
        let mut k = self.epic_jobs.lock().unwrap();
        if job.height > k.1 {
            k.1 = job.height;
        }
        if !k.0.contains(&job.id) {
            k.0.push(job.id.clone());
            if k.0.len() > 32 {
                k.0.remove(0);
            }
        }
    }

    pub fn stop(&self) {
        self.stopped.store(true, Ordering::SeqCst);
        *self.out.lock().unwrap() = None;
    }

    pub fn run(&self, route: Arc<crate::fee::Route>, tx: Sender<PoolMsg>) {
        let mut idx = 0;
        while !self.stopped.load(Ordering::SeqCst) {
            let (generation, dest) = route.current();
            *self.worker.lock().unwrap() = dest.login.clone();
            let pool = &dest.pools[idx % dest.pools.len()];
            if let Err(e) = self.session(pool, &dest.login, &dest.pass, &tx, &route, generation) {
                let _ = tx.send(PoolMsg::Ev(Event::Disconnected(format!("{pool}: {e}"))));
            }
            *self.out.lock().unwrap() = None;
            if route.generation() != generation {
                // the destination changed (dev fee slice started or ended): reconnect right away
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

    fn send(&self, v: Value) -> bool {
        match self.out.lock().unwrap().as_ref() {
            Some(o) => o.send(v.to_string()).is_ok(),
            None => false,
        }
    }

    /// Send a share: nonce, the header it was found for, and the mix hash.
    pub fn submit(&self, job: &GpuJob, nonce: u64, mix: &[u8; 32]) -> bool {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let n = format!("0x{nonce:016x}");
        let m = format!("0x{}", hex::encode(mix));
        match self.proto {
            Proto::Stratum => {
                let w = self.worker.lock().unwrap().clone();
                self.send(json!({"id": id, "method": "mining.submit", "params": [w, job.id, n, format!("0x{}", hex::encode(job.header)), m]}))
            }
            Proto::EthProxy => self.send(json!({"id": id, "jsonrpc": "2.0", "method": "eth_submitWork", "params": [n, job.id, m]})),
            Proto::Epic => {
                {
                    let k = self.epic_jobs.lock().unwrap();
                    if job.height < k.1 || !k.0.contains(&job.id) {
                        return false; // the pool would only answer "too late" or "job not found"
                    }
                }
                self.send(json!({"id": id, "jsonrpc": "2.0", "method": "submit",
                    "params": {"height": job.height, "job_id": job.id.parse::<u64>().unwrap_or(0), "nonce": nonce, "pow": {"ProgPow": mix.to_vec()}}}))
            }
            Proto::EthStratum => {
                // the pool already knows the extranonce: send only the rest of the nonce
                let w = self.worker.lock().unwrap().clone();
                let full = format!("{nonce:016x}");
                let rest = &full[(2 * job.nonce_prefix.len()).min(16)..];
                self.send(json!({"id": id, "method": "mining.submit", "params": [w, job.id, rest]}))
            }
        }
    }

    fn session(&self, pool_s: &str, login: &str, pass: &str, tx: &Sender<PoolMsg>, route: &crate::fee::Route, generation: u64) -> Result<(), String> {
        let pool = parse_pool(pool_s)?;
        let mut stream = open(&pool)?;
        let (out_tx, out_rx): (Sender<String>, Receiver<String>) = mpsc::channel();
        let write = |s: &mut Box<dyn crate::stratum::Duplex>, v: &str| -> Result<(), String> {
            s.write_all(v.as_bytes()).map_err(|e| e.to_string())?;
            s.write_all(b"\n").map_err(|e| e.to_string())?;
            s.flush().map_err(|e| e.to_string())
        };
        match self.proto {
            Proto::Stratum => {
                write(&mut stream, &json!({"id": 1, "method": "mining.subscribe", "params": [AGENT, null]}).to_string())?;
                write(&mut stream, &json!({"id": 2, "method": "mining.authorize", "params": [login, pass]}).to_string())?;
            }
            Proto::EthProxy => {
                write(&mut stream, &json!({"id": 1, "jsonrpc": "2.0", "method": "eth_submitLogin", "params": [login, pass], "worker": login}).to_string())?;
                write(&mut stream, &json!({"id": 2, "jsonrpc": "2.0", "method": "eth_getWork", "params": []}).to_string())?;
            }
            Proto::EthStratum => {
                write(&mut stream, &json!({"id": 1, "method": "mining.subscribe", "params": [AGENT, "EthereumStratum/1.0.0"]}).to_string())?;
                write(&mut stream, &json!({"id": 2, "method": "mining.authorize", "params": [login, pass]}).to_string())?;
            }
            Proto::Epic => {
                *self.epic_jobs.lock().unwrap() = (Vec::new(), 0);
                write(&mut stream, &json!({"id": 1, "jsonrpc": "2.0", "method": "login", "params": {"login": login, "pass": pass, "agent": AGENT}}).to_string())?;
            }
        }
        *self.out.lock().unwrap() = Some(out_tx);

        let mut target = [0xffu8; 32];
        target[0] = 0;
        let mut connected = false;
        let mut prefix: Vec<u8> = Vec::new();
        let mut buf: Vec<u8> = Vec::new();
        let mut chunk = [0u8; 8192];
        let mut last_rx = Instant::now();
        let mut last_poll = Instant::now();
        loop {
            if self.stopped.load(Ordering::SeqCst) || route.generation() != generation {
                return Ok(());
            }
            while let Ok(line) = out_rx.try_recv() {
                write(&mut stream, &line)?;
            }
            // EthProxy pools push work, but ask now and then in case a push was missed
            if self.proto == Proto::EthProxy && connected && last_poll.elapsed() > Duration::from_secs(20) {
                last_poll = Instant::now();
                write(&mut stream, &json!({"id": 3, "jsonrpc": "2.0", "method": "eth_getWork", "params": []}).to_string())?;
            }
            // Epic pools close idle connections: keepalive once a minute
            if self.proto == Proto::Epic && connected && last_poll.elapsed() > Duration::from_secs(60) {
                last_poll = Instant::now();
                write(&mut stream, &json!({"id": 4, "jsonrpc": "2.0", "method": "keepalive", "params": null}).to_string())?;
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
                let id = v.get("id").map(num).unwrap_or(0);
                let err = v.get("error").filter(|e| !e.is_null()).map(|e| {
                    e.get("message").and_then(|m| m.as_str()).map(String::from)
                        .or_else(|| e.as_array().and_then(|a| a.get(1)).and_then(|m| m.as_str()).map(String::from))
                        .unwrap_or_else(|| e.to_string())
                });
                let method = v.get("method").and_then(|m| m.as_str()).unwrap_or("");
                match (self.proto, method) {
                    (Proto::EthStratum, "mining.set_difficulty") => {
                        if let Some(d) = v["params"].get(0).and_then(|d| d.as_f64().or_else(|| d.as_str().and_then(|s| s.parse().ok()))) {
                            target = eth_target(d);
                        }
                    }
                    (Proto::EthStratum, "mining.notify") => {
                        let p = &v["params"];
                        let (Some(sd), Some(h)) = (p.get(1).and_then(|x| x.as_str()).and_then(hex32), p.get(2).and_then(|x| x.as_str()).and_then(hex32)) else {
                            continue;
                        };
                        let job = GpuJob { id: p[0].as_str().map(String::from).unwrap_or_else(|| p[0].to_string()), header: h, seed: sd,
                            height: 0, target, nonce_prefix: prefix.clone(), wait: None };
                        let _ = tx.send(PoolMsg::Job(job));
                    }
                    (Proto::EthStratum, "mining.set_extranonce") => {
                        if let Some(en) = v["params"].get(0).and_then(|x| x.as_str()) {
                            prefix = hex::decode(en.trim_start_matches("0x")).unwrap_or_default();
                            prefix.truncate(3);
                        }
                    }
                    (Proto::EthStratum, _) if id == 1 => {
                        if let Some(e) = err {
                            return Err(format!("subscribe refused: {e}"));
                        }
                        // result: [["mining.notify", id, "EthereumStratum/1.0.0"], extranonce]
                        if let Some(en) = v["result"].get(1).and_then(|x| x.as_str()) {
                            prefix = hex::decode(en.trim_start_matches("0x")).unwrap_or_default();
                            prefix.truncate(3);
                        }
                    }
                    (Proto::EthStratum, _) if id == 2 => {
                        if let Some(e) = err {
                            return Err(format!("login refused: {e}"));
                        }
                        if v.get("result") == Some(&Value::Bool(false)) {
                            return Err("login refused (check the wallet address)".into());
                        }
                        connected = true;
                        let tls = if pool.tls { " (TLS)" } else { "" };
                        let _ = tx.send(PoolMsg::Ev(Event::Connected(format!("{pool_s}{tls}"))));
                    }
                    (Proto::Stratum, "mining.set_target") => {
                        if let Some(t) = v["params"].get(0).and_then(|t| t.as_str()).and_then(hex32) {
                            target = t;
                        }
                    }
                    (Proto::Stratum, "mining.notify") => {
                        let p = &v["params"];
                        let (Some(h), Some(sd)) = (p.get(1).and_then(|x| x.as_str()).and_then(hex32), p.get(2).and_then(|x| x.as_str()).and_then(hex32)) else {
                            continue;
                        };
                        if let Some(t) = p.get(3).and_then(|x| x.as_str()).and_then(hex32) {
                            target = t;
                        }
                        let job = GpuJob { id: p[0].as_str().map(String::from).unwrap_or_else(|| p[0].to_string()), header: h, seed: sd,
                            height: p.get(5).map(num).unwrap_or(0), target, nonce_prefix: prefix.clone(), wait: None };
                        let _ = tx.send(PoolMsg::Job(job));
                    }
                    (Proto::Stratum, _) if id == 2 => {
                        if let Some(e) = err {
                            return Err(format!("login refused: {e}"));
                        }
                        if v.get("result") == Some(&Value::Bool(false)) {
                            return Err("login refused (check the wallet address)".into());
                        }
                        connected = true;
                        let tls = if pool.tls { " (TLS)" } else { "" };
                        let _ = tx.send(PoolMsg::Ev(Event::Connected(format!("{pool_s}{tls}"))));
                    }
                    (Proto::Stratum, _) if id == 1 => {
                        if let Some(e) = err {
                            return Err(format!("subscribe refused: {e}"));
                        }
                        // result: [[subscriptions], extranonce1, ...]; nonces must start with its first 2 bytes
                        if let Some(en) = v["result"].get(1).and_then(|x| x.as_str()) {
                            prefix = hex::decode(en.trim_start_matches("0x")).unwrap_or_default();
                            prefix.truncate(2);
                        }
                    }
                    (Proto::Stratum, "mining.set_extranonce") => {
                        if let Some(en) = v["params"].get(0).and_then(|x| x.as_str()) {
                            prefix = hex::decode(en.trim_start_matches("0x")).unwrap_or_default();
                            prefix.truncate(2);
                        }
                    }
                    (Proto::EthProxy, _) if v.get("result").map(|r| r.is_array()).unwrap_or(false) => {
                        let r = &v["result"];
                        let (Some(h), Some(sd), Some(t)) = (
                            r.get(0).and_then(|x| x.as_str()).and_then(hex32),
                            r.get(1).and_then(|x| x.as_str()).and_then(hex32),
                            r.get(2).and_then(|x| x.as_str()).and_then(hex32),
                        ) else {
                            continue;
                        };
                        let job = GpuJob { id: r[0].as_str().unwrap_or("").to_string(), header: h, seed: sd, height: r.get(3).map(num).unwrap_or(0), target: t, nonce_prefix: vec![], wait: None };
                        let _ = tx.send(PoolMsg::Job(job));
                    }
                    (Proto::EthProxy, _) if id == 1 => {
                        if let Some(e) = err {
                            return Err(format!("login refused: {e}"));
                        }
                        if v.get("result") == Some(&Value::Bool(false)) {
                            return Err("login refused (check the wallet address)".into());
                        }
                        connected = true;
                        let tls = if pool.tls { " (TLS)" } else { "" };
                        let _ = tx.send(PoolMsg::Ev(Event::Connected(format!("{pool_s}{tls}"))));
                    }
                    (Proto::Epic, _) if id == 1 => {
                        if let Some(e) = err {
                            return Err(format!("login refused: {e}"));
                        }
                        connected = true;
                        let tls = if pool.tls { " (TLS)" } else { "" };
                        let _ = tx.send(PoolMsg::Ev(Event::Connected(format!("{pool_s}{tls}"))));
                        write(&mut stream, &json!({"id": 3, "jsonrpc": "2.0", "method": "getjobtemplate", "params": null}).to_string())?;
                    }
                    (Proto::Epic, "job") => {
                        if let Some(job) = epic_job(&v["params"]) {
                            self.epic_seen(&job);
                            let _ = tx.send(PoolMsg::Job(job));
                        }
                    }
                    (Proto::Epic, _) if id == 3 => {
                        if let Some(job) = epic_job(&v["result"]) {
                            self.epic_seen(&job);
                            let _ = tx.send(PoolMsg::Job(job));
                        }
                    }
                    (_, _) if id >= 100 => {
                        // reply to a share
                        let ok = err.is_none() && v.get("result") != Some(&Value::Bool(false));
                        let _ = tx.send(PoolMsg::Ev(if ok { Event::Accepted } else { Event::Rejected(err.unwrap_or_else(|| "rejected".into())) }));
                    }
                    _ => {}
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eth_stratum_targets() {
        // difficulty 1 is 2^32 hashes: target 2^224
        let t = eth_target(1.0);
        assert_eq!(t[3], 1);
        assert!(t.iter().enumerate().all(|(i, b)| i == 3 || *b == 0));
        // the pool's GPU port starts at 0.5: target 2^225
        let t = eth_target(0.5);
        assert_eq!(t[3], 2);
        // matches GpuJob::difficulty
        let job = GpuJob { id: "1".into(), header: [0; 32], seed: [0; 32], height: 0, target: eth_target(8.0), nonce_prefix: vec![], wait: None };
        assert!((job.difficulty(false) - 8.0).abs() < 1e-6);
    }
}
