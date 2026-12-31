//! Equihash (192,7) on NVIDIA cards, for Ycash (YEC).
//!
//! kernels/eq1927.cu holds the solver (written for this miner; built to eq1927.ptx by
//! tools/eq1927/build.sh). One solve takes a 140-byte Zcash-style header and gives about two
//! solutions. It needs about 3 GB of card memory.

use super::{Arg, Buffer, Context, Function};

const PTX: &str = include_str!("../../kernels/eq1927.ptx");

unsafe extern "C" {
    fn mh_eq1927_job(person8: *const u8, header: *const u8, h8: *mut u64, rest12: *mut u8);
    fn mh_eq1927_order(sol: *mut u32);
    fn mh_eq1927_verify(person8: *const u8, header: *const u8, sol: *const u32) -> i32;
}

pub const HEADER_LEN: usize = 140;
pub const SOLUTION_LEN: usize = 400;
const PROOF: usize = 128;
// the table layout, as set at the top of kernels/eq1927.cu
const BUCKETS: usize = 1 << 13;
const SLOTS: usize = BUCKETS * 4544;
const PARTS: usize = 4;
const MAX_CAND: usize = 32768;
const MAX_SOLS: usize = 16;

/// Card memory one solver needs, with a little headroom.
pub const MEMORY_NEEDED: u64 = 3_300 << 20;

pub struct Eq1927 {
    ctx: Context,
    leaves: Function,
    rounds: [Function; 6],
    fin: Function,
    expand: Function,
    job: Buffer,
    /// tables, in the order kernels/eq1927.cu describes them
    a: Buffer,
    b: Buffer,
    d: Buffer,
    p: Buffer,
    par: [Buffer; 3],
    c: Buffer,
    counts: [Buffer; 2],
    cand: Buffer,
    sols: Buffer,
    leaf_grid: u32,
    /// seconds per stage (hashing, six rounds, the end), when MH_EQ_TIMING is set
    pub timing: Option<[f64; 8]>,
}

impl Eq1927 {
    pub fn open(index: usize) -> Result<Eq1927, String> {
        let dev = super::devices().into_iter().find(|d| d.index == index).ok_or("no such CUDA card")?;
        if dev.memory < MEMORY_NEEDED {
            return Err(format!("Ycash needs a card with 4 GB of memory or more; this card has {:.1} GB", dev.memory as f64 / (1u64 << 30) as f64));
        }
        if dev.capability.0 < 7 || dev.capability == (7, 0) || dev.capability == (7, 2) {
            return Err("Ycash needs an RTX 20 / GTX 16 series card or newer".into());
        }
        let ctx = Context::new(index)?;
        let module = ctx.module(PTX)?;
        let mut rounds = Vec::new();
        for r in 1..=6 {
            rounds.push(ctx.function(&module, &format!("eq_round{r}"))?);
        }
        Ok(Eq1927 {
            leaves: ctx.function(&module, "eq_leaves")?,
            rounds: [rounds[0], rounds[1], rounds[2], rounds[3], rounds[4], rounds[5]],
            fin: ctx.function(&module, "eq_final")?,
            expand: ctx.function(&module, "eq_expand")?,
            job: ctx.alloc(80)?,
            a: ctx.alloc(SLOTS * 16)?,
            b: ctx.alloc(SLOTS * 16)?,
            d: ctx.alloc(SLOTS * 16)?,
            p: ctx.alloc(SLOTS * 8)?,
            par: [ctx.alloc(SLOTS * 8)?, ctx.alloc(SLOTS * 8)?, ctx.alloc(SLOTS)?],
            c: ctx.alloc(SLOTS * 8)?,
            counts: [ctx.alloc(BUCKETS * 4)?, ctx.alloc(BUCKETS * 4)?],
            cand: ctx.alloc((2 + 2 * MAX_CAND) * 4)?,
            sols: ctx.alloc((1 + MAX_SOLS * PROOF) * 4)?,
            leaf_grid: 1 << 12,
            timing: std::env::var("MH_EQ_TIMING").is_ok().then_some([0.0; 8]),
            ctx,
        })
    }

    /// Raw solutions of a header: 128 indices each, ordered, not checked yet.
    fn solve_indices(&mut self, person: &[u8; 8], header: &[u8; HEADER_LEN]) -> Result<Vec<[u32; PROOF]>, String> {
        let mut h = [0u64; 8];
        let mut rest = [0u8; 16];
        unsafe { mh_eq1927_job(person.as_ptr(), header.as_ptr(), h.as_mut_ptr(), rest.as_mut_ptr()) };
        let mut job = [0u8; 80];
        for (i, w) in h.iter().enumerate() {
            job[i * 8..i * 8 + 8].copy_from_slice(&w.to_le_bytes());
        }
        job[64..80].copy_from_slice(&rest);
        let c = &self.ctx;
        c.upload(&self.job, &job)?;

        let mut t = std::time::Instant::now();
        let mut lap = |me: &mut Option<[f64; 8]>, i: usize| -> Result<(), String> {
            if let Some(acc) = me {
                c.sync()?;
                acc[i] += t.elapsed().as_secs_f64();
                t = std::time::Instant::now();
            }
            Ok(())
        };
        let (a, b, d, p) = (self.a.ptr, self.b.ptr, self.d.ptr, self.p.ptr);
        let par = [self.par[0].ptr, self.par[1].ptr, self.par[2].ptr];
        let n = [self.counts[0].ptr, self.counts[1].ptr];
        c.zero_async(&self.counts[0])?;
        c.launch_async(self.leaves, self.leaf_grid, 256,
            &mut [Arg::Ptr(self.job.ptr), Arg::Ptr(a), Arg::Ptr(p), Arg::Ptr(n[0]), Arg::U32(self.leaf_grid)])?;
        lap(&mut self.timing, 0)?;
        // (hash words in, extra words in, main record out, extra words out) of every round
        let tables = [(a, p, b, par[0]), (b, par[0], a, par[1]), (a, 0, d, par[2]), (d, 0, a, 0), (a, 0, b, 0), (b, 0, self.c.ptr, 0)];
        for (r, (hin, xin, out, xout)) in tables.into_iter().enumerate() {
            c.zero_async(&self.counts[(r + 1) & 1])?;
            c.launch_async(self.rounds[r], (BUCKETS * PARTS) as u32, 256,
                &mut [Arg::Ptr(hin), Arg::Ptr(xin), Arg::Ptr(n[r & 1]), Arg::Ptr(out), Arg::Ptr(xout), Arg::Ptr(n[(r + 1) & 1])])?;
            lap(&mut self.timing, r + 1)?;
        }
        c.upload(&self.cand, &[0u32])?;
        c.launch_async(self.fin, BUCKETS as u32, 256, &mut [Arg::Ptr(self.c.ptr), Arg::Ptr(n[0]), Arg::Ptr(self.cand.ptr)])?;
        c.sync()?;
        let mut found = [0u32; 1];
        c.download(&self.cand, &mut found)?;
        let cands = (found[0] as usize).min(MAX_CAND) as u32;
        let mut out = Vec::new();
        if cands > 0 {
            c.upload(&self.sols, &[0u32])?;
            c.launch_async(self.expand, cands, PROOF as u32,
                &mut [Arg::Ptr(self.job.ptr), Arg::Ptr(self.cand.ptr), Arg::Ptr(self.c.ptr), Arg::Ptr(b), Arg::Ptr(a), Arg::Ptr(d), Arg::Ptr(par[2]),
                    Arg::Ptr(par[1]), Arg::Ptr(par[0]), Arg::Ptr(p), Arg::Ptr(self.sols.ptr)])?;
            c.sync()?;
            let mut raw = vec![0u32; 1 + MAX_SOLS * PROOF];
            c.download(&self.sols, &mut raw)?;
            for s in raw[1..].chunks_exact(PROOF).take(raw[0] as usize) {
                let mut s: [u32; PROOF] = s.try_into().unwrap();
                unsafe { mh_eq1927_order(s.as_mut_ptr()) };
                out.push(s);
            }
        }
        lap(&mut self.timing, 7)?;
        Ok(out)
    }

    /// Solutions of a header, packed; every one has passed the CPU check.
    pub fn solve(&mut self, person: &[u8; 8], header: &[u8; HEADER_LEN]) -> Result<Vec<Vec<u8>>, String> {
        Ok(self.solve_indices(person, header)?.iter().filter(|s| verify_indices(person, header, s)).map(pack).collect())
    }

    /// Solve `nonces` headers: (solutions from the card, how many of them pass the CPU check). A card that
    /// computes right gives close to two per header, all good.
    pub fn check(&mut self, person: &[u8; 8], nonces: u32) -> Result<(u32, u32), String> {
        let mut header = [0u8; HEADER_LEN];
        for (i, b) in header.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(5).wrapping_add(1);
        }
        let (mut raw, mut good) = (0, 0);
        for nonce in 0..nonces {
            header[108..112].copy_from_slice(&nonce.to_le_bytes());
            let s = self.solve_indices(person, &header)?;
            raw += s.len() as u32;
            good += s.iter().filter(|s| verify_indices(person, &header, s)).count() as u32;
        }
        Ok((raw, good))
    }

    /// How full the tables of the last solve were: entries of the last two rounds (for tuning).
    pub fn table_counts(&self) -> Result<[(u64, u32); 2], String> {
        let mut out = [(0u64, 0u32); 2];
        for (i, o) in out.iter_mut().enumerate() {
            let mut n = vec![0u32; BUCKETS];
            self.ctx.download(&self.counts[i], &mut n)?;
            *o = (n.iter().map(|&x| x as u64).sum(), n.iter().copied().max().unwrap_or(0));
        }
        Ok(out)
    }
}

fn verify_indices(person: &[u8; 8], header: &[u8; HEADER_LEN], sol: &[u32; PROOF]) -> bool {
    unsafe { mh_eq1927_verify(person.as_ptr(), header.as_ptr(), sol.as_ptr()) == 0 }
}

/// 128 indices of 25 bits, most significant bit first.
fn pack(sol: &[u32; PROOF]) -> Vec<u8> {
    let mut out = Vec::with_capacity(SOLUTION_LEN);
    let (mut acc, mut bits) = (0u64, 0u32);
    for &i in sol {
        acc = (acc << 25) | i as u64;
        bits += 25;
        while bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
        }
    }
    out
}

/// A packed solution checked against a header on the CPU.
pub fn verify(person: &[u8; 8], header: &[u8; HEADER_LEN], sol: &[u8]) -> bool {
    if sol.len() != SOLUTION_LEN {
        return false;
    }
    let mut s = [0u32; PROOF];
    let (mut acc, mut bits, mut j) = (0u64, 0u32, 0usize);
    for &b in sol {
        acc = (acc << 8) | b as u64;
        bits += 8;
        if bits >= 25 {
            bits -= 25;
            s[j] = ((acc >> bits) & 0x1ff_ffff) as u32;
            j += 1;
        }
    }
    verify_indices(person, header, &s)
}
