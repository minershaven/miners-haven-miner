//! ExchangeCoin (EXCC): Equihash (144,5) on NVIDIA cards.
//!
//! The kernels are the ExchangeCoin project's own (their miner, https://github.com/EXCCoin/gominer,
//! GPLv3; sources in tools/exccgpu/eqcuda1445, built to kernels/excc_eq1445.ptx by
//! tools/exccgpu/build.sh). This file does what that project's solver.cu does on the host: it
//! allocates the card's buffers and runs the six stages of one solve in order.
//!
//! One solve takes a 180-byte header with a nonce and returns its solutions, about two on average.
//! It needs about 2.5 GB of card memory.

use super::{Arg, Buffer, Context, Function};

const PTX: &str = include_str!("../../kernels/excc_eq1445.ptx");

unsafe extern "C" {
    fn mh_excc_setstate(state: *mut u8, header: *const u8, nonce: u32);
    fn mh_excc_compress(sol: *const u32, out: *mut u8) -> i32;
    fn mh_excc_verify(header: *const u8, sol: *const u32) -> i32;
    fn mh_eq1445_setstate_p(state: *mut u8, person8: *const u8, data: *const u8, len: u32);
    fn mh_eq1445_verify_p(person8: *const u8, data: *const u8, len: u32, sol: *const u32) -> i32;
}

/// A Zcash-style header (version, previous hash, merkle root, reserved, time, bits, 32-byte nonce)
pub const ZHEADER_LEN: usize = 140;

/// bytes of the 144-bit header part before the nonce's extra data and the solution
pub const HEADER_LEN: usize = 180;
pub const SOLUTION_LEN: usize = 100;
const PROOF: usize = 32;
const MAX_SOLS: usize = 10;
/// `struct equi` as the kernels see it: BLAKE2b state, unused tree pointers, then these fields
const EQUI_LEN: usize = 264;
const EQUI_SOLS: usize = 248;
const EQUI_NSOLS: usize = 256;
const EQUI_NTHREADS: usize = 260;
/// one thread per bucket of the first stage, as the project's miner starts it
const NTHREADS: u32 = 1 << 20;

/// Bucket layout of one kernel set. The project ships two: one for RTX 30 cards (compute
/// capability 8.6), one for everything else.
struct Layout {
    leaf_buckets: usize,
    leaf_capacity: usize,
    mid_buckets: usize,
    mid_capacity: usize,
    digit_h: &'static str,
    rounds: [&'static str; 4],
    round_grids: [u32; 4],
    fin: &'static str,
}

const MODERN: Layout = Layout {
    leaf_buckets: 1 << 14,
    leaf_capacity: 2500,
    mid_buckets: 1 << 14,
    mid_capacity: 2500,
    digit_h: "_ZN11modern_cuda9bb_digitHEP4equiPjS2_",
    rounds: [
        "_ZN11modern_cuda8bb_roundILj1ELj0ELj14ELj2500ELj14ELj2500ELj4ELj3ELj82ELj2500ELj512EEEvPKjPjS2_S3_Pm",
        "_ZN11modern_cuda8bb_roundILj2ELj0ELj14ELj2500ELj14ELj2500ELj3ELj2ELj58ELj2500ELj512EEEvPKjPjS2_S3_Pm",
        "_ZN11modern_cuda8bb_roundILj3ELj0ELj14ELj2500ELj14ELj2500ELj2ELj2ELj34ELj2500ELj512EEEvPKjPjS2_S3_Pm",
        "_ZN11modern_cuda8bb_roundILj4ELj0ELj14ELj2500ELj14ELj2500ELj2ELj1ELj10ELj2500ELj512EEEvPKjPjS2_S3_Pm",
    ],
    round_grids: [1 << 14, 1 << 14, 1 << 14, 1 << 14],
    fin: "_ZN11modern_cuda8bb_finalILj0EEEvP4equiPKjS4_S4_PKmS6_S6_",
};

const AMPERE: Layout = Layout {
    leaf_buckets: 1 << 12,
    leaf_capacity: 8688,
    mid_buckets: 1 << 13,
    mid_capacity: 4592,
    digit_h: "_ZN11ampere_cuda9bb_digitHEP4equiPjS2_",
    rounds: [
        "_ZN11ampere_cuda8bb_roundILj1ELj2ELj12ELj8688ELj13ELj4592ELj4ELj3ELj83ELj2240ELj512EEEvPKjPjS2_S3_Pm",
        "_ZN11ampere_cuda8bb_roundILj2ELj1ELj13ELj4592ELj12ELj8688ELj3ELj2ELj60ELj2808ELj512EEEvPKjPjS2_S3_Pm",
        "_ZN11ampere_cuda8bb_roundILj3ELj2ELj12ELj8688ELj13ELj4592ELj2ELj2ELj35ELj2240ELj512EEEvPKjPjS2_S3_Pm",
        "_ZN11ampere_cuda8bb_roundILj4ELj1ELj13ELj4592ELj12ELj8688ELj2ELj1ELj12ELj2816ELj512EEEvPKjPjS2_S3_Pm",
    ],
    // leaf buckets x 4 parts, mid buckets x 2 parts
    round_grids: [1 << 14, 1 << 14, 1 << 14, 1 << 14],
    fin: "_ZN11ampere_cuda8bb_finalILj0EEEvP4equiPKjS4_S4_PKmS6_S6_",
};

/// Card memory one solver needs, with a little headroom.
pub const MEMORY_NEEDED: u64 = 2_800 << 20;

pub struct ExccCuda {
    ctx: Context,
    layout: &'static Layout,
    digit_h: Function,
    rounds: [Function; 4],
    fin: Function,
    eq: Buffer,
    big0: Buffer,
    big1: Buffer,
    big2: Buffer,
    counts0: Buffer,
    counts1: Buffer,
    parents: Buffer,
    sols: Buffer,
    pub ampere: bool,
    /// seconds spent per stage (hashing, four rounds, final), when MH_EXCC_TIMING is set
    pub timing: Option<[f64; 6]>,
}

/// One solution: the 100 bytes that follow the header in a block.
pub type Solution = [u8; SOLUTION_LEN];

impl ExccCuda {
    pub fn open(index: usize) -> Result<ExccCuda, String> {
        let dev = super::devices().into_iter().find(|d| d.index == index).ok_or("no such CUDA card")?;
        if dev.memory < MEMORY_NEEDED {
            return Err(format!("EXCC needs about 2.5 GB of card memory; this card has {:.1} GB", dev.memory as f64 / (1u64 << 30) as f64));
        }
        if dev.capability.0 < 7 || dev.capability == (7, 0) || dev.capability == (7, 2) {
            return Err("EXCC needs an RTX 20 / GTX 16 series card or newer".into());
        }
        let ampere = match std::env::var("MH_EXCC_LAYOUT").as_deref() {
            Ok("ampere") => true,
            Ok("modern") => false,
            _ => dev.capability == (8, 6),
        };
        let layout: &'static Layout = if ampere { &AMPERE } else { &MODERN };
        let ctx = Context::new(index)?;
        let module = ctx.module(PTX)?;
        let digit_h = ctx.function(&module, layout.digit_h)?;
        let mut rounds = Vec::new();
        for name in layout.rounds {
            rounds.push(ctx.function(&module, name)?);
        }
        let fin = ctx.function(&module, layout.fin)?;
        let leaf_slots = layout.leaf_buckets * layout.leaf_capacity;
        let mid_slots = layout.mid_buckets * layout.mid_capacity;
        let g = ExccCuda {
            eq: ctx.alloc(EQUI_LEN)?,
            big0: ctx.alloc(leaf_slots * 5 * 4)?,
            big1: ctx.alloc(mid_slots * 4 * 4)?,
            big2: ctx.alloc(leaf_slots * 4 * 4)?,
            counts0: ctx.alloc(layout.leaf_buckets * 4)?,
            counts1: ctx.alloc(layout.mid_buckets * 4)?,
            parents: ctx.alloc(mid_slots * 8)?,
            sols: ctx.alloc(MAX_SOLS * PROOF * 4)?,
            ctx,
            layout,
            digit_h,
            rounds: [rounds[0], rounds[1], rounds[2], rounds[3]],
            fin,
            ampere,
            timing: std::env::var("MH_EXCC_TIMING").is_ok().then_some([0.0; 6]),
        };
        Ok(g)
    }

    /// The solutions of `header` with `nonce` at offset 140, as index lists (unchecked).
    fn solve_indices(&mut self, header: &[u8; HEADER_LEN], nonce: u32) -> Result<Vec<[u32; PROOF]>, String> {
        let mut eq = [0u8; EQUI_LEN];
        unsafe { mh_excc_setstate(eq.as_mut_ptr(), header.as_ptr(), nonce) };
        self.solve_eq(eq)
    }

    /// Solve a Zcash-style coin's 140-byte header (nonce included) with its BLAKE2b
    /// personalization (8 bytes, e.g. b"BitcoinZ"): packed solutions that pass the CPU check.
    pub fn solve_zcash(&mut self, person: &[u8; 8], header: &[u8; ZHEADER_LEN]) -> Result<Vec<Solution>, String> {
        let mut eq = [0u8; EQUI_LEN];
        unsafe { mh_eq1445_setstate_p(eq.as_mut_ptr(), person.as_ptr(), header.as_ptr(), ZHEADER_LEN as u32) };
        let mut out = Vec::new();
        for s in self.solve_eq(eq)? {
            let mut packed = [0u8; SOLUTION_LEN];
            if unsafe { mh_excc_compress(s.as_ptr(), packed.as_mut_ptr()) } == 1
                && unsafe { mh_eq1445_verify_p(person.as_ptr(), header.as_ptr(), ZHEADER_LEN as u32, s.as_ptr()) } == 0
            {
                out.push(packed);
            }
        }
        Ok(out)
    }

    /// Solve `nonces` Zcash-style headers and check every solution on the CPU: (found, failed).
    pub fn check_zcash(&mut self, person: &[u8; 8], nonces: u32) -> Result<(u32, u32), String> {
        let mut header = [0u8; ZHEADER_LEN];
        for (i, b) in header.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(5).wrapping_add(1);
        }
        let (mut found, mut bad) = (0, 0);
        for nonce in 0..nonces {
            header[108..112].copy_from_slice(&nonce.to_le_bytes());
            let mut eq = [0u8; EQUI_LEN];
            unsafe { mh_eq1445_setstate_p(eq.as_mut_ptr(), person.as_ptr(), header.as_ptr(), ZHEADER_LEN as u32) };
            for s in self.solve_eq(eq)? {
                let mut packed = [0u8; SOLUTION_LEN];
                if unsafe { mh_excc_compress(s.as_ptr(), packed.as_mut_ptr()) } != 1 {
                    continue;
                }
                found += 1;
                if unsafe { mh_eq1445_verify_p(person.as_ptr(), header.as_ptr(), ZHEADER_LEN as u32, s.as_ptr()) } != 0 {
                    bad += 1;
                }
            }
        }
        Ok((found, bad))
    }

    fn solve_eq(&mut self, mut eq: [u8; EQUI_LEN]) -> Result<Vec<[u32; PROOF]>, String> {
        eq[EQUI_SOLS..EQUI_SOLS + 8].copy_from_slice(&self.sols.ptr.to_le_bytes());
        eq[EQUI_NSOLS..EQUI_NSOLS + 4].copy_from_slice(&0u32.to_le_bytes());
        eq[EQUI_NTHREADS..EQUI_NTHREADS + 4].copy_from_slice(&NTHREADS.to_le_bytes());
        let c = &self.ctx;
        c.upload(&self.eq, &eq)?;
        let (eqp, big0, big1, big2) = (self.eq.ptr, self.big0.ptr, self.big1.ptr, self.big2.ptr);
        let (c0, c1, par) = (self.counts0.ptr, self.counts1.ptr, self.parents.ptr);

        // MH_EXCC_TIMING=1 waits after every stage and adds up where the time goes (slower overall)
        let timing = self.timing.is_some();
        let mut t = std::time::Instant::now();
        let mut lap = |me: &mut Option<[f64; 6]>, i: usize, c: &Context| -> Result<(), String> {
            if let Some(acc) = me {
                c.sync()?;
                acc[i] += t.elapsed().as_secs_f64();
                t = std::time::Instant::now();
            }
            Ok(())
        };
        let _ = timing;
        c.zero_async(&self.counts0)?;
        c.launch_async(self.digit_h, NTHREADS / 256, 256, &mut [Arg::Ptr(eqp), Arg::Ptr(big0), Arg::Ptr(c0)])?;
        lap(&mut self.timing, 0, c)?;
        // rounds alternate between the two tables; only the first keeps its parents in a separate buffer
        let g = self.layout.round_grids;
        c.zero_async(&self.counts1)?;
        c.launch_async(self.rounds[0], g[0], 512, &mut [Arg::Ptr(big0), Arg::Ptr(big1), Arg::Ptr(c0), Arg::Ptr(c1), Arg::Ptr(par)])?;
        lap(&mut self.timing, 1, c)?;
        c.zero_async(&self.counts0)?;
        c.launch_async(self.rounds[1], g[1], 512, &mut [Arg::Ptr(big1), Arg::Ptr(big0), Arg::Ptr(c1), Arg::Ptr(c0), Arg::Ptr(0)])?;
        lap(&mut self.timing, 2, c)?;
        c.zero_async(&self.counts1)?;
        c.launch_async(self.rounds[2], g[2], 512, &mut [Arg::Ptr(big0), Arg::Ptr(big1), Arg::Ptr(c0), Arg::Ptr(c1), Arg::Ptr(0)])?;
        lap(&mut self.timing, 3, c)?;
        c.zero_async(&self.counts0)?;
        c.launch_async(self.rounds[3], g[3], 512, &mut [Arg::Ptr(big1), Arg::Ptr(big2), Arg::Ptr(c1), Arg::Ptr(c0), Arg::Ptr(0)])?;
        lap(&mut self.timing, 4, c)?;
        c.launch_async(self.fin, self.layout.leaf_buckets as u32, 256,
            &mut [Arg::Ptr(eqp), Arg::Ptr(big2), Arg::Ptr(c0), Arg::Ptr(big0), Arg::Ptr(par), Arg::Ptr(big0), Arg::Ptr(big1)])?;
        lap(&mut self.timing, 5, c)?;
        c.sync()?;

        c.download(&self.eq, &mut eq)?;
        let n = (u32::from_le_bytes(eq[EQUI_NSOLS..EQUI_NSOLS + 4].try_into().unwrap()) as usize).min(MAX_SOLS);
        let mut raw = [[0u32; PROOF]; MAX_SOLS];
        if n > 0 {
            c.download(&self.sols, &mut raw)?;
        }
        Ok(raw[..n].to_vec())
    }

    /// Solve one nonce: the packed solutions (index lists with repeats, which the algorithm produces
    /// now and then and no node accepts, are dropped).
    pub fn solve(&mut self, header: &[u8; HEADER_LEN], nonce: u32) -> Result<Vec<Solution>, String> {
        let mut out = Vec::new();
        for s in self.solve_indices(header, nonce)? {
            let mut packed = [0u8; SOLUTION_LEN];
            if unsafe { mh_excc_compress(s.as_ptr(), packed.as_mut_ptr()) } == 1 {
                out.push(packed);
            }
        }
        Ok(out)
    }

    /// Solve `nonces` nonces of a fixed header and check every solution on the CPU. Returns
    /// (solutions found, solutions that failed the check).
    pub fn check_against_cpu(&mut self, nonces: u32) -> Result<(u32, u32), String> {
        let mut header = [0u8; HEADER_LEN];
        for (i, b) in header.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(7).wrapping_add(3);
        }
        let (mut found, mut bad) = (0, 0);
        for nonce in 0..nonces {
            header[140..144].copy_from_slice(&nonce.to_le_bytes());
            for s in self.solve_indices(&header, nonce)? {
                let mut packed = [0u8; SOLUTION_LEN];
                if unsafe { mh_excc_compress(s.as_ptr(), packed.as_mut_ptr()) } != 1 {
                    continue;
                }
                found += 1;
                if unsafe { mh_excc_verify(header.as_ptr(), s.as_ptr()) } != 0 {
                    bad += 1;
                }
            }
        }
        Ok((found, bad))
    }
}

/// Check 32 solution indices against a header on the CPU (tests).
pub fn verify_indices(header: &[u8; HEADER_LEN], sol: &[u32; PROOF]) -> bool {
    unsafe { mh_excc_verify(header.as_ptr(), sol.as_ptr()) == 0 }
}

/// Unpack the 100 solution bytes into their 32 indices (25 bits each).
pub fn unpack(sol: &Solution) -> [u32; PROOF] {
    let mut out = [0u32; PROOF];
    let (mut acc, mut bits, mut j) = (0u64, 0u32, 0usize);
    for &b in sol.iter() {
        acc = (acc << 8) | b as u64;
        bits += 8;
        if bits >= 25 {
            bits -= 25;
            out[j] = ((acc >> bits) & 0x1ff_ffff) as u32;
            j += 1;
        }
    }
    out
}

/// A packed solution checked against a header on the CPU.
pub fn verify(header: &[u8; HEADER_LEN], sol: &Solution) -> bool {
    verify_indices(header, &unpack(sol))
}

/// A packed solution checked against a Zcash-style header on the CPU.
pub fn verify_zcash(person: &[u8; 8], header: &[u8; ZHEADER_LEN], sol: &Solution) -> bool {
    unsafe { mh_eq1445_verify_p(person.as_ptr(), header.as_ptr(), ZHEADER_LEN as u32, unpack(sol).as_ptr()) == 0 }
}
