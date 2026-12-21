//! BC3Hash (BitcoinIII) on NVIDIA cards through CUDA: the same kernel as kernels/bc3.cl, compiled
//! ahead of time (tools/bc3gpu/make_cuda.py) with its big-number arithmetic written for the card's
//! widening multiply and add-with-carry instructions. Same interface as `gpu::bc3_cl::Bc3Gpu`.

use super::{Arg, Buffer, Context, Function};
use crate::gpu::bc3_tables::{pow256_rows, pow256_words, signed_ec_table, signed_ec_words};
use crate::gpu::bc3_cl::{ec_table_cached, pow256_table_cached, words, MAX_RESULTS, POW128, POW64};

const PTX_W16: &str = include_str!("../../kernels/bc3_w16.ptx");
const PTX_W12: &str = include_str!("../../kernels/bc3_w12.ptx");

/// The fast kernel (tools/bc3gpu/bc3_fast.cl), for Volta and newer cards. Each build has its table sizes
/// compiled in: (bits per curve digit, bits per power row, card memory it needs in GB, program). The power
/// table stays at 13 bits (5 MB, held in the card's cache): on an RTX 5060 Ti 13 bits gave 808 kH/s against
/// 708 kH/s for 20 bits. Bigger curve tables mean fewer point additions.
const FAST: [(u32, u32, u64, &str); 3] = [
    (20, 13, 4, include_str!("../../kernels/bc3_fast_20.ptx")), // 2.1 GB of tables
    (17, 13, 2, include_str!("../../kernels/bc3_fast_17.ptx")), // 280 MB
    (13, 13, 0, include_str!("../../kernels/bc3_fast_13.ptx")), // 26 MB
];
/// Nonces each thread of the fast kernel works on side by side (BATCH in make_cuda.py).
const FAST_BATCH: u32 = 8;
/// Registers per thread, as below: two blocks of 256 threads on each processor.
const FAST_REGISTERS: u32 = 112;

fn env_u32(name: &str, lo: u32, hi: u32) -> Option<u32> {
    std::env::var(name).ok().and_then(|v| v.parse::<u32>().ok()).filter(|v| (lo..=hi).contains(v))
}

/// Threads per block (MH_BC3_BLOCK overrides, for tuning).
fn block() -> u32 {
    static B: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *B.get_or_init(|| env_u32("MH_BC3_BLOCK", 32, 1024).unwrap_or(256))
}

pub struct Bc3Cuda {
    ctx: Context,
    search: Function,
    hash_test: Function,
    header: Buffer,
    target: Buffer,
    results: Buffer,
    /// pow64, pow128, pow256, curve points; the last two start one word in (see `with_window`)
    tables: [Buffer; 4],
    pub ec_window: u32,
    pub fp_window: u32,
    /// nonces per thread
    batch: u32,
    fast: bool,
    /// nonces that fill the card exactly once
    unit: usize,
}

impl Bc3Cuda {
    /// Open CUDA card `index` (the driver's numbering). `memory` is the card's memory in bytes.
    pub fn open(index: usize, memory: u64) -> Result<Bc3Cuda, String> {
        Self::open_with(index, memory, true)
    }

    /// `fast: false` skips the fast kernel (the caller's fallback when it fails its check on a card).
    pub fn open_with(index: usize, memory: u64, fast: bool) -> Result<Bc3Cuda, String> {
        let modern = super::devices().iter().any(|d| d.index == index && d.capability >= (7, 0));
        if fast && modern && std::env::var("MH_BC3_PLAIN").is_err() {
            // development: MH_BC3_FAST_PTX=file with MH_BC3_WINDOW, MH_BC3_FPWINDOW and MH_BC3_BATCH as it was built
            if let Some(ptx) = std::env::var("MH_BC3_FAST_PTX").ok().and_then(|p| std::fs::read_to_string(p).ok()) {
                let e = env_u32("MH_BC3_WINDOW", 9, 24).unwrap_or(20);
                return Self::open_fast(index, e, env_u32("MH_BC3_FPWINDOW", 9, 24).unwrap_or(e), env_u32("MH_BC3_BATCH", 1, 64).unwrap_or(FAST_BATCH), &ptx);
            }
            let mut last = String::new();
            for (e, f, gb, ptx) in FAST {
                // memory is reported a little under its nominal size
                if memory + (1 << 29) < gb << 30 { continue }
                match Self::open_fast(index, e, f, FAST_BATCH, ptx) {
                    Ok(g) => return Ok(g),
                    Err(e) => last = e, // not enough free memory, most likely: try smaller tables
                }
            }
            return Err(last);
        }
        Self::open_plain(index, memory)
    }

    fn open_fast(index: usize, ec_window: u32, fp_window: u32, batch: u32, ptx: &str) -> Result<Bc3Cuda, String> {
        let ctx = Context::new(index)?;
        let mk = |w: &[u64]| -> Result<Buffer, String> { let b = ctx.alloc(8 * w.len())?; ctx.upload(&b, w)?; Ok(b) };
        // take the memory first, so a card without room for these tables is found out at once
        let ec = ctx.alloc(8 * signed_ec_words(ec_window))?;
        let pw = ctx.alloc(8 * pow256_words(fp_window))?;
        let module = match env_u32("MH_BC3_MAXREG", 0, 255).unwrap_or(FAST_REGISTERS) {
            0 => ctx.module(ptx)?,
            r => ctx.module_max_registers(ptx, r.max(16))?,
        };
        let search = ctx.function(&module, "fast_search")?;
        let hash_test = ctx.function(&module, "fast_test")?;
        std::mem::forget(module); // lives as long as the context
        {
            // one card at a time: building the tables uses every processor core
            static BUILD: std::sync::Mutex<()> = std::sync::Mutex::new(());
            let _one = BUILD.lock().unwrap_or_else(|e| e.into_inner());
            signed_ec_table(ec_window, |at, w| ctx.upload_at(&ec, 8 * at, w))?;
            pow256_rows(fp_window, |at, w| ctx.upload_at(&pw, 8 * at, w))?;
        }
        let tables = [mk(&words(POW64))?, mk(&words(POW128))?, pw, ec];
        let (header, target, results) = (ctx.alloc(80)?, ctx.alloc(32)?, ctx.alloc(4 * (1 + MAX_RESULTS))?);
        // Threads that fit on each processor at once: 65536 registers, given out in eights to groups of
        // 32 threads, at most 32 groups. A launch is a whole number of such fills, so the card is never
        // left partly empty at the end of one.
        let regs = ctx.registers(search).div_ceil(8).max(1) * 8;
        let blocks = ((65536 / (32 * regs)).min(32) * 32 / block()).max(1);
        let unit = (super::processors(index) * blocks * block() * batch * env_u32("MH_BC3_FILL", 1, 64).unwrap_or(1)) as usize;
        Ok(Bc3Cuda { ctx, search, hash_test, header, target, results, tables, ec_window, fp_window, batch, fast: true, unit })
    }

    fn open_plain(index: usize, memory: u64) -> Result<Bc3Cuda, String> {
        let ctx = Context::new(index)?;
        // Table sizes, in bits of the number looked up per row: 16 (300 MB of tables) on cards with
        // 3 GB or more, otherwise 12 (25 MB). Measured on an RTX 5060 Ti: 16 gives 598 kH/s, 12 gives
        // 533 kH/s. MH_BC3_WINDOW=12 or 16 overrides.
        let roomy = memory >= (3u64 << 30);
        let mut ec_window = env_u32("MH_BC3_WINDOW", 12, 16).filter(|w| *w == 12 || *w == 16).unwrap_or(if roomy { 16 } else { 12 });
        let mut fp_window = ec_window;
        // MH_BC3_PTX: another build of the kernels (development). One built with -DWINDOW_FROM_TABLE
        // takes any sizes: MH_BC3_WINDOW (curve points) and MH_BC3_FPWINDOW (fixed-base powers), 8..=16.
        let alt = std::env::var("MH_BC3_PTX").ok().and_then(|p| std::fs::read_to_string(p).ok());
        if alt.is_some() {
            ec_window = env_u32("MH_BC3_WINDOW", 8, 16).unwrap_or(ec_window);
            fp_window = env_u32("MH_BC3_FPWINDOW", 8, 16).unwrap_or(ec_window);
        }
        let ptx = alt.as_deref().unwrap_or(if ec_window == 16 { PTX_W16 } else { PTX_W12 });
        // Registers per thread are capped so two blocks of 256 threads fit on each part of the card
        // at once: with more threads resident, one can compute while another waits for a table read.
        // Measured on an RTX 5060 Ti: 549 kH/s uncapped (152 registers), 615 kH/s capped at 112.
        // MH_BC3_MAXREG overrides; 0 leaves the choice to the driver.
        let module = match env_u32("MH_BC3_MAXREG", 0, 255).unwrap_or(112) {
            0 => ctx.module(ptx)?,
            r => ctx.module_max_registers(ptx, r.max(16))?,
        };
        let search = ctx.function(&module, "search")?;
        let hash_test = ctx.function(&module, "hash_test")?;
        // the module must outlive the functions; it lives as long as the context
        std::mem::forget(module);
        let mk = |w: &[u64]| -> Result<Buffer, String> {
            let b = ctx.alloc(8 * w.len())?;
            ctx.upload(&b, w)?;
            Ok(b)
        };
        // the kernel reads each table's window from the word before its first entry
        let with_window = |window: u32, t: &[u64]| -> Result<Buffer, String> {
            let mut v = Vec::with_capacity(t.len() + 1);
            v.push(window as u64);
            v.extend_from_slice(t);
            mk(&v)
        };
        let tables = [
            mk(&words(POW64))?,
            mk(&words(POW128))?,
            with_window(fp_window, &pow256_table_cached(fp_window))?,
            with_window(ec_window, &ec_table_cached(ec_window))?,
        ];
        let (header, target, results) = (ctx.alloc(80)?, ctx.alloc(32)?, ctx.alloc(4 * (1 + MAX_RESULTS))?);
        Ok(Bc3Cuda { ctx, search, hash_test, header, target, results, tables, ec_window, fp_window, batch: 1, fast: false, unit: 1024 })
    }

    /// How many nonces a search should be a multiple of.
    pub fn unit(&self) -> usize {
        self.unit
    }

    pub fn is_fast(&self) -> bool {
        self.fast
    }

    /// Registers the driver gave each thread of the search kernel.
    pub fn registers(&self) -> u32 {
        self.ctx.registers(self.search)
    }

    fn table_args(&self) -> [Arg; 4] {
        let t = &self.tables;
        // the plain kernel's tables start one word in
        let skip = if self.fast { 0 } else { 8 };
        [Arg::Ptr(t[0].ptr), Arg::Ptr(t[1].ptr), Arg::Ptr(t[2].ptr + skip), Arg::Ptr(t[3].ptr + skip)]
    }

    /// The 80-byte header; its last four bytes (the nonce) are filled in on the card.
    pub fn set_header(&mut self, header: &[u8; 80]) -> Result<(), String> {
        self.ctx.upload(&self.header, &header[..76])
    }

    /// Hash nonces from `start` (`count` of them, rounded up to whole blocks of threads); returns
    /// the nonces whose hash is at or below `target`.
    pub fn search(&mut self, start: u32, target: &[u64; 4], count: usize) -> Result<Vec<u32>, String> {
        self.ctx.upload(&self.results, &[0u32])?;
        self.ctx.upload(&self.target, target)?;
        let blocks = (count.max(1) as u64).div_ceil(block() as u64 * self.batch as u64).min(1 << 24) as u32;
        let [t0, t1, t2, t3] = self.table_args();
        self.ctx.launch(self.search, (blocks, 1), block(), &mut [
            Arg::Ptr(self.header.ptr), Arg::U32(start), Arg::Ptr(self.target.ptr), Arg::Ptr(self.results.ptr), Arg::U32(MAX_RESULTS as u32),
            t0, t1, t2, t3,
        ])?;
        let mut out = [0u32; 1 + MAX_RESULTS];
        self.ctx.download(&self.results, &mut out)?;
        let n = (out[0] as usize).min(MAX_RESULTS);
        Ok(out[1..1 + n].to_vec())
    }

    /// BC3Hash of each 80-byte header, computed on the card.
    pub fn hash_headers(&mut self, headers: &[[u8; 80]]) -> Result<Vec<[u8; 32]>, String> {
        let n = headers.len();
        // whole blocks of 32 threads: pad with zero headers
        let whole = 32 * self.batch as usize;
        let padded = n.div_ceil(whole) * whole;
        let mut flat: Vec<u8> = headers.iter().flat_map(|h| h.iter().copied()).collect();
        flat.resize(80 * padded, 0);
        let (inb, outb) = (self.ctx.alloc(flat.len())?, self.ctx.alloc(32 * padded)?);
        self.ctx.upload(&inb, &flat)?;
        let [t0, t1, t2, t3] = self.table_args();
        self.ctx.launch(self.hash_test, ((padded / whole) as u32, 1), 32, &mut [Arg::Ptr(inb.ptr), Arg::Ptr(outb.ptr), t0, t1, t2, t3])?;
        let mut out = vec![0u8; 32 * padded];
        self.ctx.download(&outb, &mut out)?;
        Ok(out.chunks_exact(32).take(n).map(|c| c.try_into().unwrap()).collect())
    }
}
