//! BC3Hash (BitcoinIII) on the GPU, kernel in kernels/bc3.cl. The card hashes the 80-byte header for
//! a range of nonces and reports the ones at or below the share target; every reported nonce is
//! hashed again on the CPU with the node's own code before it goes to the pool.

use super::cl::GpuInfo;
use opencl3::command_queue::CommandQueue;
use opencl3::context::Context;
use opencl3::device::Device;
use opencl3::kernel::{ExecuteKernel, Kernel};
use opencl3::memory::{Buffer, CL_MEM_READ_ONLY, CL_MEM_READ_WRITE};
use opencl3::program::Program;
use opencl3::types::{cl_device_id, cl_uchar, cl_uint, cl_ulong, CL_BLOCKING};
use std::ptr;

pub const MAX_RESULTS: usize = 31;

const KERNEL: &str = include_str!("../../kernels/bc3.cl");
/// The node's lookup tables, as 64-bit little-endian words (tools/bc3gpu/gen_tables.py).
const POW64: &[u8] = include_bytes!("../../assets/bc3/pow64.bin");
const POW128: &[u8] = include_bytes!("../../assets/bc3/pow128.bin");
const POW256: &[u8] = include_bytes!("../../assets/bc3/pow256.bin");

fn e<T: std::fmt::Display>(x: T) -> String {
    x.to_string()
}

fn words(b: &[u8]) -> Vec<u64> {
    b.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect()
}

/// The share target for a pool difficulty, as four 64-bit limbs, least significant first:
/// 0xffff * 2^208 / difficulty (difficulty 1 is Bitcoin's). Rounded up a little; the CPU check decides.
pub fn target_limbs(diff: f64) -> [u64; 4] {
    if !(diff > 0.0) || !diff.is_finite() {
        return [u64::MAX; 4];
    }
    // value = 65535.5 / diff * 2^208 = m * 2^e with a 53-bit m
    let v = 65535.5 / diff;
    let bits = v.to_bits();
    let exp = ((bits >> 52) & 0x7ff) as i64;
    if exp == 0 {
        return [0; 4];
    }
    let mant = (bits & ((1u64 << 52) - 1)) | (1u64 << 52);
    let shift = exp - 1075 + 208; // v = mant * 2^(exp - 1075)
    if shift >= 256 - 53 {
        return [u64::MAX; 4];
    }
    let mut t = [0u64; 4];
    if shift < 0 {
        let s = (-shift) as u32;
        if s < 64 { t[0] = mant >> s; }
        return t;
    }
    let (limb, off) = ((shift / 64) as usize, (shift % 64) as u32);
    t[limb] = mant << off;
    if off > 11 && limb + 1 < 4 {
        t[limb + 1] = mant >> (64 - off);
    }
    t
}

/// The curve table for a window, built once per run and shared by all cards.
fn ec_table_cached(window: u32) -> std::sync::Arc<Vec<u64>> {
    static CACHE: std::sync::Mutex<Vec<(u32, std::sync::Arc<Vec<u64>>)>> = std::sync::Mutex::new(Vec::new());
    let mut c = CACHE.lock().unwrap();
    if let Some((_, t)) = c.iter().find(|(w, _)| *w == window) {
        return t.clone();
    }
    let t = std::sync::Arc::new(super::bc3_tables::ec_table(window));
    c.push((window, t.clone()));
    t
}

fn pow256_table_cached() -> std::sync::Arc<Vec<u64>> {
    static CACHE: std::sync::OnceLock<std::sync::Arc<Vec<u64>>> = std::sync::OnceLock::new();
    CACHE.get_or_init(|| std::sync::Arc::new(super::bc3_tables::pow256_table(16))).clone()
}

pub struct Bc3Gpu {
    queue: CommandQueue,
    search: Kernel,
    hash_test: Kernel,
    context: Context,
    _program: Program,
    header: Buffer<cl_uchar>,
    target: Buffer<cl_ulong>,
    results: Buffer<cl_uint>,
    tables: [Buffer<cl_ulong>; 4],
}

impl Bc3Gpu {
    pub fn open(info: &GpuInfo) -> Result<Bc3Gpu, String> {
        let device = Device::new(info.id as cl_device_id);
        let context = Context::from_device(&device).map_err(e)?;
        #[allow(deprecated)]
        let queue = CommandQueue::create_default(&context, 0).map_err(e)?;
        // Curve tables: 16 bits of the scalar per row (268 MB) when the card has room, otherwise 12 (23 MB).
        // MH_BC3_WINDOW overrides (8..=16).
        let window = std::env::var("MH_BC3_WINDOW").ok().and_then(|v| v.parse::<u32>().ok()).filter(|w| (8..=16).contains(w))
            .unwrap_or(if info.memory >= (3u64 << 30) && info.max_alloc >= (300u64 << 20) { 16 } else { 12 });
        // MH_BC3_CLOPTS: extra compiler options, e.g. -DPOW_WINDOW or -DNO_SQR (kernel variants to compare on a card)
        // the same room decides the fixed-base power table: 16-bit rows (34 MB) or the 8-bit ones built in
        let fp_window: u32 = if window >= 16 { 16 } else { 8 };
        // Straight-line powers (4-bit sliding window) and the branch-free inverse measured fastest on an
        // RTX 5060 Ti; MH_BC3_CLOPTS replaces these two switches when it is set.
        let variant = std::env::var("MH_BC3_CLOPTS").unwrap_or_else(|_| "-DPOW_GEN=4 -DSAFEGCD_INV".into());
        let opts = format!("-cl-std=CL1.2 -DEC_WINDOW={window} -DFP_WINDOW={fp_window} {variant}");
        // MH_BC3_KERNEL: kernel source from a file instead of the built-in one (development)
        let from_file = std::env::var("MH_BC3_KERNEL").ok().and_then(|p| std::fs::read_to_string(p).ok());
        let source = from_file.as_deref().unwrap_or(KERNEL);
        let program = Program::create_and_build_from_source(&context, source, opts.trim()).map_err(|l| format!("BC3Hash kernel: {l}"))?;
        let search = Kernel::create(&program, "search").map_err(e)?;
        let hash_test = Kernel::create(&program, "hash_test").map_err(e)?;
        let header = unsafe { Buffer::<cl_uchar>::create(&context, CL_MEM_READ_ONLY, 76, ptr::null_mut()).map_err(e)? };
        let target = unsafe { Buffer::<cl_ulong>::create(&context, CL_MEM_READ_ONLY, 4, ptr::null_mut()).map_err(e)? };
        let results = unsafe { Buffer::<cl_uint>::create(&context, CL_MEM_READ_WRITE, 1 + MAX_RESULTS, ptr::null_mut()).map_err(e)? };
        let mk = |bytes: &[u8]| -> Result<Buffer<cl_ulong>, String> {
            let w = words(bytes);
            let mut b = unsafe { Buffer::<cl_ulong>::create(&context, CL_MEM_READ_ONLY, w.len(), ptr::null_mut()).map_err(e)? };
            unsafe { queue.enqueue_write_buffer(&mut b, CL_BLOCKING, 0, &w, &[]).map_err(e)? };
            Ok(b)
        };
        let ec = ec_table_cached(window);
        let mut ecb = unsafe { Buffer::<cl_ulong>::create(&context, CL_MEM_READ_ONLY, ec.len(), ptr::null_mut()).map_err(e)? };
        unsafe { queue.enqueue_write_buffer(&mut ecb, CL_BLOCKING, 0, &ec, &[]).map_err(e)? };
        let p256 = if fp_window == 16 {
            let t = pow256_table_cached();
            let mut b = unsafe { Buffer::<cl_ulong>::create(&context, CL_MEM_READ_ONLY, t.len(), ptr::null_mut()).map_err(e)? };
            unsafe { queue.enqueue_write_buffer(&mut b, CL_BLOCKING, 0, &t, &[]).map_err(e)? };
            b
        } else {
            mk(POW256)?
        };
        let tables = [mk(POW64)?, mk(POW128)?, p256, ecb];
        Ok(Bc3Gpu { queue, search, hash_test, context, _program: program, header, target, results, tables })
    }

    /// The 80-byte header; its last four bytes (the nonce) are filled in on the card.
    pub fn set_header(&mut self, header: &[u8; 80]) -> Result<(), String> {
        unsafe { self.queue.enqueue_write_buffer(&mut self.header, CL_BLOCKING, 0, &header[..76], &[]).map_err(e)? };
        Ok(())
    }

    /// Hash nonces start..start+count; returns the nonces whose hash is at or below `target`.
    pub fn search(&mut self, start: u32, target: &[u64; 4], count: usize) -> Result<Vec<u32>, String> {
        let zero = [0 as cl_uint; 1];
        unsafe {
            self.queue.enqueue_write_buffer(&mut self.results, CL_BLOCKING, 0, &zero, &[]).map_err(e)?;
            self.queue.enqueue_write_buffer(&mut self.target, CL_BLOCKING, 0, target, &[]).map_err(e)?;
        }
        let (s, m): (cl_uint, cl_uint) = (start, MAX_RESULTS as cl_uint);
        unsafe {
            ExecuteKernel::new(&self.search)
                .set_arg(&self.header).set_arg(&s).set_arg(&self.target).set_arg(&self.results).set_arg(&m)
                .set_arg(&self.tables[0]).set_arg(&self.tables[1]).set_arg(&self.tables[2]).set_arg(&self.tables[3])
                .set_global_work_size(count.max(1))
                .enqueue_nd_range(&self.queue).map_err(e)?;
        }
        let mut out = vec![0 as cl_uint; 1 + MAX_RESULTS];
        unsafe { self.queue.enqueue_read_buffer(&self.results, CL_BLOCKING, 0, &mut out, &[]).map_err(e)? };
        let n = (out[0] as usize).min(MAX_RESULTS);
        Ok(out[1..1 + n].to_vec())
    }

    /// BC3Hash of each 80-byte header, computed on the card.
    pub fn hash_headers(&mut self, headers: &[[u8; 80]]) -> Result<Vec<[u8; 32]>, String> {
        let n = headers.len();
        let flat: Vec<u8> = headers.iter().flat_map(|h| h.iter().copied()).collect();
        let mut inb = unsafe { Buffer::<cl_uchar>::create(&self.context, CL_MEM_READ_ONLY, flat.len(), ptr::null_mut()).map_err(e)? };
        let outb = unsafe { Buffer::<cl_uchar>::create(&self.context, CL_MEM_READ_WRITE, 32 * n, ptr::null_mut()).map_err(e)? };
        unsafe {
            self.queue.enqueue_write_buffer(&mut inb, CL_BLOCKING, 0, &flat, &[]).map_err(e)?;
            ExecuteKernel::new(&self.hash_test)
                .set_arg(&inb).set_arg(&outb)
                .set_arg(&self.tables[0]).set_arg(&self.tables[1]).set_arg(&self.tables[2]).set_arg(&self.tables[3])
                .set_global_work_size(n)
                .enqueue_nd_range(&self.queue).map_err(e)?;
        }
        let mut out = vec![0u8; 32 * n];
        unsafe { self.queue.enqueue_read_buffer(&outb, CL_BLOCKING, 0, &mut out, &[]).map_err(e)? };
        Ok(out.chunks_exact(32).map(|c| c.try_into().unwrap()).collect())
    }

    /// Compare `n` GPU hashes (real blocks first, then varied headers) with the CPU.
    pub fn self_check(&mut self, n: usize) -> Result<(), String> {
        if !crate::bc3::ready() {
            return Err("the CPU BC3Hash self-test failed".into());
        }
        let mut headers: Vec<[u8; 80]> = crate::bc3::SELFTEST_BLOCKS.iter().map(|(_, _, h)| hex::decode(h).unwrap().try_into().unwrap()).collect();
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        while headers.len() < n.max(headers.len()) {
            let mut h = [0u8; 80];
            for b in h.iter_mut() {
                x ^= x << 13; x ^= x >> 7; x ^= x << 17;
                *b = x as u8;
            }
            headers.push(h);
        }
        let got = self.hash_headers(&headers)?;
        for (i, (h, g)) in headers.iter().zip(got.iter()).enumerate() {
            if *g != crate::bc3::hash(h) {
                return Err(format!("BC3Hash GPU hash differs from the CPU at item {i}"));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn target_for_difficulty_one() {
        // 0x00000000ffff0000...: 0xffff at bits 208..223
        let t = target_limbs(1.0);
        assert_eq!(t[3] >> 16, 0xffff);
        assert_eq!(t[3] >> 32, 0);
        // a lower difficulty gives a larger target, in proportion
        let t2 = target_limbs(0.5);
        assert_eq!(t2[3] >> 17, 0xffff);
        let tiny = target_limbs(2e-5);
        assert!(tiny[3] > t[3] * 40_000);
        assert_eq!(target_limbs(0.0), [u64::MAX; 4]);
    }

    fn first_device() -> Option<GpuInfo> {
        let ids = opencl3::device::get_all_devices(opencl3::device::CL_DEVICE_TYPE_ALL).ok()?;
        let id = *ids.first()?;
        let d = Device::new(id);
        Some(GpuInfo { index: 0, name: d.name().unwrap(), memory: 0, max_alloc: 0, id: id as usize, nvidia: false, pci_bus: None, nvidia_index: 0 })
    }

    /// Needs an OpenCL device (PoCL is enough): the kernel must match the node code and find a
    /// real block's nonce.
    #[test]
    #[ignore]
    fn gpu_matches_the_node_and_finds_a_real_nonce() {
        let Some(info) = first_device() else { return };
        let mut g = Bc3Gpu::open(&info).unwrap();
        g.self_check(12).unwrap();
        let (_, _, hex_header) = crate::bc3::SELFTEST_BLOCKS[4];
        let header: [u8; 80] = hex::decode(hex_header).unwrap().try_into().unwrap();
        let nonce = u32::from_le_bytes(header[76..].try_into().unwrap());
        g.set_header(&header).unwrap();
        // network difficulty was about 8.1 at that block
        let found = g.search(nonce.wrapping_sub(20), &target_limbs(8.0), 48).unwrap();
        assert_eq!(found, vec![nonce]);
    }
}
