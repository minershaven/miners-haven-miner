//! qhash (Qubitcoin) on the GPU, kernel in kernels/qhash.cl. The card hashes the 80-byte header
//! for a range of nonces; crate::qhash is the CPU reference every result is checked against.

use super::cl::GpuInfo;
use crate::qhash;
use opencl3::command_queue::CommandQueue;
use opencl3::context::Context;
use opencl3::device::Device;
use opencl3::kernel::{ExecuteKernel, Kernel};
use opencl3::memory::{Buffer, CL_MEM_READ_ONLY, CL_MEM_READ_WRITE};
use opencl3::program::Program;
use opencl3::types::{cl_device_id, cl_uint, cl_ulong, CL_BLOCKING};
use std::f64::consts::PI;
use std::ptr;

pub const MAX_RESULTS: usize = 31;

const KERNEL: &str = include_str!("../../kernels/qhash.cl");

const JOB_WORDS: usize = 13;

const H0: [u32; 8] = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];

const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

/// SHA-256 state after one 64-byte block.
fn sha256_block(state: &mut [u32; 8], block: &[u8]) {
    let mut w = [0u32; 64];
    for i in 0..16 {
        w[i] = u32::from_be_bytes(block[4 * i..4 * i + 4].try_into().unwrap());
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
    }
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for i in 0..64 {
        let t1 = h.wrapping_add(e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25)).wrapping_add((e & f) ^ (!e & g)).wrapping_add(K[i]).wrapping_add(w[i]);
        let t2 = (a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22)).wrapping_add((a & b) ^ (a & c) ^ (b & c));
        (h, g, f, e, d, c, b, a) = (g, f, e, d.wrapping_add(t1), c, b, a, t1.wrapping_add(t2));
    }
    for (s, v) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
        *s = s.wrapping_add(v);
    }
}

/// What the kernel gets per header: the SHA-256 state after the first 64 bytes, bytes 64..76 as
/// big-endian words, the angle offset and the zero-byte count that voids a hash, both from the block time.
pub fn job_words(header: &[u8; 80]) -> [u32; JOB_WORDS] {
    let mut state = H0;
    sha256_block(&mut state, &header[..64]);
    let ntime = u32::from_le_bytes(header[68..72].try_into().unwrap());
    let mut job = [0u32; JOB_WORDS];
    job[..8].copy_from_slice(&state);
    for i in 0..3 {
        job[8 + i] = u32::from_be_bytes(header[64 + 4 * i..68 + 4 * i].try_into().unwrap());
    }
    job[11] = (ntime >= qhash::ANGLE_OFFSET_TIME) as u32;
    job[12] = qhash::void_zeroes(ntime) as u32;
    job
}

/// The kernel source with its cos/sin tables (m pi / 16 for m = 0..31) in front.
fn source() -> String {
    let table = |f: fn(f64) -> f64| (0..32).map(|m| format!("{:?}", f(m as f64 * PI / 16.0))).collect::<Vec<_>>().join(", ");
    format!("#define MAX_RESULTS {MAX_RESULTS}\n#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n__constant double QC[32] = {{{}}};\n__constant double QS[32] = {{{}}};\n{KERNEL}", table(f64::cos), table(f64::sin))
}

/// The top 64 bits of a hash as a number (its last eight bytes, little-endian).
pub fn top64(h: &[u8; 32]) -> u64 {
    u64::from_le_bytes(h[24..].try_into().unwrap())
}

fn e<T: std::fmt::Display>(x: T) -> String {
    x.to_string()
}

pub struct QhashGpu {
    queue: CommandQueue,
    kernel: Kernel,
    _program: Program,
    job: Buffer<cl_uint>,
    results: Buffer<cl_uint>,
    debug: Option<Buffer<cl_uint>>,
    group: usize,
}

impl QhashGpu {
    pub fn open(info: &GpuInfo, debug_threads: usize) -> Result<QhashGpu, String> {
        let device = Device::new(info.id as cl_device_id);
        let context = Context::from_device(&device).map_err(e)?;
        #[allow(deprecated)]
        let queue = CommandQueue::create_default(&context, 0).map_err(e)?;
        let opts = format!("-cl-std=CL1.2 {}", if debug_threads > 0 { "-DDEBUG_OUT" } else { "" });
        let program = Program::create_and_build_from_source(&context, &source(), &opts).map_err(|l| format!("qhash kernel: {l}"))?;
        let kernel = Kernel::create(&program, "qhash_search").map_err(e)?;
        let job = unsafe { Buffer::<cl_uint>::create(&context, CL_MEM_READ_ONLY, JOB_WORDS, ptr::null_mut()).map_err(e)? };
        let results = unsafe { Buffer::<cl_uint>::create(&context, CL_MEM_READ_WRITE, 1 + MAX_RESULTS, ptr::null_mut()).map_err(e)? };
        let debug = if debug_threads > 0 {
            Some(unsafe { Buffer::<cl_uint>::create(&context, CL_MEM_READ_WRITE, debug_threads * 8, ptr::null_mut()).map_err(e)? })
        } else {
            None
        };
        let group = std::env::var("MH_QHASH_GROUP").ok().and_then(|v| v.parse().ok()).unwrap_or(256);
        Ok(QhashGpu { queue, kernel, _program: program, job, results, debug, group })
    }

    /// The 80-byte header; bytes 76..80 (the nonce) are filled in on the card.
    pub fn set_header(&mut self, header: &[u8; 80]) -> Result<(), String> {
        let job = job_words(header);
        unsafe { self.queue.enqueue_write_buffer(&mut self.job, CL_BLOCKING, 0, &job, &[]).map_err(e)? };
        Ok(())
    }

    /// Hash nonces start..start+count; returns the nonces whose top 64 hash bits are <= target.
    pub fn search(&mut self, start: u32, target: u64, count: usize) -> Result<Vec<u32>, String> {
        let zero = [0 as cl_uint; 1];
        unsafe { self.queue.enqueue_write_buffer(&mut self.results, CL_BLOCKING, 0, &zero, &[]).map_err(e)? };
        let global = count.div_ceil(self.group) * self.group;
        let (s, t): (cl_uint, cl_ulong) = (start, target);
        unsafe {
            let mut k = ExecuteKernel::new(&self.kernel);
            k.set_arg(&self.job).set_arg(&s).set_arg(&t).set_arg(&self.results);
            if let Some(d) = &self.debug {
                k.set_arg(d);
            }
            k.set_global_work_size(global).set_local_work_size(self.group).enqueue_nd_range(&self.queue).map_err(e)?;
        }
        let mut out = vec![0 as cl_uint; 1 + MAX_RESULTS];
        unsafe { self.queue.enqueue_read_buffer(&self.results, CL_BLOCKING, 0, &mut out, &[]).map_err(e)? };
        let n = (out[0] as usize).min(MAX_RESULTS);
        Ok(out[1..1 + n].to_vec())
    }

    fn read_debug(&self, n: usize) -> Vec<[u8; 32]> {
        let mut v = vec![0u32; n * 8];
        if let Some(d) = &self.debug {
            let _ = unsafe { self.queue.enqueue_read_buffer(d, CL_BLOCKING, 0, &mut v, &[]) };
        }
        v.chunks(8).map(|c| core::array::from_fn(|i| c[i / 4].to_be_bytes()[i % 4])).collect()
    }

    /// Compare `n` GPU hashes with the CPU under the rules mined today.
    pub fn self_check(info: &GpuInfo, n: usize) -> Result<(), String> {
        QhashGpu::open(info, n)?.check_at(1_800_000_000, n)
    }

    /// Compare `n` GPU hashes with the CPU for headers with this block time (which picks the rule set).
    fn check_at(&mut self, ntime: u32, n: usize) -> Result<(), String> {
        let mut hdr: [u8; 80] = core::array::from_fn(|i| (i * 53 + 7) as u8);
        hdr[68..72].copy_from_slice(&ntime.to_le_bytes());
        self.set_header(&hdr)?;
        let start = 0xffff_fff0u32.wrapping_sub(n as u32 / 2);
        self.search(start, 0, n)?;
        for (i, h) in self.read_debug(n).iter().enumerate() {
            hdr[76..].copy_from_slice(&start.wrapping_add(i as u32).to_le_bytes());
            if *h != qhash::hash(&hdr) {
                return Err(format!("qhash GPU hash differs from the CPU at item {i} (block time {ntime})"));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    fn first_device() -> Option<GpuInfo> {
        let ids = opencl3::device::get_all_devices(opencl3::device::CL_DEVICE_TYPE_ALL).ok()?;
        let id = *ids.first()?;
        let d = Device::new(id);
        Some(GpuInfo { index: 0, name: d.name().unwrap(), memory: 0, max_alloc: 0, id: id as usize, nvidia: false, pci_bus: None, nvidia_index: 0 })
    }

    #[test]
    fn midstate_is_sha256_of_the_first_block() {
        // finishing the hash from the job's state gives SHA-256 of the whole header
        let hdr: [u8; 80] = core::array::from_fn(|i| (i * 31 + 3) as u8);
        let job = job_words(&hdr);
        let mut state: [u32; 8] = job[..8].try_into().unwrap();
        let mut tail = [0u8; 64];
        tail[..16].copy_from_slice(&hdr[64..]);
        tail[16] = 0x80;
        tail[62..].copy_from_slice(&640u16.to_be_bytes());
        sha256_block(&mut state, &tail);
        let got: Vec<u8> = state.iter().flat_map(|w| w.to_be_bytes()).collect();
        assert_eq!(got, Sha256::digest(hdr).to_vec());
        assert_eq!(job[8], u32::from_be_bytes(hdr[64..68].try_into().unwrap()));
    }

    #[test]
    fn job_carries_the_rules_of_the_block_time() {
        let mut hdr = [0u8; 80];
        let rules = |t: u32, hdr: &mut [u8; 80]| { hdr[68..72].copy_from_slice(&t.to_le_bytes()); let j = job_words(hdr); (j[11], j[12]) };
        assert_eq!(rules(1_730_075_215, &mut hdr), (0, 0));
        assert_eq!(rules(1_753_105_444, &mut hdr), (0, 32));
        assert_eq!(rules(1_753_305_380, &mut hdr), (0, 24));
        assert_eq!(rules(1_754_220_531, &mut hdr), (0, 8));
        assert_eq!(rules(1_758_762_000, &mut hdr), (1, 8));
    }

    #[test]
    fn gpu_matches_cpu() {
        if let Some(info) = first_device() {
            QhashGpu::self_check(&info, 512).unwrap();
        }
    }

    /// The kernel also follows the chain's earlier rule sets: before any zero-byte rule, after each
    /// of the three, and (in gpu_matches_cpu) with the angle offset.
    #[test]
    fn gpu_matches_cpu_under_the_old_rules() {
        let Some(info) = first_device() else { return };
        let mut g = QhashGpu::open(&info, 512).unwrap();
        for ntime in [1_730_075_215u32, 1_753_200_000, 1_753_400_000, 1_755_000_000] {
            g.check_at(ntime, 512).unwrap();
        }
    }

    #[test]
    fn gpu_finds_shares() {
        let Some(info) = first_device() else { return };
        let mut g = QhashGpu::open(&info, 0).unwrap();
        let mut hdr = [7u8; 80];
        hdr[68..72].copy_from_slice(&1_800_000_000u32.to_le_bytes());
        g.set_header(&hdr).unwrap();
        let target = u64::MAX / 16;
        let found = g.search(1000, target, 512).unwrap();
        let mut expect = 0;
        for n in 1000u32..1512 {
            hdr[76..].copy_from_slice(&n.to_le_bytes());
            if top64(&qhash::hash(&hdr)) <= target {
                expect += 1;
                assert!(found.contains(&n), "nonce {n} missing");
            }
        }
        assert!(expect > 0);
        assert_eq!(found.len(), expect.min(MAX_RESULTS));
    }
}

#[cfg(test)]
mod speed {
    use super::*;

    /// cargo test --release qhash_speed -- --ignored --nocapture
    #[test]
    #[ignore]
    fn qhash_speed() {
        let ids = opencl3::device::get_all_devices(opencl3::device::CL_DEVICE_TYPE_ALL).unwrap();
        let d = Device::new(ids[0]);
        let info = GpuInfo { index: 0, name: d.name().unwrap(), memory: 0, max_alloc: 0, id: ids[0] as usize, nvidia: false, pci_bus: None, nvidia_index: 0 };
        let mut g = QhashGpu::open(&info, 0).unwrap();
        let mut hdr = [5u8; 80];
        hdr[68..72].copy_from_slice(&1_800_000_000u32.to_le_bytes());
        g.set_header(&hdr).unwrap();
        g.search(0, 0, 1 << 18).unwrap();
        let t = std::time::Instant::now();
        let n = 1usize << 21;
        g.search(1 << 20, 0, n).unwrap();
        println!("SPEED {:.2} MH/s on {}", n as f64 / t.elapsed().as_secs_f64() / 1e6, info.name);
    }
}
