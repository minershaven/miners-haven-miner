//! VerusHash 2.2 / 2.3 (Verus, VRSC) through the native code in native/verushash. Blocks with
//! solution version 9 and up (Verus v1.3.0, from Dec 4 2026) use 2.3.

use std::sync::Once;

unsafe extern "C" {
    fn mhv_init();
    fn mhv_optimized() -> i32;
    fn mhv_new(solution_version: i32) -> *mut std::ffi::c_void;
    fn mhv_free(c: *mut std::ffi::c_void);
    fn mhv_prefix(c: *mut std::ffi::c_void, data: *const u8, len: usize);
    fn mhv_tail(c: *mut std::ffi::c_void, tail: *const u8, len: usize, out: *mut u8);
    fn mhv_full(c: *mut std::ffi::c_void, data: *const u8, len: usize, out: *mut u8);
}

static INIT: Once = Once::new();

/// Selects the AES-NI or the portable Haraka, once.
pub fn init() {
    INIT.call_once(|| unsafe { mhv_init() });
}

/// True when the CPU has AES-NI, PCLMUL and AVX (the fast path).
pub fn optimized() -> bool {
    init();
    unsafe { mhv_optimized() != 0 }
}

/// One hasher per thread (its clhash key is thread-local): hash a fixed prefix once with
/// [`Hasher::prefix`], then each attempt with [`Hasher::tail`].
pub struct Hasher(*mut std::ffi::c_void);

impl Hasher {
    /// `solution_version` is the block's solution version (9+ = VerusHash 2.3, below = 2.2).
    pub fn new(solution_version: u32) -> Option<Hasher> {
        init();
        let p = unsafe { mhv_new(solution_version.min(i32::MAX as u32) as i32) };
        if p.is_null() { None } else { Some(Hasher(p)) }
    }
    pub fn prefix(&mut self, data: &[u8]) {
        unsafe { mhv_prefix(self.0, data.as_ptr(), data.len()) }
    }
    pub fn tail(&mut self, tail: &[u8]) -> [u8; 32] {
        let mut out = [0u8; 32];
        unsafe { mhv_tail(self.0, tail.as_ptr(), tail.len(), out.as_mut_ptr()) };
        out
    }
    pub fn full(&mut self, data: &[u8]) -> [u8; 32] {
        let mut out = [0u8; 32];
        unsafe { mhv_full(self.0, data.as_ptr(), data.len(), out.as_mut_ptr()) };
        out
    }
}

impl Drop for Hasher {
    fn drop(&mut self) {
        unsafe { mhv_free(self.0) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_then_tail_equals_whole_input() {
        let mut h = Hasher::new(4).unwrap();
        let data: Vec<u8> = (0..1487u32).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8).collect();
        let whole = h.full(&data);
        for split in [1472usize, 1440, 1000, 64, 32, 31, 0] {
            h.prefix(&data[..split]);
            assert_eq!(h.tail(&data[split..]), whole, "split at {split}");
        }
        // the state is restored for every tail, not consumed
        h.prefix(&data[..1472]);
        let a = h.tail(&data[1472..]);
        let b = h.tail(&data[1472..]);
        assert_eq!(a, b);
        assert_eq!(a, whole);
    }
}

#[cfg(test)]
mod pool_vectors {
    use super::*;

    /// Hashes made by the pool's own libverushash (Miningcore on EU) for post-PBaaS inputs; the
    /// miner hashes the pre-cleared input with the prefix state and the 15-byte tail.
    #[test]
    fn matches_the_pool_library() {
        let v: serde_json::Value = serde_json::from_str(include_str!("../tests/verus_pool_vectors.json")).unwrap();
        let mut h = Hasher::new(7).unwrap();
        for (i, c) in v.as_array().unwrap().iter().enumerate() {
            let input = hex::decode(c["miner_input"].as_str().unwrap()).unwrap();
            let want = c["pool_hash"].as_str().unwrap();
            assert_eq!(input.len(), 1487);
            h.prefix(&input[..1472]);
            assert_eq!(hex::encode(h.tail(&input[1472..])), want, "case {i}");
        }
    }
}

#[cfg(test)]
mod v23_vectors {
    use super::*;

    /// Mainnet blocks mined after the Dec 4 2026 VerusHash 2.3 fork (solution version 9). The
    /// input is the header with non-canonical PBaaS data cleared, as the pool hashes it; the
    /// result must be the real block hash. VerusHash 2.2 must not match.
    #[test]
    fn matches_mainnet_blocks_after_the_fork() {
        let v: serde_json::Value = serde_json::from_str(include_str!("../tests/verus23_block_vectors.json")).unwrap();
        let mut h23 = Hasher::new(9).unwrap();
        let mut h22 = Hasher::new(4).unwrap();
        for c in v.as_array().unwrap() {
            let input = hex::decode(c["miner_input"].as_str().unwrap()).unwrap();
            let want = c["pool_hash"].as_str().unwrap();
            let height = c["height"].as_u64().unwrap();
            h23.prefix(&input[..1472]);
            assert_eq!(hex::encode(h23.tail(&input[1472..])), want, "block {height}");
            assert_eq!(hex::encode(h23.full(&input)), want, "block {height} (whole)");
            assert_ne!(hex::encode(h22.full(&input)), want, "block {height} must not match 2.2");
        }
    }
}
