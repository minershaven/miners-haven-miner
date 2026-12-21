//! Epic Cash's RandomX: RandomX with Epic's own instruction frequencies, so its hashes differ from
//! Monero's and QRL's for the same input and key.
//!
//! Same interface as `rx`, over a separate build of EpicCash/randomx (native/randomx-epic, BSD-3)
//! whose symbols build.rs renames to `erx_*` so it can be linked next to the standard RandomX.

use std::ffi::c_void;
use std::os::raw::c_ulong;
use std::sync::Arc;

#[allow(non_camel_case_types)]
type randomx_flags = u32;

pub const FLAG_LARGE_PAGES: u32 = 1;
pub const FLAG_HARD_AES: u32 = 2;
pub const FLAG_FULL_MEM: u32 = 4;
pub const FLAG_JIT: u32 = 8;

unsafe extern "C" {
    #[link_name = "erx_randomx_get_flags"]
    fn randomx_get_flags() -> randomx_flags;
    #[link_name = "erx_randomx_alloc_cache"]
    fn randomx_alloc_cache(flags: randomx_flags) -> *mut c_void;
    #[link_name = "erx_randomx_init_cache"]
    fn randomx_init_cache(cache: *mut c_void, key: *const c_void, key_size: usize);
    #[link_name = "erx_randomx_release_cache"]
    fn randomx_release_cache(cache: *mut c_void);
    #[link_name = "erx_randomx_alloc_dataset"]
    fn randomx_alloc_dataset(flags: randomx_flags) -> *mut c_void;
    #[link_name = "erx_randomx_dataset_item_count"]
    fn randomx_dataset_item_count() -> c_ulong;
    #[link_name = "erx_randomx_init_dataset"]
    fn randomx_init_dataset(dataset: *mut c_void, cache: *mut c_void, start: c_ulong, count: c_ulong);
    #[link_name = "erx_randomx_release_dataset"]
    fn randomx_release_dataset(dataset: *mut c_void);
    #[link_name = "erx_randomx_create_vm"]
    fn randomx_create_vm(flags: randomx_flags, cache: *mut c_void, dataset: *mut c_void) -> *mut c_void;
    #[link_name = "erx_randomx_destroy_vm"]
    fn randomx_destroy_vm(vm: *mut c_void);
    #[link_name = "erx_randomx_calculate_hash"]
    fn randomx_calculate_hash(vm: *mut c_void, input: *const c_void, input_size: usize, output: *mut c_void);
}

/// Flags the CPU supports (JIT, hardware AES, Argon2 SIMD).
pub fn cpu_flags() -> u32 {
    unsafe { randomx_get_flags() }
}

/// RandomX cache (256 MB) for one seed. Read-only after init, so safe to share.
pub struct Cache {
    ptr: *mut c_void,
    pub large_pages: bool,
}
unsafe impl Send for Cache {}
unsafe impl Sync for Cache {}

impl Cache {
    pub fn new(flags: u32, seed: &[u8]) -> Option<Cache> {
        let lp_guard = crate::hugepages::LARGE_PAGE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut large_pages = crate::hugepages::large_pages_free(256 << 20);
        let mut ptr = if large_pages { unsafe { randomx_alloc_cache(flags | FLAG_LARGE_PAGES) } } else { std::ptr::null_mut() };
        drop(lp_guard);
        if ptr.is_null() {
            large_pages = false;
            ptr = unsafe { randomx_alloc_cache(flags) };
        }
        if ptr.is_null() {
            return None;
        }
        unsafe { randomx_init_cache(ptr, seed.as_ptr() as *const c_void, seed.len()) };
        Some(Cache { ptr, large_pages })
    }
}

impl Drop for Cache {
    fn drop(&mut self) {
        unsafe { randomx_release_cache(self.ptr) }
    }
}

/// The 2 GB RandomX dataset ("fast mode"), built from a cache on all threads. Read-only once built.
pub struct Dataset {
    ptr: *mut c_void,
    pub large_pages: bool,
}
unsafe impl Send for Dataset {}
unsafe impl Sync for Dataset {}

impl Dataset {
    pub fn new(cache: &Cache, init_threads: usize) -> Option<Dataset> {
        let lp_guard = crate::hugepages::LARGE_PAGE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut large_pages = crate::hugepages::large_pages_free((unsafe { randomx_dataset_item_count() } as usize) * 64);
        let mut ptr = if large_pages { unsafe { randomx_alloc_dataset(FLAG_LARGE_PAGES) } } else { std::ptr::null_mut() };
        drop(lp_guard);
        if ptr.is_null() {
            large_pages = false;
            ptr = unsafe { randomx_alloc_dataset(0) };
        }
        if ptr.is_null() {
            return None;
        }

        let items = unsafe { randomx_dataset_item_count() } as u64;
        let threads = init_threads.max(1) as u64;
        let per = items / threads;
        let cache_ptr = cache.ptr as usize;
        let ds_ptr = ptr as usize;

        std::thread::scope(|s| {
            for t in 0..threads {
                let start = t * per;
                let count = if t == threads - 1 { items - start } else { per };
                s.spawn(move || unsafe {
                    randomx_init_dataset(ds_ptr as *mut c_void, cache_ptr as *mut c_void, start as c_ulong, count as c_ulong);
                });
            }
        });

        Some(Dataset { ptr, large_pages })
    }
}

impl Drop for Dataset {
    fn drop(&mut self) {
        unsafe { randomx_release_dataset(self.ptr) }
    }
}

/// Everything a VM needs for one seed: the cache (light mode) or the dataset (fast mode).
pub struct Seed {
    pub seed: Vec<u8>,
    pub cache: Arc<Cache>,
    pub dataset: Option<Arc<Dataset>>,
}

/// One RandomX virtual machine. Not shareable: each mining thread owns its own.
pub struct Vm {
    ptr: *mut c_void,
    _seed: Arc<Seed>,
}
unsafe impl Send for Vm {}

impl Vm {
    pub fn new(flags: u32, seed: Arc<Seed>) -> Option<Vm> {
        let (vm_flags, cache, dataset) = match &seed.dataset {
            Some(ds) => (flags | FLAG_FULL_MEM, std::ptr::null_mut(), ds.ptr),
            None => (flags, seed.cache.ptr, std::ptr::null_mut()),
        };
        // the scratchpad (2 MB) and program buffers: large pages only when Windows has them free
        let lp_guard = crate::hugepages::LARGE_PAGE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut ptr = if crate::hugepages::large_pages_free((2 << 20) + (256 << 10)) { unsafe { randomx_create_vm(vm_flags | FLAG_LARGE_PAGES, cache, dataset) } } else { std::ptr::null_mut() };
        drop(lp_guard);
        if ptr.is_null() {
            ptr = unsafe { randomx_create_vm(vm_flags, cache, dataset) };
        }
        if ptr.is_null() {
            return None;
        }
        Some(Vm { ptr, _seed: seed })
    }

    #[inline]
    pub fn hash(&mut self, input: &[u8], out: &mut [u8; 32]) {
        unsafe {
            randomx_calculate_hash(self.ptr, input.as_ptr() as *const c_void, input.len(), out.as_mut_ptr() as *mut c_void)
        }
    }
}

impl Drop for Vm {
    fn drop(&mut self) {
        unsafe { randomx_destroy_vm(self.ptr) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Test vector from EpicCash/randomx-rust (src/lib.rs, test_verify): 128 zero bytes, zero key.
    #[test]
    fn epic_vector() {
        let flags = cpu_flags();
        let cache = Arc::new(Cache::new(flags, &[0u8; 32]).unwrap());
        let mut vm = Vm::new(flags, Arc::new(Seed { seed: vec![0; 32], cache, dataset: None })).unwrap();
        let mut out = [0u8; 32];
        vm.hash(&[0u8; 128], &mut out);
        assert_eq!(out, [58, 219, 87, 205, 58, 5, 219, 157, 210, 19, 148, 114, 219, 191, 100, 122,
            49, 51, 224, 67, 83, 184, 50, 73, 105, 255, 58, 230, 35, 20, 232, 244]);
    }
}
