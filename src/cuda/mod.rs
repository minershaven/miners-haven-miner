//! NVIDIA's CUDA driver interface, loaded at run time from the graphics driver itself
//! (`nvcuda.dll` / `libcuda.so.1`). Nothing from NVIDIA's toolkit is needed or shipped: kernels
//! are PTX text built ahead of time (see `kernels/`), which the driver compiles for the card.

pub mod bc3_gpu;
pub mod eq1927_gpu;
pub mod excc_gpu;
pub mod neb_gpu;
pub mod neb_fast_gpu;
pub mod pearl_gpu;
pub mod bench;
pub mod probe;
pub mod ptxbench;

use libloading::{Library, Symbol};
use std::ffi::{CString, c_char, c_int, c_uint, c_void};
use std::sync::OnceLock;

type Res = c_int;

struct Api {
    _lib: Library,
    init: unsafe extern "C" fn(c_uint) -> Res,
    device_count: unsafe extern "C" fn(*mut c_int) -> Res,
    device_get: unsafe extern "C" fn(*mut c_int, c_int) -> Res,
    device_name: unsafe extern "C" fn(*mut c_char, c_int, c_int) -> Res,
    device_mem: unsafe extern "C" fn(*mut usize, c_int) -> Res,
    device_attr: unsafe extern "C" fn(*mut c_int, c_int, c_int) -> Res,
    ctx_create: unsafe extern "C" fn(*mut *mut c_void, c_uint, c_int) -> Res,
    ctx_destroy: unsafe extern "C" fn(*mut c_void) -> Res,
    ctx_sync: unsafe extern "C" fn() -> Res,
    module_load: unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> Res,
    module_load_ex: unsafe extern "C" fn(*mut *mut c_void, *const c_void, c_uint, *mut c_int, *mut *mut c_void) -> Res,
    module_fn: unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const c_char) -> Res,
    func_attr: unsafe extern "C" fn(*mut c_int, c_int, *mut c_void) -> Res,
    mem_alloc: unsafe extern "C" fn(*mut u64, usize) -> Res,
    mem_free: unsafe extern "C" fn(u64) -> Res,
    h2d: unsafe extern "C" fn(u64, *const c_void, usize) -> Res,
    d2h: unsafe extern "C" fn(*mut c_void, u64, usize) -> Res,
    memset8: unsafe extern "C" fn(u64, u8, usize) -> Res,
    memset8_async: unsafe extern "C" fn(u64, u8, usize, *mut c_void) -> Res,
    launch: unsafe extern "C" fn(*mut c_void, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, *mut c_void, *mut *mut c_void, *mut *mut c_void) -> Res,
}

unsafe impl Send for Api {}
unsafe impl Sync for Api {}

fn api() -> Option<&'static Api> {
    static API: OnceLock<Option<Api>> = OnceLock::new();
    API.get_or_init(|| unsafe {
        let name = if cfg!(windows) { "nvcuda.dll" } else { "libcuda.so.1" };
        let lib = Library::new(name).ok()?;
        macro_rules! sym {
            ($n:literal) => {{
                let s: Symbol<_> = lib.get($n).ok()?;
                *s
            }};
        }
        let a = Api {
            init: sym!(b"cuInit\0"),
            device_count: sym!(b"cuDeviceGetCount\0"),
            device_get: sym!(b"cuDeviceGet\0"),
            device_name: sym!(b"cuDeviceGetName\0"),
            device_mem: sym!(b"cuDeviceTotalMem_v2\0"),
            device_attr: sym!(b"cuDeviceGetAttribute\0"),
            ctx_create: sym!(b"cuCtxCreate_v2\0"),
            ctx_destroy: sym!(b"cuCtxDestroy_v2\0"),
            ctx_sync: sym!(b"cuCtxSynchronize\0"),
            module_load: sym!(b"cuModuleLoadData\0"),
            module_load_ex: sym!(b"cuModuleLoadDataEx\0"),
            module_fn: sym!(b"cuModuleGetFunction\0"),
            func_attr: sym!(b"cuFuncGetAttribute\0"),
            mem_alloc: sym!(b"cuMemAlloc_v2\0"),
            mem_free: sym!(b"cuMemFree_v2\0"),
            h2d: sym!(b"cuMemcpyHtoD_v2\0"),
            d2h: sym!(b"cuMemcpyDtoH_v2\0"),
            memset8: sym!(b"cuMemsetD8_v2\0"),
            memset8_async: sym!(b"cuMemsetD8Async\0"),
            launch: sym!(b"cuLaunchKernel\0"),
            _lib: lib,
        };
        if (a.init)(0) != 0 {
            return None;
        }
        Some(a)
    })
    .as_ref()
}

fn check(what: &str, r: Res) -> Result<(), String> {
    if r == 0 { Ok(()) } else { Err(format!("{what} failed (CUDA error {r})")) }
}

#[derive(Clone, Debug)]
pub struct Device {
    pub index: usize,
    pub name: String,
    pub memory: u64,
    /// compute capability, e.g. (8, 9) for an RTX 40 card
    pub capability: (u32, u32),
    /// PCI bus number, to tell which card of the sensor and OpenCL listings this is
    pub pci_bus: Option<u32>,
}

/// The number of processors (streaming multiprocessors) on card `index`.
pub fn processors(index: usize) -> u32 {
    let Some(a) = api() else { return 1 };
    let (mut dev, mut n) = (0, 0);
    unsafe {
        if (a.device_get)(&mut dev, index as c_int) != 0 || (a.device_attr)(&mut n, 16, dev) != 0 { return 1 }
    }
    n.max(1) as u32
}

/// NVIDIA cards the driver exposes (empty when there is no NVIDIA driver).
pub fn devices() -> Vec<Device> {
    let Some(a) = api() else { return vec![] };
    let mut out = Vec::new();
    unsafe {
        let mut n = 0;
        if (a.device_count)(&mut n) != 0 {
            return out;
        }
        for i in 0..n {
            let mut dev = 0;
            if (a.device_get)(&mut dev, i) != 0 {
                continue;
            }
            let mut name = [0 as c_char; 128];
            (a.device_name)(name.as_mut_ptr(), 127, dev);
            let mut mem = 0usize;
            (a.device_mem)(&mut mem, dev);
            let (mut major, mut minor) = (0, 0);
            (a.device_attr)(&mut major, 75, dev);
            (a.device_attr)(&mut minor, 76, dev);
            let name = std::ffi::CStr::from_ptr(name.as_ptr()).to_string_lossy().trim().to_string();
            let mut bus = -1;
            let pci_bus = ((a.device_attr)(&mut bus, 33, dev) == 0 && bus >= 0).then_some(bus as u32);
            out.push(Device { index: i as usize, name, memory: mem as u64, capability: (major as u32, minor as u32), pci_bus });
        }
    }
    out
}

/// A CUDA context on one card. It belongs to the thread that created it.
pub struct Context {
    ctx: *mut c_void,
}

pub struct Module(*mut c_void);
#[derive(Clone, Copy)]
pub struct Function(*mut c_void);

/// Device memory, freed when dropped.
pub struct Buffer {
    pub ptr: u64,
    pub len: usize,
}

impl Drop for Buffer {
    fn drop(&mut self) {
        if let Some(a) = api() {
            unsafe { (a.mem_free)(self.ptr) };
        }
    }
}

impl Context {
    pub fn new(index: usize) -> Result<Context, String> {
        let a = api().ok_or("no NVIDIA CUDA driver found")?;
        unsafe {
            let mut dev = 0;
            check("cuDeviceGet", (a.device_get)(&mut dev, index as c_int))?;
            let mut ctx = std::ptr::null_mut();
            // 4 = CU_CTX_SCHED_BLOCKING_SYNC: sleep while the card works instead of spinning on a
            // processor core. Measured on Pearl: no speed lost. MH_CUDA_SPIN=1 restores spinning.
            let flags = if std::env::var("MH_CUDA_SPIN").is_ok() { 0 } else { 4 };
            check("cuCtxCreate", (a.ctx_create)(&mut ctx, flags, dev))?;
            Ok(Context { ctx })
        }
    }

    /// Load PTX text (the driver compiles it for this card).
    pub fn module(&self, ptx: &str) -> Result<Module, String> {
        let text = CString::new(ptx).map_err(|_| "PTX contains a NUL byte")?;
        let mut m = std::ptr::null_mut();
        check("loading the GPU program", unsafe { (api().unwrap().module_load)(&mut m, text.as_ptr() as *const c_void) })?;
        Ok(Module(m))
    }

    /// Load PTX text with a cap on the registers each thread may use. Fewer registers let more
    /// threads run at once on each part of the card; values that do not fit go to slower memory.
    pub fn module_max_registers(&self, ptx: &str, registers: u32) -> Result<Module, String> {
        let text = CString::new(ptx).map_err(|_| "PTX contains a NUL byte")?;
        let mut m = std::ptr::null_mut();
        // option 0 = CU_JIT_MAX_REGISTERS; its value travels in the pointer slot
        let mut opts = [0 as c_int];
        let mut vals = [registers as usize as *mut c_void];
        check("loading the GPU program", unsafe { (api().unwrap().module_load_ex)(&mut m, text.as_ptr() as *const c_void, 1, opts.as_mut_ptr(), vals.as_mut_ptr()) })?;
        Ok(Module(m))
    }

    pub fn function(&self, module: &Module, name: &str) -> Result<Function, String> {
        let n = CString::new(name).unwrap();
        let mut f = std::ptr::null_mut();
        check(&format!("finding kernel {name}"), unsafe { (api().unwrap().module_fn)(&mut f, module.0, n.as_ptr()) })?;
        Ok(Function(f))
    }

    /// Registers the driver gave each thread of a kernel (what limits how many run at once).
    pub fn registers(&self, f: Function) -> u32 {
        let mut n = 0;
        unsafe { (api().unwrap().func_attr)(&mut n, 4, f.0) };
        n as u32
    }

    pub fn alloc(&self, len: usize) -> Result<Buffer, String> {
        let mut ptr = 0u64;
        check(&format!("allocating {} MB on the GPU", len >> 20), unsafe { (api().unwrap().mem_alloc)(&mut ptr, len.max(1)) })?;
        Ok(Buffer { ptr, len })
    }

    pub fn upload<T: Copy>(&self, buf: &Buffer, data: &[T]) -> Result<(), String> {
        let bytes = std::mem::size_of_val(data);
        if bytes > buf.len {
            return Err("upload larger than the GPU buffer".into());
        }
        check("copying to the GPU", unsafe { (api().unwrap().h2d)(buf.ptr, data.as_ptr() as *const c_void, bytes) })
    }

    /// Copy to the GPU, `at` bytes into the buffer.
    pub fn upload_at<T: Copy>(&self, buf: &Buffer, at: usize, data: &[T]) -> Result<(), String> {
        let bytes = std::mem::size_of_val(data);
        if at + bytes > buf.len {
            return Err("upload larger than the GPU buffer".into());
        }
        check("copying to the GPU", unsafe { (api().unwrap().h2d)(buf.ptr + at as u64, data.as_ptr() as *const c_void, bytes) })
    }

    pub fn download<T: Copy>(&self, buf: &Buffer, out: &mut [T]) -> Result<(), String> {
        let bytes = std::mem::size_of_val(out);
        if bytes > buf.len {
            return Err("download larger than the GPU buffer".into());
        }
        check("copying from the GPU", unsafe { (api().unwrap().d2h)(out.as_mut_ptr() as *mut c_void, buf.ptr, bytes) })
    }

    pub fn zero(&self, buf: &Buffer) -> Result<(), String> {
        check("clearing a GPU buffer", unsafe { (api().unwrap().memset8)(buf.ptr, 0, buf.len) })
    }

    /// Run `f` over `grid` blocks of `block` threads and wait for it. Each argument is the raw
    /// bytes of one kernel parameter (a device pointer as u64, or a 32-bit value).
    pub fn launch(&self, f: Function, grid: (u32, u32), block: u32, args: &mut [Arg]) -> Result<(), String> {
        let mut ptrs: Vec<*mut c_void> = args.iter_mut().map(|a| a.as_ptr()).collect();
        let a = api().unwrap();
        unsafe {
            check("starting a GPU kernel", (a.launch)(f.0, grid.0, grid.1, 1, block, 1, 1, 0, std::ptr::null_mut(), ptrs.as_mut_ptr(), std::ptr::null_mut()))?;
            check("running a GPU kernel", (a.ctx_sync)())
        }
    }
}

impl Context {
    /// Queue `f` without waiting for it (kernels on one context run in the order they are queued).
    pub fn launch_async(&self, f: Function, grid: u32, block: u32, args: &mut [Arg]) -> Result<(), String> {
        let mut ptrs: Vec<*mut c_void> = args.iter_mut().map(|a| a.as_ptr()).collect();
        check("starting a GPU kernel", unsafe {
            (api().unwrap().launch)(f.0, grid, 1, 1, block, 1, 1, 0, std::ptr::null_mut(), ptrs.as_mut_ptr(), std::ptr::null_mut())
        })
    }

    /// As `launch_async`, for a kernel that takes `shared` bytes of dynamic shared memory per block.
    pub fn launch_async_shared(&self, f: Function, grid: u32, block: u32, shared: u32, args: &mut [Arg]) -> Result<(), String> {
        let mut ptrs: Vec<*mut c_void> = args.iter_mut().map(|a| a.as_ptr()).collect();
        check("starting a GPU kernel", unsafe {
            (api().unwrap().launch)(f.0, grid, 1, 1, block, 1, 1, shared, std::ptr::null_mut(), ptrs.as_mut_ptr(), std::ptr::null_mut())
        })
    }

    /// Queue clearing a buffer, in order with the kernels around it.
    pub fn zero_async(&self, buf: &Buffer) -> Result<(), String> {
        check("clearing a GPU buffer", unsafe { (api().unwrap().memset8_async)(buf.ptr, 0, buf.len, std::ptr::null_mut()) })
    }

    /// Wait for everything queued on this context.
    pub fn sync(&self) -> Result<(), String> {
        check("running a GPU kernel", unsafe { (api().unwrap().ctx_sync)() })
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        if let Some(a) = api() {
            unsafe { (a.ctx_destroy)(self.ctx) };
        }
    }
}

/// One kernel argument.
pub enum Arg {
    Ptr(u64),
    U32(u32),
}

impl Arg {
    fn as_ptr(&mut self) -> *mut c_void {
        match self {
            Arg::Ptr(p) => p as *mut u64 as *mut c_void,
            Arg::U32(v) => v as *mut u32 as *mut c_void,
        }
    }
}
