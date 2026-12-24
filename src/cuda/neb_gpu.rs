//! NEB (nebhash v2) on NVIDIA cards: attempts read from a table of per-sample gradients.
//!
//! The gradient of an attempt is the sum of the gradients of its 16 samples, and the gradient of a
//! sample depends on the model and that sample only. So for each model state the host evaluates every
//! sample of the dataset once (with the C reference of the NEB project) and uploads one row per
//! sample; an attempt on the card then reads 16 rows, adds them, clips the sum and hashes it. The
//! kernels are the NEB project's (kernels/neb_table.cu); this file is their host side, a port of the
//! host half of pow/gpu/nebhash2_table_cuda.cu and combined_cuda.cu. The miner checks every hit with
//! the reference before sending it (nebminer.rs).

use super::{Arg, Buffer, Context, Function};
use neb_pow::shares::{sample_grad, Arch, Dataset, Model};

const PTX: &str = include_str!("../../kernels/neb_table.ptx");
const TABLE_KERNEL: &str = "_Z16neb_table_kernelPKhjPK5TPlanPKjjS5_PjjjS6_";
const COMBINE_KERNEL: &str = "_Z18neb_combine_kernelPKjmjS0_jjS0_Pjj";
/// Threads of a block of the table kernel (THREADS in the kernel source): one block is one attempt.
const THREADS: u32 = 256;
/// Attempts per launch of the table kernel.
const CHUNK: u32 = 65536;
/// Hits kept per scan; the miner scans against the share target, so a scan has a few at most.
pub const MAX_HITS: usize = 1024;
const MAX_LAYERS: usize = 6;
pub const MAX_SLOTS: usize = neb_pow::shares::MAX_SLOTS;

const NARROW: i32 = 0;
const WIDE: i32 = 1;
const LINEAR: i32 = 2;

/// The layout of a row and of the shared memory of a block: `TPlan` of the kernel source.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Plan {
    nlayers: i32,
    kind: [i32; MAX_LAYERS],
    nw: [i32; MAX_LAYERS],
    cin: [i32; MAX_LAYERS],
    cout: [i32; MAX_LAYERS],
    at: [i32; MAX_LAYERS],
    sh_d: [i32; MAX_LAYERS],
    sh_in: [i32; MAX_LAYERS],
    row: i32,
    shared_words: i32,
}

impl Plan {
    /// The layout for an architecture. A convolution's entries take 16 bits when one sample cannot push
    /// an entry past them (at most `positions` products of two values up to 8), else 32.
    pub fn of(arch: Arch) -> Result<Plan, String> {
        let layers = arch.layers();
        if layers.is_empty() || layers.len() > MAX_LAYERS {
            return Err("the table kernel needs a v2 model".into());
        }
        let mut p = Plan { nlayers: layers.len() as i32, ..Plan::default() };
        let (mut at, mut sh) = (0usize, 0usize);
        for (i, l) in layers.iter().enumerate() {
            p.nw[i] = l.weights as i32;
            p.cin[i] = l.cin as i32;
            p.cout[i] = l.cout as i32;
            p.at[i] = at as i32;
            if l.linear {
                p.kind[i] = LINEAR;
                at += l.cout + l.cin;
                p.sh_d[i] = sh as i32;
                sh += 4 * l.cout;
                p.sh_in[i] = sh as i32;
                sh += 4 * l.cin;
            } else if l.positions * 64 <= i16::MAX as usize {
                p.kind[i] = NARROW;
                at += 2 * l.weights;
            } else {
                p.kind[i] = WIDE;
                at += 4 * l.weights;
            }
            at = (at + 3) & !3;
        }
        p.row = at as i32;
        p.shared_words = sh as i32;
        Ok(p)
    }

    pub fn row_bytes(&self) -> usize {
        self.row as usize
    }
}

/// The rows of one model state on one dataset, ready to upload.
pub struct Rows {
    pub plan: Plan,
    pub n: u32,
    pub weights_hash: [u8; 32],
    pub bytes: Vec<u8>,
}

fn fill(model: &Model, dataset: &dyn Dataset, plan: &Plan, first: u32, rows: &mut [u8]) -> Result<(), String> {
    let arch = model.arch();
    let layers = arch.layers();
    let mut x = vec![0u8; arch.nin()];
    let mut g = vec![0i32; arch.weights()];
    let mut fac = vec![0i8; arch.factor_bytes()];
    for (i, out) in rows.chunks_exact_mut(plan.row_bytes()).enumerate() {
        let label = dataset.sample(first + i as u32, &mut x);
        sample_grad(model, &x, label, &mut g, Some(&mut fac));
        let mut f = 0;
        for (l, layer) in layers.iter().enumerate() {
            let at = plan.at[l] as usize;
            let values = &g[layer.offset..][..layer.weights];
            match plan.kind[l] {
                LINEAR => {
                    let len = layer.cout + layer.cin;
                    for (b, &v) in out[at..at + len].iter_mut().zip(&fac[f..f + len]) {
                        *b = v as u8;
                    }
                    f += len;
                }
                WIDE => {
                    for (b, v) in out[at..at + 4 * layer.weights].chunks_exact_mut(4).zip(values) {
                        b.copy_from_slice(&v.to_le_bytes());
                    }
                }
                _ => {
                    for (b, &v) in out[at..at + 2 * layer.weights].chunks_exact_mut(2).zip(values) {
                        let v = i16::try_from(v).map_err(|_| "a gradient entry does not fit 16 bits".to_string())?;
                        b.copy_from_slice(&v.to_le_bytes());
                    }
                }
            }
        }
    }
    Ok(())
}

impl Rows {
    /// Evaluates every sample of `dataset` on `model` with `threads` threads of the processor.
    pub fn build(model: &Model, dataset: &dyn Dataset, threads: usize) -> Result<Rows, String> {
        let arch = model.arch();
        if dataset.arch() != arch {
            return Err("the model and the dataset are of different architectures".into());
        }
        let plan = Plan::of(arch)?;
        let n = dataset.n();
        let row = plan.row_bytes();
        let mut bytes = vec![0u8; row * n as usize];
        let chunk = (n as usize).div_ceil(threads.max(1)).max(1);
        let result: Result<(), String> = std::thread::scope(|scope| {
            let handles: Vec<_> = bytes
                .chunks_mut(row * chunk)
                .enumerate()
                .map(|(c, rows)| {
                    let plan = &plan;
                    scope.spawn(move || fill(model, dataset, plan, (c * chunk) as u32, rows))
                })
                .collect();
            handles.into_iter().try_for_each(|h| h.join().map_err(|_| "a table thread panicked".to_string())?)
        });
        result?;
        Ok(Rows { plan, n, weights_hash: model.weights_hash(), bytes })
    }
}

struct Slot {
    rows: Buffer,
    plan: Buffer,
    n: u32,
    shared_bytes: u32,
    weights_hash: [u8; 32],
}

/// One card. It belongs to the thread that opened it.
pub struct NebGpu {
    ctx: Context,
    table: Function,
    combine: Function,
    header: Buffer,
    bound: Buffer,
    hits: Buffer,
    digests: Buffer,
    slots: Vec<Slot>,
    /// Attempts a scan may cover.
    pub capacity: u32,
}

impl NebGpu {
    /// Opens CUDA card `index` (the driver's numbering) with room for scans of `capacity` attempts.
    pub fn open(index: usize, capacity: u32) -> Result<NebGpu, String> {
        if !super::devices().iter().any(|d| d.index == index && d.capability >= (7, 5)) {
            return Err("NEB needs an NVIDIA card of the RTX 20 series, GTX 16 series or newer".into());
        }
        let capacity = capacity.clamp(THREADS, 1 << 24);
        let ctx = Context::new(index)?;
        let module = ctx.module(PTX)?;
        let table = ctx.function(&module, TABLE_KERNEL)?;
        let combine = ctx.function(&module, COMBINE_KERNEL)?;
        let header = ctx.alloc(80)?;
        let bound = ctx.alloc(32)?;
        let hits = ctx.alloc(4 * (MAX_HITS + 1))?;
        let digests = ctx.alloc(MAX_SLOTS.min(4) * 32 * capacity as usize)?;
        std::mem::forget(module); // the functions live as long as the context
        Ok(NebGpu { ctx, table, combine, header, bound, hits, digests, slots: Vec::new(), capacity })
    }

    /// Slots the digest memory has room for.
    fn max_slots(&self) -> usize {
        self.digests.len / (32 * self.capacity as usize)
    }

    /// Uploads the tables of the models of a job, slot by slot. A slot that already holds the same model
    /// state is left alone.
    pub fn set_models(&mut self, rows: &[std::sync::Arc<Rows>]) -> Result<(), String> {
        if rows.is_empty() || rows.len() > self.max_slots() {
            return Err(format!("a job of {} models does not fit this build", rows.len()));
        }
        self.slots.truncate(rows.len());
        for (s, r) in rows.iter().enumerate() {
            if let Some(slot) = self.slots.get(s) {
                if slot.weights_hash == r.weights_hash && slot.n == r.n && slot.rows.len == r.bytes.len() {
                    continue;
                }
            }
            let reuse = self.slots.get(s).map(|slot| slot.rows.len == r.bytes.len()).unwrap_or(false);
            if !reuse {
                if s < self.slots.len() {
                    // free the old table before asking for the new one
                    self.slots.truncate(s);
                }
                let buf = self.ctx.alloc(r.bytes.len()).map_err(|e| format!("{e} (the table of a model takes {} MB of card memory)", r.bytes.len() >> 20))?;
                let plan = self.ctx.alloc(std::mem::size_of::<Plan>())?;
                self.slots.push(Slot { rows: buf, plan, n: r.n, shared_bytes: 0, weights_hash: [0; 32] });
            }
            let slot = &mut self.slots[s];
            self.ctx.upload(&slot.rows, &r.bytes)?;
            self.ctx.upload(&slot.plan, std::slice::from_ref(&r.plan))?;
            slot.n = r.n;
            slot.shared_bytes = 4 * r.plan.shared_words as u32;
            slot.weights_hash = r.weights_hash;
        }
        if self.slots.len() != rows.len() {
            return Err("the tables of a job were not all loaded".into());
        }
        Ok(())
    }

    /// The nonces `start .. start + count` of `header` (its own nonce field is ignored) whose ticket is
    /// not above `bound` (a 256-bit little-endian number), in no particular order. `count` may not pass
    /// `capacity`, nor `start + count` pass 2^32.
    pub fn scan(&self, header: &[u8; 80], start: u32, count: u32, bound: &[u8; 32]) -> Result<Vec<u32>, String> {
        if self.slots.is_empty() {
            return Err("no model loaded".into());
        }
        if count == 0 || count > self.capacity || start.checked_add(count - 1).is_none() {
            return Err("scan out of range".into());
        }
        let k = self.slots.len() as u32;
        self.ctx.upload(&self.header, &header[..])?;
        self.ctx.upload(&self.bound, &bound[..])?;
        self.ctx.upload_at(&self.hits, 0, &[0u32])?;
        let stride_words = 8 * self.capacity as u64;
        let mut done = 0u32;
        while done < count {
            let part = (count - done).min(CHUNK);
            for (s, slot) in self.slots.iter().enumerate() {
                let digests = if k == 1 { 0 } else { self.digests.ptr + 4 * (s as u64 * stride_words + 8 * done as u64) };
                self.ctx.launch_async_shared(self.table, part, THREADS, slot.shared_bytes, &mut [
                    Arg::Ptr(slot.rows.ptr), Arg::U32(slot.n), Arg::Ptr(slot.plan.ptr), Arg::Ptr(self.header.ptr), Arg::U32(start + done),
                    Arg::Ptr(self.bound.ptr), Arg::Ptr(self.hits.ptr), Arg::U32(MAX_HITS as u32), Arg::U32(s as u32), Arg::Ptr(digests),
                ])?;
            }
            done += part;
        }
        if k > 1 {
            self.ctx.launch_async(self.combine, count.div_ceil(THREADS), THREADS, &mut [
                Arg::Ptr(self.digests.ptr), Arg::Ptr(stride_words), Arg::U32(k), Arg::Ptr(self.header.ptr), Arg::U32(start), Arg::U32(count),
                Arg::Ptr(self.bound.ptr), Arg::Ptr(self.hits.ptr), Arg::U32(MAX_HITS as u32),
            ])?;
        }
        self.ctx.sync()?;
        let mut found = [0u32; MAX_HITS + 1];
        self.ctx.download(&self.hits, &mut found)?;
        let n = (found[0] as usize).min(MAX_HITS);
        Ok(found[1..1 + n].to_vec())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_matches_the_kernel_struct() {
        // TPlan: 1 + 7 * 6 + 2 ints
        assert_eq!(std::mem::size_of::<Plan>(), 4 * 45);
        for arch in [Arch::Kep1, Arch::Ret2] {
            let p = Plan::of(arch).unwrap();
            assert!(p.row > 0 && p.row % 4 == 0);
            assert_eq!(p.nlayers as usize, arch.layers().len());
        }
        assert!(Plan::of(Arch::V1).is_err());
    }
}
