//! NEB on NVIDIA cards, "screen and look up": host side of kernels/neb_fast.cu.
//!
//! The digest of an attempt on a model slot depends only on which of its 16 samples have a non-zero gradient
//! ("live"). `Tables` holds, for one model state, the live samples as sparse rows and the digests of the attempts
//! with no or one live sample (built on the processor); the card builds the digests of the pairs and then
//! screens nonces: an attempt with at most two live samples in every slot is evaluated by lookup, the others are
//! skipped. The miner checks every hit with the reference before sending it (nebminer.rs).

use super::{Arg, Buffer, Context, Function};
use neb_pow::shares::{sample_grad, Dataset, Model};

const PTX: &str = include_str!("../../kernels/neb_fast.ptx");
const SCREEN_KERNEL: &str = "_Z17neb_screen_kernelPKjjjjPK4SlotS0_PjjS4_";
const PAIR_KERNEL: &str = "_Z15neb_pair_kernelPKjPKtPKiS0_PKhS0_PjPijjj";
pub const MAX_HITS: usize = 4096;
const THREADS: u32 = 256;
/// Pair rows built per launch (each needs a scratch of one gradient).
const PAIR_BATCH: u32 = 256;
/// Most pairs of a slot for which a pair table is built (32 bytes each).
const MAX_PAIRS: usize = 40_000_000;
const DEAD: u16 = 0xFFFF;

/// One model state on one dataset, prepared on the processor.
pub struct Tables {
    pub n: u32,
    pub weights: u32,
    pub weights_hash: [u8; 32],
    /// Per sample: its position among the live samples, or 0xFFFF.
    pub live_of: Vec<u16>,
    pub live: usize,
    /// 8 words per live sample, then the digest with no live sample.
    pub single: Vec<u32>,
    pub row_off: Vec<u32>,
    pub ent_idx: Vec<u16>,
    pub ent_val: Vec<i32>,
    /// Per gradient entry: its constant f + 7919 * (layer + 1) and its lane f & 7, f counted inside the layer.
    pub cst: Vec<u32>,
    pub lane: Vec<u8>,
}

fn clipu(v: i32) -> u32 {
    v.clamp(-256, 256) as u32
}

impl Tables {
    pub fn build(model: &Model, ds: &dyn Dataset, threads: usize) -> Result<Tables, String> {
        let arch = model.arch();
        if ds.arch() != arch {
            return Err("the model and the dataset are of different architectures".into());
        }
        let layers = arch.layers();
        let (n, nw) = (ds.n() as usize, arch.weights());
        if layers.is_empty() || nw > 65536 {
            return Err("the lookup kernel needs a v2 model".into());
        }
        let mut cst = vec![0u32; nw];
        let mut lane = vec![0u8; nw];
        let mut base = [0u32; 8];
        for (l, layer) in layers.iter().enumerate() {
            for f in 0..layer.weights {
                let c = (f as u32).wrapping_add(7919u32.wrapping_mul(l as u32 + 1));
                cst[layer.offset + f] = c;
                lane[layer.offset + f] = (f & 7) as u8;
                base[f & 7] = base[f & 7].wrapping_add(c);
            }
        }
        // the non-zero entries of every sample's gradient, in sample order
        let chunk = n.div_ceil(threads.max(1)).max(1);
        let parts: Vec<Vec<Vec<(u16, i32)>>> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..n).step_by(chunk).map(|first| {
                scope.spawn(move || {
                    let mut x = vec![0u8; arch.nin()];
                    let mut g = vec![0i32; nw];
                    (first..(first + chunk).min(n)).map(|i| {
                        let label = ds.sample(i as u32, &mut x);
                        sample_grad(model, &x, label, &mut g, None);
                        g.iter().enumerate().filter(|(_, v)| **v != 0).map(|(f, v)| (f as u16, *v)).collect::<Vec<_>>()
                    }).collect::<Vec<_>>()
                })
            }).collect();
            handles.into_iter().map(|h| h.join().unwrap_or_default()).collect()
        });
        let mut live_of = vec![DEAD; n];
        let (mut row_off, mut ent_idx, mut ent_val, mut single) = (vec![0u32], Vec::new(), Vec::new(), Vec::new());
        let mut live = 0usize;
        for (i, row) in parts.into_iter().flatten().enumerate() {
            if row.is_empty() {
                continue;
            }
            if live >= DEAD as usize {
                return Err("too many live samples".into());
            }
            live_of[i] = live as u16;
            live += 1;
            let mut d = base;
            for (f, v) in &row {
                let c = cst[*f as usize];
                let k = lane[*f as usize] as usize;
                d[k] = d[k].wrapping_add((clipu(*v) ^ c).wrapping_sub(c));
                ent_idx.push(*f);
                ent_val.push(*v);
            }
            single.extend_from_slice(&d);
            row_off.push(ent_idx.len() as u32);
        }
        single.extend_from_slice(&base);
        Ok(Tables { n: n as u32, weights: nw as u32, weights_hash: model.weights_hash(), live_of, live, single, row_off, ent_idx, ent_val, cst, lane })
    }

    /// Pairs a <= b of live samples.
    pub fn pairs(&self) -> usize {
        self.live * (self.live + 1) / 2
    }

    /// Whether the card builds a pair table for this state (an untrained model has nearly every sample live:
    /// the table would be huge and hardly any attempt would have so few live samples).
    pub fn with_pairs(&self) -> bool {
        self.live > 0 && self.pairs() <= MAX_PAIRS
    }
}

/// `Slot` of the kernel source.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct SlotDesc {
    live: u64,
    single: u64,
    pair: u64,
    n: u32,
    l: u32,
    pair_rows: u32,
    pad: u32,
}

#[allow(dead_code)] // `live` only keeps its card memory alive
struct SlotBufs {
    live: Buffer,
    single: Buffer,
    pair: Option<Buffer>,
    row_off: Buffer,
    ent_idx: Buffer,
    ent_val: Buffer,
    cst: Buffer,
    lane: Buffer,
    desc: SlotDesc,
    weights: u32,
    weights_hash: [u8; 32],
}

/// One card. It belongs to the thread that opened it.
pub struct NebFastGpu {
    ctx: Context,
    screen: Function,
    pair: Function,
    header: Buffer,
    bound: Buffer,
    hits: Buffer,
    evaluated: Buffer,
    desc: Buffer,
    scratch: Option<Buffer>,
    slots: Vec<SlotBufs>,
}

impl NebFastGpu {
    pub fn open(index: usize) -> Result<NebFastGpu, String> {
        if !super::devices().iter().any(|d| d.index == index && d.capability >= (7, 5)) {
            return Err("NEB needs an NVIDIA card of the RTX 20 series, GTX 16 series or newer".into());
        }
        let ctx = Context::new(index)?;
        let module = ctx.module(PTX)?;
        let screen = ctx.function(&module, SCREEN_KERNEL)?;
        let pair = ctx.function(&module, PAIR_KERNEL)?;
        std::mem::forget(module);
        let header = ctx.alloc(80)?;
        let bound = ctx.alloc(32)?;
        let hits = ctx.alloc(4 * (MAX_HITS + 1))?;
        let evaluated = ctx.alloc(4)?;
        let desc = ctx.alloc(2 * std::mem::size_of::<SlotDesc>())?;
        Ok(NebFastGpu { ctx, screen, pair, header, bound, hits, evaluated, desc, scratch: None, slots: Vec::new() })
    }

    fn put<T: Copy>(&self, data: &[T]) -> Result<Buffer, String> {
        let buf = self.ctx.alloc(std::mem::size_of_val(data).max(8))?;
        if !data.is_empty() {
            self.ctx.upload(&buf, data)?;
        }
        Ok(buf)
    }

    /// Loads the tables of a job's models (one or two slots). A slot that already holds the same model state keeps
    /// its pair table.
    pub fn set_models(&mut self, tables: &[std::sync::Arc<Tables>]) -> Result<(), String> {
        if tables.is_empty() || tables.len() > 2 {
            return Err(format!("the lookup kernel mines jobs of one or two models, not {}", tables.len()));
        }
        let mut old: Vec<Option<SlotBufs>> = self.slots.drain(..).map(Some).collect();
        for (s, t) in tables.iter().enumerate() {
            if let Some(Some(keep)) = old.get(s) {
                if keep.weights_hash == t.weights_hash && keep.desc.n == t.n {
                    self.slots.push(old[s].take().unwrap());
                    continue;
                }
            }
            if let Some(slot) = old.get_mut(s) {
                *slot = None; // free the old tables before asking for the new ones
            }
            let live = self.put(&t.live_of)?;
            let single = self.put(&t.single)?;
            let pair = if t.with_pairs() {
                Some(self.ctx.alloc(32 * t.pairs()).map_err(|e| format!("{e} (the pair table takes {} MB of card memory)", (32 * t.pairs()) >> 20))?)
            } else {
                None
            };
            let desc = SlotDesc { live: live.ptr, single: single.ptr, pair: pair.as_ref().map(|p| p.ptr).unwrap_or(0), n: t.n, l: t.live as u32, pair_rows: 0, pad: 0 };
            self.slots.push(SlotBufs {
                live, single, pair,
                row_off: self.put(&t.row_off)?, ent_idx: self.put(&t.ent_idx)?, ent_val: self.put(&t.ent_val)?,
                cst: self.put(&t.cst)?, lane: self.put(&t.lane)?,
                desc, weights: t.weights, weights_hash: t.weights_hash,
            });
        }
        let need = self.slots.iter().map(|s| s.weights as usize).max().unwrap_or(0) * 4 * PAIR_BATCH as usize;
        if self.scratch.as_ref().map(|b| b.len < need).unwrap_or(true) {
            self.scratch = None;
            self.scratch = Some(self.ctx.alloc(need)?);
        }
        self.upload_desc()
    }

    fn upload_desc(&self) -> Result<(), String> {
        let d: Vec<SlotDesc> = self.slots.iter().map(|s| s.desc).collect();
        self.ctx.upload_at(&self.desc, 0, &d)
    }

    /// Pair rows still to build, over all slots.
    pub fn pair_rows_left(&self) -> u32 {
        self.slots.iter().filter(|s| s.pair.is_some()).map(|s| s.desc.l - s.desc.pair_rows).sum()
    }

    /// Builds up to `batches` more batches of pair rows (the smaller table first). Returns the rows left.
    pub fn build_pairs(&mut self, batches: u32) -> Result<u32, String> {
        let scratch = self.scratch.as_ref().ok_or("no model loaded")?.ptr;
        for _ in 0..batches {
            let Some(s) = (0..self.slots.len()).filter(|s| self.slots[*s].pair.is_some() && self.slots[*s].desc.pair_rows < self.slots[*s].desc.l)
                .min_by_key(|s| self.slots[*s].desc.l) else { break };
            let slot = &mut self.slots[s];
            let rows = (slot.desc.l - slot.desc.pair_rows).min(PAIR_BATCH);
            self.ctx.launch(self.pair, (rows, 1), THREADS, &mut [
                Arg::Ptr(slot.row_off.ptr), Arg::Ptr(slot.ent_idx.ptr), Arg::Ptr(slot.ent_val.ptr), Arg::Ptr(slot.cst.ptr), Arg::Ptr(slot.lane.ptr),
                Arg::Ptr(slot.single.ptr), Arg::Ptr(slot.desc.pair), Arg::Ptr(scratch), Arg::U32(slot.weights), Arg::U32(slot.desc.l), Arg::U32(slot.desc.pair_rows),
            ])?;
            slot.desc.pair_rows += rows;
        }
        self.upload_desc()?;
        Ok(self.pair_rows_left())
    }

    /// Screens the nonces `start .. start + threads * per_thread` of `header` (its own nonce field is ignored) and
    /// returns the nonces whose ticket is not above `bound` and the number of attempts that were evaluated.
    /// `threads` is rounded up to whole blocks; the range may not pass 2^32.
    pub fn scan(&self, header: &[u8; 80], start: u32, threads: u32, per_thread: u32, bound: &[u8; 32]) -> Result<(Vec<u32>, u32, u64), String> {
        if self.slots.is_empty() {
            return Err("no model loaded".into());
        }
        let blocks = threads.div_ceil(THREADS).max(1);
        let count = (blocks as u64) * THREADS as u64 * per_thread as u64;
        if per_thread == 0 || start as u64 + count > 1 << 32 {
            return Err("scan out of range".into());
        }
        self.ctx.upload(&self.header, &header[..])?;
        self.ctx.upload(&self.bound, &bound[..])?;
        self.ctx.upload_at(&self.hits, 0, &[0u32])?;
        self.ctx.upload(&self.evaluated, &[0u32])?;
        self.ctx.launch(self.screen, (blocks, 1), THREADS, &mut [
            Arg::Ptr(self.header.ptr), Arg::U32(start), Arg::U32(per_thread), Arg::U32(self.slots.len() as u32), Arg::Ptr(self.desc.ptr),
            Arg::Ptr(self.bound.ptr), Arg::Ptr(self.hits.ptr), Arg::U32(MAX_HITS as u32), Arg::Ptr(self.evaluated.ptr),
        ])?;
        let mut found = vec![0u32; MAX_HITS + 1];
        self.ctx.download(&self.hits, &mut found)?;
        let mut evaluated = [0u32];
        self.ctx.download(&self.evaluated, &mut evaluated)?;
        let n = (found[0] as usize).min(MAX_HITS);
        Ok((found[1..1 + n].to_vec(), evaluated[0], count))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slot_desc_matches_the_kernel_struct() {
        assert_eq!(std::mem::size_of::<SlotDesc>(), 40);
    }
}
