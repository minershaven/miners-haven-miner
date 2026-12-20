//! ProgPoW family reference implementation (CPU): ethash light cache / DAG items and the ProgPoW
//! hash for KawPoW (NEOX, ABRS), FiroPoW (FIRO) and ProgPowZ (ZANO).
//!
//! The GPU kernels compute the same thing much faster; this version builds the light cache the GPU
//! uses to generate the DAG, checks every GPU result before it is sent to the pool, and is the
//! reference the GPU code is tested against.

use sha3::{Digest, Keccak256, Keccak512};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Kaw,
    /// Evrmore's EvrProgPoW: KawPoW with its own padding ("EVRMORE-PROGPOW"), 12000-block epochs and a 3 GB first DAG
    Evr,
    Firo,
    Z,
    /// Epic Cash: ProgPoW 0.9.2 as written (ProgPowZ's keccak but the standard math-op order)
    Epic,
    /// Veil: ProgPoW 0.9.4 as written (FiroPoW's keccak padding) with a 10-block period and a 2 GB first DAG
    Veil,
    /// Nember's EmberPow: KawPoW with its own padding ("NEMBER-EMBERPOW"), a seed chain that starts at
    /// keccak256("Nember"), and a light cache and DAG fixed at the size of ethash epoch 192 (2.5 GB)
    Ember,
}

/// The parameters that differ between the ProgPoW coins.
#[derive(Clone, Copy, Debug)]
pub struct Variant {
    pub kind: Kind,
    pub epoch_length: u64,
    pub full_init: u64,
    pub full_growth: u64,
    pub parents: u32,
    pub period: u64,
    pub cnt_cache: usize,
    pub cnt_math: usize,
}

pub const KAWPOW: Variant = Variant {
    kind: Kind::Kaw, epoch_length: 7500, full_init: 1 << 30, full_growth: 1 << 23, parents: 512,
    period: 3, cnt_cache: 11, cnt_math: 18,
};
pub const EVRPROGPOW: Variant = Variant {
    kind: Kind::Evr, epoch_length: 12000, full_init: 3 << 30, full_growth: 1 << 23, parents: 512,
    period: 3, cnt_cache: 11, cnt_math: 18,
};
pub const FIROPOW: Variant = Variant {
    kind: Kind::Firo, epoch_length: 1300, full_init: (1 << 30) + (1 << 29), full_growth: 1 << 23, parents: 512,
    period: 1, cnt_cache: 11, cnt_math: 18,
};
pub const PROGPOWZ: Variant = Variant {
    kind: Kind::Z, epoch_length: 30000, full_init: 1 << 30, full_growth: 1 << 23, parents: 256,
    period: 50, cnt_cache: 12, cnt_math: 20,
};
/// Epic Cash's ProgPoW (0.9.2, Parity's implementation): the ethash DAG and ProgPowZ's period and counts.
pub const PROGPOW_EPIC: Variant = Variant {
    kind: Kind::Epic, epoch_length: 30000, full_init: 1 << 30, full_growth: 1 << 23, parents: 256,
    period: 50, cnt_cache: 12, cnt_math: 20,
};

/// Veil (VEIL): ProgPoW 0.9.4 over Veil's ethash (2 GB first DAG, 12 MB more each epoch, 512 parents).
/// Veil restarted its epoch count at its DAG-size fork; the pool's seed hash names the epoch.
pub const PROGPOW_VEIL: Variant = Variant {
    kind: Kind::Veil, epoch_length: 8175, full_init: 1 << 31, full_growth: (1 << 23) | (1 << 22), parents: 512,
    period: 10, cnt_cache: 11, cnt_math: 18,
};

/// Nember (NEMB): EmberPow. KawPoW's maths and 7500-block epochs; the DAG never grows (see `size_epoch`).
pub const EMBERPOW: Variant = Variant {
    kind: Kind::Ember, epoch_length: 7500, full_init: 1 << 30, full_growth: 1 << 23, parents: 512,
    period: 3, cnt_cache: 11, cnt_math: 18,
};
/// EmberPow's light cache and DAG always have the ethash size of this epoch.
pub const EMBERPOW_SIZE_EPOCH: u64 = 192;

/// Etchash (Ethereum Classic): plain ethash over the same DAG, 60000-block epochs since ECIP-1099.
/// Only `full_init`, `full_growth`, `parents` and `epoch_length` are used; the ProgPoW fields are not.
pub const ETCHASH: Variant = Variant {
    kind: Kind::Kaw, epoch_length: 60000, full_init: 1 << 30, full_growth: 1 << 23, parents: 256,
    period: 1, cnt_cache: 0, cnt_math: 0,
};

const LIGHT_INIT: u64 = 1 << 24;
const LIGHT_GROWTH: u64 = 1 << 17;
pub const NUM_LANES: usize = 16;
pub const NUM_REGS: usize = 32;
pub const L1_WORDS: usize = 16 * 1024 / 4;
const FNV_PRIME: u32 = 0x01000193;
const FNV_OFFSET: u32 = 0x811c9dc5;

const RAVENCOIN_KAWPOW: [u32; 15] = [0x72, 0x41, 0x56, 0x45, 0x4E, 0x43, 0x4F, 0x49, 0x4E, 0x4B, 0x41, 0x57, 0x50, 0x4F, 0x57];
/// "EVRMORE-PROGPOW"
pub const EVRMORE_PROGPOW: [u32; 15] = [0x45, 0x56, 0x52, 0x4D, 0x4F, 0x52, 0x45, 0x2D, 0x50, 0x52, 0x4F, 0x47, 0x50, 0x4F, 0x57];

/// "NEMBER-EMBERPOW"
pub const NEMBER_EMBERPOW: [u32; 15] = [0x4E, 0x45, 0x4D, 0x42, 0x45, 0x52, 0x2D, 0x45, 0x4D, 0x42, 0x45, 0x52, 0x50, 0x4F, 0x57];

/// The 15-word keccak padding of the KawPoW family.
pub fn pad(kind: Kind) -> &'static [u32; 15] {
    match kind {
        Kind::Evr => &EVRMORE_PROGPOW,
        Kind::Ember => &NEMBER_EMBERPOW,
        _ => &RAVENCOIN_KAWPOW,
    }
}

/// The epoch whose size the light cache and DAG take (EmberPow's never grow).
pub fn size_epoch(kind: Kind, epoch: u64) -> u64 {
    if kind == Kind::Ember { EMBERPOW_SIZE_EPOCH } else { epoch }
}

#[inline]
pub fn fnv1(u: u32, v: u32) -> u32 {
    u.wrapping_mul(FNV_PRIME) ^ v
}
#[inline]
pub fn fnv1a(u: u32, v: u32) -> u32 {
    (u ^ v).wrapping_mul(FNV_PRIME)
}

// ---------------------------------------------------------------------------- keccak-f[800]

const RC800: [u32; 22] = [
    0x00000001, 0x00008082, 0x0000808A, 0x80008000, 0x0000808B, 0x80000001, 0x80008081, 0x00008009, 0x0000008A,
    0x00000088, 0x80008009, 0x8000000A, 0x8000808B, 0x0000008B, 0x00008089, 0x00008003, 0x00008002, 0x00000080,
    0x0000800A, 0x8000000A, 0x80008081, 0x00008080,
];
const RHO: [u32; 24] = [1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 2, 14, 27, 41, 56, 8, 25, 43, 62, 18, 39, 61, 20, 44];
const PI: [usize; 24] = [10, 7, 11, 17, 18, 3, 5, 16, 8, 21, 24, 4, 15, 23, 19, 13, 12, 2, 20, 14, 22, 9, 6, 1];

pub fn keccak_f800(a: &mut [u32; 25]) {
    for rc in RC800 {
        let mut c = [0u32; 5];
        for x in 0..5 {
            c[x] = a[x] ^ a[x + 5] ^ a[x + 10] ^ a[x + 15] ^ a[x + 20];
        }
        for x in 0..5 {
            let d = c[(x + 4) % 5] ^ c[(x + 1) % 5].rotate_left(1);
            for y in 0..5 {
                a[x + 5 * y] ^= d;
            }
        }
        let mut last = a[1];
        for i in 0..24 {
            let j = PI[i];
            let t = a[j];
            a[j] = last.rotate_left(RHO[i] % 32);
            last = t;
        }
        for y in 0..5 {
            let row = [a[5 * y], a[5 * y + 1], a[5 * y + 2], a[5 * y + 3], a[5 * y + 4]];
            for x in 0..5 {
                a[5 * y + x] = row[x] ^ (!row[(x + 1) % 5] & row[(x + 2) % 5]);
            }
        }
        a[0] ^= rc;
    }
}

// ---------------------------------------------------------------------------- KISS99

#[derive(Clone, Copy)]
pub struct Kiss99 {
    pub z: u32,
    pub w: u32,
    pub jsr: u32,
    pub jcong: u32,
}

impl Kiss99 {
    #[inline]
    pub fn next(&mut self) -> u32 {
        self.z = 36969u32.wrapping_mul(self.z & 0xffff).wrapping_add(self.z >> 16);
        self.w = 18000u32.wrapping_mul(self.w & 0xffff).wrapping_add(self.w >> 16);
        self.jcong = 69069u32.wrapping_mul(self.jcong).wrapping_add(1234567);
        self.jsr ^= self.jsr << 17;
        self.jsr ^= self.jsr >> 13;
        self.jsr ^= self.jsr << 5;
        (((self.z << 16).wrapping_add(self.w)) ^ self.jcong).wrapping_add(self.jsr)
    }
}

// ---------------------------------------------------------------------------- epochs and the light cache

fn is_odd_prime(n: u64) -> bool {
    let mut d = 3u64;
    while d * d <= n {
        if n % d == 0 {
            return false;
        }
        d += 2;
    }
    true
}

fn largest_prime(upper: u64) -> u64 {
    let mut n = upper;
    if n < 2 {
        return 0;
    }
    if n == 2 {
        return 2;
    }
    if n % 2 == 0 {
        n -= 1;
    }
    while !is_odd_prime(n) {
        n -= 2;
    }
    n
}

pub fn light_items(epoch: u64) -> u64 {
    largest_prime(LIGHT_INIT / 64 + epoch * (LIGHT_GROWTH / 64))
}

/// Number of 1024-bit dataset items (the DAG is twice as many 512-bit nodes).
pub fn full_items(v: &Variant, epoch: u64) -> u64 {
    let epoch = size_epoch(v.kind, epoch);
    largest_prime(v.full_init / 128 + epoch * (v.full_growth / 128))
}

pub fn seed_hash(epoch: u64) -> [u8; 32] {
    seed_hash_for(Kind::Kaw, epoch)
}

/// The first seed of the chain: 32 zero bytes, except EmberPow's keccak256("Nember").
fn seed0(kind: Kind) -> [u8; 32] {
    if kind == Kind::Ember { Keccak256::digest(b"Nember").into() } else { [0u8; 32] }
}

pub fn seed_hash_for(kind: Kind, epoch: u64) -> [u8; 32] {
    let mut s = seed0(kind);
    for _ in 0..epoch {
        s = Keccak256::digest(s).into();
    }
    s
}

/// Epoch whose seed hash this is (pools send the seed, not the epoch).
pub fn epoch_of_seed(seed: &[u8; 32]) -> Option<u64> {
    epoch_of_seed_for(Kind::Kaw, seed)
}

pub fn epoch_of_seed_for(kind: Kind, seed: &[u8; 32]) -> Option<u64> {
    let mut s = seed0(kind);
    for e in 0..60000 {
        if &s == seed {
            return Some(e);
        }
        s = Keccak256::digest(s).into();
    }
    None
}

fn keccak512(data: &[u8]) -> [u8; 64] {
    Keccak512::digest(data).into()
}

fn words16(b: &[u8; 64]) -> [u32; 16] {
    let mut w = [0u32; 16];
    for i in 0..16 {
        w[i] = u32::from_le_bytes(b[i * 4..i * 4 + 4].try_into().unwrap());
    }
    w
}

fn bytes64(w: &[u32; 16]) -> [u8; 64] {
    let mut b = [0u8; 64];
    for i in 0..16 {
        b[i * 4..i * 4 + 4].copy_from_slice(&w[i].to_le_bytes());
    }
    b
}

/// Everything the CPU (and the GPU DAG generator) needs for one epoch.
pub struct Light {
    pub variant: Variant,
    pub epoch: u64,
    pub cache: Vec<[u32; 16]>,
    pub full_items: u64,
    /// first 16 KB of the DAG (ProgPoW's L1 cache)
    pub l1: Vec<u32>,
}

impl Light {
    pub fn new(v: Variant, epoch: u64) -> Light {
        Light::with_seed(v, epoch, epoch)
    }

    /// Sizes from `epoch`, seed from `seed_epoch`. They differ for Etchash: since ECIP-1099 an epoch
    /// is 60000 blocks but the seed still advances every 30000, so epoch E uses seed 2E.
    pub fn with_seed(v: Variant, epoch: u64, seed_epoch: u64) -> Light {
        let n = light_items(size_epoch(v.kind, epoch)) as usize;
        let seed = seed_hash_for(v.kind, seed_epoch);
        let mut cache: Vec<[u8; 64]> = Vec::with_capacity(n);
        let mut item = keccak512(&seed);
        cache.push(item);
        for _ in 1..n {
            item = keccak512(&item);
            cache.push(item);
        }
        for _ in 0..3 {
            for i in 0..n {
                let t = u32::from_le_bytes(cache[i][0..4].try_into().unwrap());
                let v_ = (t as usize) % n;
                let w = (n + i - 1) % n;
                let mut x = [0u8; 64];
                for k in 0..64 {
                    x[k] = cache[v_][k] ^ cache[w][k];
                }
                cache[i] = keccak512(&x);
            }
        }
        let mut light = Light {
            variant: v,
            epoch,
            cache: cache.iter().map(words16).collect(),
            full_items: full_items(&v, epoch),
            l1: Vec::new(),
        };
        let mut l1 = Vec::with_capacity(L1_WORDS);
        for i in 0..(L1_WORDS / 16) as u64 {
            l1.extend_from_slice(&light.dataset_item(i));
        }
        light.l1 = l1;
        light
    }

    /// One 512-bit DAG node.
    pub fn dataset_item(&self, index: u64) -> [u32; 16] {
        let n = self.cache.len() as u64;
        let mut mix = self.cache[(index % n) as usize];
        mix[0] ^= index as u32;
        mix = words16(&keccak512(&bytes64(&mix)));
        let seed = index as u32;
        for j in 0..self.variant.parents {
            let t = fnv1(seed ^ j, mix[(j % 16) as usize]);
            let parent = &self.cache[(t as u64 % n) as usize];
            for k in 0..16 {
                mix[k] = fnv1(mix[k], parent[k]);
            }
        }
        words16(&keccak512(&bytes64(&mix)))
    }

    /// 2048-bit item (4 consecutive nodes) as 64 words.
    fn item2048(&self, index: u32) -> [u32; 64] {
        let mut out = [0u32; 64];
        for k in 0..4 {
            out[k * 16..k * 16 + 16].copy_from_slice(&self.dataset_item(index as u64 * 4 + k as u64));
        }
        out
    }
}

// ---------------------------------------------------------------------------- the random program

/// The per-period random program: register order and the KISS99 stream that picks the operations.
#[derive(Clone)]
pub struct ProgState {
    pub rng: Kiss99,
    dst_seq: [u32; NUM_REGS],
    src_seq: [u32; NUM_REGS],
    dst_counter: usize,
    src_counter: usize,
}

impl ProgState {
    pub fn new(prog_seed: u64) -> ProgState {
        let lo = prog_seed as u32;
        let hi = (prog_seed >> 32) as u32;
        let z = fnv1a(FNV_OFFSET, lo);
        let w = fnv1a(z, hi);
        let jsr = fnv1a(w, lo);
        let jcong = fnv1a(jsr, hi);
        let mut rng = Kiss99 { z, w, jsr, jcong };
        let mut dst_seq = [0u32; NUM_REGS];
        let mut src_seq = [0u32; NUM_REGS];
        for i in 0..NUM_REGS {
            dst_seq[i] = i as u32;
            src_seq[i] = i as u32;
        }
        for i in (2..=NUM_REGS).rev() {
            let j = (rng.next() % i as u32) as usize;
            dst_seq.swap(i - 1, j);
            let j = (rng.next() % i as u32) as usize;
            src_seq.swap(i - 1, j);
        }
        ProgState { rng, dst_seq, src_seq, dst_counter: 0, src_counter: 0 }
    }
    pub fn next_dst(&mut self) -> usize {
        let d = self.dst_seq[self.dst_counter % NUM_REGS];
        self.dst_counter += 1;
        d as usize
    }
    pub fn next_src(&mut self) -> usize {
        let s = self.src_seq[self.src_counter % NUM_REGS];
        self.src_counter += 1;
        s as usize
    }
}

/// Map the selector to a math operation index in the KawPoW/FiroPoW order (0 = add ... 10 = popcount).
#[inline]
pub fn math_op(kind: Kind, sel: u32) -> u32 {
    let s = sel % 11;
    match kind {
        Kind::Z => (s + 9) % 11, // ProgPowZ (ProgPoW 0.9.2) starts with clz, popcount
        _ => s,
    }
}

#[inline]
pub fn do_math(op: u32, a: u32, b: u32) -> u32 {
    match op {
        0 => a.wrapping_add(b),
        1 => a.wrapping_mul(b),
        2 => ((a as u64 * b as u64) >> 32) as u32,
        3 => a.min(b),
        4 => a.rotate_left(b & 31),
        5 => a.rotate_right(b & 31),
        6 => a & b,
        7 => a | b,
        8 => a ^ b,
        9 => a.leading_zeros() + b.leading_zeros(),
        _ => a.count_ones() + b.count_ones(),
    }
}

#[inline]
pub fn merge(a: u32, b: u32, sel: u32) -> u32 {
    let x = (sel >> 16) % 31 + 1;
    match sel % 4 {
        0 => a.wrapping_mul(33).wrapping_add(b),
        1 => (a ^ b).wrapping_mul(33),
        2 => a.rotate_left(x) ^ b,
        _ => a.rotate_right(x) ^ b,
    }
}

type Mix = [[u32; NUM_REGS]; NUM_LANES];

fn init_mix(seed_lo: u32, seed_hi: u32) -> Mix {
    let z = fnv1a(FNV_OFFSET, seed_lo);
    let w = fnv1a(z, seed_hi);
    let mut mix = [[0u32; NUM_REGS]; NUM_LANES];
    for l in 0..NUM_LANES {
        let jsr = fnv1a(w, l as u32);
        let jcong = fnv1a(jsr, l as u32);
        let mut rng = Kiss99 { z, w, jsr, jcong };
        for r in 0..NUM_REGS {
            mix[l][r] = rng.next();
        }
    }
    mix
}

fn hash_mix(light: &Light, height: u64, seed_lo: u32, seed_hi: u32) -> [u32; 8] {
    let v = light.variant;
    let mut mix = init_mix(seed_lo, seed_hi);
    let prog = ProgState::new(height / v.period);
    let num_items = (light.full_items / 2) as u32;
    let max_ops = v.cnt_cache.max(v.cnt_math);
    for r in 0..64u32 {
        let mut st = prog.clone();
        let item_index = mix[r as usize % NUM_LANES][0] % num_items;
        let item = light.item2048(item_index);
        for i in 0..max_ops {
            if i < v.cnt_cache {
                let src = st.next_src();
                let dst = st.next_dst();
                let sel = st.rng.next();
                for l in 0..NUM_LANES {
                    let off = mix[l][src] as usize % L1_WORDS;
                    mix[l][dst] = merge(mix[l][dst], light.l1[off], sel);
                }
            }
            if i < v.cnt_math {
                let src_rnd = st.rng.next() % (NUM_REGS * (NUM_REGS - 1)) as u32;
                let src1 = (src_rnd % NUM_REGS as u32) as usize;
                let mut src2 = (src_rnd / NUM_REGS as u32) as usize;
                if src2 >= src1 {
                    src2 += 1;
                }
                let sel1 = st.rng.next();
                let dst = st.next_dst();
                let sel2 = st.rng.next();
                let op = math_op(v.kind, sel1);
                for l in 0..NUM_LANES {
                    let data = do_math(op, mix[l][src1], mix[l][src2]);
                    mix[l][dst] = merge(mix[l][dst], data, sel2);
                }
            }
        }
        let mut dsts = [0usize; 4];
        let mut sels = [0u32; 4];
        for i in 0..4 {
            dsts[i] = if i == 0 { 0 } else { st.next_dst() };
            sels[i] = st.rng.next();
        }
        for l in 0..NUM_LANES {
            let off = ((l ^ r as usize) % NUM_LANES) * 4;
            for i in 0..4 {
                mix[l][dsts[i]] = merge(mix[l][dsts[i]], item[off + i], sels[i]);
            }
        }
    }
    let mut lane_hash = [0u32; NUM_LANES];
    for l in 0..NUM_LANES {
        lane_hash[l] = FNV_OFFSET;
        for i in 0..NUM_REGS {
            lane_hash[l] = fnv1a(lane_hash[l], mix[l][i]);
        }
    }
    let mut out = [FNV_OFFSET; 8];
    for l in 0..NUM_LANES {
        out[l % 8] = fnv1a(out[l % 8], lane_hash[l]);
    }
    out
}

pub fn header_words(h: &[u8; 32]) -> [u32; 8] {
    let mut w = [0u32; 8];
    for i in 0..8 {
        w[i] = u32::from_le_bytes(h[i * 4..i * 4 + 4].try_into().unwrap());
    }
    w
}

pub fn words_to_bytes(w: &[u32; 8]) -> [u8; 32] {
    let mut b = [0u8; 32];
    for i in 0..8 {
        b[i * 4..i * 4 + 4].copy_from_slice(&w[i].to_le_bytes());
    }
    b
}

/// The first keccak: the 64-bit seed for the mix (as lo, hi words) plus what the final keccak needs.
pub fn seed_state(kind: Kind, header: &[u32; 8], nonce: u64) -> ([u32; 8], u32, u32) {
    let mut st = [0u32; 25];
    st[..8].copy_from_slice(header);
    st[8] = nonce as u32;
    st[9] = (nonce >> 32) as u32;
    match kind {
        Kind::Kaw | Kind::Evr | Kind::Ember => st[10..25].copy_from_slice(pad(kind)),
        Kind::Firo | Kind::Veil => {
            st[10] = 1;
            st[18] = 0x80008081;
        }
        Kind::Z | Kind::Epic => {}
    }
    keccak_f800(&mut st);
    let mut s8 = [0u32; 8];
    s8.copy_from_slice(&st[..8]);
    match kind {
        // ProgPowZ takes the first 8 bytes as a big-endian number
        Kind::Z | Kind::Epic => (s8, st[1].swap_bytes(), st[0].swap_bytes()),
        _ => (s8, st[0], st[1]),
    }
}

pub fn final_hash(kind: Kind, header: &[u32; 8], seed8: &[u32; 8], seed_lo: u32, seed_hi: u32, mix: &[u32; 8]) -> [u32; 8] {
    let mut st = [0u32; 25];
    match kind {
        Kind::Kaw | Kind::Evr | Kind::Ember => {
            st[..8].copy_from_slice(seed8);
            st[8..16].copy_from_slice(mix);
            st[16..25].copy_from_slice(&pad(kind)[..9]);
        }
        Kind::Firo | Kind::Veil => {
            st[..8].copy_from_slice(seed8);
            st[8..16].copy_from_slice(mix);
            st[17] = 1;
            st[24] = 0x80008081;
        }
        Kind::Z | Kind::Epic => {
            st[..8].copy_from_slice(header);
            st[8] = seed_lo;
            st[9] = seed_hi;
            st[10..18].copy_from_slice(mix);
        }
    }
    keccak_f800(&mut st);
    let mut out = [0u32; 8];
    out.copy_from_slice(&st[..8]);
    out
}

/// Full ProgPoW hash on the CPU: (final hash, mix hash), both as bytes.
pub fn hash(light: &Light, height: u64, header: &[u8; 32], nonce: u64) -> ([u8; 32], [u8; 32]) {
    let kind = light.variant.kind;
    let hw = header_words(header);
    let (seed8, lo, hi) = seed_state(kind, &hw, nonce);
    let mix = hash_mix(light, height, lo, hi);
    let fin = final_hash(kind, &hw, &seed8, lo, hi, &mix);
    (words_to_bytes(&fin), words_to_bytes(&mix))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(v: Variant, file: &str, height: u64) {
        let path = std::env::var("PROGPOW_VECTORS").unwrap_or_default();
        let Ok(text) = std::fs::read_to_string(format!("{path}/{file}")) else {
            eprintln!("skipping {file}: set PROGPOW_VECTORS");
            return;
        };
        let j: serde_json::Value = serde_json::from_str(&text).unwrap();
        let epoch = height / v.epoch_length;
        assert_eq!(j["epoch"].as_u64().unwrap(), epoch);
        assert_eq!(j["seed"].as_str().unwrap(), hex::encode(seed_hash(epoch)));
        let light = Light::new(v, epoch);
        assert_eq!(j["light_items"].as_u64().unwrap(), light.cache.len() as u64);
        assert_eq!(j["full_items"].as_u64().unwrap(), light.full_items);
        assert_eq!(j["light0"].as_str().unwrap(), hex::encode(bytes64(&light.cache[0])));
        for (i, idx) in [0u64, 1, 2, 12345, 1000003].iter().enumerate() {
            assert_eq!(j["items"][i].as_str().unwrap(), hex::encode(bytes64(&light.dataset_item(*idx))), "item {idx}");
        }
        assert_eq!(j["l1"][0].as_u64().unwrap() as u32, light.l1[0]);
        assert_eq!(j["l1"][2].as_u64().unwrap() as u32, light.l1[4095]);
        let mut header = [0u8; 32];
        for i in 0..32 {
            header[i] = (i * 7 + 1) as u8;
        }
        for h in j["hashes"].as_array().unwrap() {
            let nonce = u64::from_str_radix(h["nonce"].as_str().unwrap(), 16).unwrap();
            let (fin, mix) = hash(&light, height, &header, nonce);
            assert_eq!(h["mix"].as_str().unwrap(), hex::encode(mix), "{file} mix nonce {nonce:x}");
            assert_eq!(h["final"].as_str().unwrap(), hex::encode(fin), "{file} final nonce {nonce:x}");
        }
    }

    #[test]
    fn kawpow() { check(KAWPOW, "kawpow.json", 1_300_000); }
    #[test]
    fn kawpow_epoch1() { check(KAWPOW, "kawpow2.json", 7500); }
    #[test]
    fn firopow() { check(FIROPOW, "firopow.json", 1_100_000); }
    #[test]
    fn progpowz() { check(PROGPOWZ, "progpowz.json", 3_000_000); }
    #[test]
    fn firopow_live() { check(FIROPOW, "firopow3.json", 1_413_881); }
}

#[cfg(test)]
mod evr_tests {
    use super::*;

    fn hex(b: &[u8]) -> String {
        b.iter().map(|x| format!("{x:02x}")).collect()
    }

    /// Reference values from Miningcore's libevrprogpow (the pool's own EvrProgPoW verifier).
    #[test]
    fn evrprogpow_matches_the_pool() {
        let mut header = [0u8; 32];
        for (i, b) in header.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(7).wrapping_add(1);
        }
        let nonce = 0x0123456789abcdefu64;
        for (height, fin, mix) in [
            (100u64, "175dd159a7da663dd27b240cf554dac68208d944f9d4cd4571e6e5e933dc6d00", "e689c9e972270b9f2a8e98d30ade10fd1844413a1031cff21830e8ebc657aa1c"),
            (2140662, "900d37bb68b2b3062313b59e75db7cfd32e65158af3fd523c48bd2ca310a6a47", "79c77a4f2a20fe0c332c3ab65aa028c3deae7367c992e1f881b7c8a5d60a8dba"),
        ] {
            let light = Light::new(EVRPROGPOW, height / EVRPROGPOW.epoch_length);
            let (f, m) = hash(&light, height, &header, nonce);
            assert_eq!((hex(&f), hex(&m)), (fin.to_string(), mix.to_string()), "height {height}");
        }
    }
}

#[cfg(test)]
mod veil_tests {
    use super::*;

    /// Veil's ProgPoW on the CPU matches Veil's own C++ (src/crypto/ethash in the Veil node, as
    /// libveilprogpow builds it for the pool): header bytes i*7+3, light-cache hashes.
    #[test]
    fn veil_matches_the_node() {
        let mut header = [0u8; 32];
        for (i, b) in header.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(7).wrapping_add(3);
        }
        for (epoch, height, nonce, fin, mix) in [
            (5u64, 41000u64, 0x0123456789abcdefu64,
             "01d0c9637a865e81eb034120a7c1fc54ec2d584e098fe7e45fa92b9627702e62",
             "15a81f9accc4c48d2467b09ea8a706a39d120fbd822bb9beb7884bae5ab00f91"),
            (0, 12, 0xffffffffffffffff,
             "6c6cbdaa3bcada26d1a6056fab6cd35928f22afe8503168546ac69ba7bcb6959",
             "eb4042f2e2b07f6c7d4cae13614cc56a0520fbd0e9e6a48529e84bf7eb8f2415"),
            (7, 57351, 0x00000000deadbeef,
             "ee93577a332f7ffc9050c4efbe60e54bf462b371f6f9e152aaed418aed63b387",
             "3e8fad1306d27824ec5063b322ebb4fb9e5ac3f4e0a9aa442b2212acf3a63b2b"),
        ] {
            let light = Light::new(PROGPOW_VEIL, epoch);
            let (f, m) = hash(&light, height, &header, nonce);
            assert_eq!(hex::encode(f), fin, "final hash, epoch {epoch}");
            assert_eq!(hex::encode(m), mix, "mix hash, epoch {epoch}");
        }
    }
}

#[cfg(test)]
mod ember_tests {
    use super::*;

    fn run(cases: &[(u64, &str, u64, &str, &str)]) {
        let mut lights: std::collections::HashMap<u64, Light> = Default::default();
        for &(height, header, nonce, mix, fin) in cases {
            let epoch = height / EMBERPOW.epoch_length;
            let light = lights.entry(epoch).or_insert_with(|| Light::new(EMBERPOW, epoch));
            let h: [u8; 32] = hex::decode(header).unwrap().try_into().unwrap();
            let (f, m) = hash(light, height, &h, nonce);
            assert_eq!(hex::encode(m), mix, "mix at height {height}");
            assert_eq!(hex::encode(f), fin, "final at height {height}");
        }
    }

    /// Seeds and sizes from Nember's docs: the chain starts at keccak256("Nember"), DAG fixed at 2.5 GB.
    #[test]
    fn emberpow_seed_and_sizes() {
        assert_eq!(hex::encode(seed_hash_for(Kind::Ember, 0)), "365192176ad66433db1f0fb78263a0546db6647a964ba5c7b15d702c35fa7695");
        assert_eq!(hex::encode(seed_hash_for(Kind::Ember, 1)), "94b52135dac97de9b614621d48ecdfd40078eba5070bf40e5b6b3230c194720e");
        assert_eq!(epoch_of_seed_for(Kind::Ember, &seed_hash_for(Kind::Ember, 5)), Some(5));
        assert_eq!(full_items(&EMBERPOW, 0), 20_971_507);
        assert_eq!(full_items(&EMBERPOW, 900), 20_971_507);
        assert_eq!(light_items(size_epoch(Kind::Ember, 0)), 655_357);
    }

    /// Nember's published EmberPow test vectors (nember-miner ethash/test/progpow_test_vectors.hpp).
    #[test]
    fn emberpow_matches_nembers_vectors() {
        run(&[
            (0, "0000000000000000000000000000000000000000000000000000000000000000", 0x0000000000000000, "28905232da27db5987bfd3ab5203bc53cd3deeb2080f78eae0e4d8702be87610", "507a1a66cf214b0183ed9a29adb7d87d32b330fb49f4f18ed209d7dc50f13792"),
            (49, "63155f732f2bf556967f906155b510c917e48e99685ead76ea83f4eca03ab12b", 0x0000000007073c07, "29f3df491513380479f768eb9e851294cbf87b5a45441d2840aa3df3af0e967f", "d2745e8ae81908f7da7a58e2b48ee28f618894f4cbb40377a1a1f61151506b61"),
            (50, "9e7248f20914913a73d80a70174c331b1d34f260535ac3631d770e656b5dd922", 0x00000000076e482e, "cf99ef9bdfbc592836c0e6aff315d4670f5520cb9f0b2042f85a1ce2adeda9b7", "c6e3d549fe70e6ac2b4a4b83fadd626256719b42efc88166bcfac3fb35f30dc7"),
            (99, "de37e1824c86d35d154cf65a88de6d9286aec4f7f10c3fc9f0fa1bcc2687188d", 0x000000003917afab, "b8d04f4d2155dba80e2e22b782843bac5b4d6929ec6b6b1679b9e3a0df8f4ee2", "3df131ba7de91570704beaa4610e3a0345f373762f2337531d742b7fd3982984"),
            (29950, "ac7b55e801511b77e11d52e9599206101550144525b5679f2dab19386f23dcce", 0x005d409dbc23a62a, "447d5aac376595a20ac710ce446a86ccb335162e182e4bc878d3a1e092f2a24a", "6c8f79b2bb7a8ce8d280a1a87e5d38518f110bb897defa4940bb36c3bec68225"),
            (29999, "e43d7e0bdc8a4a3f6e291a5ed790b9fa1a0948a2b9e33c844888690847de19f5", 0x005db5fa4c2a3d03, "b8adceeaed89c4fe213d826ed12c688ea3553e00be6eda9a13221a3986f1850d", "809494aaa847c3da09dbc6aefd9230b4be0639939d33d938e3534a11977abe4d"),
            (1, "ffeeddccbbaa9988776655443322110000112233445566778899aabbccddeeff", 0x123456789abcdef0, "15115d5d59d7656dfaca6504671747287f928532c6d4bdbe6c6216c064c189cd", "945060879949c1f87e6b6f81468aea72bb9bdbb39e57634cf69be594d2f72d74"),
        ]);
    }

    /// Real Nember mainnet blocks (header hash, nonce, mix and block hash from the node).
    #[test]
    fn emberpow_matches_the_chain() {
        run(&[
            (1, "4198092bf2fc4958a0eb21009d6edf11363f9ea019960f09f3748dd0fe57b422", 2074624197880973348u64, "32458fabb1dd2ee136bab8d33f3b093acff2145dde734fd0545485ca0c8847de", "000000f9372b9f2128fa6d4c0a0896b9cbe03f0a169479e5dca9d11bbbf891b9"),
            (7499, "73c051132c36bb13900d6efca28edfec214cad3f3230152ef481991e418f655e", 175121737704729169u64, "a3c4d5e9fb4cc466cd51f22b7fe2f13134bfe36eb11277da3b47bd8a4eceeeae", "0000000018d1f3b31337fb7c0050d3f379308731a380458124e9c0fbc6abe992"),
            (7500, "734a82a50c6295bdbe11a05757f84f5eac029d844a6523ad52d1251374e9f8bc", 7208536454317155419u64, "357215b083e5736c1d0170305471ba7988af19acc30d69d27cef954a32cd46c6", "0000000008c36ad1c323c5ee5614864105218502f2a523d9a8cf0047b46e215e"),
        ]);
    }
}
