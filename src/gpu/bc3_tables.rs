//! The elliptic-curve lookup tables of the BC3Hash kernel, built at start-up: for each of the four
//! fixed secp256k1 points of BC3Mix and each window of the scalar, every multiple j * 2^(w*d) * P as
//! an affine point. A wider window means fewer point additions per hash and a bigger table.

/// secp256k1 field prime 2^256 - C
const C: u64 = 0x1_0000_03D1;
type Fe = [u64; 4];

const P: Fe = [0xFFFF_FFFE_FFFF_FC2F, u64::MAX, u64::MAX, u64::MAX];

/// The points H, J, K, L of the BitcoinIII node's constants.hpp (x, y), most significant limb last.
const POINTS: [(Fe, Fe); 4] = [
    ([0x9e376c2727dd1f51, 0xc68d19daac88c4f2, 0x908da9d9fc9974a3, 0x01f2a7758a894831], [0xe63515bdc148278a, 0xbc11f967389e16f3, 0x7233f2f21a81f7da, 0x0451ca57637f5410]),
    ([0x6c9d0eb3936b3d02, 0x54886da7a336b8e5, 0x992bccdf95badacc, 0x5ef83d753a1c8f8b], [0x8ceac5c945d05d5f, 0x6703e3e3b5feac89, 0x933f6e2d1a12f2c2, 0xce9c40d1d51301d7]),
    ([0x6b1be2d29086a7d4, 0x0ed27c06fd39ac54, 0x577fb84108c5b1a9, 0x304053761b5b7b89], [0xe821f1712c441b58, 0xf5b289ad67aa61ca, 0x840bb99184802f35, 0x2466a619190c993b]),
    ([0x967eeae175b44f54, 0x1a4dfd84ef6e506f, 0x4e671752e4325abb, 0x00830b79c191b3a7], [0xdd4ceb9296544e56, 0xf5bb0790dc35d7b2, 0xadf19e234da0ef8b, 0x1c79c0c4acfbe7b4]),
];

fn ge(a: &Fe, b: &Fe) -> bool {
    for i in (0..4).rev() {
        if a[i] != b[i] {
            return a[i] > b[i];
        }
    }
    true
}

fn sub_raw(a: &Fe, b: &Fe) -> (Fe, bool) {
    let mut r = [0u64; 4];
    let mut borrow = false;
    for i in 0..4 {
        let (d, b1) = a[i].overflowing_sub(b[i]);
        let (d, b2) = d.overflowing_sub(borrow as u64);
        r[i] = d;
        borrow = b1 | b2;
    }
    (r, borrow)
}

fn add_small(a: &mut Fe, x: u64) {
    let mut c = x;
    for l in a.iter_mut() {
        let (s, o) = l.overflowing_add(c);
        *l = s;
        c = o as u64;
        if c == 0 {
            break;
        }
    }
}

fn norm(mut a: Fe) -> Fe {
    if ge(&a, &P) {
        add_small(&mut a, C); // a - p = a + C modulo 2^256
    }
    a
}

fn sub(a: &Fe, b: &Fe) -> Fe {
    let (mut r, borrow) = sub_raw(a, b);
    if borrow {
        // r = a - b + 2^256; subtract C to add p instead
        let (r2, _) = sub_raw(&r, &[C, 0, 0, 0]);
        r = r2;
    }
    r
}

/// a * b modulo 2^256 - c
fn mul_c(a: &Fe, b: &Fe, c: u64) -> Fe {
    let mut t = [0u64; 8];
    for i in 0..4 {
        let mut carry = 0u128;
        for j in 0..4 {
            let v = a[i] as u128 * b[j] as u128 + t[i + j] as u128 + carry;
            t[i + j] = v as u64;
            carry = v >> 64;
        }
        t[i + 4] = carry as u64;
    }
    // fold the high half: hi * c
    let mut r = [0u64; 4];
    let mut carry = 0u128;
    for i in 0..4 {
        let v = t[4 + i] as u128 * c as u128 + t[i] as u128 + carry;
        r[i] = v as u64;
        carry = v >> 64;
    }
    let mut carry = carry * c as u128;
    for l in r.iter_mut() {
        carry += *l as u128;
        *l = carry as u64;
        carry >>= 64;
    }
    if carry != 0 {
        add_small(&mut r, c);
    }
    // r >= modulus ? r - modulus : r
    if r[0] >= 0u64.wrapping_sub(c) && r[1] == u64::MAX && r[2] == u64::MAX && r[3] == u64::MAX {
        add_small(&mut r, c);
    }
    r
}

fn mul(a: &Fe, b: &Fe) -> Fe {
    mul_c(a, b, C)
}

fn inv(a: &Fe) -> Fe {
    // a^(p - 2)
    let e: Fe = [P[0] - 2, P[1], P[2], P[3]];
    let mut r: Fe = [1, 0, 0, 0];
    for i in (0..256).rev() {
        r = mul(&r, &r);
        if (e[i / 64] >> (i % 64)) & 1 == 1 {
            r = mul(&r, a);
        }
    }
    r
}

/// Inverses of all (non-zero) values with one field inversion.
fn batch_inv(v: &[Fe]) -> Vec<Fe> {
    let mut pre = Vec::with_capacity(v.len());
    let mut acc: Fe = [1, 0, 0, 0];
    for x in v {
        pre.push(acc);
        acc = mul(&acc, x);
    }
    let mut i = inv(&acc);
    let mut out = vec![[0u64; 4]; v.len()];
    for k in (0..v.len()).rev() {
        out[k] = mul(&i, &pre[k]);
        i = mul(&i, &v[k]);
    }
    out
}

type Pt = (Fe, Fe);

/// 2 * p for each point (none has y = 0 on this curve).
fn double_all(pts: &[Pt]) -> Vec<Pt> {
    let den: Vec<Fe> = pts.iter().map(|(_, y)| norm(sub(&[0; 4], &sub(&[0; 4], &mul(y, &[2, 0, 0, 0]))))).collect();
    let inv = batch_inv(&den);
    pts.iter().zip(inv.iter()).map(|((x, y), i)| {
        let xx = mul(x, x);
        let l = mul(&mul(&xx, &[3, 0, 0, 0]), i);
        let x3 = sub(&sub(&mul(&l, &l), x), x);
        let y3 = sub(&mul(&l, &sub(x, &x3)), y);
        (x3, y3)
    }).collect()
}

/// p + q for each p (p is never q or -q in the tables).
fn add_all(pts: &[Pt], q: &Pt) -> Vec<Pt> {
    let den: Vec<Fe> = pts.iter().map(|(x, _)| sub(&q.0, x)).collect();
    let inv = batch_inv(&den);
    pts.iter().zip(inv.iter()).map(|((x, y), i)| {
        let l = mul(&sub(&q.1, y), i);
        let x3 = sub(&sub(&mul(&l, &l), x), &q.0);
        let y3 = sub(&mul(&l, &sub(x, &x3)), y);
        (x3, y3)
    }).collect()
}

/// g256 of the node's constants.hpp and the modulus 2^256 - 36113 of its fixed-base powers.
const G256: Fe = [0x43d782e9b25aae2b, 0x1d4342fa7317c716, 0xb1f0dd8aee8aa6e2, 0x49158f5d1ca2d69c];
const C_F256: u64 = 36113;

/// g256^x from table[row][digit]: for each `window`-bit digit position, every power g^(j * 2^(window * row)),
/// j = 0..2^window. `window` must divide 256 (8 or 16).
pub fn pow256_table(window: u32) -> Vec<u64> {
    let rows = (256 + window as usize - 1) / window as usize;
    let n = 1usize << window;
    let mut out = Vec::with_capacity(rows * n * 4);
    let mut base = G256;
    for _ in 0..rows {
        let mut cur: Fe = [1, 0, 0, 0];
        for _ in 0..n {
            out.extend_from_slice(&cur);
            cur = mul_c(&cur, &base, C_F256);
        }
        base = cur; // base^(2^window)
    }
    out
}

/// Number of window positions for a window of `window` bits.
pub fn digits(window: u32) -> usize {
    256usize.div_ceil(window as usize)
}

/// One curve's rows: [digits][2^window - 1] points, x then y, 4 limbs each.
fn curve_table(base: Pt, window: u32) -> Vec<u64> {
    let entries = (1usize << window) - 1;
    let nd = digits(window);
    let mut out = Vec::with_capacity(nd * entries * 8);
    let mut b = base;
    for _ in 0..nd {
        // row[j - 1] = j * b, built level by level: 2k from k by doubling, 2k + 1 from 2k by adding b
        let mut row: Vec<Pt> = Vec::with_capacity(entries);
        row.push(b);
        let mut lo = 1usize; // the last finished level holds j in lo..2*lo
        while row.len() < entries {
            let level: Vec<Pt> = row[lo - 1..2 * lo - 1].to_vec();
            let even = double_all(&level);
            let odd = add_all(&even, &b);
            for k in 0..level.len() {
                row.push(even[k]);
                row.push(odd[k]);
            }
            lo *= 2;
        }
        // next base: 2^window * b = 2 * (2^(window-1) * b)
        b = double_all(&[row[(1usize << (window - 1)) - 1]])[0];
        for (x, y) in &row {
            out.extend_from_slice(x);
            out.extend_from_slice(y);
        }
    }
    out
}

/// The whole table: the four curves one after the other (built on four threads).
pub fn ec_table(window: u32) -> Vec<u64> {
    let handles: Vec<_> = POINTS.iter().map(|p| { let p = *p; std::thread::spawn(move || curve_table(p, window)) }).collect();
    let mut out = Vec::new();
    for h in handles {
        out.extend(h.join().expect("table thread"));
    }
    out
}

// ---- tables of the fast NVIDIA kernel (tools/bc3gpu/bc3_fast.cl) ---------------------------------
// These run to gigabytes, so they are made row by row on all processor cores and handed to `put`
// (word offset in the table, words) as they come.

/// Curve rows for signed digits of `w` bits: 256 / w + 1 digits, j * 2^(w * d) * P for j = 1..=2^(w-1);
/// the top digit is unsigned and has only the bits that are left.
pub fn signed_digits(w: u32) -> usize {
    256 / w as usize + 1
}
fn signed_row_len(w: u32, d: usize) -> usize {
    if d + 1 == signed_digits(w) { 1 << (256 - w as usize * d) } else { 1 << (w - 1) }
}
/// Words in the whole curve table.
pub fn signed_ec_words(w: u32) -> usize {
    4 * 8 * (0..signed_digits(w)).map(|d| signed_row_len(w, d)).sum::<usize>()
}

/// j * b for j = 1..=n (n a power of two), doubling the finished part each time.
fn multiples(b: Pt, n: usize) -> Vec<Pt> {
    let mut row = Vec::with_capacity(n);
    row.push(b);
    while row.len() < n {
        let k = row.len();
        let top = row[k - 1];
        let mut next = add_all(&row[..k - 1], &top); // j + k for j < k
        next.push(double_all(&[top])[0]);
        row.extend(next);
    }
    row
}

fn in_order<T: Send>(jobs: usize, make: impl Fn(usize) -> T + Sync, mut put: impl FnMut(usize, T) -> Result<(), String>) -> Result<(), String> {
    use rayon::prelude::*;
    let step = rayon::current_num_threads().clamp(1, 16);
    for from in (0..jobs).step_by(step) {
        let part: Vec<T> = (from..jobs.min(from + step)).into_par_iter().map(&make).collect();
        for (i, t) in part.into_iter().enumerate() {
            put(from + i, t)?;
        }
    }
    Ok(())
}

pub fn signed_ec_table(w: u32, mut put: impl FnMut(usize, &[u64]) -> Result<(), String>) -> Result<(), String> {
    let nd = signed_digits(w);
    // first entry of each row: 2^(w * d) * P
    let mut bases: Vec<Pt> = Vec::with_capacity(4 * nd);
    for p in POINTS {
        let mut b = p;
        for _ in 0..nd {
            bases.push(b);
            for _ in 0..w {
                b = double_all(&[b])[0];
            }
        }
    }
    let curve: usize = (0..nd).map(|d| signed_row_len(w, d)).sum();
    let make = |i: usize| -> Vec<u64> {
        multiples(bases[i], signed_row_len(w, i % nd)).iter().flat_map(|(x, y)| x.iter().chain(y.iter()).copied()).collect()
    };
    in_order(4 * nd, make, |i, words| put(8 * ((i / nd) * curve + ((i % nd) << (w - 1))), &words))
}

/// Digits of the fixed-base powers with `w` bits per row, and the words of their table (the last row is short).
fn pow_rows(w: u32) -> usize {
    256usize.div_ceil(w as usize)
}
fn pow_row_len(w: u32, i: usize) -> usize {
    1 << (256 - w as usize * i).min(w as usize)
}
pub fn pow256_words(w: u32) -> usize {
    4 * (0..pow_rows(w)).map(|i| pow_row_len(w, i)).sum::<usize>()
}
pub fn pow256_rows(w: u32, mut put: impl FnMut(usize, &[u64]) -> Result<(), String>) -> Result<(), String> {
    let mut bases = Vec::new();
    let mut b = G256;
    for _ in 0..pow_rows(w) {
        bases.push(b);
        for _ in 0..w {
            b = mul_c(&b, &b, C_F256);
        }
    }
    let make = |i: usize| -> Vec<u64> {
        let mut cur: Fe = [1, 0, 0, 0];
        let mut out = Vec::with_capacity(4 * pow_row_len(w, i));
        for _ in 0..pow_row_len(w, i) {
            out.extend_from_slice(&cur);
            cur = mul_c(&cur, &bases[i], C_F256);
        }
        out
    };
    in_order(bases.len(), make, |i, words| put(4 * (i << w), &words))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The 8-bit table must be the one made from the reference model (tools/bc3gpu/gen_tables.py).
    #[test]
    fn eight_bit_table_matches_the_reference() {
        let want: Vec<u64> = include_bytes!("../../assets/bc3/ectab.bin").chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
        let got = ec_table(8);
        assert_eq!(got.len(), want.len());
        assert!(got == want, "table differs from the reference");
    }

    /// The 8-bit power table must be the one made from the reference model.
    #[test]
    fn eight_bit_power_table_matches_the_reference() {
        let want: Vec<u64> = include_bytes!("../../assets/bc3/pow256.bin").chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
        assert!(pow256_table(8) == want, "table differs from the reference");
        assert_eq!(pow256_table(16).len(), 16 * 65536 * 4);
    }

    #[test]
    fn field_inverse() {
        let a: Fe = [0x1234_5678_9abc_def0, 7, 0, 0x0fff_ffff_ffff_ffff];
        assert_eq!(mul(&a, &inv(&a)), [1, 0, 0, 0]);
    }

    /// The rows of the fast kernel's tables hold the same points and powers as the plain tables.
    #[test]
    fn signed_and_wide_rows_match_the_plain_tables() {
        let w = 10;
        let mut got = vec![0u64; signed_ec_words(w)];
        signed_ec_table(w, |at, v| { got[at..at + v.len()].copy_from_slice(v); Ok(()) }).unwrap();
        let plain = ec_table(w);
        let (nd, plain_row, curve) = (signed_digits(w), (1usize << w) - 1, signed_ec_words(w) / 4);
        for c in 0..4 {
            for d in 0..nd {
                let n = signed_row_len(w, d).min(plain_row);
                let a = c * curve + 8 * (d << (w - 1));
                let b = 8 * (c * digits(w) * plain_row + d * plain_row);
                assert!(got[a..a + 8 * n] == plain[b..b + 8 * n], "curve {c} digit {d}");
            }
        }
        let mut pw = vec![0u64; pow256_words(w)];
        pow256_rows(w, |at, v| { pw[at..at + v.len()].copy_from_slice(v); Ok(()) }).unwrap();
        assert!(pw[..] == pow256_table(w)[..pw.len()]);
    }
}
