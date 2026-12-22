//! qhash, the proof of work of Qubitcoin (superquantum.io/qubitcoin): the block hash is
//! SHA-256( SHA-256(header) | sixteen fixed-point numbers ), where the numbers are the <Z>
//! expectation values of a 16-qubit, 2-layer circuit whose rotation angles are the hex digits of
//! SHA-256(header).
//!
//! The reference node simulates the circuit's 65,536 amplitudes. The same sixteen values follow
//! exactly from the circuit's shape: rotations V_k on |0>, a CNOT ladder, rotations U_k, a CNOT
//! ladder, measure Z. Pulled back through the last ladder Z_q becomes Z_0..Z_q, and through U_k
//! each Z becomes M_k = U_k^+ Z U_k (the RZ part drops out). The state after the first ladder has
//! amplitudes prod_k u_k[x_k ^ x_{k-1}], a chain with a one-bit link, so each expectation is a
//! product of sixteen 2x2 steps. This is the reference the graphics-card kernel is checked against;
//! it reproduces every block hash of the Qubitcoin chain.

use sha2::{Digest, Sha256};
use std::f64::consts::PI;

pub const QUBITS: usize = 16;

/// From this block time on every angle gets half a step added (the rule set mined today).
pub const ANGLE_OFFSET_TIME: u32 = 1_758_762_000;
/// Block times from which a hash with 32 / at least 24 / at least 8 zero bytes among the sixteen
/// numbers is replaced by all ones (never a valid block).
const ZERO_RULES: [(usize, u32); 3] = [(32, 1_753_105_444), (24, 1_753_305_380), (8, 1_754_220_531)];

/// How many zero bytes among the sixteen numbers void a hash at this block time (0: no rule yet).
pub fn void_zeroes(ntime: u32) -> usize {
    ZERO_RULES.iter().filter(|&&(_, from)| ntime >= from).map(|&(n, _)| n).min().unwrap_or(0)
}

/// The sixteen <Z_q> for the 64 hex digits of SHA-256(header).
pub fn expectations(nibbles: &[u8; 64], angle_offset: u32) -> [f64; QUBITS] {
    let angle = |n: u8| (2 * n as u32 + angle_offset) as f64 * PI / 32.0;
    // layer-0 amplitudes u_k[0], u_k[1] and M_k = [[m00, m01], [m01, -m00]]
    let (mut ur, mut ui) = ([[0f64; 2]; QUBITS], [[0f64; 2]; QUBITS]);
    let (mut m00, mut m01) = ([0f64; QUBITS], [0f64; QUBITS]);
    for k in 0..QUBITS {
        let (a0, b0, a1) = (angle(nibbles[k]), angle(nibbles[QUBITS + k]), angle(nibbles[2 * QUBITS + k]));
        let (c, s) = (a0.cos(), a0.sin());
        ur[k] = [c * b0.cos(), s * b0.cos()];
        ui[k] = [-c * b0.sin(), s * b0.sin()];
        m00[k] = (2.0 * a1).cos();
        m01[k] = -(2.0 * a1).sin();
    }
    // rho(x, y): sum over the earlier sites of conj(phi(..x)) phi(..y) with M_0..M_k applied
    let (mut rr, mut ri) = ([[1.0, 0.0], [0.0, 0.0]], [[0f64; 2]; 2]);
    let mut out = [0f64; QUBITS];
    for k in 0..QUBITS {
        let (mut nr, mut ni) = ([[0f64; 2]; 2], [[0f64; 2]; 2]);
        for xp in 0..2 {
            for yp in 0..2 {
                let (mut sr, mut si) = (0f64, 0f64);
                for x in 0..2 {
                    for y in 0..2 {
                        // conj(u[xp^x]) * u[yp^y]
                        let (ar, ai) = (ur[k][xp ^ x], -ui[k][xp ^ x]);
                        let (br, bi) = (ur[k][yp ^ y], ui[k][yp ^ y]);
                        let (pr, pi) = (ar * br - ai * bi, ar * bi + ai * br);
                        sr += rr[x][y] * pr - ri[x][y] * pi;
                        si += rr[x][y] * pi + ri[x][y] * pr;
                    }
                }
                let w = if xp == yp { if xp == 1 { -m00[k] } else { m00[k] } } else { m01[k] };
                nr[xp][yp] = sr * w;
                ni[xp][yp] = si * w;
            }
        }
        (rr, ri) = (nr, ni);
        // close the chain: the sites after k carry the identity
        let cross = if k + 1 < QUBITS { 2.0 * (ur[k + 1][0] * ur[k + 1][1] + ui[k + 1][0] * ui[k + 1][1]) } else { 1.0 };
        out[k] = rr[0][0] + rr[1][1] + cross * (rr[0][1] + rr[1][0]);
    }
    out
}

/// The node's fixed-point form of an expectation: 15 fractional bits, rounded half away from zero,
/// kept as 16 bits.
pub fn to_fixed(v: f64) -> i16 {
    let x = if v >= 0.0 { v * 32768.0 + 0.5 } else { v * 32768.0 - 0.5 };
    x as i32 as i16
}

/// Block hash of an 80-byte header, in the node's byte order (reverse it for display; as a number
/// it is little-endian, like a Bitcoin hash).
pub fn hash(header: &[u8; 80]) -> [u8; 32] {
    let ntime = u32::from_le_bytes(header[68..72].try_into().unwrap());
    let first: [u8; 32] = Sha256::digest(header).into();
    let mut nibbles = [0u8; 64];
    for (i, b) in first.iter().enumerate() {
        nibbles[2 * i] = b >> 4;
        nibbles[2 * i + 1] = b & 15;
    }
    let ex = expectations(&nibbles, (ntime >= ANGLE_OFFSET_TIME) as u32);
    let mut h = Sha256::new();
    h.update(first);
    let mut zeroes = 0;
    for e in ex {
        let b = to_fixed(e).to_le_bytes();
        zeroes += b.iter().filter(|&&x| x == 0).count();
        h.update(b);
    }
    let void = void_zeroes(ntime);
    if void != 0 && zeroes >= void {
        return [0xff; 32];
    }
    h.finalize().into()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block_hash(header_hex: &str) -> String {
        let mut h = hash(&hex::decode(header_hex).unwrap().try_into().unwrap());
        h.reverse();
        hex::encode(h)
    }

    /// Real Qubitcoin mainnet headers and their block hashes, one from each rule set.
    #[test]
    fn real_blocks() {
        let blocks = [
            // genesis
            ("040000000000000000000000000000000000000000000000000000000000000000000000af8b22048cd16e5f4d091b8efaca699bcaab143214608e4cd07722631d67a8684fda1e67ffff051e0062b97c",
             "00000021cce0cd4553ffc5545f38c6ec2696783f87a1252818f07c52bf9b362b"),
            // block 30000
            ("040000205cec6b9d4278019d7f6180ee8b763b61df5c14e91612485c47a0e68c0c0000004bffcd573eb7d7d5c3a4ce29a81e89991962c7c16d811ef0d8274cf45f4775c4ea982468772e331dd0120000",
             "0000001201cfbd8b1bc68ff645d1159dec8d9df4deaaeaf4127b26e055423ae8"),
            // block 42813, after the second zero-byte rule
            ("04000020a24dc59785c2c7ade7aeb5f5991affb7050f1aa712b25d6fea70c80700000000f3f928f8e28d6472f23fa8db680f20bc6ff0fccb98e43f755b58bb8fc3d8fb03605781680486141c8f7c2200",
             "00000000103811af89bb0645c168974c80509d9df4237aea6dafa3a93a1e3b2f"),
            // block 45473, after the third zero-byte rule
            ("04000020209b55cabbaa68c86fe582a68f6211a9fbe5eee337f7cb349103560100000000bea57d555e353e04a20616ca7ad7f7fdb78ab73a63a5cfb620ff34a02370573822488f681357011c001a70be",
             "0000000000ac0a13401584b52d81e06e7d450a1a0c5e91e362bb0ee41fe94226"),
            // block 55312, the first with the angle offset
            ("0400002080dc7ad4ed2b82a47392fb68ddf3f23207c1ace8a56b4847ee59010000000000c99659fb576839e234239aac083b57134521f464860ed8d88b2ba629472757b1d598d468a273011bffc10eb5",
             "000000000000c88b51270132b6ed789803384c42c9b85e649c211dc78d02030c"),
            // block 100000
            ("04000020bcd3d11f3353794110a0dd38a4a6991a13a2fc9b6a55c2b6db010000000000002e5b991fa53206d7389224cc82758cb09fb92581a9dc05d423cd100d801ad8a668c75f6a2c7d091ae0b90270",
             "00000000000005daca4b44930e2899f46b68be4802c60a90e761d4c5627b3dd0"),
            // block 121875
            ("04000020034b38f450ded2ec5a70fa92646166dade9a1eefb2ccecb962000000000000007ba85b314a2d1db80af52b57ea90bd6d3220252926f1c9f52f2b119d62e8547de41e2a6b7d78101a29111031",
             "0000000000000d125bb28f17ca23c9934366e0306bfa2dcae056e898d998caf1"),
        ];
        for (header, want) in blocks {
            assert_eq!(block_hash(header), want);
        }
    }

    #[test]
    fn fixed_point_rounds_half_away_from_zero() {
        assert_eq!(to_fixed(0.0), 0);
        assert_eq!(to_fixed(0.5), 16384);
        assert_eq!(to_fixed(-0.5), -16384);
        assert_eq!(to_fixed(1.4 / 32768.0), 1);
        assert_eq!(to_fixed(-1.6 / 32768.0), -2);
        // +1 does not fit in 16 bits and wraps, as in the node
        assert_eq!(to_fixed(1.0), i16::MIN);
    }

    /// With every angle at a multiple of pi/2 the circuit is classical, so each <Z> is exactly +1 or -1.
    #[test]
    fn classical_angles_give_plus_or_minus_one() {
        // digit 8 without the offset is the angle pi/2: RY flips the qubit
        let mut n = [0u8; 64];
        n[0] = 8;
        let e = expectations(&n, 0);
        // qubit 0 is flipped once; the first ladder flips everything after it, the second ladder
        // turns that into alternating parities
        for (q, v) in e.iter().enumerate() {
            assert!((v.abs() - 1.0).abs() < 1e-12, "qubit {q}: {v}");
        }
        assert!((e[0] + 1.0).abs() < 1e-12);
        assert!((e[1] - 1.0).abs() < 1e-12);
    }
}
