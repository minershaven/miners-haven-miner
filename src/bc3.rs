//! BC3Hash, the proof of work of BitcoinIII (BC3) since block 64360, through the node's own code in
//! native/bc3hash. The hash input is the plain 80-byte Bitcoin header.

use std::sync::OnceLock;

unsafe extern "C" {
    fn mhb_init() -> i32;
    fn mhb_hash(data: *const u8, len: usize, out: *mut u8) -> i32;
}

static READY: OnceLock<bool> = OnceLock::new();

/// Builds the shared tables once and checks the node's start-up vector. False means this build
/// computes wrong hashes and must not mine.
pub fn ready() -> bool {
    *READY.get_or_init(|| unsafe { mhb_init() } == 0 && selftest_vector())
}

/// BC3Hash of `data`, in the byte order the node keeps its hashes (little-endian number).
pub fn hash(data: &[u8]) -> [u8; 32] {
    let mut out = [0xffu8; 32];
    if unsafe { mhb_hash(data.as_ptr(), data.len(), out.as_mut_ptr()) } != 0 {
        out = [0xff; 32]; // never a share
    }
    out
}

/// The vector the BitcoinIII node checks at start-up: bytes 0..79 with version 0x20000800.
fn selftest_vector() -> bool {
    let mut h = [0u8; 80];
    for (i, b) in h.iter_mut().enumerate() {
        *b = i as u8;
    }
    h[..4].copy_from_slice(&0x2000_0800u32.to_le_bytes());
    hex::encode(hash(&h)) == "8ac68f8041fc6f33b708ee9cb86341c3b1595af0d284cbd778e4653998e92b5d"
}

/// (height, block hash as the explorer shows it, 80-byte header hex) of real BitcoinIII blocks.
pub const SELFTEST_BLOCKS: &[(u32, &str, &str)] = &[
    (64360, "000000000da56f194224134e40a1d3d93fd1aa6bd00d54d3b59b2f1e8c823b06", "000800209219cef2cf201ada2bce40a334827e0994a32ed3f3253b8bcc080000000000006b865962c670dd6108a7f88c031cb83e59bfd29de69395d32ea557ff5025ac97b236cc6af0ff0f1cab155b28"),
    (64361, "0000000005057e26c0249d957ddfb7cf790caf36a86cd9ac2668f46a9e4ed798", "00080020063b828c1e2f9bb5d3540dd06baad13fd9d3a1404e132442196fa50d00000000eab32cb1154d284ecb90ff9ce7ed6544720173cd68999da94adda156747cfc1d0a43cd6af0ff0f1c15ba5100"),
    (70000, "00000000202fa88f1ee72cc63e69dcec32ac2ddbe8fd816b11123ce1bea03827", "00080020fe7fdedaca665a3f48af682cd1d853290183fa0613b83b1e3ad4b808000000005c4825de091ea404c780701a0b228da674511e19f37949d47ecb3eeb18865505ec87026b9464201c55605f3b"),
    (72890, "000000000cf56a699671c168d7a47258a737d5ef07087e38598ca9fe6394f54c", "00080020be5daaa65df8110d34c2b54834ba2499505afd1f9bd04ba378d3d20700000000b3ccb3abc90e35a27235d158bf827898eddaa53d049c5e60583ebba9e98ce22f3ae71c6b44ae1f1c01397abf"),
    (72891, "000000001d105c420c4f17a7969b79d679a490144fd026fbc91eb3c5cd45758c", "000800204cf59463fea98c59387e0807efd537a75872a4d768c17196696af50c000000003c6832ea60f6025b7d5c69d7c1593c7327f52580b3ca017021de07600e13457263e71c6bb8a61f1c3ab3946c"),
];

/// Real blocks must hash to their block hash. Returns (name, passed).
pub fn selftest() -> Vec<(String, bool)> {
    let mut v = vec![("BC3Hash node vector".to_string(), ready())];
    for (height, want, header) in SELFTEST_BLOCKS {
        let mut h = hash(&hex::decode(header).unwrap());
        h.reverse();
        v.push((format!("BC3Hash block {height}"), hex::encode(h) == *want));
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn node_vector_and_real_blocks() {
        for (name, ok) in selftest() {
            assert!(ok, "{name}");
        }
    }

    /// The last block mined with the old proof of work (SHA3-256t) must not match BC3Hash.
    #[test]
    fn block_before_the_fork_does_not_match() {
        let header = hex::decode("00100020fbcea2c7b1a1a12724cc1196928118dbbd134d3dcf89b75d671700000000000034a0f879b0b1b3ceb8d8d91d1e02d575e705b3ef43ed2ce6e5ed509e4062b2515a34cc6a05db421ab5d8bc80").unwrap();
        let mut h = hash(&header);
        h.reverse();
        assert_ne!(hex::encode(h), "00000000000008cc8b3b25f3d32ea394097e8234a340ce2bda1a20cff2ce1992");
    }
}
