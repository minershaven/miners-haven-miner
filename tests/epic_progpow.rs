//! Epic Cash's ProgPoW against the test vectors that ship with EpicCash/progpow-rust (pp_light/res).
use mhminer::gpu::progpow::{hash, Light, PROGPOW_EPIC};

#[test]
fn epic_vectors() {
    let text = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/epic_progpow_vectors.json")).unwrap();
    let v: serde_json::Value = serde_json::from_str(&text).unwrap();
    // [block, header hash, nonce, mix hash, final hash]
    for t in v.as_array().unwrap() {
        let h = t[0].as_u64().unwrap();
        let header: [u8; 32] = hex::decode(t[1].as_str().unwrap()).unwrap().try_into().unwrap();
        let nonce = u64::from_str_radix(t[2].as_str().unwrap(), 16).unwrap();
        let light = Light::new(PROGPOW_EPIC, h / PROGPOW_EPIC.epoch_length);
        let (fin, mix) = hash(&light, h, &header, nonce);
        assert_eq!(hex::encode(mix), t[3].as_str().unwrap(), "mix at {h}");
        assert_eq!(hex::encode(fin), t[4].as_str().unwrap(), "final at {h}");
    }
}
