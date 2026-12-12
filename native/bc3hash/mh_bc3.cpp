// Miners Haven Miner: C interface to BC3Hash, the proof of work of BitcoinIII (BC3) since block 64360.
// bc3/ is the BitcoinIII node's own src/crypto/bc3 (MIT, see COPYING.bitcoiniii), unchanged, and
// secp256k1/ is the copy of libsecp256k1 the node builds against (MIT).
#include <bc3/bc3.hpp>
#include <cstddef>
#include <cstdint>
#include <cstring>

extern "C" {

// builds the shared tables (about 7 MB); 0 on success
int mhb_init()
{
    try { bc3::initialize(); return 0; } catch (...) { return 1; }
}

// BC3Hash of `len` bytes (the 80-byte block header); out is in the node's uint256 byte order. 0 on success
int mhb_hash(const unsigned char *data, size_t len, unsigned char out[32])
{
    try {
        const bc3::Digest d = bc3::bc3hash(data, len);
        std::memcpy(out, d.data(), 32);
        return 0;
    } catch (...) {
        return 1;
    }
}

}
