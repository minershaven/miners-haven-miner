// Host side of the Equihash (192,7) solver (Ycash; kernels in kernels/eq1927.cu): prepares the BLAKE2b
// state for the card, puts a solution's 128 indices into the order the algorithm wants, checks it and packs
// it into the 400 bytes that go into a block.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include "blake/blake2.h"

namespace {
constexpr uint32_t N = 192, K = 7, PROOF = 1u << K, HASH = N / 8, DIGIT = 24;

void start(blake2b_state *ctx, const char *person8) {
    blake2b_param p;
    memset(&p, 0, sizeof(p));
    p.fanout = 1;
    p.depth = 1;
    p.digest_length = 2 * HASH;
    memcpy(p.personal, person8, 8);
    memcpy(p.personal + 8, &N, 4); // little-endian hosts only (x86-64)
    memcpy(p.personal + 12, &K, 4);
    blake2b_init_param(ctx, &p);
}

// at every level the half with the smaller first index comes first
void order(uint32_t *s, uint32_t len) {
    if (len == 1)
        return;
    const uint32_t half = len / 2;
    order(s, half);
    order(s + half, half);
    if (s[0] > s[half])
        std::swap_ranges(s, s + half, s + half);
}

int check(const blake2b_state *ctx, const uint32_t *s, uint32_t level, uint8_t *hash) {
    if (level == 0) {
        blake2b_state state = *ctx;
        const uint32_t block = s[0] / 2;
        uint8_t out[2 * HASH];
        blake2b_update(&state, (const uint8_t *)&block, 4);
        blake2b_final(&state, out, sizeof(out));
        memcpy(hash, out + (s[0] & 1) * HASH, HASH);
        return 0;
    }
    const uint32_t half = 1u << (level - 1);
    if (s[0] >= s[half])
        return 3;
    uint8_t a[HASH], b[HASH];
    int r = check(ctx, s, level - 1, a);
    if (!r)
        r = check(ctx, s + half, level - 1, b);
    if (r)
        return r;
    for (uint32_t i = 0; i < HASH; ++i)
        hash[i] = a[i] ^ b[i];
    const uint32_t zero = level < K ? level * DIGIT / 8 : HASH;
    for (uint32_t i = 0; i < zero; ++i)
        if (hash[i])
            return 4;
    return 0;
}
} // namespace

extern "C" {

// What the card starts from for a 140-byte header: the chaining value after its first 128 bytes, then the last 12.
void mh_eq1927_job(const char *person8, const uint8_t *header, uint64_t *h8, uint8_t *rest12) {
    blake2b_state ctx;
    start(&ctx, person8);
    blake2b_update(&ctx, header, 128);
    blake2b_update(&ctx, header + 128, 12); // more input: now the first block has been compressed
    memcpy(h8, ctx.h, 64);
    memcpy(rest12, header + 128, 12);
}

void mh_eq1927_order(uint32_t *sol) { order(sol, PROOF); }

// Check 128 ordered indices against a 140-byte header. 0 = valid.
int mh_eq1927_verify(const char *person8, const uint8_t *header, const uint32_t *sol) {
    uint32_t sorted[PROOF];
    memcpy(sorted, sol, sizeof(sorted));
    std::sort(sorted, sorted + PROOF);
    if (std::adjacent_find(sorted, sorted + PROOF) != sorted + PROOF || sorted[PROOF - 1] >> (DIGIT + 1))
        return 2;
    blake2b_state ctx;
    start(&ctx, person8);
    blake2b_update(&ctx, header, 140);
    uint8_t hash[HASH];
    return check(&ctx, sol, K, hash);
}
}
