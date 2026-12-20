// Host side of the Equihash (144,5) solver for ExchangeCoin (EXCC).
//
// Derived from the ExchangeCoin project's miner (https://github.com/EXCCoin/gominer, commit b996c18,
// eqcuda1445/solver_details.cuh and solver.cu):
//   Copyright (c) 2016 John Tromp
//   Copyright (c) 2018-2026 The ExchangeCoin team
// Licensed under the GNU General Public License v3 (see LICENSE.gominer in this folder).
//
// The graphics-card kernels are that project's (tools/exccgpu/eqcuda1445, built into
// kernels/excc_eq1445.ptx). This file prepares the BLAKE2b state the kernels start from, packs the
// 32 indices of a solution into the 100 bytes that go into a block, and checks a solution on the CPU.
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include "blake/blake2.h"

#define WN 144
#define WK 5
#define DIGITBITS (WN / (WK + 1))
#define PROOFSIZE (1 << WK)
#define HASHESPERBLAKE (512 / WN)
#define HASHOUT (HASHESPERBLAKE * WN / 8)
#define COMPRESSED_SOL_SIZE (PROOFSIZE * (DIGITBITS + 1) / 8)

typedef uint32_t u32;
typedef unsigned char uchar;

// the kernels read this structure straight from card memory: its layout must not change
static_assert(sizeof(blake2b_state) == 196, "blake2b_state layout");

static void setperson_p(blake2b_state *ctx, const char *person8) {
    blake2b_param P;
    memset(&P, 0, sizeof(blake2b_param));
    P.fanout = 1;
    P.depth = 1;
    P.digest_length = (512 / WN) * WN / 8;
    memcpy(P.personal, person8, 8);
    const u32 n = WN, k = WK; // little-endian hosts only (x86-64)
    memcpy(P.personal + 8, &n, 4);
    memcpy(P.personal + 12, &k, 4);
    blake2b_init_param(ctx, &P);
}

static void setperson(blake2b_state *ctx) { setperson_p(ctx, "ZcashPoW"); }

static void genhash(const blake2b_state *ctx, u32 idx, uchar *hash) {
    blake2b_state state = *ctx;
    u32 leb = idx / HASHESPERBLAKE;
    blake2b_update(&state, (uchar *)&leb, sizeof(u32));
    uchar blakehash[HASHOUT];
    blake2b_final(&state, blakehash, HASHOUT);
    memcpy(hash, blakehash + (idx % HASHESPERBLAKE) * WN / 8, WN / 8);
}

// 0 = valid
static int verifyrec(const blake2b_state *ctx, const u32 *indices, uchar *hash, int r) {
    if (r == 0) {
        genhash(ctx, *indices, hash);
        return 0;
    }
    const u32 *indices1 = indices + u32(1 << (r - 1));
    if (*indices >= *indices1)
        return 3; // out of order
    uchar hash0[WN / 8], hash1[WN / 8];
    int v = verifyrec(ctx, indices, hash0, r - 1);
    if (v)
        return v;
    v = verifyrec(ctx, indices1, hash1, r - 1);
    if (v)
        return v;
    for (int i = 0; i < WN / 8; i++)
        hash[i] = hash0[i] ^ hash1[i];
    int i, b = r < WK ? r * DIGITBITS : WN;
    for (i = 0; i < b / 8; i++)
        if (hash[i])
            return 4; // nonzero xor
    if ((b % 8) && hash[i] >> (8 - (b % 8)))
        return 4;
    return 0;
}

static int compu32(const void *pa, const void *pb) {
    u32 a = *(u32 *)pa, b = *(u32 *)pb;
    return a < b ? -1 : a == b ? 0 : +1;
}

static bool duped(const u32 *prf) {
    u32 sortprf[PROOFSIZE];
    memcpy(sortprf, prf, sizeof(sortprf));
    qsort(sortprf, PROOFSIZE, sizeof(u32), &compu32);
    for (u32 i = 1; i < PROOFSIZE; i++)
        if (sortprf[i] <= sortprf[i - 1])
            return true;
    return false;
}

extern "C" {

// BLAKE2b state after the 180-byte header with `nonce` written at offset 140 (196 bytes out).
void mh_excc_setstate(uint8_t *state, const uint8_t *header, uint32_t nonce) {
    blake2b_state ctx;
    setperson(&ctx);
    uint8_t local[180];
    memcpy(local, header, 180);
    memcpy(local + 140, &nonce, 4);
    blake2b_update(&ctx, local, 180);
    memcpy(state, &ctx, sizeof(ctx));
}

// Pack 32 indices (25 bits each, big-endian bit order) into 100 bytes. Returns 0 when the
// indices repeat (not a usable solution), 1 otherwise.
int mh_excc_compress(const uint32_t *sol, uint8_t *output) {
    if (duped(sol))
        return 0;
    uchar b;
    for (u32 i = 0, j = 0, bits_left = DIGITBITS + 1; j < COMPRESSED_SOL_SIZE; output[j++] = b) {
        if (bits_left >= 8) {
            b = sol[i] >> (bits_left -= 8);
        } else {
            b = sol[i];
            b <<= (8 - bits_left);
            bits_left += DIGITBITS + 1 - 8;
            b |= sol[++i] >> bits_left;
        }
    }
    return 1;
}

// Check 32 indices against a 180-byte header (the nonce already in place). 0 = valid.
int mh_excc_verify(const uint8_t *header, const uint32_t *sol) {
    if (duped(sol))
        return 2;
    blake2b_state ctx;
    setperson(&ctx);
    blake2b_update(&ctx, header, 180);
    uchar hash[WN / 8];
    return verifyrec(&ctx, sol, hash, WK);
}


// Zcash-style coins (BitcoinZ: personalization "BitcoinZ"): the BLAKE2b state after a whole
// header of `len` bytes (140 for Zcash-style headers, nonce included).
void mh_eq1445_setstate_p(uint8_t *state, const char *person8, const uint8_t *data, uint32_t len) {
    blake2b_state ctx;
    setperson_p(&ctx, person8);
    blake2b_update(&ctx, data, len);
    memcpy(state, &ctx, sizeof(ctx));
}

// Check 32 indices against a header of `len` bytes with the given personalization. 0 = valid.
int mh_eq1445_verify_p(const char *person8, const uint8_t *data, uint32_t len, const uint32_t *sol) {
    if (duped(sol))
        return 2;
    blake2b_state ctx;
    setperson_p(&ctx, person8);
    blake2b_update(&ctx, data, len);
    uchar hash[WN / 8];
    return verifyrec(&ctx, sol, hash, WK);
}

}
