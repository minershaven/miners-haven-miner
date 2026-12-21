// Runs the fast NVIDIA kernel's code on the processor and compares it with the BitcoinIII node's hash.
// Built and run by cputest_fast.sh.
#include <bc3/bc3.hpp>
#include <secp256k1.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
static thread_local unsigned long g_id;
#define BC3_CUDA 1
typedef unsigned long ulong; typedef unsigned int uint; typedef unsigned char uchar;
typedef unsigned __int128 u128; typedef __int128 s128;
#define KERNEL
#define PLAIN_KERNEL static inline
#define DEVICE static inline
#define INLINE static inline __attribute__((always_inline))
DEVICE ulong mul_hi(ulong a, ulong b) { return (ulong)(((u128)a * b) >> 64); }
DEVICE long mul_hi(long a, long b) { return (long)(((s128)a * b) >> 64); }
DEVICE ulong rotate(ulong x, ulong n) { n &= 63; return (x << n) | (x >> ((64 - n) & 63)); }
DEVICE uint rotate(uint x, uint n) { n &= 31; return (x << n) | (x >> ((32 - n) & 31)); }
#define NOUNROLL
#define atomic_inc(p) __sync_fetch_and_add(p, 1u)
#define get_global_id(d) g_id
namespace gpu {
#include "body.h"
}
using gpu::u64;
static std::vector<u64> file(const char *p) { FILE *f = fopen(p, "rb"); if (!f) { perror(p); exit(2); } std::vector<u64> v; u64 x; while (fread(&x, 8, 1, f) == 1) v.push_back(x); fclose(f); return v; }
static u64 be(const unsigned char *p) { u64 v = 0; for (int i = 0; i < 8; i++) v = v << 8 | p[i]; return v; }
int main(int argc, char **argv)
{
    std::string dir = argv[1]; int rounds = atoi(argv[2]);
    auto p64 = file((dir + "/pow64.bin").c_str()), p128 = file((dir + "/pow128.bin").c_str()), p8 = file((dir + "/pow256.bin").c_str()), e8 = file((dir + "/ectab.bin").c_str());
    // fixed-base powers with FPW-bit rows: row base g^(2^(FPW i)), from the 8-bit table
    std::vector<u64> fp;
    for (int i = 0; i < FPD; i++) {
        u64 x[4] = {0, 0, 0, 0}, base[4], cur[4] = {1, 0, 0, 0}; x[i * FPW / 64] = 1ul << (i * FPW % 64);
        gpu::m_fixed_power256(base, x, p8.data(), C_F256);
        int n = i == FPD - 1 ? 1 << (256 - FPW * i) : 1 << FPW;
        for (int j = 0; j < n; j++) { fp.insert(fp.end(), cur, cur + 4); gpu::m_mul(cur, cur, base, C_F256, 4); }
    }
    // signed-digit curve rows, by libsecp256k1
    auto *ctx = secp256k1_context_create(SECP256K1_CONTEXT_NONE);
    std::vector<u64> ec;
    for (int c = 0; c < 4; c++) {
        unsigned char enc[65] = {4}; const u64 *p = &e8[c * 32 * 255 * 8];
        for (int i = 0; i < 4; i++) for (int j = 0; j < 8; j++) { enc[1 + 8 * i + j] = p[3 - i] >> (56 - 8 * j); enc[33 + 8 * i + j] = p[7 - i] >> (56 - 8 * j); }
        secp256k1_pubkey b, r; if (!secp256k1_ec_pubkey_parse(ctx, &b, enc, 65)) return 3;
        for (int d = 0; d < ECD; d++) {
            r = b; int n = d == ECD - 1 ? EC_LAST : EC_ROW;
            for (int j = 1; j <= n; j++) {
                size_t l = 65; secp256k1_ec_pubkey_serialize(ctx, enc, &l, &r, SECP256K1_EC_UNCOMPRESSED);
                for (int i = 3; i >= 0; i--) ec.push_back(be(enc + 1 + 8 * i));
                for (int i = 3; i >= 0; i--) ec.push_back(be(enc + 33 + 8 * i));
                const secp256k1_pubkey *in[2] = {&r, j == n ? &r : &b}; secp256k1_pubkey o;
                if (!secp256k1_ec_pubkey_combine(ctx, &o, in, 2) && j == 1) in[1] = &b;
                r = o;
            }
            b = r;   // 2 * (2^(w-1) b)
        }
    }
    std::mt19937_64 rnd(5);
    int bad = 0, n = 0;
    for (int r = 0; r < rounds; r++) {
        std::vector<unsigned char> in(80 * BATCH), out(32 * BATCH);
        for (auto &x : in) x = rnd();
        if (!r) for (int i = 0; i < 80; i++) in[i] = 0;
        g_id = 0; gpu::fast_test(in.data(), out.data(), p64.data(), p128.data(), fp.data(), ec.data());
        for (int b = 0; b < BATCH; b++, n++) { auto d = bc3::bc3hash(&in[80 * b], 80); if (memcmp(d.data(), &out[32 * b], 32)) bad++; }
    }
    // the search kernel must report exactly the nonces at or below a target
    unsigned char h[80]; for (auto &x : h) x = rnd();
    u64 target[4] = {~0ul, ~0ul, ~0ul, ~0ul >> 2}; uint found[65] = {0}; int want = 0, hit = 0;
    for (g_id = 0; g_id < 8; g_id++) gpu::fast_search(h, 1000, target, found, 64, p64.data(), p128.data(), fp.data(), ec.data());
    for (uint x = 1000; x < 1000 + 8 * BATCH; x++) {
        memcpy(h + 76, &x, 4); auto d = bc3::bc3hash(h, 80);
        if (d[31] < 0x40) { want++; for (uint k = 0; k < found[0]; k++) hit += found[1 + k] == x; }
    }
    printf("windows %d/%d, batch %d: %d hashes, %d wrong; search found %u, expected %d, matching %d\n", ECW, FPW, BATCH, n, bad, found[0], want, hit);
    return bad || (int)found[0] != want || hit != want;
}
