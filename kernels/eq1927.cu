// Equihash (192,7) for NVIDIA cards (Ycash and other Zcash-style coins). Written for Miners Haven Miner.
//
// Wagner's algorithm on 2^25 hashes of 192 bits, eight digits of 24 bits. A table has 2^13 buckets: a digit's
// first 13 bits are the bucket an entry lies in, its last 11 bits are the key the entries of one bucket are
// matched by (in four parts, by the key's first two bits, so that a part fits into shared memory). Few buckets
// matter: the entries of a round land in random buckets, and the card's cache has to hold the end of every
// bucket at once or half-filled cache lines go back and forth to memory.
//
// Entries keep only the hash bits still to be matched, so each round shifts the hash left by 24 bits. The last
// 12 of the 192 bits are never stored (that saves a write per entry); the few thousand matches this leaves at
// the end are checked against the full hashes on the card.
//
// Tables, one entry each (a parent field is 13 + 13 bits of slots and 13 bits of bucket: lo 32, hi 7):
//   leaves   A: 128 bits of hash              P: uint2, 39 bits of hash, 25 bits of leaf number     167 bits
//   round 1  B: 128 bits of hash              P1: uint2 lo, 15 bits of hash | hi                    143 bits
//   round 2  A: 119 bits of hash              P2: uint2 lo, hi                                      119 bits
//   round 3  D: 95 bits of hash, lo           P3: one byte, hi                                       95 bits
//   round 4  A: 71 bits of hash | hi, lo                                                             71 bits
//   round 5  B: 47 bits of hash | hi, lo                                                             47 bits
//   round 6  C: uint2 lo, 23 bits of hash | hi                                                       23 bits
#include <cuda_runtime.h>
#include <stdint.h>
typedef uint32_t u32;
typedef uint64_t u64;
typedef uint16_t u16;
typedef unsigned char u8;

#ifndef BUCKET_BITS
#define BUCKET_BITS 13
#define SLOT_BITS 13
#define CAP 4544u
#define PART_BITS 2
#endif
#define BUCKETS (1u << BUCKET_BITS)
#define SLOT_MASK ((1u << SLOT_BITS) - 1)
#define PARTS (1u << PART_BITS)
#define KEY_BITS (24 - BUCKET_BITS)          // key bits left inside a bucket
#define HEAD_BITS (KEY_BITS - PART_BITS)     // of which the hash table of one part uses these
#define KEYS (1u << HEAD_BITS)
#define SEL 1280u                            // entries one part holds in shared memory
#define PROOF 128
#define MAXCAND 32768
#define MAXSOLS 16

// ---- BLAKE2b, second block of a 140-byte header: 12 header bytes, then the hash number ----

static constexpr unsigned char SIGMA[12][16] = {
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}, {14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3},
    {11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4}, {7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8},
    {9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13}, {2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9},
    {12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11}, {13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10},
    {6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5}, {10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0},
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}, {14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3}};

__device__ __forceinline__ u64 lohi(u32 lo, u32 hi) { return ((u64)hi << 32) | lo; }
__device__ __forceinline__ u64 ror32(u64 x) { return lohi((u32)(x >> 32), (u32)x); }
__device__ __forceinline__ u64 ror24(u64 x) {
    const u32 l = (u32)x, h = (u32)(x >> 32);
    return lohi(__funnelshift_r(l, h, 24), __funnelshift_r(h, l, 24));
}
__device__ __forceinline__ u64 ror16(u64 x) {
    const u32 l = (u32)x, h = (u32)(x >> 32);
    return lohi(__funnelshift_r(l, h, 16), __funnelshift_r(h, l, 16));
}
__device__ __forceinline__ u64 ror63(u64 x) {
    const u32 l = (u32)x, h = (u32)(x >> 32);
    return lohi(__funnelshift_l(h, l, 1), __funnelshift_l(l, h, 1));
}

// a message word that is known to be zero costs nothing
template <int W> __device__ __forceinline__ u64 add_m(u64 a, u64 m0, u64 m1) {
    if constexpr (W == 0) return a + m0;
    else if constexpr (W == 1) return a + m1;
    else return a;
}

template <int R, int I>
__device__ __forceinline__ void g(u64 &a, u64 &b, u64 &c, u64 &d, u64 m0, u64 m1) {
    constexpr int x = SIGMA[R][2 * I], y = SIGMA[R][2 * I + 1];
    a = add_m<x>(a + b, m0, m1);
    d = ror32(d ^ a);
    c += d;
    b = ror24(b ^ c);
    a = add_m<y>(a + b, m0, m1);
    d = ror16(d ^ a);
    c += d;
    b = ror63(b ^ c);
}

template <int R> __device__ __forceinline__ void rounds(u64 *v, u64 m0, u64 m1) {
    if constexpr (R < 12) {
        g<R, 0>(v[0], v[4], v[8], v[12], m0, m1);
        g<R, 1>(v[1], v[5], v[9], v[13], m0, m1);
        g<R, 2>(v[2], v[6], v[10], v[14], m0, m1);
        g<R, 3>(v[3], v[7], v[11], v[15], m0, m1);
        g<R, 4>(v[0], v[5], v[10], v[15], m0, m1);
        g<R, 5>(v[1], v[6], v[11], v[12], m0, m1);
        g<R, 6>(v[2], v[7], v[8], v[13], m0, m1);
        g<R, 7>(v[3], v[4], v[9], v[14], m0, m1);
        rounds<R + 1>(v, m0, m1);
    }
}

__device__ __forceinline__ u32 bswap(u32 x) { return __byte_perm(x, 0, 0x0123); }

// h: BLAKE2b chaining value after the first 128 header bytes; m: header bytes 128..140 (three words)
__device__ __forceinline__ void blake(const u64 *h, u64 m0, u32 m1lo, u32 index, u64 *out) {
    const u64 m1 = lohi(m1lo, index);
    u64 v[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = h[i];
    v[8] = 0x6a09e667f3bcc908ULL;
    v[9] = 0xbb67ae8584caa73bULL;
    v[10] = 0x3c6ef372fe94f82bULL;
    v[11] = 0xa54ff53a5f1d36f1ULL;
    v[12] = 0x510e527fade682d1ULL ^ 144ULL;
    v[13] = 0x9b05688c2b3e6c1fULL;
    v[14] = ~0x1f83d9abfb41bd6bULL;
    v[15] = 0x5be0cd19137e2179ULL;
    rounds<0>(v, m0, m1);
#pragma unroll
    for (int i = 0; i < 6; ++i) out[i] = h[i] ^ v[i] ^ v[i + 8];
}

struct Job {
    u64 h[8];
    u64 m0;
    u32 m1;
    u32 pad;
};

extern "C" __global__ __launch_bounds__(256) void eq_leaves(const Job *__restrict__ job, uint4 *__restrict__ A,
                                                           uint2 *__restrict__ P, u32 *__restrict__ counts,
                                                           u32 blocks) {
    u64 h[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) h[i] = job->h[i];
    const u64 m0 = job->m0;
    const u32 m1 = job->m1;
    const u32 step = blocks * blockDim.x;
    for (u32 n = blockIdx.x * blockDim.x + threadIdx.x; n < (1u << 24); n += step) {
        u64 o[6];
        blake(h, m0, m1, n, o);
#pragma unroll
        for (u32 half = 0; half < 2; ++half) {
            u32 w[6];
#pragma unroll
            for (u32 i = 0; i < 3; ++i) {
                w[2 * i] = bswap((u32)o[half * 3 + i]);
                w[2 * i + 1] = bswap((u32)(o[half * 3 + i] >> 32));
            }
            const u32 bucket = w[0] >> (32 - BUCKET_BITS);
            const u32 slot = atomicAdd(&counts[bucket], 1);
            if (slot >= CAP) continue;
            const u32 at = bucket * CAP + slot;
            A[at] = make_uint4(__funnelshift_l(w[1], w[0], BUCKET_BITS), __funnelshift_l(w[2], w[1], BUCKET_BITS),
                               __funnelshift_l(w[3], w[2], BUCKET_BITS), __funnelshift_l(w[4], w[3], BUCKET_BITS));
            P[at] = make_uint2(__funnelshift_l(w[5], w[4], BUCKET_BITS), ((w[5] << BUCKET_BITS) & 0xfe000000u) | (2 * n + half));
        }
    }
}

// words of hash an entry has going into round R (1..6)
template <int R> struct In { static constexpr u32 W = R == 1 ? 6 : R == 2 ? 5 : R == 3 ? 4 : R <= 5 ? 3 : 2; };

template <int R>
__device__ __forceinline__ void load(const uint4 r, const void *X, u32 at, u32 *w) {
    w[0] = r.x;
    w[1] = r.y;
    if constexpr (R == 1) {
        const uint2 t = ((const uint2 *)X)[at];
        w[2] = r.z; w[3] = r.w; w[4] = t.x; w[5] = t.y & 0xfe000000u;
    } else if constexpr (R == 2) {
        w[2] = r.z; w[3] = r.w;
        w[4] = ((const uint2 *)X)[at].y & 0xfffe0000u;
    } else if constexpr (R == 3) {
        w[2] = r.z; w[3] = r.w;
    } else if constexpr (R == 4) {
        w[2] = r.z;
    } else if constexpr (R == 5) {
        w[2] = r.z & 0xfe000000u;
    } else {
        w[1] = r.y & 0xfffe0000u;
    }
}

// One round: match the entries of a bucket on their next 9 bits, write the XOR of each pair to its new bucket.
//   H, X: input table (hash words, extra words);  O, Y: output table (main record, extra words)
template <int R>
__device__ __forceinline__ void round_body(const uint4 *__restrict__ H, const void *__restrict__ X, const u32 *__restrict__ in_counts,
                                           void *__restrict__ O, void *__restrict__ Y, u32 *__restrict__ out_counts) {
    constexpr u32 W = In<R>::W;
    __shared__ u32 heads[KEYS];
    __shared__ u16 next[SEL];
    __shared__ u16 slots[SEL];
    __shared__ u32 hash[SEL * W];
    __shared__ u32 selected;

    const u32 bucket = blockIdx.x >> PART_BITS, part = blockIdx.x & (PARTS - 1), tid = threadIdx.x, base = bucket * CAP;
    const u32 stored = min(in_counts[bucket], CAP);
    for (u32 k = tid; k < KEYS; k += blockDim.x) heads[k] = 0xffffu;
    if (tid == 0) selected = 0;
    __syncthreads();
    for (u32 s = tid; s < stored; s += blockDim.x) {
        const uint4 r = H[base + s];
        const u32 key = r.x >> (32 - KEY_BITS);
        if ((key >> HEAD_BITS) != part) continue;
        const u32 pos = atomicAdd(&selected, 1);
        if (pos >= SEL) continue;
        u32 w[W];
        load<R>(r, X, base + s, w);
#pragma unroll
        for (u32 i = 0; i < W; ++i) hash[pos * W + i] = w[i];
        slots[pos] = s;
        next[pos] = (u16)atomicExch(&heads[key & (KEYS - 1)], pos);
    }
    __syncthreads();
    const u32 n = min(selected, SEL);

    for (u32 s1 = tid; s1 < n; s1 += blockDim.x) {
        u32 w1[W];
        bool have = false;
        for (u32 s0 = next[s1]; s0 != 0xffffu; s0 = next[s0]) {
            if (!have) {
#pragma unroll
                for (u32 i = 0; i < W; ++i) w1[i] = hash[s1 * W + i];
                have = true;
            }
            u32 x[W];
#pragma unroll
            for (u32 i = 0; i < W; ++i) x[i] = hash[s0 * W + i] ^ w1[i];
            // the same hash on both sides: the two trees share leaves and can never become a solution
            if ((x[W - 1] | x[W - 2]) == 0) continue;
            const u32 out_bucket = (x[0] >> 8) & (BUCKETS - 1);
            const u32 slot = atomicAdd(&out_counts[out_bucket], 1);
            if (slot >= CAP) continue;
            const u32 at = out_bucket * CAP + slot;
            // 24 hash bits are used up: 9 of them matched, 15 are the new bucket
            u32 y[W];
#pragma unroll
            for (u32 i = 0; i < W; ++i) y[i] = i + 1 < W ? __funnelshift_l(x[i + 1], x[i], 24) : x[i] << 24;
            const u32 lo = slots[s0] | ((u32)slots[s1] << SLOT_BITS) | (bucket << (2 * SLOT_BITS));
            const u32 hi = bucket >> (32 - 2 * SLOT_BITS);
            if constexpr (R == 1) {
                ((uint4 *)O)[at] = make_uint4(y[0], y[1], y[2], y[3]);
                ((uint2 *)Y)[at] = make_uint2(lo, hi | y[4]);
            } else if constexpr (R == 2) {
                ((uint4 *)O)[at] = make_uint4(y[0], y[1], y[2], y[3]);
                ((uint2 *)Y)[at] = make_uint2(lo, hi);
            } else if constexpr (R == 3) {
                ((uint4 *)O)[at] = make_uint4(y[0], y[1], y[2], lo);
                ((u8 *)Y)[at] = hi;
            } else if constexpr (R == 4) {
                ((uint4 *)O)[at] = make_uint4(y[0], y[1], y[2] | hi, lo);
            } else if constexpr (R == 5) {
                ((uint4 *)O)[at] = make_uint4(y[0], y[1] | hi, lo, 0);
            } else {
                ((uint2 *)O)[at] = make_uint2(lo, y[0] | hi);
            }
        }
    }
}

#define ROUND(R)                                                                                                       \
    extern "C" __global__ __launch_bounds__(256) void eq_round##R(const uint4 *H, const void *X, const u32 *ic, void *O, \
                                                                  void *Y, u32 *oc) {                                  \
        round_body<R>(H, X, ic, O, Y, oc);                                                                             \
    }
ROUND(1) ROUND(2) ROUND(3) ROUND(4) ROUND(5) ROUND(6)

// Last step: pairs of one bucket whose remaining bits are all equal. out[0] counts them, then pairs of entries.
extern "C" __global__ __launch_bounds__(256) void eq_final(const uint2 *__restrict__ C, const u32 *__restrict__ counts, u32 *__restrict__ cand) {
    __shared__ u32 heads[KEYS];
    __shared__ u16 next[CAP];
    __shared__ u32 hash[CAP];
    // (KEYS lists are enough here: the whole bucket is in shared memory and full hashes are compared)
    const u32 tid = threadIdx.x, base = blockIdx.x * CAP;
    const u32 n = min(counts[blockIdx.x], CAP);
    for (u32 k = tid; k < KEYS; k += blockDim.x) heads[k] = 0xffffu;
    __syncthreads();
    for (u32 s = tid; s < n; s += blockDim.x) {
        const u32 h = C[base + s].y & 0xfffffe00u;
        hash[s] = h;
        next[s] = (u16)atomicExch(&heads[h >> (32 - HEAD_BITS)], s);
    }
    __syncthreads();
    for (u32 s1 = tid; s1 < n; s1 += blockDim.x) {
        const u32 h1 = hash[s1];
        for (u32 s0 = next[s1]; s0 != 0xffffu; s0 = next[s0]) {
            if (hash[s0] != h1) continue;
            const u32 i = atomicAdd(&cand[0], 1);
            if (i < MAXCAND) {
                cand[2 + 2 * i] = base + s0;
                cand[3 + 2 * i] = base + s1;
            }
        }
    }
}

// an entry's parent (which: 0 or 1) in the table one round earlier
__device__ __forceinline__ u32 parent(u32 lo, u32 hi, u32 which) {
    const u32 bucket = (lo >> (2 * SLOT_BITS)) | ((hi & 127u) << (32 - 2 * SLOT_BITS));
    return bucket * CAP + ((lo >> (which * SLOT_BITS)) & SLOT_MASK);
}

// One block per candidate: thread t walks down to leaf t, the leaves' full hashes have to cancel out, and trees
// that use a leaf twice are dropped.
extern "C" __global__ __launch_bounds__(PROOF) void eq_expand(const Job *__restrict__ job, const u32 *__restrict__ cand,
                                                             const uint2 *__restrict__ C, const uint4 *__restrict__ B5,
                                                             const uint4 *__restrict__ A4, const uint4 *__restrict__ D3, const u8 *__restrict__ P3,
                                                             const uint2 *__restrict__ P2, const uint2 *__restrict__ P1,
                                                             const uint2 *__restrict__ P, u32 *__restrict__ sols) {
    __shared__ u32 leaf[PROOF];
    __shared__ u32 sum[6];
    __shared__ u32 state;
    const u32 t = threadIdx.x;
    if (t < 6) sum[t] = 0;
    if (t == 0) state = 0;
    u32 at = cand[2 + 2 * blockIdx.x + (t >> 6)];
    const uint2 p6 = C[at];
    at = parent(p6.x, p6.y, (t >> 5) & 1);
    const uint4 p5 = B5[at];
    at = parent(p5.z, p5.y, (t >> 4) & 1);
    const uint4 p4 = A4[at];
    at = parent(p4.w, p4.z, (t >> 3) & 1);
    at = parent(D3[at].w, P3[at], (t >> 2) & 1);
    const uint2 p2 = P2[at];
    at = parent(p2.x, p2.y, (t >> 1) & 1);
    const uint2 p1 = P1[at];
    at = parent(p1.x, p1.y, t & 1);
    const u32 me = P[at].y & 0x1ffffffu;
    leaf[t] = me;
    u64 o[6];
    blake(job->h, job->m0, job->m1, me >> 1, o);
    __syncthreads();
#pragma unroll
    for (u32 i = 0; i < 3; ++i) {
        const u64 v = (me & 1) ? o[3 + i] : o[i];
        atomicXor(&sum[2 * i], (u32)v);
        atomicXor(&sum[2 * i + 1], (u32)(v >> 32));
    }
    __syncthreads();
    if (sum[0] | sum[1] | sum[2] | sum[3] | sum[4] | sum[5]) return;
    bool dup = false;
    for (u32 i = t + 1; i < PROOF; ++i) dup |= leaf[i] == me;
    if (dup) state = 1;
    __syncthreads();
    if (state) return;
    __syncthreads();
    if (t == 0) state = atomicAdd(&sols[0], 1);
    __syncthreads();
    if (state < MAXSOLS) sols[1 + state * PROOF + t] = me;
}
