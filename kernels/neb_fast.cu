// NEB (nebhash v2) on NVIDIA cards, "screen and look up". The digest of an attempt on a model slot depends only on
// which of its 16 samples have a non-zero gradient ("live"). For attempts with no, one or two live samples the
// digest is read from tables built once per model state; attempts with more are skipped: a miner is free to choose
// the nonces it evaluates. Screening a nonce costs one BLAKE3 compression and one ChaCha8 block per slot.
// The hash helpers are the NEB project's (https://github.com/SilasEigen/neb, Apache-2.0, see neb_table.cu); the
// kernels are Miners Haven's. Host side: src/cuda/neb_fast_gpu.rs. Every hit is checked with the reference on the
// processor before it is sent.
#include <stdint.h>

#define NEB_NB 16
#define NEB_CLIP 256
#define DEAD 0xFFFFu

__device__ __forceinline__ uint32_t rotl32(uint32_t x, int n) { return (x << n) | (x >> (32 - n)); }
__device__ __forceinline__ uint32_t rotr32(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

#define QR(a, b, c, d) \
  x[a] += x[b]; x[d] = rotl32(x[d] ^ x[a], 16); x[c] += x[d]; x[b] = rotl32(x[b] ^ x[c], 12); \
  x[a] += x[b]; x[d] = rotl32(x[d] ^ x[a], 8);  x[c] += x[d]; x[b] = rotl32(x[b] ^ x[c], 7);

// Block `counter` of the ChaCha8 keystream: block s gives the sample indices of slot s (neb_slot_indices).
static __device__ void chacha8_block(const uint32_t key[8], uint32_t counter, uint32_t out[16]) {
  uint32_t s[16], x[16];
  s[0] = 0x61707865u; s[1] = 0x3320646eu; s[2] = 0x79622d32u; s[3] = 0x6b206574u;
  for (int i = 0; i < 8; i++) s[4 + i] = key[i];
  s[12] = counter; s[13] = 0; s[14] = 0; s[15] = 0;
  for (int i = 0; i < 16; i++) x[i] = s[i];
  for (int r = 0; r < 4; r++) {
    QR(0, 4, 8, 12) QR(1, 5, 9, 13) QR(2, 6, 10, 14) QR(3, 7, 11, 15)
    QR(0, 5, 10, 15) QR(1, 6, 11, 12) QR(2, 7, 8, 13) QR(3, 4, 9, 14)
  }
  for (int i = 0; i < 16; i++) out[i] = x[i] + s[i];
}

static __device__ __constant__ uint32_t kIV[8] = {0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
                                                  0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u};

static __device__ __forceinline__ void g3(uint32_t *v, int a, int b, int c, int d, uint32_t mx, uint32_t my) {
  v[a] = v[a] + v[b] + mx; v[d] = rotr32(v[d] ^ v[a], 16);
  v[c] = v[c] + v[d];      v[b] = rotr32(v[b] ^ v[c], 12);
  v[a] = v[a] + v[b] + my; v[d] = rotr32(v[d] ^ v[a], 8);
  v[c] = v[c] + v[d];      v[b] = rotr32(v[b] ^ v[c], 7);
}

static __device__ void b3_compress(const uint32_t cv[8], const uint32_t blk[16], uint32_t blen, uint32_t flags, uint32_t out[8]) {
  const uint8_t perm[16] = {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8};
  uint32_t m[16], v[16];
  for (int i = 0; i < 16; i++) m[i] = blk[i];
  for (int i = 0; i < 8; i++) v[i] = cv[i];
  v[8] = kIV[0]; v[9] = kIV[1]; v[10] = kIV[2]; v[11] = kIV[3];
  v[12] = 0; v[13] = 0; v[14] = blen; v[15] = flags;
  for (int r = 0; r < 7; r++) {
    g3(v, 0, 4, 8, 12, m[0], m[1]);   g3(v, 1, 5, 9, 13, m[2], m[3]);
    g3(v, 2, 6, 10, 14, m[4], m[5]);  g3(v, 3, 7, 11, 15, m[6], m[7]);
    g3(v, 0, 5, 10, 15, m[8], m[9]);  g3(v, 1, 6, 11, 12, m[10], m[11]);
    g3(v, 2, 7, 8, 13, m[12], m[13]); g3(v, 3, 4, 9, 14, m[14], m[15]);
    if (r < 6) {
      uint32_t t[16];
      for (int i = 0; i < 16; i++) t[i] = m[perm[i]];
      for (int i = 0; i < 16; i++) m[i] = t[i];
    }
  }
  for (int i = 0; i < 8; i++) out[i] = v[i] ^ v[i + 8];
}


// One model slot on the card (mirrored by SlotDesc in src/cuda/neb_fast_gpu.rs).
struct Slot {
  const uint16_t *live;    // per sample: its position among the live samples, or DEAD
  const uint32_t *single;  // 8 words per live sample; row L is the digest with no live sample
  const uint32_t *pair;    // 8 words per pair a <= b; row a starts at a*L - a*(a-1)/2
  uint32_t n, L;
  uint32_t pair_rows;      // rows a < pair_rows of the pair table are built
  uint32_t pad;
};

// The digest words of the attempt `key` on slot s, or NULL when it has more than two live samples (or two and
// the pair row is not built yet).
static __device__ __forceinline__ const uint32_t *slot_digest(const Slot &S, const uint32_t key[8], uint32_t s) {
  uint32_t u[16];
  chacha8_block(key, s, u);
  uint32_t a = 0, b = 0, cnt = 0;
  for (int j = 0; j < NEB_NB; j++) {
    const uint32_t l = S.live[(uint32_t)(((unsigned long long)u[j] * S.n) >> 32)];
    if (l != DEAD) {
      if (cnt == 0) a = l;
      else if (cnt == 1) b = l;
      else return 0;
      cnt++;
    }
  }
  if (cnt == 0) return S.single + 8 * (size_t)S.L;
  if (cnt == 1) return S.single + 8 * (size_t)a;
  const uint32_t lo = a < b ? a : b, hi = a < b ? b : a;
  if (lo >= S.pair_rows) return 0;
  const size_t row = (size_t)lo * S.L - ((size_t)lo * (lo == 0 ? 0 : lo - 1)) / 2;
  return S.pair + 8 * (row + (hi - lo));
}

// Each thread screens `per_thread` nonces from start + thread * per_thread. h0: the 80-byte header as 20 words
// (word 19, the nonce, is replaced). Hits (ticket <= bound) go to hits[1..]; hits[0] counts them. evaluated[0]
// counts the attempts that were evaluated (the others were skipped).
__global__ void neb_screen_kernel(const uint32_t *__restrict__ h0, uint32_t start, uint32_t per_thread, uint32_t k,
                                  const Slot *__restrict__ slots, const uint32_t *__restrict__ bound, uint32_t *hits,
                                  uint32_t max_hits, uint32_t *evaluated) {
  const uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
  const Slot S0 = slots[0];
  const Slot S1 = slots[k > 1 ? 1 : 0];
  uint32_t b0[16], b1[16], iv[8], cv0[8], bd[8];
  for (int i = 0; i < 8; i++) { iv[i] = kIV[i]; bd[i] = bound[i]; }
  for (int i = 0; i < 16; i++) { b0[i] = h0[i]; b1[i] = i < 4 ? h0[16 + i] : 0u; }
  b3_compress(iv, b0, 64, 1u, cv0);
  uint32_t done = 0;
  uint32_t nonce = start + t * per_thread;
  for (uint32_t j = 0; j < per_thread; j++, nonce++) {
    uint32_t key[8];
    b1[3] = nonce;
    b3_compress(cv0, b1, 16, 2u | 8u, key);
    const uint32_t *d0 = slot_digest(S0, key, 0);
    if (!d0) continue;
    uint32_t blk[16], tk[8];
    if (k > 1) {
      const uint32_t *d1 = slot_digest(S1, key, 1);
      if (!d1) continue;
      uint32_t cv[8];
      for (int i = 0; i < 8; i++) { blk[i] = d0[i]; blk[8 + i] = d1[i]; }
      b3_compress(iv, blk, 64, 1u, cv);
      for (int i = 0; i < 16; i++) blk[i] = i < 8 ? key[i] : 0u;
      b3_compress(cv, blk, 32, 2u | 8u, tk);
    } else {
      for (int i = 0; i < 8; i++) { blk[i] = d0[i]; blk[8 + i] = key[i]; }
      b3_compress(iv, blk, 64, 1u | 2u | 8u, tk);
    }
    done++;
    bool ok = true;
    for (int i = 7; i >= 0; i--) {
      if (tk[i] != bd[i]) { ok = tk[i] < bd[i]; break; }
    }
    if (ok) {
      const uint32_t at = atomicAdd(hits, 1u);
      if (at < max_hits) hits[1 + at] = nonce;
    }
  }
  if (done) atomicAdd(evaluated, done);
}

static __device__ __forceinline__ uint32_t clipu(int v) { return (uint32_t)(v < -NEB_CLIP ? -NEB_CLIP : (v > NEB_CLIP ? NEB_CLIP : v)); }

// Builds the pair rows a0 .. a0 + blocks - 1: one thread block per row. The live rows are sparse lists
// (row_off, ent_idx, ent_val); cst[f] and lane[f] are the constant and the lane of gradient entry f; scratch has
// nw words per block. pair(a, b) = single(a) changed at the non-zero entries of b:
// D[lane] += (clip(Ga + Gb) ^ c) - (clip(Ga) ^ c).
__global__ void neb_pair_kernel(const uint32_t *__restrict__ row_off, const uint16_t *__restrict__ ent_idx,
                                const int32_t *__restrict__ ent_val, const uint32_t *__restrict__ cst,
                                const uint8_t *__restrict__ lane, const uint32_t *__restrict__ single, uint32_t *pair,
                                int32_t *scratch, uint32_t nw, uint32_t L, uint32_t a0) {
  const uint32_t a = a0 + blockIdx.x;
  if (a >= L) return;
  const uint32_t tid = threadIdx.x, T = blockDim.x;
  int32_t *G = scratch + (size_t)blockIdx.x * nw;
  for (uint32_t f = tid; f < nw; f += T) G[f] = 0;
  __syncthreads();
  for (uint32_t e = row_off[a] + tid; e < row_off[a + 1]; e += T) G[ent_idx[e]] = ent_val[e];
  __syncthreads();
  const size_t row = (size_t)a * L - ((size_t)a * (a == 0 ? 0 : a - 1)) / 2;
  uint32_t s[8];
  for (int i = 0; i < 8; i++) s[i] = single[8 * (size_t)a + i];
  for (uint32_t b = a + tid; b < L; b += T) {
    uint32_t d[8];
    for (int i = 0; i < 8; i++) d[i] = s[i];
    const uint32_t e1 = row_off[b + 1];
    for (uint32_t e = row_off[b]; e < e1; e++) {
      const uint32_t f = ent_idx[e], c = cst[f];
      const int ga = G[f];
      d[lane[f]] += (clipu(ga + ent_val[e]) ^ c) - (clipu(ga) ^ c);
    }
    uint32_t *o = pair + 8 * (row + (b - a));
    for (int i = 0; i < 8; i++) o[i] = d[i];
  }
}
