// NEB (nebhash v2) attempts on NVIDIA cards from a table of per-sample gradients, and the ticket over the model
// slots. Device code of the NEB project (https://github.com/SilasEigen/neb, rev 9ee2cdc1, Apache-2.0):
// pow/gpu/nebhash2_table_cuda.cu (table_kernel) and pow/gpu/combined_cuda.cu (combine_kernel), copied
// with three changes: the row layout comes as a kernel argument instead of constant memory
// (the miner loads PTX through the driver and sets no module globals), dp4a is written out for clang, and the kernels
// carry a neb_ prefix. The host side (row building, uploads, the scan loop) is src/cuda/neb_gpu.rs.
#include <stdint.h>

#define NEB2_MAX_LAYERS 6
#define NEB_NB 16
#define NEB_CLIP 256
#define CLIPV NEB_CLIP
#ifndef THREADS
#define THREADS 256
#endif

// The signed dot product of the four bytes of a and b, added to c (nvcc's __dp4a).
static __device__ __forceinline__ int dp4a(int a, int b, int c) {
  int r;
  asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
  return r;
}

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

enum { NARROW = 0, WIDE = 1, LINEAR = 2 };

// The layout of a row and of the shared memory of a block (mirrored by Plan in src/cuda/neb_gpu.rs).
struct TPlan {
  int nlayers;
  int kind[NEB2_MAX_LAYERS], nw[NEB2_MAX_LAYERS], cin[NEB2_MAX_LAYERS], cout[NEB2_MAX_LAYERS];
  int at[NEB2_MAX_LAYERS];                             // offset of the layer in a row
  int sh_d[NEB2_MAX_LAYERS], sh_in[NEB2_MAX_LAYERS];   // linear: the transposed factors in shared memory, in words
  int row, shared_words;
};

__global__ void __launch_bounds__(THREADS) neb_table_kernel(const uint8_t *__restrict__ rows, uint32_t n,
                                                        const TPlan *__restrict__ plan,
                                                        const uint32_t *__restrict__ h0, uint32_t start,
                                                        const uint32_t *__restrict__ bound, uint32_t *hits,
                                                        uint32_t max_hits, uint32_t slot, uint32_t *digests) {
  extern __shared__ int32_t S[];  // per linear layer: cout x 4 words of errors, cin x 4 words of inputs
  const TPlan P = *plan;  // the layout of this model's rows (upstream keeps it in constant memory)
  __shared__ uint32_t key[8], idx[NEB_NB], lanes[8];
  const int tid = threadIdx.x;
  const uint32_t nonce = start + blockIdx.x;
  if (tid < 8) lanes[tid] = 0;
  if (tid == 0) {
    uint32_t b0[16], b1[16], iv[8], cv[8], k[8], u[16];
    for (int i = 0; i < 8; i++) iv[i] = kIV[i];
    for (int i = 0; i < 16; i++) { b0[i] = h0[i]; b1[i] = i < 4 ? h0[16 + i] : 0u; }
    b1[3] = nonce;
    b3_compress(iv, b0, 64, 1u, cv);
    b3_compress(cv, b1, 16, 2u | 8u, k);
    for (int i = 0; i < 8; i++) key[i] = k[i];
    chacha8_block(k, slot, u);
    for (int j = 0; j < NEB_NB; j++) idx[j] = (uint32_t)(((unsigned long long)u[j] * n) >> 32);
  }
  __syncthreads();
  // gather the factors of the linear layers: element e of the 16 rows becomes 16 bytes, sample b in byte b
  for (int i = 0; i < P.nlayers; i++) {
    if (P.kind[i] != LINEAR) continue;
    const int total = P.cout[i] + P.cin[i];
    for (int e = tid; e < total; e += THREADS) {
      int32_t *dst = e < P.cout[i] ? S + P.sh_d[i] + 4 * e : S + P.sh_in[i] + 4 * (e - P.cout[i]);
      for (int w = 0; w < 4; w++) {
        uint32_t v = 0;
        for (int b = 0; b < 4; b++)
          v |= (uint32_t)rows[(size_t)idx[4 * w + b] * P.row + P.at[i] + e] << (8 * b);
        dst[w] = (int32_t)v;
      }
    }
  }
  __syncthreads();
  uint32_t lane[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int i = 0; i < P.nlayers; i++) {
    const uint32_t base = 7919u * (uint32_t)(i + 1);
    if (P.kind[i] == LINEAR) {
      const int cin = P.cin[i], cout = P.cout[i];
      for (int o = 0; o < cout; o++) {
        const int32_t *d = S + P.sh_d[i] + 4 * o;
        const int32_t d0 = d[0], d1 = d[1], d2 = d[2], d3 = d[3];
        const bool zero = (d0 | d1 | d2 | d3) == 0;
        for (int q = tid; q < cin; q += THREADS) {
          const uint32_t f = (uint32_t)(o * cin + q);
          int G = 0;
          if (!zero) {
            const int32_t *x = S + P.sh_in[i] + 4 * q;
            G = dp4a(d0, x[0], G);
            G = dp4a(d1, x[1], G);
            G = dp4a(d2, x[2], G);
            G = dp4a(d3, x[3], G);
          }
          const int cg = G < -CLIPV ? -CLIPV : (G > CLIPV ? CLIPV : G);
          lane[f & 7] += (uint32_t)cg ^ (f + base);
        }
      }
    } else {
      for (int f = tid; f < P.nw[i]; f += THREADS) {
        int G = 0;
        if (P.kind[i] == NARROW) {
          for (int b = 0; b < NEB_NB; b++) G += *(const int16_t *)(rows + (size_t)idx[b] * P.row + P.at[i] + 2 * f);
        } else {
          for (int b = 0; b < NEB_NB; b++) G += *(const int32_t *)(rows + (size_t)idx[b] * P.row + P.at[i] + 4 * f);
        }
        const int cg = G < -CLIPV ? -CLIPV : (G > CLIPV ? CLIPV : G);
        lane[f & 7] += (uint32_t)cg ^ ((uint32_t)f + base);
      }
    }
  }
  for (int k = 0; k < 8; k++) atomicAdd(&lanes[k], lane[k]);
  __syncthreads();
  if (tid == 0 && digests) {
    // the digest of the slot, for a ticket that covers every slot (combined_cuda.h)
    for (int i = 0; i < 8; i++) digests[8 * (size_t)blockIdx.x + i] = lanes[i];
  } else if (tid == 0) {
    uint32_t blk[16], iv[8], t[8];
    for (int i = 0; i < 8; i++) { blk[i] = lanes[i]; blk[8 + i] = key[i]; iv[i] = kIV[i]; }
    b3_compress(iv, blk, 64, 1u | 2u | 8u, t);
    bool ok = true;
    for (int k = 7; k >= 0; k--) {
      if (t[k] != bound[k]) { ok = t[k] < bound[k]; break; }
    }
    if (ok) {
      const uint32_t at = atomicAdd(hits, 1u);
      if (at < max_hits) hits[1 + at] = nonce;
    }
  }
}

// digests: slot s at word s * stride, 8 words per nonce.
__global__ void neb_combine_kernel(const uint32_t *__restrict__ digests, size_t stride, uint32_t k,
                               const uint32_t *__restrict__ h0, uint32_t start, uint32_t count,
                               const uint32_t *__restrict__ bound, uint32_t *hits, uint32_t max_hits) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const uint32_t nonce = start + i;
  uint32_t b0[16], b1[16], cv[8], key[8], blk[16];
  for (int j = 0; j < 16; j++) { b0[j] = h0[j]; b1[j] = j < 4 ? h0[16 + j] : 0u; }
  b1[3] = nonce;  // header word 19: the nonce
  for (int j = 0; j < 8; j++) cv[j] = kIV[j];
  b3_compress(cv, b0, 64, 1u, cv);
  b3_compress(cv, b1, 16, 2u | 8u, key);
  // the words of digest_0 || ... || digest_(k-1) || key, 16 per block; the last block ends the chunk and is the root
  const uint32_t words = 8u * k + 8u, blocks = (words + 15u) / 16u;
  for (int j = 0; j < 8; j++) cv[j] = kIV[j];
  for (uint32_t b = 0; b < blocks; b++) {
    for (uint32_t j = 0; j < 16; j++) {
      const uint32_t w = 16u * b + j;
      if (w < 8u * k) blk[j] = digests[(size_t)(w / 8u) * stride + 8u * (size_t)i + (w & 7u)];
      else blk[j] = w < words ? key[w - 8u * k] : 0u;
    }
    const uint32_t left = words - 16u * b;
    b3_compress(cv, blk, 4u * (left < 16u ? left : 16u), (b == 0 ? 1u : 0u) | (b + 1 == blocks ? 2u | 8u : 0u), cv);
  }
  bool ok = true;
  for (int j = 7; j >= 0; j--) {
    if (cv[j] != bound[j]) { ok = cv[j] < bound[j]; break; }
  }
  if (ok) {
    const uint32_t at = atomicAdd(hits, 1u);
    if (at < max_hits) hits[1 + at] = nonce;
  }
}

