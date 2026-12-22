// qhash (Qubitcoin) for graphics cards. See src/qhash.rs for what is computed; this kernel uses the
// same chain of sixteen steps, reduced to four real numbers per step:
//
//   rho = [[a, z], [conj z, d]],  T = a + d,  D = a - d,  z = zr + i zi
//   T'  = m00 (D C - zi Gi)          C      = cos(A0)
//   D'  = m00 (T + zr Gr)            Gr, Gi = 2 sin(A0) (cos(B0), sin(B0))
//   zr' = m01 (T Gr / 4 + zr)        m00    = cos(A1),  m01 = -sin(A1)
//   zi' = m01 (D Gi / 4 + zi C)      <Z_k>  = T' + Gr(next step) zr'   (last step: T' + 2 zr')
//
// with A0, B0, A1 = (2 digit + offset) pi / 16 read from QC/QS, two 32-entry tables of
// cos and sin of m pi / 16 that the host prepends to this source.
//
// job: [0..8) SHA-256 state after the first 64 header bytes, [8..11) header bytes 64..76 as
// big-endian words, [11] angle offset (0 or 1), [12] number of zero bytes that voids a hash (0: none).

#pragma OPENCL EXTENSION cl_khr_fp64 : enable

__constant uint K256[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};

#define ROTR(x, n) rotate((uint)(x), (uint)(32 - (n)))
#define BSWAP(x) ((rotate((uint)(x), 8U) & 0x00ff00ffU) | (rotate((uint)(x), 24U) & 0xff00ff00U))

// one SHA-256 block: s is updated in place, w (16 words) is used up
static void sha256_block(uint *s, uint *w)
{
    uint a = s[0], b = s[1], c = s[2], d = s[3], e = s[4], f = s[5], g = s[6], h = s[7];
    for (int i = 0; i < 64; i++) {
        uint wi;
        if (i < 16) {
            wi = w[i];
        } else {
            const uint w15 = w[(i + 1) & 15], w2 = w[(i + 14) & 15];
            wi = w[i & 15] + (ROTR(w15, 7) ^ ROTR(w15, 18) ^ (w15 >> 3)) + w[(i + 9) & 15] + (ROTR(w2, 17) ^ ROTR(w2, 19) ^ (w2 >> 10));
            w[i & 15] = wi;
        }
        const uint t1 = h + (ROTR(e, 6) ^ ROTR(e, 11) ^ ROTR(e, 25)) + bitselect(g, f, e) + K256[i] + wi;
        const uint t2 = (ROTR(a, 2) ^ ROTR(a, 13) ^ ROTR(a, 22)) + bitselect(a, b, a ^ c);
        h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    s[0] += a; s[1] += b; s[2] += c; s[3] += d; s[4] += e; s[5] += f; s[6] += g; s[7] += h;
}

#define NIB(s, j) (((s)[(j) >> 3] >> (28 - 4 * ((j) & 7))) & 15U)

__kernel void qhash_search(__global const uint *job, const uint start, const ulong target, __global uint *results
#ifdef DEBUG_OUT
    , __global uint *debug
#endif
)
{
    const uint gid = (uint)get_global_id(0);
    const uint nonce = start + gid;
    const uint off = job[11];
    const uint void_zeroes = job[12];

    // SHA-256 of the header: second block (16 header bytes, padding, length 640 bits)
    uint in[8], w[16];
    for (int i = 0; i < 8; i++) in[i] = job[i];
    w[0] = job[8]; w[1] = job[9]; w[2] = job[10]; w[3] = BSWAP(nonce);
    w[4] = 0x80000000U;
    for (int i = 5; i < 15; i++) w[i] = 0;
    w[15] = 640;
    sha256_block(in, w);

    // the sixteen expectation values
    double T = 1.0, D = 1.0, zr = 0.0, zi = 0.0;
    uint m0 = 2 * NIB(in, 0) + off, mb = 2 * NIB(in, 16) + off;
    double sa = QS[m0];
    double C = QC[m0], Gr = 2.0 * sa * QC[mb], Gi = 2.0 * sa * QS[mb];
    uint fx[16];
    uint zeroes = 0;
    for (int k = 0; k < 16; k++) {
        const uint m1 = 2 * NIB(in, 32 + k) + off;
        const double m00 = QC[m1], m01 = -QS[m1];
        const double T2 = m00 * (D * C - zi * Gi);
        const double D2 = m00 * (T + zr * Gr);
        const double zr2 = m01 * (T * Gr * 0.25 + zr);
        const double zi2 = m01 * (D * Gi * 0.25 + zi * C);
        T = T2; D = D2; zr = zr2; zi = zi2;
        double ex;
        if (k < 15) {
            m0 = 2 * NIB(in, k + 1) + off;
            mb = 2 * NIB(in, 17 + k) + off;
            sa = QS[m0];
            C = QC[m0]; Gr = 2.0 * sa * QC[mb]; Gi = 2.0 * sa * QS[mb];
            ex = T + Gr * zr;
        } else {
            ex = T + 2.0 * zr;
        }
        // 15 fractional bits, rounded half away from zero, kept as 16 bits
        const double x = ex * 32768.0 + (ex >= 0.0 ? 0.5 : -0.5);
        const uint f = ((uint)(int)x) & 0xffffU;
        fx[k] = f;
        zeroes += ((f & 0xffU) == 0) + ((f >> 8) == 0);
    }

    // SHA-256( first hash | sixteen numbers, low byte first )
    uint s[8] = {0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU, 0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U};
    for (int i = 0; i < 8; i++) w[i] = in[i];
    for (int i = 0; i < 8; i++) {
        const uint p = fx[2 * i], q = fx[2 * i + 1];
        w[8 + i] = ((p & 0xffU) << 24) | ((p >> 8) << 16) | ((q & 0xffU) << 8) | (q >> 8);
    }
    sha256_block(s, w);
    w[0] = 0x80000000U;
    for (int i = 1; i < 15; i++) w[i] = 0;
    w[15] = 512;
    sha256_block(s, w);

    const bool voided = void_zeroes != 0 && zeroes >= void_zeroes;
#ifdef DEBUG_OUT
    for (int i = 0; i < 8; i++) debug[gid * 8 + i] = voided ? 0xffffffffU : s[i];
#endif
    // as a little-endian number the hash's top 64 bits are its last eight bytes
    const ulong top = ((ulong)BSWAP(s[7]) << 32) | (ulong)BSWAP(s[6]);
    if (!voided && top <= target) {
        const uint slot = atomic_inc(&results[0]);
        if (slot < MAX_RESULTS) results[1 + slot] = nonce;
    }
}
