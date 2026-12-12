// BC3Hash on top of bc3_mix.cl: the six standard hashes of the tagged header, BC3Mix512 of the
// SHA3-512, and the final SHA3-256. Byte-oriented and simple; the standard hashes are a small part
// of the cost next to the mix.

// ---- Keccak / SHA-3 -------------------------------------------------------------------------------
__constant u64 KECCAK_RC[24] = {
    0x0000000000000001UL, 0x0000000000008082UL, 0x800000000000808aUL, 0x8000000080008000UL, 0x000000000000808bUL, 0x0000000080000001UL,
    0x8000000080008081UL, 0x8000000000008009UL, 0x000000000000008aUL, 0x0000000000000088UL, 0x0000000080008009UL, 0x000000008000000aUL,
    0x000000008000808bUL, 0x800000000000008bUL, 0x8000000000008089UL, 0x8000000000008003UL, 0x8000000000008002UL, 0x8000000000000080UL,
    0x000000000000800aUL, 0x800000008000000aUL, 0x8000000080008081UL, 0x8000000000008080UL, 0x0000000080000001UL, 0x8000000080008008UL};
__constant int KECCAK_ROT[24] = {1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 2, 14, 27, 41, 56, 8, 25, 43, 62, 18, 39, 61, 20, 44};
__constant int KECCAK_PIL[24] = {10, 7, 11, 17, 18, 3, 5, 16, 8, 21, 24, 4, 15, 23, 19, 13, 12, 2, 20, 14, 22, 9, 6, 1};

static void keccak_f(u64 *s)
{
    for (int r = 0; r < 24; r++) {
        u64 bc[5];
        for (int i = 0; i < 5; i++) bc[i] = s[i] ^ s[i + 5] ^ s[i + 10] ^ s[i + 15] ^ s[i + 20];
        for (int i = 0; i < 5; i++) {
            u64 t = bc[(i + 4) % 5] ^ rotate(bc[(i + 1) % 5], (u64)1);
            for (int j = 0; j < 25; j += 5) s[j + i] ^= t;
        }
        u64 t = s[1];
        for (int i = 0; i < 24; i++) {
            int j = KECCAK_PIL[i];
            u64 b = s[j];
            s[j] = rotate(t, (u64)KECCAK_ROT[i]);
            t = b;
        }
        for (int j = 0; j < 25; j += 5) {
            for (int i = 0; i < 5; i++) bc[i] = s[j + i];
            for (int i = 0; i < 5; i++) s[j + i] ^= (~bc[(i + 1) % 5]) & bc[(i + 2) % 5];
        }
        s[0] ^= KECCAK_RC[r];
    }
}
// SHA3 with `outlen` bytes of output (rate = 200 - 2 * outlen)
static void sha3(const uchar *msg, int len, int outlen, uchar *out)
{
    int rate = 200 - 2 * outlen;
    u64 s[25];
    for (int i = 0; i < 25; i++) s[i] = 0;
    int pos = 0;
    for (int i = 0; i < len; i++) {
        s[pos / 8] ^= (u64)msg[i] << (8 * (pos % 8));
        if (++pos == rate) { keccak_f(s); pos = 0; }
    }
    s[pos / 8] ^= (u64)0x06 << (8 * (pos % 8));
    s[(rate - 1) / 8] ^= (u64)0x80 << (8 * ((rate - 1) % 8));
    keccak_f(s);
    for (int i = 0; i < outlen; i++) out[i] = (uchar)(s[i / 8] >> (8 * (i % 8)));
}

// ---- SHA-512 --------------------------------------------------------------------------------------
__constant u64 SHA512_K[80] = {
    0x428a2f98d728ae22UL, 0x7137449123ef65cdUL, 0xb5c0fbcfec4d3b2fUL, 0xe9b5dba58189dbbcUL, 0x3956c25bf348b538UL, 0x59f111f1b605d019UL, 0x923f82a4af194f9bUL, 0xab1c5ed5da6d8118UL,
    0xd807aa98a3030242UL, 0x12835b0145706fbeUL, 0x243185be4ee4b28cUL, 0x550c7dc3d5ffb4e2UL, 0x72be5d74f27b896fUL, 0x80deb1fe3b1696b1UL, 0x9bdc06a725c71235UL, 0xc19bf174cf692694UL,
    0xe49b69c19ef14ad2UL, 0xefbe4786384f25e3UL, 0x0fc19dc68b8cd5b5UL, 0x240ca1cc77ac9c65UL, 0x2de92c6f592b0275UL, 0x4a7484aa6ea6e483UL, 0x5cb0a9dcbd41fbd4UL, 0x76f988da831153b5UL,
    0x983e5152ee66dfabUL, 0xa831c66d2db43210UL, 0xb00327c898fb213fUL, 0xbf597fc7beef0ee4UL, 0xc6e00bf33da88fc2UL, 0xd5a79147930aa725UL, 0x06ca6351e003826fUL, 0x142929670a0e6e70UL,
    0x27b70a8546d22ffcUL, 0x2e1b21385c26c926UL, 0x4d2c6dfc5ac42aedUL, 0x53380d139d95b3dfUL, 0x650a73548baf63deUL, 0x766a0abb3c77b2a8UL, 0x81c2c92e47edaee6UL, 0x92722c851482353bUL,
    0xa2bfe8a14cf10364UL, 0xa81a664bbc423001UL, 0xc24b8b70d0f89791UL, 0xc76c51a30654be30UL, 0xd192e819d6ef5218UL, 0xd69906245565a910UL, 0xf40e35855771202aUL, 0x106aa07032bbd1b8UL,
    0x19a4c116b8d2d0c8UL, 0x1e376c085141ab53UL, 0x2748774cdf8eeb99UL, 0x34b0bcb5e19b48a8UL, 0x391c0cb3c5c95a63UL, 0x4ed8aa4ae3418acbUL, 0x5b9cca4f7763e373UL, 0x682e6ff3d6b2b8a3UL,
    0x748f82ee5defb2fcUL, 0x78a5636f43172f60UL, 0x84c87814a1f0ab72UL, 0x8cc702081a6439ecUL, 0x90befffa23631e28UL, 0xa4506cebde82bde9UL, 0xbef9a3f7b2c67915UL, 0xc67178f2e372532bUL,
    0xca273eceea26619cUL, 0xd186b8c721c0c207UL, 0xeada7dd6cde0eb1eUL, 0xf57d4f7fee6ed178UL, 0x06f067aa72176fbaUL, 0x0a637dc5a2c898a6UL, 0x113f9804bef90daeUL, 0x1b710b35131c471bUL,
    0x28db77f523047d84UL, 0x32caab7b40c72493UL, 0x3c9ebe0a15c9bebcUL, 0x431d67c49c100d4cUL, 0x4cc5d4becb3e42b6UL, 0x597f299cfc657e2aUL, 0x5fcb6fab3ad6faecUL, 0x6c44198c4a475817UL};
#define ROR64(x, n) rotate((u64)(x), (u64)(64 - (n)))
static void sha512_block(u64 *h, const uchar *p)
{
    u64 w[80];
    for (int i = 0; i < 16; i++) {
        u64 v = 0;
        for (int j = 0; j < 8; j++) v = (v << 8) | p[8 * i + j];
        w[i] = v;
    }
    for (int i = 16; i < 80; i++) {
        u64 s0 = ROR64(w[i - 15], 1) ^ ROR64(w[i - 15], 8) ^ (w[i - 15] >> 7);
        u64 s1 = ROR64(w[i - 2], 19) ^ ROR64(w[i - 2], 61) ^ (w[i - 2] >> 6);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    u64 a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 80; i++) {
        u64 S1 = ROR64(e, 14) ^ ROR64(e, 18) ^ ROR64(e, 41);
        u64 t1 = hh + S1 + ((e & f) ^ (~e & g)) + SHA512_K[i] + w[i];
        u64 S0 = ROR64(a, 28) ^ ROR64(a, 34) ^ ROR64(a, 39);
        u64 t2 = S0 + ((a & b) ^ (a & c) ^ (b & c));
        hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
}
// messages up to 239 bytes (two blocks)
static void sha512(const uchar *msg, int len, uchar *out)
{
    u64 h[8] = {0x6a09e667f3bcc908UL, 0xbb67ae8584caa73bUL, 0x3c6ef372fe94f82bUL, 0xa54ff53a5f1d36f1UL, 0x510e527fade682d1UL, 0x9b05688c2b3e6c1fUL, 0x1f83d9abfb41bd6bUL, 0x5be0cd19137e2179UL};
    uchar buf[256];
    int total = ((len + 17 + 127) / 128) * 128;
    for (int i = 0; i < total; i++) buf[i] = i < len ? msg[i] : 0;
    buf[len] = 0x80;
    u64 bits = (u64)len * 8;
    for (int i = 0; i < 8; i++) buf[total - 1 - i] = (uchar)(bits >> (8 * i));
    for (int o = 0; o < total; o += 128) sha512_block(h, buf + o);
    for (int i = 0; i < 8; i++)
        for (int j = 0; j < 8; j++) out[8 * i + j] = (uchar)(h[i] >> (56 - 8 * j));
}

// ---- RIPEMD-160 -----------------------------------------------------------------------------------
__constant uchar RMD_RL[80] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 7, 4, 13, 1, 10, 6, 15, 3, 12, 0, 9, 5, 2, 14, 11, 8,
    3, 10, 14, 4, 9, 15, 8, 1, 2, 7, 0, 6, 13, 11, 5, 12, 1, 9, 11, 10, 0, 8, 12, 4, 13, 3, 7, 15, 14, 5, 6, 2, 4, 0, 5, 9, 7, 12, 2, 10, 14, 1, 3, 8, 11, 6, 15, 13};
__constant uchar RMD_RR[80] = {5, 14, 7, 0, 9, 2, 11, 4, 13, 6, 15, 8, 1, 10, 3, 12, 6, 11, 3, 7, 0, 13, 5, 10, 14, 15, 8, 12, 4, 9, 1, 2,
    15, 5, 1, 3, 7, 14, 6, 9, 11, 8, 12, 2, 10, 0, 4, 13, 8, 6, 4, 1, 3, 11, 15, 0, 5, 12, 2, 13, 9, 7, 10, 14, 12, 15, 10, 4, 1, 5, 8, 7, 6, 2, 13, 14, 0, 3, 9, 11};
__constant uchar RMD_SL[80] = {11, 14, 15, 12, 5, 8, 7, 9, 11, 13, 14, 15, 6, 7, 9, 8, 7, 6, 8, 13, 11, 9, 7, 15, 7, 12, 15, 9, 11, 7, 13, 12,
    11, 13, 6, 7, 14, 9, 13, 15, 14, 8, 13, 6, 5, 12, 7, 5, 11, 12, 14, 15, 14, 15, 9, 8, 9, 14, 5, 6, 8, 6, 5, 12, 9, 15, 5, 11, 6, 8, 13, 12, 5, 12, 13, 14, 11, 8, 5, 6};
__constant uchar RMD_SR[80] = {8, 9, 9, 11, 13, 15, 15, 5, 7, 7, 8, 11, 14, 14, 12, 6, 9, 13, 15, 7, 12, 8, 9, 11, 7, 7, 12, 7, 6, 15, 13, 11,
    9, 7, 15, 11, 8, 6, 6, 14, 12, 13, 5, 14, 13, 13, 7, 5, 15, 5, 8, 11, 14, 14, 6, 14, 6, 9, 12, 9, 12, 5, 15, 8, 8, 5, 12, 9, 12, 5, 14, 6, 8, 13, 6, 5, 15, 13, 11, 11};
__constant uint RMD_KL[5] = {0x00000000u, 0x5a827999u, 0x6ed9eba1u, 0x8f1bbcdcu, 0xa953fd4eu};
__constant uint RMD_KR[5] = {0x50a28be6u, 0x5c4dd124u, 0x6d703ef3u, 0x7a6d76e9u, 0x00000000u};
static inline uint rmd_f(int j, uint x, uint y, uint z)
{
    if (j == 0) return x ^ y ^ z;
    if (j == 1) return (x & y) | (~x & z);
    if (j == 2) return (x | ~y) ^ z;
    if (j == 3) return (x & z) | (y & ~z);
    return x ^ (y | ~z);
}
static void rmd160_block(uint *h, const uchar *p)
{
    uint x[16];
    for (int i = 0; i < 16; i++) x[i] = (uint)p[4 * i] | ((uint)p[4 * i + 1] << 8) | ((uint)p[4 * i + 2] << 16) | ((uint)p[4 * i + 3] << 24);
    uint al = h[0], bl = h[1], cl = h[2], dl = h[3], el = h[4];
    uint ar = h[0], br = h[1], cr = h[2], dr = h[3], er = h[4];
    for (int j = 0; j < 80; j++) {
        int rnd = j / 16;
        uint t = rotate(al + rmd_f(rnd, bl, cl, dl) + x[RMD_RL[j]] + RMD_KL[rnd], (uint)RMD_SL[j]) + el;
        al = el; el = dl; dl = rotate(cl, 10u); cl = bl; bl = t;
        t = rotate(ar + rmd_f(4 - rnd, br, cr, dr) + x[RMD_RR[j]] + RMD_KR[rnd], (uint)RMD_SR[j]) + er;
        ar = er; er = dr; dr = rotate(cr, 10u); cr = br; br = t;
    }
    uint t = h[1] + cl + dr;
    h[1] = h[2] + dl + er; h[2] = h[3] + el + ar; h[3] = h[4] + al + br; h[4] = h[0] + bl + cr; h[0] = t;
}
// messages up to 183 bytes (three blocks)
static void ripemd160(const uchar *msg, int len, uchar *out)
{
    uint h[5] = {0x67452301u, 0xefcdab89u, 0x98badcfeu, 0x10325476u, 0xc3d2e1f0u};
    uchar buf[192];
    int total = ((len + 9 + 63) / 64) * 64;
    for (int i = 0; i < total; i++) buf[i] = i < len ? msg[i] : 0;
    buf[len] = 0x80;
    u64 bits = (u64)len * 8;
    for (int i = 0; i < 8; i++) buf[total - 8 + i] = (uchar)(bits >> (8 * i));
    for (int o = 0; o < total; o += 64) rmd160_block(h, buf + o);
    for (int i = 0; i < 5; i++)
        for (int j = 0; j < 4; j++) out[4 * i + j] = (uchar)(h[i] >> (8 * j));
}

// ---- BLAKE2s-256 and BLAKE2b-512, unkeyed, with a personalization field ----------------------------
__constant uchar B2_SIGMA[12][16] = {
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}, {14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3},
    {11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4}, {7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8},
    {9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13}, {2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9},
    {12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11}, {13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10},
    {6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5}, {10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0},
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}, {14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3}};
__constant uint B2S_IV[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au, 0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
__constant u64 B2B_IV[8] = {0x6a09e667f3bcc908UL, 0xbb67ae8584caa73bUL, 0x3c6ef372fe94f82bUL, 0xa54ff53a5f1d36f1UL, 0x510e527fade682d1UL, 0x9b05688c2b3e6c1fUL, 0x1f83d9abfb41bd6bUL, 0x5be0cd19137e2179UL};
#define B2S_G(a, b, c, d, x, y) { a += b + x; d = rotate(d ^ a, 16u); c += d; b = rotate(b ^ c, 20u); a += b + y; d = rotate(d ^ a, 24u); c += d; b = rotate(b ^ c, 25u); }
#define B2B_G(a, b, c, d, x, y) { a += b + x; d = ROR64(d ^ a, 32); c += d; b = ROR64(b ^ c, 24); a += b + y; d = ROR64(d ^ a, 16); c += d; b = ROR64(b ^ c, 63); }
// messages of 1..192 bytes
static void blake2s(const uchar *msg, int len, const uchar *person, uchar *out)
{
    uint h[8];
    for (int i = 0; i < 8; i++) h[i] = B2S_IV[i];
    h[0] ^= 0x01010020u;
    h[6] ^= (uint)person[0] | ((uint)person[1] << 8) | ((uint)person[2] << 16) | ((uint)person[3] << 24);
    h[7] ^= (uint)person[4] | ((uint)person[5] << 8) | ((uint)person[6] << 16) | ((uint)person[7] << 24);
    int blocks = (len + 63) / 64;
    for (int b = 0; b < blocks; b++) {
        uint m[16];
        for (int i = 0; i < 16; i++) {
            uint v = 0;
            for (int j = 3; j >= 0; j--) { int k = b * 64 + 4 * i + j; v = (v << 8) | (k < len ? msg[k] : 0); }
            m[i] = v;
        }
        int last = b == blocks - 1;
        uint t = last ? (uint)len : (uint)(b + 1) * 64;
        uint v[16];
        for (int i = 0; i < 8; i++) { v[i] = h[i]; v[8 + i] = B2S_IV[i]; }
        v[12] ^= t;
        if (last) v[14] = ~v[14];
        for (int r = 0; r < 10; r++) {
            B2S_G(v[0], v[4], v[8], v[12], m[B2_SIGMA[r][0]], m[B2_SIGMA[r][1]]);
            B2S_G(v[1], v[5], v[9], v[13], m[B2_SIGMA[r][2]], m[B2_SIGMA[r][3]]);
            B2S_G(v[2], v[6], v[10], v[14], m[B2_SIGMA[r][4]], m[B2_SIGMA[r][5]]);
            B2S_G(v[3], v[7], v[11], v[15], m[B2_SIGMA[r][6]], m[B2_SIGMA[r][7]]);
            B2S_G(v[0], v[5], v[10], v[15], m[B2_SIGMA[r][8]], m[B2_SIGMA[r][9]]);
            B2S_G(v[1], v[6], v[11], v[12], m[B2_SIGMA[r][10]], m[B2_SIGMA[r][11]]);
            B2S_G(v[2], v[7], v[8], v[13], m[B2_SIGMA[r][12]], m[B2_SIGMA[r][13]]);
            B2S_G(v[3], v[4], v[9], v[14], m[B2_SIGMA[r][14]], m[B2_SIGMA[r][15]]);
        }
        for (int i = 0; i < 8; i++) h[i] ^= v[i] ^ v[8 + i];
    }
    for (int i = 0; i < 8; i++)
        for (int j = 0; j < 4; j++) out[4 * i + j] = (uchar)(h[i] >> (8 * j));
}
static void blake2b(const uchar *msg, int len, const uchar *person, uchar *out)
{
    u64 h[8];
    for (int i = 0; i < 8; i++) h[i] = B2B_IV[i];
    h[0] ^= 0x01010040UL;
    for (int k = 0; k < 2; k++) {
        u64 v = 0;
        for (int j = 7; j >= 0; j--) v = (v << 8) | person[8 * k + j];
        h[6 + k] ^= v;
    }
    int blocks = (len + 127) / 128;
    for (int b = 0; b < blocks; b++) {
        u64 m[16];
        for (int i = 0; i < 16; i++) {
            u64 v = 0;
            for (int j = 7; j >= 0; j--) { int k = b * 128 + 8 * i + j; v = (v << 8) | (k < len ? msg[k] : 0); }
            m[i] = v;
        }
        int last = b == blocks - 1;
        u64 t = last ? (u64)len : (u64)(b + 1) * 128;
        u64 v[16];
        for (int i = 0; i < 8; i++) { v[i] = h[i]; v[8 + i] = B2B_IV[i]; }
        v[12] ^= t;
        if (last) v[14] = ~v[14];
        for (int r = 0; r < 12; r++) {
            B2B_G(v[0], v[4], v[8], v[12], m[B2_SIGMA[r][0]], m[B2_SIGMA[r][1]]);
            B2B_G(v[1], v[5], v[9], v[13], m[B2_SIGMA[r][2]], m[B2_SIGMA[r][3]]);
            B2B_G(v[2], v[6], v[10], v[14], m[B2_SIGMA[r][4]], m[B2_SIGMA[r][5]]);
            B2B_G(v[3], v[7], v[11], v[15], m[B2_SIGMA[r][6]], m[B2_SIGMA[r][7]]);
            B2B_G(v[0], v[5], v[10], v[15], m[B2_SIGMA[r][8]], m[B2_SIGMA[r][9]]);
            B2B_G(v[1], v[6], v[11], v[12], m[B2_SIGMA[r][10]], m[B2_SIGMA[r][11]]);
            B2B_G(v[2], v[7], v[8], v[13], m[B2_SIGMA[r][12]], m[B2_SIGMA[r][13]]);
            B2B_G(v[3], v[4], v[9], v[14], m[B2_SIGMA[r][14]], m[B2_SIGMA[r][15]]);
        }
        for (int i = 0; i < 8; i++) h[i] ^= v[i] ^ v[8 + i];
    }
    for (int i = 0; i < 8; i++)
        for (int j = 0; j < 8; j++) out[8 * i + j] = (uchar)(h[i] >> (8 * j));
}

// ---- BC3Hash --------------------------------------------------------------------------------------
// "BC3Hash-BlockHash-Algorithm/BitcoinIII-PoW/2026"
#define TAG_LEN 47
__constant uchar BC3_TAG[TAG_LEN] = {'B','C','3','H','a','s','h','-','B','l','o','c','k','H','a','s','h','-','A','l','g','o','r','i','t','h','m','/',
    'B','i','t','c','o','i','n','I','I','I','-','P','o','W','/','2','0','2','6'};
__constant uchar SFX_SHA3_512[9] = {'/','S','H','A','3','-','5','1','2'};
__constant uchar SFX_SHA3_384[9] = {'/','S','H','A','3','-','3','8','4'};
__constant uchar SFX_SHA3_256[9] = {'/','S','H','A','3','-','2','5','6'};
__constant uchar SFX_SHA512[8] = {'/','S','H','A','-','5','1','2'};
__constant uchar SFX_RMD[11] = {'/','R','I','P','E','M','D','-','1','6','0'};
__constant uchar SFX_B2S[8] = {'/','B','L','A','K','E','2','s'};
__constant uchar SFX_B2B[8] = {'/','B','L','A','K','E','2','b'};
__constant uchar PERSON_S[8] = {0x0a, 0x20, 0xe8, 0x11, 0x61, 0x09, 0x08, 0xba};
__constant uchar PERSON_B[16] = {0x1e, 0x80, 0xf2, 0xfd, 0xdc, 0x58, 0x18, 0xd6, 0xfe, 0x9b, 0x58, 0x1e, 0x3b, 0xd4, 0x93, 0x0b};

static inline int put_tag(uchar *buf, __constant uchar *sfx, int n)
{
    for (int i = 0; i < TAG_LEN; i++) buf[i] = BC3_TAG[i];
    for (int i = 0; i < n; i++) buf[TAG_LEN + i] = sfx[i];
    return TAG_LEN + n;
}

// data: `len` bytes (the 80-byte header) -> 32-byte BC3Hash
static void bc3_hash(const uchar *data, int len, uchar *out, __global const u64 *pow64, __global const u64 *pow128,
                     __global const u64 *pow256, __global const u64 *ectab)
{
    uchar buf[160], pre[64], mix[32], s384[48], s512[64], r160[20], bs[32], bb[64];
    uchar ps[8], pb[16];
    for (int i = 0; i < 8; i++) ps[i] = PERSON_S[i];
    for (int i = 0; i < 16; i++) pb[i] = PERSON_B[i];
    int n;
    n = put_tag(buf, SFX_SHA3_512, 9); for (int i = 0; i < len; i++) buf[n + i] = data[i];
    sha3(buf, n + len, 64, pre);
    bc3_mix512(pre, mix, pow64, pow128, pow256, ectab);
    n = put_tag(buf, SFX_SHA3_384, 9); for (int i = 0; i < len; i++) buf[n + i] = data[i];
    sha3(buf, n + len, 48, s384);
    n = put_tag(buf, SFX_SHA512, 8); for (int i = 0; i < len; i++) buf[n + i] = data[i];
    sha512(buf, n + len, s512);
    n = put_tag(buf, SFX_RMD, 11); for (int i = 0; i < len; i++) buf[n + i] = data[i];
    ripemd160(buf, n + len, r160);
    n = put_tag(buf, SFX_B2S, 8); for (int i = 0; i < len; i++) buf[n + i] = data[i];
    blake2s(buf, n + len, ps, bs);
    n = put_tag(buf, SFX_B2B, 8); for (int i = 0; i < len; i++) buf[n + i] = data[i];
    blake2b(buf, n + len, pb, bb);
    uchar fin[320];
    n = put_tag(fin, SFX_SHA3_256, 9);
    for (int i = 0; i < 48; i++) fin[n++] = s384[i];
    for (int i = 0; i < 32; i++) fin[n++] = mix[i];
    for (int i = 0; i < 64; i++) fin[n++] = s512[i];
    for (int i = 0; i < 20; i++) fin[n++] = r160[i];
    for (int i = 0; i < 32; i++) fin[n++] = bs[i];
    for (int i = 0; i < 64; i++) fin[n++] = bb[i];
    sha3(fin, n, 32, out);
}

__kernel void hash_test(__global const uchar *in, __global uchar *out, __global const u64 *pow64,
                        __global const u64 *pow128, __global const u64 *pow256, __global const u64 *ectab)
{
    size_t g = get_global_id(0);
    uchar a[80], o[32];
    for (int i = 0; i < 80; i++) a[i] = in[g * 80 + i];
    bc3_hash(a, 80, o, pow64, pow128, pow256, ectab);
    for (int i = 0; i < 32; i++) out[g * 32 + i] = o[i];
}

// Search: header76 is the header without its nonce; work item g tries nonce `start + g`. A hash at or
// below `target` (4 limbs, least significant first; the hash is a little-endian number, as in Bitcoin)
// is reported: found[0] counts them, found[1..] holds up to `maxfound` nonces.
__kernel void search(__global const uchar *header76, uint start, __global const u64 *target, __global volatile uint *found, uint maxfound,
                     __global const u64 *pow64, __global const u64 *pow128, __global const u64 *pow256, __global const u64 *ectab)
{
    uint nonce = start + (uint)get_global_id(0);
    uchar a[80], o[32];
    for (int i = 0; i < 76; i++) a[i] = header76[i];
    a[76] = (uchar)nonce; a[77] = (uchar)(nonce >> 8); a[78] = (uchar)(nonce >> 16); a[79] = (uchar)(nonce >> 24);
    bc3_hash(a, 80, o, pow64, pow128, pow256, ectab);
    for (int l = 3; l >= 0; l--) {
        u64 v = 0;
        for (int j = 7; j >= 0; j--) v = (v << 8) | o[8 * l + j];
        u64 t = target[l];
        if (v < t) break;
        if (v > t) return;
    }
    uint slot = atomic_inc(found);
    if (slot < maxfound) found[1 + slot] = nonce;
}
