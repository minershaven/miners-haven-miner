// BC3Hash, the proof of work of BitcoinIII (BC3) since block 64360, for graphics cards.
// Written for Miners Haven Miner from the BitcoinIII node's src/crypto/bc3 (MIT); the constants are
// the node's. Checked bit for bit against the node code (tools/bc3gpu) and, at start-up, against the
// CPU build on every card. First version: written for correctness, not yet tuned for speed.

// BC3Mix512 (BitcoinIII proof of work) in OpenCL. Correctness-first port of the node's
// src/crypto/bc3/mix.cpp: every number is an array of 64-bit limbs, least significant first.
// Stage 2 of the GPU miner: checked on PoCL against the reference model (bc3ref.py).

typedef ulong u64;

// ---- multi-limb helpers (L = 1, 2 or 4 limbs) ----------------------------------------------------
static inline void w_copy(u64 *r, const u64 *a, int L) { for (int i = 0; i < L; i++) r[i] = a[i]; }
static inline void w_zero(u64 *r, int L) { for (int i = 0; i < L; i++) r[i] = 0; }
static inline void w_xor(u64 *r, const u64 *a, const u64 *b, int L) { for (int i = 0; i < L; i++) r[i] = a[i] ^ b[i]; }
static inline void w_not(u64 *r, const u64 *a, int L) { for (int i = 0; i < L; i++) r[i] = ~a[i]; }
static inline u64 w_add(u64 *r, const u64 *a, const u64 *b, int L)
{
    u64 c = 0;
    for (int i = 0; i < L; i++) {
        u64 x = a[i], s = x + b[i];
        u64 c1 = s < x;
        u64 s2 = s + c;
        c = c1 | (s2 < s);
        r[i] = s2;
    }
    return c;
}
static inline u64 w_sub(u64 *r, const u64 *a, const u64 *b, int L)
{
    u64 br = 0;
    for (int i = 0; i < L; i++) {
        u64 x = a[i], y = b[i];
        u64 d = x - y;
        u64 b1 = x < y;
        u64 d2 = d - br;
        br = b1 | (d < br);
        r[i] = d2;
    }
    return br;
}
static inline u64 w_add_small(u64 *r, u64 x, int L)
{
    u64 c = x;
    for (int i = 0; i < L; i++) {
        u64 s = r[i] + c;
        c = s < c;
        r[i] = s;
    }
    return c;
}
static inline int w_ge(const u64 *a, const u64 *b, int L)
{
    for (int i = L - 1; i >= 0; i--) {
        if (a[i] != b[i]) return a[i] > b[i];
    }
    return 1;
}
static inline int w_is_zero(const u64 *a, int L) { u64 x = 0; for (int i = 0; i < L; i++) x |= a[i]; return x == 0; }
// rotate / shift right by n bits (0 <= n < 64*L); r must not alias a
static inline void w_ror(u64 *r, const u64 *a, int n, int L)
{
    int q = (n / 64) % L, s = n % 64;
    for (int i = 0; i < L; i++) {
        u64 v = a[(i + q) % L] >> s;
        if (s) v |= a[(i + q + 1) % L] << (64 - s);
        r[i] = v;
    }
}
static inline void w_rol(u64 *r, const u64 *a, int n, int L) { w_ror(r, a, (64 * L - n % (64 * L)) % (64 * L), L); }
static inline void w_shr(u64 *r, const u64 *a, int n, int L)
{
    int q = n / 64, s = n % 64;
    for (int i = 0; i < L; i++) {
        u64 v = 0;
        if (i + q < L) v = a[i + q] >> s;
        if (s && i + q + 1 < L) v |= a[i + q + 1] << (64 - s);
        r[i] = v;
    }
}

// rotation constants, indexed by limb count: 1 -> 0, 2 -> 1, 4 -> 2
#define LI(L) ((L) == 1 ? 0 : (L) == 2 ? 1 : 2)
__constant int SIG0U[3][3] = {{28, 34, 39}, {57, 63, 92}, {113, 146, 171}};
__constant int SIG1U[3][3] = {{14, 18, 41}, {35, 44, 51}, {88, 97, 201}};
__constant int SIG0L[3][3] = {{1, 8, 7}, {42, 83, 20}, {131, 57, 56}};
__constant int SIG1L[3][3] = {{19, 61, 6}, {24, 119, 18}, {53, 247, 26}};
__constant int BETAROL[3] = {51, 54, 81};
__constant int GAMMAC[3][3] = {{30, 38, 12}, {48, 99, 22}, {58, 183, 32}};

static inline void f_rrr(u64 *r, const u64 *x, int a, int b, int c, int L)
{
    u64 t[4];
    w_ror(r, x, a, L);
    w_ror(t, x, b, L); w_xor(r, r, t, L);
    w_ror(t, x, c, L); w_xor(r, r, t, L);
}
static inline void f_rrs(u64 *r, const u64 *x, int a, int b, int c, int L)
{
    u64 t[4];
    w_ror(r, x, a, L);
    w_ror(t, x, b, L); w_xor(r, r, t, L);
    w_shr(t, x, c, L); w_xor(r, r, t, L);
}
// r must not alias x in the four below
static inline void f_Sig0(u64 *r, const u64 *x, int L) { int k = LI(L); f_rrr(r, x, SIG0U[k][0], SIG0U[k][1], SIG0U[k][2], L); }
static inline void f_Sig1(u64 *r, const u64 *x, int L) { int k = LI(L); f_rrr(r, x, SIG1U[k][0], SIG1U[k][1], SIG1U[k][2], L); }
static inline void f_sig0(u64 *r, const u64 *x, int L) { int k = LI(L); f_rrs(r, x, SIG0L[k][0], SIG0L[k][1], SIG0L[k][2], L); }
static inline void f_sig1(u64 *r, const u64 *x, int L) { int k = LI(L); f_rrs(r, x, SIG1L[k][0], SIG1L[k][1], SIG1L[k][2], L); }
// beta(x) = x ^ Sig0 ^ Sig1 ^ sig0 ^ sig1 ^ rol(x); r may alias x
static inline void f_beta(u64 *r, const u64 *x, int L)
{
    u64 a[4], t[4];
    w_copy(a, x, L);
    f_Sig0(t, x, L); w_xor(a, a, t, L);
    f_Sig1(t, x, L); w_xor(a, a, t, L);
    f_sig0(t, x, L); w_xor(a, a, t, L);
    f_sig1(t, x, L); w_xor(a, a, t, L);
    w_rol(t, x, BETAROL[LI(L)], L); w_xor(a, a, t, L);
    w_copy(r, a, L);
}
// gamma(x, y) = x ^ beta(y) ^ ror(y) ^ rol(sig1(x)) ^ shr(y); r may alias x or y
static inline void f_gamma(u64 *r, const u64 *x, const u64 *y, int L)
{
    int k = LI(L);
    u64 a[4], t[4], s[4];
    f_beta(a, y, L); w_xor(a, a, x, L);
    w_ror(t, y, GAMMAC[k][0], L); w_xor(a, a, t, L);
    f_sig1(s, x, L); w_rol(t, s, GAMMAC[k][1], L); w_xor(a, a, t, L);
    w_shr(t, y, GAMMAC[k][2], L); w_xor(a, a, t, L);
    w_copy(r, a, L);
}
static inline void f_ch(u64 *r, const u64 *x, const u64 *y, const u64 *z, int L) { for (int i = 0; i < L; i++) r[i] = z[i] ^ (x[i] & (y[i] ^ z[i])); }
static inline void f_maj(u64 *r, const u64 *x, const u64 *y, const u64 *z, int L) { for (int i = 0; i < L; i++) r[i] = (x[i] & y[i]) | (z[i] & (x[i] | y[i])); }

// ---- arithmetic modulo 2^(64 L) - C ---------------------------------------------------------------
// a >= modulus ? a - modulus : a   (a - modulus = a + C modulo 2^(64 L))
static inline void m_norm(u64 *a, u64 C, int L)
{
    int ge = a[0] >= (u64)0 - C;
    for (int i = 1; i < L; i++) ge &= (a[i] == ~(u64)0);
    if (ge) w_add_small(a, C, L);
}
// r = a * b mod (2^(64 L) - C); any inputs below 2^(64 L); r may alias a or b
static inline void m_mul(u64 *r, const u64 *a, const u64 *b, u64 C, int L)
{
    u64 t[8];
    for (int i = 0; i < 2 * L; i++) t[i] = 0;
    for (int i = 0; i < L; i++) {
        u64 carry = 0, ai = a[i];
        for (int j = 0; j < L; j++) {
            u64 lo = ai * b[j], hi = mul_hi(ai, b[j]);
            u64 s = lo + t[i + j];
            hi += s < lo;
            u64 s2 = s + carry;
            hi += s2 < s;
            t[i + j] = s2;
            carry = hi;
        }
        t[i + L] = carry;
    }
    u64 o[4];
    u64 chi = 0;
    for (int i = 0; i < L; i++) {
        // t[L+i] * C + t[i] + chi
        u64 lo = t[L + i] * C, hi = mul_hi(t[L + i], C);
        u64 s = lo + t[i];
        hi += s < lo;
        u64 s2 = s + chi;
        hi += s2 < s;
        o[i] = s2;
        chi = hi;
    }
    // carry = chi * C (up to 128 bits), added from limb 0 up
    u64 acc = chi * C, nxt = mul_hi(chi, C);
    for (int i = 0; i < L; i++) {
        u64 s = o[i] + acc;
        u64 c = s < acc;
        o[i] = s;
        acc = nxt + c;
        nxt = 0;
    }
    u64 over = acc;
    if (over) w_add_small(o, C, L);
    m_norm(o, C, L);
    w_copy(r, o, L);
}
// r = a ^ e mod (2^(64 L) - C), e given as L limbs in constant memory; r may alias a
static inline void m_pow_const(u64 *r, const u64 *a, __constant u64 *e, u64 C, int L)
{
    u64 base[4], acc[4];
    w_copy(base, a, L);
    m_norm(base, C, L);
    w_zero(acc, L);
    acc[0] = 1;
    int started = 0;
    for (int i = 64 * L - 1; i >= 0; i--) {
        if (started) m_mul(acc, acc, acc, C, L);
        if ((e[i / 64] >> (i % 64)) & 1) {
            if (started) m_mul(acc, acc, base, C, L); else { w_copy(acc, base, L); started = 1; }
        }
    }
    w_copy(r, acc, L);
}
// r = (a + b) mod m for a, b < m
static inline void m_addmod(u64 *r, const u64 *a, const u64 *b, u64 C, int L)
{
    u64 o[4];
    u64 c = w_add(o, a, b, L);
    if (c) w_add_small(o, C, L);
    m_norm(o, C, L);
    w_copy(r, o, L);
}
// r = (a - b) mod m for a, b < m
static inline void m_submod(u64 *r, const u64 *a, const u64 *b, u64 C, int L)
{
    u64 o[4];
    u64 br = w_sub(o, a, b, L);
    if (br) {
        u64 cc[4];
        w_zero(cc, L);
        cc[0] = C;
        w_sub(o, o, cc, L);
    }
    w_copy(r, o, L);
}
// g^x from the byte tables of FixedPower: table[position][byte], L limbs each
static inline void m_fixed_power(u64 *r, const u64 *x, __global const u64 *table, u64 C, int L)
{
    u64 acc[4], e[4];
    for (int k = 0; k < L; k++) acc[k] = table[(x[0] & 255) * L + k];
    for (int i = 1; i < 8 * L; i++) {
        u64 byte = (x[i / 8] >> (8 * (i % 8))) & 255;
        for (int k = 0; k < L; k++) e[k] = table[(i * 256 + byte) * L + k];
        m_mul(acc, acc, e, C, L);
    }
    w_copy(r, acc, L);
}

#define C_M64 59UL
#define C_M128 159UL
#define C_M256 189UL
#define C_F64 1469UL
#define C_F128 15449UL
#define C_F256 36113UL
#define C_SECP 0x1000003D1UL

__constant u64 E64[1] = {0x08cc1751c4763fa1UL};
__constant u64 E128[2] = {0xfa5aa27fac6a65b3UL, 0x928a70e905d1724aUL};
__constant u64 E256[4] = {0xa30182cddcf6c2a9UL, 0x2d97ec3a6a936438UL, 0xb27c7c729029c0a7UL, 0x77f21ca678d771adUL};
// F256 - 2 and the secp256k1 field prime - 2 (Fermat inverses)
__constant u64 F256M2[4] = {0xffffffffffff72edUL, 0xffffffffffffffffUL, 0xffffffffffffffffUL, 0xffffffffffffffffUL};
__constant u64 SECPM2[4] = {0xfffffffefffffc2dUL, 0xffffffffffffffffUL, 0xffffffffffffffffUL, 0xffffffffffffffffUL};
__constant u64 SECP_N[4] = {0xbfd25e8cd0364141UL, 0xbaaedce6af48a03bUL, 0xfffffffffffffffeUL, 0xffffffffffffffffUL};
__constant u64 INVALID_X[4] = {0xfffffffefffffc2fUL, 0xffffffffffffffffUL, 0xffffffffffffffffUL, 0xffffffffffffffffUL};
__constant u64 INVALID_Y[4] = {0xb0d1596d3e58acfdUL, 0xcca6988067678d8dUL, 0xae3609da2bb48f73UL, 0x0f63cbbb426c5da1UL};

// ---- secp256k1: k * P for one of the four fixed points, from 8-bit window tables --------------------
// table: [curve][32 digits][255 values] affine points, x then y, 4 limbs each
#define EC_DIGITS 32
#define EC_ENTRIES 255
static inline void ec_mul_fixed(u64 *ox, u64 *oy, const u64 *scalar, int curve, __global const u64 *ectab)
{
    u64 k[4];
    w_copy(k, scalar, 4);
    {
        u64 n[4];
        for (int i = 0; i < 4; i++) n[i] = SECP_N[i];
        if (w_ge(k, n, 4)) w_sub(k, k, n, 4);
    }
    if (w_is_zero(k, 4)) {
        for (int i = 0; i < 4; i++) { ox[i] = INVALID_X[i]; oy[i] = INVALID_Y[i]; }
        return;
    }
    u64 X[4], Y[4], Z[4];
    int have = 0;
    for (int d = 0; d < EC_DIGITS; d++) {
        u64 b = (k[d / 8] >> (8 * (d % 8))) & 255;
        if (!b) continue;
        __global const u64 *p = ectab + (((ulong)curve * EC_DIGITS + d) * EC_ENTRIES + (b - 1)) * 8;
        u64 x2[4], y2[4];
        for (int i = 0; i < 4; i++) { x2[i] = p[i]; y2[i] = p[4 + i]; }
        if (!have) {
            w_copy(X, x2, 4); w_copy(Y, y2, 4); w_zero(Z, 4); Z[0] = 1;
            have = 1;
            continue;
        }
        // mixed Jacobian + affine addition; the two points are never equal or opposite here
        u64 zz[4], u2[4], s2[4], h[4], hh[4], hhh[4], rr[4], v[4], t[4];
        m_mul(zz, Z, Z, C_SECP, 4);
        m_mul(u2, x2, zz, C_SECP, 4);
        m_mul(s2, y2, Z, C_SECP, 4);
        m_mul(s2, s2, zz, C_SECP, 4);
        m_submod(h, u2, X, C_SECP, 4);
        m_mul(hh, h, h, C_SECP, 4);
        m_mul(hhh, h, hh, C_SECP, 4);
        m_submod(rr, s2, Y, C_SECP, 4);
        m_mul(v, X, hh, C_SECP, 4);
        m_mul(t, rr, rr, C_SECP, 4);
        m_submod(t, t, hhh, C_SECP, 4);
        m_submod(t, t, v, C_SECP, 4);
        m_submod(t, t, v, C_SECP, 4);          // X3
        u64 y3[4];
        m_submod(y3, v, t, C_SECP, 4);
        m_mul(y3, y3, rr, C_SECP, 4);
        m_mul(hhh, hhh, Y, C_SECP, 4);
        m_submod(y3, y3, hhh, C_SECP, 4);
        m_mul(Z, Z, h, C_SECP, 4);
        w_copy(X, t, 4);
        w_copy(Y, y3, 4);
    }
    u64 zi[4], zi2[4];
    m_pow_const(zi, Z, SECPM2, C_SECP, 4);
    m_mul(zi2, zi, zi, C_SECP, 4);
    m_mul(ox, X, zi2, C_SECP, 4);
    m_mul(zi2, zi2, zi, C_SECP, 4);
    m_mul(oy, Y, zi2, C_SECP, 4);
}

// ---- constants generated by gen_consts.py ---------------------------------------------------------
// generated by gen_tables.py from the node's constants.hpp
__constant ulong BASE64[8] = {0xf70c6462eb2ae2d6UL, 0x927cb0e2c353f73eUL, 0xbf2f9516fc9c4330UL, 0xc15671f266593ff5UL, 0x762c297f71890b5eUL, 0x108c447e7ebcd488UL, 0xc24818761058e50eUL, 0x36fd1f3c7fa624b2UL};
__constant ulong ROUND64[32] = {0x80b4847ee1d126d5UL, 0xc52a0d9a387a457bUL, 0x22e65c431bed21b2UL, 0x14667805c6955887UL, 0xe17b3ee0aa3cf44eUL, 0xd2cd9d698d6a1671UL, 0xdb425c815c0704feUL, 0x066c4ffd688e12a5UL, 0x419215840b275a8cUL, 0x369230ade1d36976UL, 0x6bab679cb1b90894UL, 0x2c1c295d2e646b3bUL, 0x3e59f4830d13644dUL, 0x1b0031adae0acaf8UL, 0x3796b541775d8e24UL, 0x2f3efa4806170292UL, 0x16075331aa74e4e4UL, 0xdae9d5b3ec6cefedUL, 0x2820ef5c65f86f0bUL, 0x7588f2cff28b3fc5UL, 0xa37049d63b598ca5UL, 0x3edd8b4d6ca62563UL, 0x43e59de592ba46a0UL, 0xcf164eec37b7f680UL, 0xffeeebd5c0653331UL, 0xebf298d3d723ccdaUL, 0xb2c336ac814e438dUL, 0xd0a3b74e43a31fb5UL, 0x1a6309def1115850UL, 0x156d245c87623bedUL, 0x81971caeb07b6180UL, 0x08cd67e5ce559832UL};
__constant ulong ROUND128[16][2] = {{0xb446f99f1909aa84UL, 0x72d2dabbaac34eefUL}, {0x711549a20ca98933UL, 0xd15a623dd1654d61UL}, {0xc2399226e67a0018UL, 0xf80af0b8c6f423c7UL}, {0x05cc4bf907121fedUL, 0x2be1771ab79765a4UL}, {0x49a987a99529b720UL, 0x75ddc3d8e0566ca8UL}, {0xa1d91327ebdd2c4dUL, 0x60826fc8e665ede7UL}, {0x5f7e14cdd2cb98b8UL, 0xaf5f60a2275a84b4UL}, {0xb6a7e0025fb3c250UL, 0xa28ab2aa854ec5beUL}, {0x9680b307838b4544UL, 0x95481fcea93b3421UL}, {0x8da650a396026d41UL, 0xa1d6048ac9f8f630UL}, {0x37448d77338dea6bUL, 0xf9556fbf52a88c13UL}, {0xeba00bae9a3aa372UL, 0xead719a4044d895dUL}, {0x5dc6d29da087752fUL, 0xe6bc94f7926414a3UL}, {0xd9e1d13da4ef534cUL, 0xdc248964f9a21c16UL}, {0xe87b49495b47cfddUL, 0xee3ca1fb0e50d3f5UL}, {0x82a524368adf3893UL, 0x49b06366a722cff5UL}};
__constant ulong ROUND256[16][4] = {{0x37861eaa70b39a41UL, 0x305580c292edc126UL, 0x396410c3827e8d0aUL, 0x6111f39bfd11b164UL}, {0x78c70bc875a9669aUL, 0x5f0693792b60006bUL, 0x464535d0a21a31dbUL, 0xe1490e4bf73d5aeaUL}, {0xaffc74849b7bb962UL, 0xd7de1078d67685a5UL, 0xd1a5ba1b790d2374UL, 0xfe00099f5049ad0eUL}, {0xee761ec225206318UL, 0x9037f4db5550af11UL, 0xcf7cd1d6d31f3f07UL, 0xd1d70fddb21d577bUL}, {0xcd11d4fe89327b8fUL, 0xb0fe38675d26281bUL, 0x96caa96b03cd8242UL, 0xcf0e2c6afd6fadfbUL}, {0xdf19dafcdd5bb1f0UL, 0xd282b4ab122fce31UL, 0xafe08dc41326e314UL, 0x3bdd3a3c74d68e63UL}, {0x29675e8674bbc2c4UL, 0xdfbd4c541ceb948eUL, 0x8a128eccabd57250UL, 0x351c9afb5cb7987bUL}, {0x456167a9a6a691eaUL, 0xf0b9328f0ba9cbd4UL, 0xa8a181aa42a58c66UL, 0x0fb1b2ec6b8c8d10UL}, {0x60a6f3adc03159d4UL, 0x4a29260de0268f70UL, 0x9763d26dcdcab4ffUL, 0xe38b86a71f2ae6d6UL}, {0xf83a498bfecffb06UL, 0x9f8a6e614127b710UL, 0xc55cb557f99c60d8UL, 0x14be1b97b838aca8UL}, {0xfb080b788e02f0e1UL, 0x207b6d170dc53239UL, 0xe89ba2d35ffeada6UL, 0x79c5d2a0e9c9c3d2UL}, {0x57b9e4e324f2b1bbUL, 0x8f05d8e3a804bc89UL, 0xb7c03690e3234b46UL, 0x40c94e657e14192dUL}, {0x1138790ee09cd03bUL, 0x49d9fa3b78cd94b8UL, 0xffd351652d7d7316UL, 0x474cd214da0634afUL}, {0x12e40443ebc81f63UL, 0x66daf436f0f55faeUL, 0xa0445bc6296f9bbcUL, 0x900ebe45b91037f8UL}, {0x6654e39eedc737e1UL, 0xe839b455dd7b5fd4UL, 0x023e1571bb8d4fa3UL, 0x5aef38a1b25c2be9UL}, {0xdbabd97368b8a187UL, 0x459daab2788d2031UL, 0x1b80fd175ae409fdUL, 0x73949255913776deUL}};
__constant ulong FINAL256[64][4] = {{0x817083395555c30fUL, 0xd95a85dfc873ac54UL, 0xcf6ba04a683d7a60UL, 0x9955b67ba23081f7UL}, {0x4651c0dce4e415c5UL, 0xceef42e7fa66331fUL, 0xa0a54813a9d3ea9dUL, 0x99784555ee242dfdUL}, {0xbaa8ebfecbf90b46UL, 0x4e362ea94f962c31UL, 0x84c0636bf6818ffbUL, 0x170f26673e7dbb0aUL}, {0x16c48f46b4f733fcUL, 0x51f91ea5843f1e83UL, 0x178921653f63d8d2UL, 0x07aa11fa2a5fcfeeUL}, {0x3b7176a8440fbb27UL, 0x9a2f60d493f872c9UL, 0x3975e3b82d679f5fUL, 0xd735370d48bfdcceUL}, {0x3e722447a516b4c9UL, 0x23c8b930c24ab561UL, 0x35864c083059205eUL, 0xd899501de756bcb1UL}, {0xb012027930f5ab63UL, 0x71874f942d6eb59fUL, 0xcbbc6a933900dacdUL, 0x180e6ad999dd9db2UL}, {0xee639bc6dd332995UL, 0x61033b4fe9244710UL, 0xe53869e7ce97778fUL, 0xdcb0af221294f003UL}, {0x5906bfd8ad93e48aUL, 0x362deef1f1c0ba8dUL, 0x00c5c514e05a2f81UL, 0x912a7b68f34f6eeeUL}, {0x80991ddb2c3b113aUL, 0x76d17a95f7e7d29aUL, 0xf8c31b7e33458a44UL, 0xf5befb974f5feb7dUL}, {0x64ae619444ed9fe8UL, 0xc2d35daf57dbcadaUL, 0x5ccdfdfd712c421bUL, 0xf1313f1399472a6fUL}, {0xc99f669e768f23eaUL, 0x6480fdefa405b9f6UL, 0x52bf81f3a739e396UL, 0x68877600cbbaff50UL}, {0xd890bb67328fdf7fUL, 0x58390731d6a3b913UL, 0x890645bf615e27c0UL, 0x673f37f85f3b2f13UL}, {0xeb0e5619f25c48a6UL, 0xf39b9e5197060f27UL, 0xc0772ed24b553f10UL, 0x0650a4eca8b60dacUL}, {0x2a868b7a9f434519UL, 0x3caeb76d0615e5d5UL, 0x6c661d95765377feUL, 0x3731b934e3849714UL}, {0x771aa47493332e30UL, 0xb3bfef97dccb5bd2UL, 0x7775842bab918482UL, 0x101d01fe3f98e74bUL}, {0x143ac89dfe80eab6UL, 0x59ed4354c04ee809UL, 0x75f4d19ee9215fccUL, 0x4ae24cc98f987ef6UL}, {0xd89e4848e896d1b6UL, 0x5207cad331ea1de1UL, 0x498969c35a4b8cc6UL, 0x4c9356eba43c4324UL}, {0x80fce2f269aeaef4UL, 0x5a1a6eb16dd70d6fUL, 0xd19c79d0fa8f3269UL, 0xbbbdd512ae282ccaUL}, {0xb7005ecd7a1d5c1bUL, 0xb0a69d436d746990UL, 0xb5ebf69f31961744UL, 0x32828e0b7e350cf8UL}, {0xec8afde7284bc232UL, 0x678aeea88c1ed974UL, 0x83be5b9af0657182UL, 0x755820e7ff973146UL}, {0x70b3978e5901b6a0UL, 0x86b1b3ad728fccc2UL, 0x2abc0943fdb61c45UL, 0x1c82c1614ebf98acUL}, {0xa9c3d061fa3df727UL, 0x73dd3171e403304fUL, 0xbde528cffd3eebb2UL, 0x4a30eeef58c74af4UL}, {0xa110a69caf6fb820UL, 0x56acf773f839b3f5UL, 0xddc0054536cb2edeUL, 0x4ea5259761fe70b5UL}, {0x37df9a34c054fcf6UL, 0xd51be7f84b164ae3UL, 0x827dfbd303eca5f2UL, 0x6da17ae5e890f07aUL}, {0xe418212ddff2d318UL, 0x153585c78ab82ac1UL, 0x0f54ccf511035d2dUL, 0xafd1dc3c5ea81907UL}, {0x4f7938a15b6374a4UL, 0x93de10ef5eae66c8UL, 0xef7bf20247c0fc1cUL, 0x5590f6b776f76817UL}, {0x55dbfe0727d6e5f5UL, 0x9344e69a351acc57UL, 0x5efde95b19694c30UL, 0xa1357f946b693c2fUL}, {0xb437b1cd798dd2f2UL, 0xb9c2b941aa464b02UL, 0xa8441df79eb8fbd2UL, 0x4e38c422f62b5823UL}, {0xcbb9a8c91faec809UL, 0xc349f4c32d679fc5UL, 0x240cb209683469b9UL, 0xee939c7637580417UL}, {0x086b80cdfed83435UL, 0xce919488b37d1627UL, 0x7da34fefe118b158UL, 0xcd9879979778216eUL}, {0xf95c27f9e489a029UL, 0x5a45e98cb3c17adfUL, 0xed803a6996e7dae5UL, 0x7fc58ed8b6f4b34bUL}, {0x585de1ae6fc3441dUL, 0xa1eebae3675b0ec6UL, 0x4a22305be4a5c246UL, 0x3710e04efbd62c6dUL}, {0xbd71610480d26760UL, 0xf55b8de6dcdc7351UL, 0x417561bead79891cUL, 0xf1cd05d64625d55fUL}, {0x4754d1054703346eUL, 0x9ebcbeb575f472e2UL, 0x6e3cdf7dafbd8ae6UL, 0x273cc20d22bae544UL}, {0x9b9b7fcf81630a72UL, 0xa89ee2553cc12703UL, 0xeabab1c45a45a615UL, 0xfb85f5fa5dfcf868UL}, {0x85c885725555a6a0UL, 0x63375462b0df01d5UL, 0x93772851d0a7b22bUL, 0x76d12280182f5e00UL}, {0xe888e8e8a61c2841UL, 0x3370cc67f7408465UL, 0x4634344f6e8a031dUL, 0xaf0c661b32eb31b4UL}, {0x3757cdcb26d95c2cUL, 0x53e509d0f32aeb55UL, 0x1304b17927b2dfcbUL, 0xa7a2320511061575UL}, {0x3ecc8f7495140f28UL, 0x8b596ca141685444UL, 0x5be4561a5f229a18UL, 0xd387d84911209f0dUL}, {0x5e66560bf72e1a5fUL, 0x32b504d96136384dUL, 0x31c69fa0540a4aecUL, 0x1563bfdefacc80b1UL}, {0x172c9c5613a717ebUL, 0x1f805827a347ea9dUL, 0xae0070ee2f6afb3aUL, 0xe1f77bb83abe2e45UL}, {0xfb1fe0f95b210f80UL, 0xe7580352e5c95776UL, 0x1646e12c209284c7UL, 0x3f97105dc086f1d1UL}, {0x4e1d420a8b183fbdUL, 0xda82b46684070428UL, 0xb6b2c089f87fa9f6UL, 0x2db485e568750050UL}, {0x0ac96805e1e334a7UL, 0xb8279822c219eec5UL, 0xff3b2fce537e028aUL, 0x405fff4a93c4f70fUL}, {0x661cbe2703641379UL, 0xbdb957c4d7659545UL, 0x4ffb42e3c3f2099eUL, 0xa901c8e4585ed757UL}, {0x4cabcc116b5d19adUL, 0x8e9472e15d4413bdUL, 0x0001a0f2e798b51cUL, 0x0e5b32c400c04baeUL}, {0x290b6cf63894f77bUL, 0xd0cb3f0ad7eea67dUL, 0x0b556e145fa979a1UL, 0x26446d2b4cfa5b7bUL}, {0xd98e63688809a927UL, 0xc078c4efc627b530UL, 0xd0f8c452ed4747afUL, 0xe42fb0dd2e00b32fUL}, {0x5751cc98b1812ebcUL, 0x9bf2f9c7a5592224UL, 0x72dc31f9827929acUL, 0x388b5e4c9933b600UL}, {0x46a96722fc856d15UL, 0x33abd57d1fccb4f6UL, 0xf5a32e8628e36127UL, 0x8437e139f1a563acUL}, {0x0f1b47ab2c1bb213UL, 0xfe1245392c2940e4UL, 0x52c82ccd0bfd2dabUL, 0x5a8ec26dffa90c5dUL}, {0x7b2923f08ce3c5baUL, 0x8ba684b4fc24483fUL, 0x8879172903cf3236UL, 0x49a7d025205daca7UL}, {0xf6e267857aacea89UL, 0x32422cc5a16f71acUL, 0xc3b2ef06d2cdffe3UL, 0x1a689e0246346b2eUL}, {0xbe82aa7ee027adc1UL, 0xbffaa5e9f9b857f4UL, 0x9de97718e6cb3629UL, 0xeaaab1036f119011UL}, {0x8bc731fe9c5e954bUL, 0xfa3d55e426003402UL, 0x35b4884bc6e3aa8eUL, 0x4967e0525cf1f050UL}, {0xf9651571f3e4df9eUL, 0x3fe3c4f2723e8938UL, 0x0b0d62835ce112a9UL, 0x60be27cc1bb8fdc1UL}, {0xa03d6d8b8b021999UL, 0x0653ae9e3125479eUL, 0x2810de3c1cd36bdfUL, 0xc3c09a1a2af40fccUL}, {0xd962e9576c6a2ef1UL, 0x0d8c75a7e1196c9eUL, 0x1fa26f5be2a4f258UL, 0x930873d43406c399UL}, {0xa21027269105a62eUL, 0x50bcd2d7d6509bc7UL, 0x494f1e91ff17f2f1UL, 0xe969ccbf6d73649eUL}, {0xc3e22109f6a96e98UL, 0x035949c07b738144UL, 0x56e24a3016f6addfUL, 0xed69c264a65d7920UL}, {0x59c6040b58498838UL, 0xa45a8e51d4bb9110UL, 0xf721cbe37c81042bUL, 0xf40f828787f7af6bUL}, {0xaa75827ad27b2e72UL, 0x4778f53847660432UL, 0xcf20ee66047fb084UL, 0xa85f0ba124516696UL}, {0xafa82a2ead66dad2UL, 0x87c0dc112fde6941UL, 0xd866934046e7fe7bUL, 0x07725b2a7c500486UL}};

static inline u64 load_be64(const uchar *p)
{
    u64 v = 0;
    for (int i = 0; i < 8; i++) v = (v << 8) | p[i];
    return v;
}

// r += a (mod 2^(64 L))
#define ADD(r, a, L) w_add(r, r, a, L)

// BC3Mix512 of 64 bytes -> 32 bytes
static void bc3_mix512(const uchar *in, uchar *out, __global const u64 *pow64, __global const u64 *pow128,
                       __global const u64 *pow256, __global const u64 *ectab)
{
    u64 m64[32];
    u64 m128[16][2];   // m128[32..47]
    u64 m256[16][4];   // m256[48..63]
    for (int i = 0; i < 8; i++) m64[i] = load_be64(in + 8 * i);
    u64 c1 = m64[0] ^ BASE64[0], c2 = m64[1] ^ BASE64[1], c3 = m64[2] ^ BASE64[2], c4 = m64[3] ^ BASE64[3];
    u64 c5 = m64[4] ^ BASE64[4], c6 = m64[5] ^ BASE64[5], c7 = m64[6] ^ BASE64[6], c8 = m64[7] ^ BASE64[7];
    for (int i = 8; i < 32; i++) {
        u64 a, b;
        f_gamma(&a, &m64[i - 8], &m64[i - 4], 1);
        f_gamma(&b, &m64[i - 7], &m64[i - 3], 1); a += b;
        f_gamma(&b, &m64[i - 6], &m64[i - 2], 1); a += b;
        f_gamma(&b, &m64[i - 5], &m64[i - 1], 1); a += b;
        m64[i] = a;
    }
    {
        // w128[i] for i = 24..47 (24..31 are the zero-extended m64)
        u64 w[24][2];
        for (int i = 0; i < 8; i++) { w[i][0] = m64[24 + i]; w[i][1] = 0; }
        for (int i = 8; i < 24; i++) {
            u64 a[2], b[2];
            f_beta(a, w[i - 8], 2);
            f_beta(b, w[i - 7], 2); ADD(a, b, 2);
            f_beta(b, w[i - 4], 2); ADD(a, b, 2);
            f_beta(b, w[i - 3], 2); ADD(a, b, 2);
            w[i][0] = a[0]; w[i][1] = a[1];
            m128[i - 8][0] = a[0]; m128[i - 8][1] = a[1];
        }
        // w256[i] for i = 41..63 (41..47 are the zero-extended m128)
        u64 x[23][4];
        for (int i = 0; i < 7; i++) { x[i][0] = w[17 + i][0]; x[i][1] = w[17 + i][1]; x[i][2] = 0; x[i][3] = 0; }
        for (int i = 7; i < 23; i++) {
            u64 a[4], b[4];
            f_beta(a, x[i - 7], 4);
            f_beta(b, x[i - 6], 4); ADD(a, b, 4);
            f_beta(b, x[i - 2], 4); ADD(a, b, 4);
            f_beta(b, x[i - 1], 4); ADD(a, b, 4);
            w_copy(x[i], a, 4);
            w_copy(m256[i - 7], a, 4);
        }
    }
    // 32 rounds on 64-bit words
    for (int i = 0; i < 32; i++) {
        u64 t, u, p1, p2, d1, d2, d3, d4, pw;
        f_sig0(&t, &c2, 1); t ^= c1; m_pow_const(&p1, &t, E64, C_M64, 1);
        f_sig1(&t, &c4, 1); t ^= c3; m_pow_const(&p2, &t, E64, C_M64, 1);
        d1 = p1 + rotate(c6, (u64)57) + rotate(c5, (u64)13);
        d2 = p2 + (c7 ^ (c5 & (c6 ^ c7))) + ((c1 & c4) | (c8 & (c1 | c4)));
        f_Sig0(&t, &c7, 1); d3 = c8 + t + ROUND64[i];
        m_fixed_power(&pw, &d3, pow64, C_F64, 1);
        f_Sig1(&t, &c1, 1); d4 = c5 + t + d1 + m64[i] + pw;
        c8 = c7;
        m_mul(&t, &d1, &d3, C_M64, 1); f_sig0(&u, &t, 1); c7 = c6 + d1 + u;
        t = d2 ^ d3; f_sig1(&u, &t, 1); c6 = c5 + u;
        c5 = c4;
        c4 = c3 + d4;
        c3 = c2;
        c2 = c1 ^ d3;
        m_mul(&t, &d2, &d4, C_M64, 1); f_beta(&u, &t, 1);
        f_gamma(&t, &d1, &d2, 1);
        c1 = t + (d3 ^ d4) + u;
    }
    // 16 rounds on 128-bit words
    u64 f1[2] = {c5, c1}, f2[2] = {c6, c2}, f3[2] = {c7, c3}, f4[2] = {c8, c4};
    for (int i = 0; i < 16; i++) {
        u64 t[2], u[2], a[2], b[2], c[2], d[2], n1[2], n2[2], n3[2], n4[2];
        f_beta(t, f3, 2); w_xor(t, t, f1, 2); m_pow_const(a, t, E128, C_M128, 2);
        f_beta(t, f4, 2); w_xor(t, t, f2, 2); m_pow_const(b, t, E128, C_M128, 2);
        w_xor(t, f2, f4, 2); f_sig0(u, t, 2); ADD(a, u, 2); f_ch(u, f2, f3, f4, 2); ADD(a, u, 2);
        w_xor(t, f1, f3, 2); f_sig1(u, t, 2); ADD(b, u, 2); f_maj(u, f1, f2, f3, 2); ADD(b, u, 2);
        w_not(n1, f1, 2); w_not(n2, f2, 2); w_not(n3, f3, 2); w_not(n4, f4, 2);
        w_rol(c, n1, 29, 2); w_ror(u, n2, 7, 2); ADD(c, u, 2); ADD(c, f3, 2); ADD(c, n4, 2); ADD(c, m128[i], 2);
        m_fixed_power(u, f3, pow128, C_F128, 2); ADD(c, u, 2);
        w_rol(d, n3, 29, 2); w_ror(u, f4, 7, 2); ADD(d, u, 2); ADD(d, f2, 2); ADD(d, n1, 2);
        u[0] = ROUND128[i][0]; u[1] = ROUND128[i][1]; ADD(d, u, 2);
        // f4 = f3 + a; f3 = f2; f2 = f1 + c + beta(d); f1 = b + Sig0(a ^ c ^ d)
        u64 nf4[2], nf2[2], nf1[2];
        w_add(nf4, f3, a, 2);
        f_beta(u, d, 2); w_add(nf2, f1, c, 2); ADD(nf2, u, 2);
        w_xor(t, a, c, 2); w_xor(t, t, d, 2); f_Sig0(u, t, 2); w_add(nf1, b, u, 2);
        w_copy(f4, nf4, 2); w_copy(f3, f2, 2); w_copy(f2, nf2, 2); w_copy(f1, nf1, 2);
    }
    // 16 rounds on 256-bit words
    u64 h1[4] = {f3[0], f3[1], f1[0], f1[1]}, h2[4] = {f4[0], f4[1], f2[0], f2[1]};
    for (int i = 0; i < 16; i++) {
        u64 t[4], u[4], j1[4], j2[4], j3[4], j4[4], q1[4], q2[4];
        u64 j5[4], j6[4], j7[4], j8[4], j9[4], j10[4], j11[4], j12[4];
        w_rol(t, h1, 11, 4); w_xor(t, t, h2, 4); m_pow_const(j1, t, E256, C_M256, 4);
        w_xor(t, h1, h2, 4); f_beta(u, t, 4); ADD(j1, u, 4);
        w_not(t, h2, 4); f_beta(u, t, 4); w_xor(t, u, h1, 4); m_pow_const(j2, t, E256, C_M256, 4);
        f_gamma(u, h1, h2, 4); ADD(j2, u, 4);
        m_pow_const(q1, j1, E256, C_M256, 4);
        m_pow_const(q2, j2, E256, C_M256, 4);
        f_gamma(j3, j1, j2, 4); ADD(j3, q1, 4);
        for (int k = 0; k < 4; k++) u[k] = ROUND256[i][k];
        ADD(j3, u, 4);
        f_beta(t, h2, 4); f_gamma(j4, j3, t, 4); ADD(j4, q2, 4); ADD(j4, m256[i], 4);
        f_ch(u, j1, j2, j3, 4); ADD(j4, u, 4);
        ec_mul_fixed(j5, j6, h1, 0, ectab);
        ec_mul_fixed(j7, j8, h2, 1, ectab);
        ec_mul_fixed(j9, j10, j1, 2, ectab);
        ec_mul_fixed(j11, j12, j3, 3, ectab);
        // h2' = h1 + gamma(j1,j3) + maj(j2,j3,j4) + j5 + j8 + ch(j1,j6,j7) + beta(j10) + j11
        u64 nh2[4], nh1[4];
        f_gamma(u, j1, j3, 4); w_add(nh2, h1, u, 4);
        f_maj(u, j2, j3, j4, 4); ADD(nh2, u, 4);
        ADD(nh2, j5, 4); ADD(nh2, j8, 4);
        f_ch(u, j1, j6, j7, 4); ADD(nh2, u, 4);
        f_beta(u, j10, 4); ADD(nh2, u, 4);
        ADD(nh2, j11, 4);
        // h1' = beta(j2) + gamma(j3,j4) + Sig1(j1*j2 mod M256) + maj(j7,j6,j5) + Sig0(j9) + j12
        f_beta(nh1, j2, 4);
        f_gamma(u, j3, j4, 4); ADD(nh1, u, 4);
        m_mul(t, j1, j2, C_M256, 4); f_Sig1(u, t, 4); ADD(nh1, u, 4);
        f_maj(u, j7, j6, j5, 4); ADD(nh1, u, 4);
        f_Sig0(u, j9, 4); ADD(nh1, u, 4);
        ADD(nh1, j12, 4);
        w_copy(h1, nh1, 4); w_copy(h2, nh2, 4);
    }
    // 64 final rounds
    u64 u1[4], u2[4];
    w_copy(u1, h1, 4); w_copy(u2, h2, 4);
    for (int i = 0; i < 64; i++) {
        u64 t[4], u[4], k1[4], k2[4], k3[4], fc[4];
        for (int k = 0; k < 4; k++) fc[k] = FINAL256[i][k];
        m_fixed_power(k1, u1, pow256, C_F256, 4); f_beta(u, u2, 4); ADD(k1, u, 4);
        m_fixed_power(k2, u2, pow256, C_F256, 4); f_gamma(u, u1, u2, 4); ADD(k2, u, 4);
        f_ch(u, k1, u2, u1, 4); ADD(k2, u, 4);
        // inverse of k2 modulo F256 (0 stays 0): k2 ^ (p - 2)
        m_pow_const(k3, k2, F256M2, C_F256, 4);
        f_beta(u, u1, 4); ADD(k3, u, 4);
        w_xor(t, u2, k1, 4); w_xor(t, t, fc, 4); f_beta(u, t, 4); ADD(k3, u, 4);
        u64 nu2[4], nu1[4];
        w_xor(nu2, k1, u1, 4); f_maj(u, k1, k2, u2, 4); ADD(nu2, u, 4); f_beta(u, k3, 4); ADD(nu2, u, 4);
        f_beta(nu1, k1, 4); ADD(nu1, k2, 4);
        w_copy(u1, nu1, 4); w_copy(u2, nu2, 4);
    }
    u64 res[4], bt[4];
    f_beta(bt, u2, 4);
    w_add(res, u1, bt, 4);
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 8; j++) out[i * 8 + j] = (uchar)(res[3 - i] >> (56 - 8 * j));
}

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
