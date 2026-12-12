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
// -DMUL32: 256-bit products from 32-bit limbs (one widening multiply per limb pair, summed by
// column), for cards whose 64-bit high multiply is slow.
#ifdef MUL32
#define COL_ADD(p) { ulong _p = (p); lo += _p; hi += (uint)(lo < _p); }
#define COL_OUT(dst) { dst = (uint)lo; lo = (lo >> 32) | ((ulong)hi << 32); hi = 0; }
static inline void mul256_w32(u64 *t, const u64 *a, const u64 *b)
{
    uint x[8], y[8], z[16];
    for (int i = 0; i < 4; i++) { x[2 * i] = (uint)a[i]; x[2 * i + 1] = (uint)(a[i] >> 32); y[2 * i] = (uint)b[i]; y[2 * i + 1] = (uint)(b[i] >> 32); }
    ulong lo = 0; uint hi = 0;
    for (int k = 0; k < 15; k++) {
        int i0 = k < 8 ? 0 : k - 7, i1 = k < 8 ? k : 7;
        for (int i = i0; i <= i1; i++) COL_ADD((ulong)x[i] * (ulong)y[k - i]);
        COL_OUT(z[k]);
    }
    z[15] = (uint)lo;
    for (int i = 0; i < 8; i++) t[i] = (ulong)z[2 * i] | ((ulong)z[2 * i + 1] << 32);
}
static inline void sqr256_w32(u64 *t, const u64 *a)
{
    uint x[8], z[16];
    for (int i = 0; i < 4; i++) { x[2 * i] = (uint)a[i]; x[2 * i + 1] = (uint)(a[i] >> 32); }
    ulong lo = 0; uint hi = 0;
    for (int k = 0; k < 15; k++) {
        int i0 = k < 8 ? 0 : k - 7;
        // cross products x[i] * x[k - i] for i < k - i, counted twice, then the square in the middle
        for (int i = i0; 2 * i < k; i++) { ulong p = (ulong)x[i] * (ulong)x[k - i]; COL_ADD(p); COL_ADD(p); }
        if (!(k & 1)) COL_ADD((ulong)x[k / 2] * (ulong)x[k / 2]);
        COL_OUT(z[k]);
    }
    z[15] = (uint)lo;
    for (int i = 0; i < 8; i++) t[i] = (ulong)z[2 * i] | ((ulong)z[2 * i + 1] << 32);
}
#endif
static inline void m_reduce(u64 *r, const u64 *t, u64 C, int L);
// r = a * b mod (2^(64 L) - C); any inputs below 2^(64 L); r may alias a or b
static inline void m_mul(u64 *r, const u64 *a, const u64 *b, u64 C, int L)
{
    u64 t[8];
#ifdef MUL32
    if (L == 4) { mul256_w32(t, a, b); m_reduce(r, t, C, L); return; }
#endif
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
    m_reduce(r, t, C, L);
}
// -DNO_SQR: use the general multiplication for squares too (to compare on a card)
#ifdef NO_SQR
#define SQR(r, a, C, L) m_mul(r, a, a, C, L)
#else
#define SQR(r, a, C, L) m_sqr(r, a, C, L)
#endif
// fold a 2L-limb product t into r modulo 2^(64 L) - C
static inline void m_reduce(u64 *r, const u64 *t, u64 C, int L)
{
    u64 o[4];
    u64 chi = 0;
    for (int i = 0; i < L; i++) {
        u64 lo = t[L + i] * C, hi = mul_hi(t[L + i], C);
        u64 s = lo + t[i];
        hi += s < lo;
        u64 s2 = s + chi;
        hi += s2 < s;
        o[i] = s2;
        chi = hi;
    }
    u64 acc = chi * C, nxt = mul_hi(chi, C);
    for (int i = 0; i < L; i++) {
        u64 s = o[i] + acc;
        u64 c = s < acc;
        o[i] = s;
        acc = nxt + c;
        nxt = 0;
    }
    if (acc) w_add_small(o, C, L);
    m_norm(o, C, L);
    w_copy(r, o, L);
}
// r = a * a mod (2^(64 L) - C): the cross products once, doubled, plus the squares; r may alias a
static inline void m_sqr(u64 *r, const u64 *a, u64 C, int L)
{
    u64 t[8];
#ifdef MUL32
    if (L == 4) { sqr256_w32(t, a); m_reduce(r, t, C, L); return; }
#endif
    for (int i = 0; i < 2 * L; i++) t[i] = 0;
    for (int i = 0; i < L; i++) {
        u64 carry = 0, ai = a[i];
        for (int j = i + 1; j < L; j++) {
            u64 lo = ai * a[j], hi = mul_hi(ai, a[j]);
            u64 s = lo + t[i + j];
            hi += s < lo;
            u64 s2 = s + carry;
            hi += s2 < s;
            t[i + j] = s2;
            carry = hi;
        }
        t[i + L] = carry;
    }
    u64 top = 0;
    for (int i = 0; i < 2 * L; i++) {
        u64 v = t[i];
        t[i] = (v << 1) | top;
        top = v >> 63;
    }
    u64 carry = 0;
    for (int i = 0; i < L; i++) {
        u64 lo = a[i] * a[i], hi = mul_hi(a[i], a[i]);
        u64 s = t[2 * i] + lo;
        u64 c1 = s < lo;
        u64 s2 = s + carry;
        c1 += s2 < s;
        t[2 * i] = s2;
        u64 u = t[2 * i + 1] + hi;
        u64 c2 = u < hi;
        u64 u2 = u + c1;
        c2 += u2 < u;
        t[2 * i + 1] = u2;
        carry = c2;
    }
    m_reduce(r, t, C, L);
}
// r = a ^ e mod (2^(64 L) - C), e given as L limbs in constant memory; r may alias a.
// Bit by bit by default: the exponent is a constant, so the card runs straight-line code with no
// table in per-thread memory. -DPOW_WINDOW selects the 4-bit window version instead.
#ifndef POW_WINDOW
static inline void m_pow_const(u64 *r, const u64 *a, __constant u64 *e, u64 C, int L)
{
    u64 base[4], acc[4];
    w_copy(base, a, L);
    m_norm(base, C, L);
    w_zero(acc, L);
    acc[0] = 1;
    int started = 0;
    for (int i = 64 * L - 1; i >= 0; i--) {
        if (started) SQR(acc, acc, C, L);
        if ((e[i / 64] >> (i % 64)) & 1) {
            if (started) m_mul(acc, acc, base, C, L); else { w_copy(acc, base, L); started = 1; }
        }
    }
    w_copy(r, acc, L);
}
#else
// r = a ^ e mod (2^(64 L) - C), e given as L limbs in constant memory, 4 bits at a time; r may alias a
static inline void m_pow_const(u64 *r, const u64 *a, __constant u64 *e, u64 C, int L)
{
    u64 tb[15][4];   // a^1 .. a^15
    w_copy(tb[0], a, L);
    m_norm(tb[0], C, L);
    SQR(tb[1], tb[0], C, L);
    for (int i = 2; i < 15; i++) m_mul(tb[i], tb[i - 1], tb[0], C, L);
    u64 acc[4];
    w_zero(acc, L);
    acc[0] = 1;
    int started = 0;
    for (int i = 16 * L - 1; i >= 0; i--) {
        int nib = (int)((e[i / 16] >> (4 * (i % 16))) & 15);
        if (started) { SQR(acc, acc, C, L); SQR(acc, acc, C, L); SQR(acc, acc, C, L); SQR(acc, acc, C, L); }
        if (nib) {
            if (started) m_mul(acc, acc, tb[nib - 1], C, L); else { w_copy(acc, tb[nib - 1], L); started = 1; }
        }
    }
    w_copy(r, acc, L);
}
#endif
// r = a ^ (((2^ones - 1) << lowbits) | low) for 256-bit moduli: the exponents of the two Fermat
// inverses are a long run of one bits followed by a few low bits. a must be below the modulus.
static inline void m_pow_ones(u64 *r, const u64 *a, int ones, int lowbits, u64 low, u64 C)
{
    // acc = a^(2^run - 1), built by doubling the run (and adding one) along the bits of `ones`
    u64 acc[4], t[4];
    w_copy(acc, a, 4);
    int run = 1, top = 0;
    for (int i = 0; i < 16; i++) if ((ones >> i) & 1) top = i;
    for (int i = top - 1; i >= 0; i--) {
        w_copy(t, acc, 4);
        for (int j = 0; j < run; j++) SQR(t, t, C, 4);
        m_mul(acc, t, acc, C, 4);
        run *= 2;
        if ((ones >> i) & 1) {
            SQR(acc, acc, C, 4);
            m_mul(acc, acc, a, C, 4);
            run += 1;
        }
    }
    for (int i = lowbits - 1; i >= 0; i--) {
        SQR(acc, acc, C, 4);
        if ((low >> i) & 1) m_mul(acc, acc, a, C, 4);
    }
    w_copy(r, acc, 4);
}
// r = 1 / a mod p for p = 2^256 - C (0 stays 0); a must be below p; r may alias a.
// Binary extended Euclid, one small step per turn: far fewer limb operations than a Fermat power, but
// every thread takes its own path through it, which a graphics card punishes (126 against 187 kH/s
// on an RTX 5060 Ti). Kept for comparison: -DEUCLID_INV selects it; the default is the power.
static inline void m_half(u64 *x, u64 C)
{
    // x even: x / 2; x odd: (x + p) / 2, where x + p = (x - C) + 2^256
    u64 top = 0;
    if (x[0] & 1) {
        u64 ge = (x[0] >= C) | ((x[1] | x[2] | x[3]) != 0);
        u64 cc[4] = {C, 0, 0, 0};
        w_sub(x, x, cc, 4);
        top = ge;
    }
    x[0] = (x[0] >> 1) | (x[1] << 63);
    x[1] = (x[1] >> 1) | (x[2] << 63);
    x[2] = (x[2] >> 1) | (x[3] << 63);
    x[3] = (x[3] >> 1) | (top << 63);
}
static inline void m_shr1(u64 *x)
{
    x[0] = (x[0] >> 1) | (x[1] << 63);
    x[1] = (x[1] >> 1) | (x[2] << 63);
    x[2] = (x[2] >> 1) | (x[3] << 63);
    x[3] >>= 1;
}
static inline void m_submod(u64 *r, const u64 *a, const u64 *b, u64 C, int L);
static inline void m_inv(u64 *r, const u64 *a, u64 C)
{
    u64 u[4], v[4], x1[4] = {1, 0, 0, 0}, x2[4] = {0, 0, 0, 0};
    w_copy(u, a, 4);
    v[0] = (u64)0 - C; v[1] = ~(u64)0; v[2] = ~(u64)0; v[3] = ~(u64)0;
    if (w_is_zero(u, 4)) { w_zero(r, 4); return; }
    for (int guard = 0; guard < 1600; guard++) {
        int uone = (u[0] == 1) & ((u[1] | u[2] | u[3]) == 0);
        int vone = (v[0] == 1) & ((v[1] | v[2] | v[3]) == 0);
        if (uone | vone) break;
        if (!(u[0] & 1)) { m_shr1(u); m_half(x1, C); }
        else if (!(v[0] & 1)) { m_shr1(v); m_half(x2, C); }
        else if (w_ge(u, v, 4)) { w_sub(u, u, v, 4); m_submod(x1, x1, x2, C, 4); }
        else { w_sub(v, v, u, 4); m_submod(x2, x2, x1, C, 4); }
    }
    if ((u[0] == 1) & ((u[1] | u[2] | u[3]) == 0)) w_copy(r, x1, 4); else w_copy(r, x2, 4);
}
// ---- modular inverse without data-dependent branches (Bernstein-Yang "safegcd", as in libsecp256k1's
// modinv64): 10 rounds of 59 division steps on the low words, each followed by one update of the big
// numbers. Every thread runs exactly the same instructions. -DSAFEGCD_INV selects it.
typedef struct { ulong lo; long hi; } i128;
static inline i128 i_mul(long a, long b) { i128 r; r.lo = (ulong)a * (ulong)b; r.hi = mul_hi(a, b); return r; }
static inline i128 i_add(i128 a, i128 b) { i128 r; r.lo = a.lo + b.lo; r.hi = a.hi + b.hi + (long)(r.lo < a.lo); return r; }
static inline i128 i_shr62(i128 a) { i128 r; r.lo = (a.lo >> 62) | ((ulong)a.hi << 2); r.hi = a.hi >> 62; return r; }
#define M62 0x3fffffffffffffffUL
// r = 1 / a mod (2^256 - C) (0 stays 0); a below the modulus; minv = modulus^-1 mod 2^62
static inline void m_inv_sg(u64 *r, const u64 *a, u64 C, u64 minv)
{
    const long m0 = -(long)C, m4 = 256;   // the modulus in signed 62-bit limbs: (-C, 0, 0, 0, 2^8)
    long d[5] = {0, 0, 0, 0, 0}, e[5] = {1, 0, 0, 0, 0};
    long f[5] = {m0, 0, 0, 0, m4};
    long g[5];
    g[0] = (long)(a[0] & M62);
    g[1] = (long)(((a[0] >> 62) | (a[1] << 2)) & M62);
    g[2] = (long)(((a[1] >> 60) | (a[2] << 4)) & M62);
    g[3] = (long)(((a[2] >> 58) | (a[3] << 6)) & M62);
    g[4] = (long)(a[3] >> 56);
    long zeta = -1;
    for (int it = 0; it < 10; it++) {
        // 59 division steps on the low limbs; the transition matrix comes out scaled by 2^62
        ulong u = 8, v = 0, q = 0, rr = 8;
        ulong ff = (ulong)f[0], gg = (ulong)g[0];
        for (int i = 3; i < 62; i++) {
            ulong mask1 = (ulong)(zeta >> 63);
            ulong mask2 = (ulong)0 - (gg & 1);
            ulong x = (ff ^ mask1) - mask1, y = (u ^ mask1) - mask1, z = (v ^ mask1) - mask1;
            gg += x & mask2; q += y & mask2; rr += z & mask2;
            mask1 &= mask2;
            zeta = (long)((ulong)zeta ^ mask1) - 1;
            ff += gg & mask1; u += q & mask1; v += rr & mask1;
            gg >>= 1; u <<= 1; v <<= 1;
        }
        const long tu = (long)u, tv = (long)v, tq = (long)q, tr = (long)rr;
        // d, e <- (t * [d, e] + modulus * [md, me]) / 2^62
        {
            long sd = d[4] >> 63, se = e[4] >> 63;
            long md = (tu & sd) + (tv & se);
            long me = (tq & sd) + (tr & se);
            i128 cd = i_add(i_mul(tu, d[0]), i_mul(tv, e[0]));
            i128 ce = i_add(i_mul(tq, d[0]), i_mul(tr, e[0]));
            md -= (long)((minv * cd.lo + (ulong)md) & M62);
            me -= (long)((minv * ce.lo + (ulong)me) & M62);
            cd = i_add(cd, i_mul(m0, md));
            ce = i_add(ce, i_mul(m0, me));
            cd = i_shr62(cd); ce = i_shr62(ce);
            for (int k = 1; k < 5; k++) {
                cd = i_add(cd, i_add(i_mul(tu, d[k]), i_mul(tv, e[k])));
                ce = i_add(ce, i_add(i_mul(tq, d[k]), i_mul(tr, e[k])));
                if (k == 4) { cd = i_add(cd, i_mul(m4, md)); ce = i_add(ce, i_mul(m4, me)); }
                d[k - 1] = (long)(cd.lo & M62); cd = i_shr62(cd);
                e[k - 1] = (long)(ce.lo & M62); ce = i_shr62(ce);
            }
            d[4] = (long)cd.lo; e[4] = (long)ce.lo;
        }
        // f, g <- t * [f, g] / 2^62
        {
            i128 cf = i_add(i_mul(tu, f[0]), i_mul(tv, g[0]));
            i128 cg = i_add(i_mul(tq, f[0]), i_mul(tr, g[0]));
            cf = i_shr62(cf); cg = i_shr62(cg);
            for (int k = 1; k < 5; k++) {
                cf = i_add(cf, i_add(i_mul(tu, f[k]), i_mul(tv, g[k])));
                cg = i_add(cg, i_add(i_mul(tq, f[k]), i_mul(tr, g[k])));
                f[k - 1] = (long)(cf.lo & M62); cf = i_shr62(cf);
                g[k - 1] = (long)(cg.lo & M62); cg = i_shr62(cg);
            }
            f[4] = (long)cf.lo; g[4] = (long)cg.lo;
        }
    }
    // d is +-1/a: bring it into [0, modulus) with the sign of f
    {
        long add = d[4] >> 63;
        d[0] += m0 & add; d[4] += m4 & add;
        long neg = f[4] >> 63;
        for (int k = 0; k < 5; k++) d[k] = (d[k] ^ neg) - neg;
        for (int k = 0; k < 4; k++) { d[k + 1] += d[k] >> 62; d[k] &= (long)M62; }
        add = d[4] >> 63;
        d[0] += m0 & add; d[4] += m4 & add;
        for (int k = 0; k < 4; k++) { d[k + 1] += d[k] >> 62; d[k] &= (long)M62; }
    }
    r[0] = (ulong)d[0] | ((ulong)d[1] << 62);
    r[1] = ((ulong)d[1] >> 2) | ((ulong)d[2] << 60);
    r[2] = ((ulong)d[2] >> 4) | ((ulong)d[3] << 58);
    r[3] = ((ulong)d[3] >> 6) | ((ulong)d[4] << 56);
}
#define MINV62_F256 0x0e2881788f6bfc0fUL
#define MINV62_SECP 0x27c7f6e22ddacacfUL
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
// the 256-bit one with FP_WINDOW bits per table row (8 unless the host passes -DFP_WINDOW=16 with a matching table)
#ifndef FP_WINDOW
#define FP_WINDOW 8
#endif
static inline void m_fixed_power256(u64 *r, const u64 *x, __global const u64 *table, u64 C)
{
    u64 acc[4], e[4];
    for (int i = 0; i < 256 / FP_WINDOW; i++) {
        int pos = i * FP_WINDOW;
        u64 digit = (x[pos / 64] >> (pos % 64)) & ((1UL << FP_WINDOW) - 1);
        __global const u64 *p = table + (((ulong)i << FP_WINDOW) + digit) * 4;
        if (i == 0) { for (int k = 0; k < 4; k++) acc[k] = p[k]; continue; }
        for (int k = 0; k < 4; k++) e[k] = p[k];
        m_mul(acc, acc, e, C, 4);
    }
    w_copy(r, acc, 4);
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
__constant u64 SECP_N[4] = {0xbfd25e8cd0364141UL, 0xbaaedce6af48a03bUL, 0xfffffffffffffffeUL, 0xffffffffffffffffUL};
__constant u64 INVALID_X[4] = {0xfffffffefffffc2fUL, 0xffffffffffffffffUL, 0xffffffffffffffffUL, 0xffffffffffffffffUL};
__constant u64 INVALID_Y[4] = {0xb0d1596d3e58acfdUL, 0xcca6988067678d8dUL, 0xae3609da2bb48f73UL, 0x0f63cbbb426c5da1UL};

// ---- secp256k1: k * P for one of the four fixed points, from window tables --------------------
// table: [curve][EC_DIGITS][EC_ENTRIES] affine points, x then y, 4 limbs each
// EC_WINDOW bits of the scalar per table row (8 unless the host passes -DEC_WINDOW=n with a matching table)
#ifndef EC_WINDOW
#define EC_WINDOW 8
#endif
#define EC_DIGITS ((256 + EC_WINDOW - 1) / EC_WINDOW)
#define EC_ENTRIES ((1 << EC_WINDOW) - 1)
// k * P in Jacobian coordinates (x = X / Z^2, y = Y / Z^3); the invalid point comes back with Z = 1
static inline void ec_mul_jac(u64 *X, u64 *Y, u64 *Z, const u64 *scalar, int curve, __global const u64 *ectab)
{
    u64 k[4];
    w_copy(k, scalar, 4);
    {
        u64 n[4];
        for (int i = 0; i < 4; i++) n[i] = SECP_N[i];
        if (w_ge(k, n, 4)) w_sub(k, k, n, 4);
    }
    if (w_is_zero(k, 4)) {
        for (int i = 0; i < 4; i++) { X[i] = INVALID_X[i]; Y[i] = INVALID_Y[i]; Z[i] = 0; }
        Z[0] = 1;
        return;
    }
    int have = 0;
    for (int d = 0; d < EC_DIGITS; d++) {
        int pos = d * EC_WINDOW, limb = pos / 64, sh = pos % 64;
        u64 b = k[limb] >> sh;
        if (sh && limb + 1 < 4) b |= k[limb + 1] << (64 - sh);
        b &= EC_ENTRIES;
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
        SQR(zz, Z, C_SECP, 4);
        m_mul(u2, x2, zz, C_SECP, 4);
        m_mul(s2, y2, Z, C_SECP, 4);
        m_mul(s2, s2, zz, C_SECP, 4);
        m_submod(h, u2, X, C_SECP, 4);
        SQR(hh, h, C_SECP, 4);
        m_mul(hhh, h, hh, C_SECP, 4);
        m_submod(rr, s2, Y, C_SECP, 4);
        m_mul(v, X, hh, C_SECP, 4);
        SQR(t, rr, C_SECP, 4);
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
}
// affine coordinates of four Jacobian points with one field inversion (Montgomery's trick)
static inline void ec_affine4(u64 X[4][4], u64 Y[4][4], u64 Z[4][4])
{
    u64 pre[4][4], inv[4], zi[4], zi2[4];
    w_copy(pre[0], Z[0], 4);
    for (int i = 1; i < 4; i++) m_mul(pre[i], pre[i - 1], Z[i], C_SECP, 4);
#if defined(SAFEGCD_INV)
    m_inv_sg(inv, pre[3], C_SECP, MINV62_SECP);
#elif !defined(EUCLID_INV)
    m_pow_ones(inv, pre[3], 223, 33, 0xfffffc2dUL, C_SECP);
#else
    m_inv(inv, pre[3], C_SECP);
#endif
    for (int i = 3; i >= 0; i--) {
        if (i) { m_mul(zi, inv, pre[i - 1], C_SECP, 4); m_mul(inv, inv, Z[i], C_SECP, 4); } else w_copy(zi, inv, 4);
        SQR(zi2, zi, C_SECP, 4);
        m_mul(X[i], X[i], zi2, C_SECP, 4);
        m_mul(zi2, zi2, zi, C_SECP, 4);
        m_mul(Y[i], Y[i], zi2, C_SECP, 4);
    }
}

// ---- constants generated by gen_consts.py ---------------------------------------------------------
#include "bc3_consts.h"

static inline u64 load_be64(const uchar *p)
{
    u64 v = 0;
    for (int i = 0; i < 8; i++) v = (v << 8) | p[i];
    return v;
}

// r += a (mod 2^(64 L))
#define ADD(r, a, L) w_add(r, r, a, L)

#ifdef POW_GEN
#define POW_E64(r, a) pow_e64(r, a)
#define POW_E128(r, a) pow_e128(r, a)
#define POW_E256(r, a) pow_e256(r, a)
#else
#define POW_E64(r, a) m_pow_const(r, a, E64, C_M64, 1)
#define POW_E128(r, a) m_pow_const(r, a, E128, C_M128, 2)
#define POW_E256(r, a) m_pow_const(r, a, E256, C_M256, 4)
#endif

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
        f_sig0(&t, &c2, 1); t ^= c1; POW_E64(&p1, &t);
        f_sig1(&t, &c4, 1); t ^= c3; POW_E64(&p2, &t);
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
        f_beta(t, f3, 2); w_xor(t, t, f1, 2); POW_E128(a, t);
        f_beta(t, f4, 2); w_xor(t, t, f2, 2); POW_E128(b, t);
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
        w_rol(t, h1, 11, 4); w_xor(t, t, h2, 4); POW_E256(j1, t);
        w_xor(t, h1, h2, 4); f_beta(u, t, 4); ADD(j1, u, 4);
        w_not(t, h2, 4); f_beta(u, t, 4); w_xor(t, u, h1, 4); POW_E256(j2, t);
        f_gamma(u, h1, h2, 4); ADD(j2, u, 4);
        POW_E256(q1, j1);
        POW_E256(q2, j2);
        f_gamma(j3, j1, j2, 4); ADD(j3, q1, 4);
        for (int k = 0; k < 4; k++) u[k] = ROUND256[i][k];
        ADD(j3, u, 4);
        f_beta(t, h2, 4); f_gamma(j4, j3, t, 4); ADD(j4, q2, 4); ADD(j4, m256[i], 4);
        f_ch(u, j1, j2, j3, 4); ADD(j4, u, 4);
        {
            u64 PX[4][4], PY[4][4], PZ[4][4];
            ec_mul_jac(PX[0], PY[0], PZ[0], h1, 0, ectab);
            ec_mul_jac(PX[1], PY[1], PZ[1], h2, 1, ectab);
            ec_mul_jac(PX[2], PY[2], PZ[2], j1, 2, ectab);
            ec_mul_jac(PX[3], PY[3], PZ[3], j3, 3, ectab);
            ec_affine4(PX, PY, PZ);
            w_copy(j5, PX[0], 4); w_copy(j6, PY[0], 4); w_copy(j7, PX[1], 4); w_copy(j8, PY[1], 4);
            w_copy(j9, PX[2], 4); w_copy(j10, PY[2], 4); w_copy(j11, PX[3], 4); w_copy(j12, PY[3], 4);
        }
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
        m_fixed_power256(k1, u1, pow256, C_F256); f_beta(u, u2, 4); ADD(k1, u, 4);
        m_fixed_power256(k2, u2, pow256, C_F256); f_gamma(u, u1, u2, 4); ADD(k2, u, 4);
        f_ch(u, k1, u2, u1, 4); ADD(k2, u, 4);
        // inverse of k2 modulo F256 (0 stays 0): k2 ^ (p - 2)
        w_copy(t, k2, 4); m_norm(t, C_F256, 4);
#if defined(SAFEGCD_INV)
        m_inv_sg(k3, t, C_F256, MINV62_F256);
#elif !defined(EUCLID_INV)
        m_pow_ones(k3, t, 240, 16, 0x72edUL, C_F256);
#else
        m_inv(k3, t, C_F256);
#endif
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

__kernel void mix_test(__global const uchar *in, __global uchar *out, __global const u64 *pow64,
                       __global const u64 *pow128, __global const u64 *pow256, __global const u64 *ectab)
{
    size_t g = get_global_id(0);
    uchar a[64], o[32];
    for (int i = 0; i < 64; i++) a[i] = in[g * 64 + i];
    bc3_mix512(a, o, pow64, pow128, pow256, ectab);
    for (int i = 0; i < 32; i++) out[g * 32 + i] = o[i];
}
