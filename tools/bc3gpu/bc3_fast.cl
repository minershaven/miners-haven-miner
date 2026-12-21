// ---- the fast NVIDIA search kernel ------------------------------------------------------------------
// Same hash as bc3_hash above, arranged for throughput:
//  * field arithmetic on 29- and 26-bit limbs (gen_limbs.py), one multiply-add per limb product;
//  * each thread works on BATCH nonces side by side, so the modular inverses of a round are shared
//    (Montgomery's trick): one inversion instead of BATCH;
//  * signed curve digits (a table row holds j * 2^(w d) * P for j = 1..2^(w-1)) and XYZZ point additions.
// Zero inputs to an inverse and the point at infinity have odds near 1 in 2^250 and are not handled;
// every nonce found is hashed again on the processor before it is sent.
#ifndef BATCH
#define BATCH 8
#endif
#ifndef ECW
#define ECW 20
#endif
#ifndef FPW
#define FPW 20
#endif
#if 256 % ECW == 0
#error "ECW must not divide 256: the top signed digit needs at least one bit of its own"
#endif
#define ECD (256 / ECW + 1)
#define EC_ROW (1u << (ECW - 1))
#define EC_LAST (1u << (256 - ECW * (ECD - 1)))
#define EC_CURVE ((ulong)EC_ROW * (ECD - 1) + EC_LAST)
#define FPD ((256 + FPW - 1) / FPW)

// SKIP: leave one stage out, to time the rest (development only)
#ifndef SKIP
#define SKIP 0
#endif
#define SKIP_POW(N) (SKIP == 1 && N == 9)
// larger routines: one copy each with -DBIG_CALLS (smaller code), otherwise the compiler decides
#ifdef BIG_CALLS
#define BIG static __attribute__((device, noinline))
#else
#define BIG DEVICE
#endif

INLINE void l_copy(uint *r, const uint *a, int n) { for (int i = 0; i < n; i++) r[i] = a[i]; }

// a^E by a sliding window over the schedule from gen_tables.py
#define DEF_POW(NAME, F, N, L, SCHED, SN, ST)                                   \
BIG void NAME(u64 *r, const u64 *a)                                          \
{                                                                               \
    uint tb[ST][N], a2[N], acc[N];                                              \
    if (SKIP_POW(N)) { w_copy(r, a, L); r[0] += 1; return; }                    \
    F##_from(acc, a);                                                           \
    l_copy(tb[0], acc, N);                                                      \
    F##_sqr(a2, acc);                                                           \
    NOUNROLL                                                                    \
    for (int i = 1; i < ST; i++) { F##_mul(acc, acc, a2); l_copy(tb[i], acc, N); } \
    l_copy(acc, tb[SCHED[1]], N);                                               \
    NOUNROLL                                                                    \
    for (int k = 1; k < SN; k++) {                                              \
        int ns = SCHED[2 * k], ix = SCHED[2 * k + 1];                           \
        NOUNROLL                                                                \
        for (int q = 0; q < ns; q++) F##_sqr(acc, acc);                         \
        if (ix != 255) F##_mul(acc, acc, tb[ix]);                               \
    }                                                                           \
    F##_to(r, acc);                                                             \
}
DEF_POW(powf_128, m128, 5, 2, POW_SCHED128, POW_SCHED128_N, POW_SCHED128_T)
DEF_POW(powf_256, m256, 9, 4, POW_SCHED256, POW_SCHED256_N, POW_SCHED256_T)

INLINE uint digit256(const u64 *x, int pos, int w)
{
    int limb = pos / 64, sh = pos % 64;
    u64 v = x[limb] >> sh;
    if (sh && limb < 3) v |= x[limb + 1] << (64 - sh);
    return (uint)v & ((1u << w) - 1);
}
// Two powers side by side. Table entries are read AHEAD rows before they are needed, so the card
// multiplies while the reads are on their way.
#ifndef AHEAD
#define AHEAD 1
#endif
INLINE void fp_read(u64 *e, const u64 *x, int i, const u64 *table)
{
    if (i >= FPD) return;
    const u64 *p = table + 4 * (((ulong)i << FPW) + (digit256(x, i * FPW, FPW) & (SKIP == 8 ? 7u : ~0u)));
    for (int k = 0; k < 4; k++) e[k] = p[k];
}
BIG void fixf_256x2(u64 *r, u64 *s, const u64 *x, const u64 *y, const u64 *table)
{
    uint acc[9], bcc[9], e[9];
    u64 q[AHEAD + 1][4], w[AHEAD + 1][4];
    for (int i = 0; i <= AHEAD; i++) { fp_read(q[i], x, i, table); fp_read(w[i], y, i, table); }
    f256_from(acc, q[0]);
    f256_from(bcc, w[0]);
    NOUNROLL
    for (int i = 1; i < FPD; i++) {
        for (int k = 0; k < AHEAD; k++) { w_copy(q[k], q[k + 1], 4); w_copy(w[k], w[k + 1], 4); }
        fp_read(q[AHEAD], x, i + AHEAD, table);
        fp_read(w[AHEAD], y, i + AHEAD, table);
        f256_from(e, q[0]); f256_mul(acc, acc, e);
        f256_from(e, w[0]); f256_mul(bcc, bcc, e);
    }
    f256_to(r, acc);
    f256_to(s, bcc);
}
BIG void fixf_128(u64 *r, const u64 *x, const u64 *table)
{
    uint acc[5], e[5];
    f128_from(acc, table + 2 * (x[0] & 255));
    NOUNROLL
    for (int i = 1; i < 16; i++) {
        f128_from(e, table + 2 * (i * 256 + ((x[i / 8] >> (8 * (i % 8))) & 255)));
        f128_mul(acc, acc, e);
    }
    f128_to(r, acc);
}

// a - b with limbs brought back near 29 bits (one carry step, not a full chain)
INLINE void secp_sub(uint *r, const uint *a, const uint *b)
{
    uint d[9];
    for (int i = 0; i < 9; i++) d[i] = a[i] + SECP_B30[i] - b[i];
    const uint t = d[8] >> 29;
    r[0] = (d[0] & 0x1fffffffu) + t * 31264u;
    r[1] = (d[1] & 0x1fffffffu) + (d[0] >> 29) + t * 256u;
    for (int i = 2; i < 9; i++) r[i] = (d[i] & 0x1fffffffu) + (d[i - 1] >> 29);
}
// b30 - a, limb by limb: only as an addend or a "_wide" factor
INLINE void secp_neg(uint *r, const uint *a) { for (int i = 0; i < 9; i++) r[i] = SECP_B30[i] - a[i]; }

// X3, Y3 from P-derived values: X3 = R^2 - PPP - 2 Q, Y3 = R (Q - X3) - Y1 PPP
INLINE void xyzz_tail(uint *X, uint *Y, const uint *R, const uint *PPP, const uint *Q)
{
    uint s[9], w[9];
    for (int i = 0; i < 9; i++) s[i] = SECP_B31[i] - PPP[i] - 2 * Q[i];
    secp_sqr_add(X, R, s);
    secp_mul(w, Y, PPP);
    secp_neg(w, w);
    for (int i = 0; i < 9; i++) s[i] = Q[i] + SECP_B30[i] - X[i];
    secp_mul_wide_add(Y, R, s, w);
}

// signed digit d of k: v = its size, neg = its sign
INLINE void ec_digit(uint *v, uint *neg, uint *carry, const u64 *k, int d)
{
    uint x;
    if (d < ECD - 1) {
        x = digit256(k, d * ECW, ECW) + *carry;
        *neg = *carry = x > EC_ROW;
        if (*neg) x = (1u << ECW) - x;
    } else { x = (uint)(k[3] >> (64 - (256 - ECW * (ECD - 1)))) + *carry; *neg = 0; }
    *v = x;
}
// the point for digit v of a row (v = 0: reads the first one, unused)
INLINE void ec_read(u64 *p, const u64 *row, uint v)
{
    const u64 *q = row + 8 * (ulong)(SKIP == 8 ? v & 7 : v ? v - 1 : 0);
    for (int i = 0; i < 8; i++) p[i] = q[i];
}
// scalar * point `curve`, as (X / ZZ, Y / ZZZ)
BIG void ecf_mul(uint *Xo, uint *Yo, uint *ZZo, uint *ZZZo, const u64 *k, int curve, const u64 *ectab)
{
    if (SKIP == 2) { secp_from(Xo, k); l_copy(Yo, Xo, 9); l_copy(ZZo, Xo, 9); l_copy(ZZZo, Xo, 9); return; }
    uint X[9], Y[9], ZZ[9], ZZZ[9];
    uint carry = 0, nv, nneg;
    int have = 0;          // 0: nothing yet, 1: X, Y with Z = 1, 2: the general case
    const u64 *row = ectab + 8 * (curve * EC_CURVE);
    u64 np[8];
    ec_digit(&nv, &nneg, &carry, k, 0); ec_read(np, row, nv);
    NOUNROLL
    for (int d = 0; d < ECD; d++) {
        const uint v = nv, neg = nneg;
        u64 pw[8];
        w_copy(pw, np, 8);
        if (d + 1 < ECD) { ec_digit(&nv, &nneg, &carry, k, d + 1); ec_read(np, row + 8 * ((ulong)EC_ROW * (d + 1)), nv); }
        if (!v) continue;
        uint x2[9], y2[9];
        secp_from(x2, pw);
        secp_from(y2, pw + 4);
        for (int i = 0; i < 9; i++) y2[i] = neg ? SECP_B30[i] - y2[i] : y2[i];
        uint P[9], R[9], PP[9], PPP[9], Q[9], n[9];
        if (have == 2) {
            secp_neg(n, X); secp_mul_add(P, x2, ZZ, n);
            secp_neg(n, Y); secp_mul_wide_add(R, ZZZ, y2, n);
            secp_sqr(PP, P);
            secp_mul(PPP, P, PP);
            secp_mul(ZZ, ZZ, PP);
            secp_mul(ZZZ, ZZZ, PPP);
        } else if (have == 1) {
            secp_sub(P, x2, X);
            secp_sub(R, y2, Y);
            secp_sqr(PP, P);
            secp_mul(PPP, P, PP);
            l_copy(ZZ, PP, 9);
            l_copy(ZZZ, PPP, 9);
            have = 2;
        } else {
            const uint zero[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
            l_copy(X, x2, 9);
            if (neg) secp_sub(Y, y2, zero); else l_copy(Y, y2, 9);
            have = 1;
            continue;
        }
        secp_mul(Q, X, PP);
        xyzz_tail(X, Y, R, PPP, Q);
    }
    l_copy(Xo, X, 9); l_copy(Yo, Y, 9); l_copy(ZZo, ZZ, 9); l_copy(ZZZo, ZZZ, 9);
}

BIG void inv_plain(u64 *r, const u64 *a, int secp)
{
    if (secp) m_inv_sg30(r, a, -0x3D1, -4, MINV30_SECP); else m_inv_sg30(r, a, -(int)C_F256, 0, MINV30_F256);
}
#ifdef AFFINE
// Not used: measured on an RTX 5060 Ti at 578 kH/s against 842 kH/s for the XYZZ path (BATCH 8, 20/13-bit
// tables), because the state of all 4 * BATCH points in step lives in local memory. Kept for reference.
// ---- all 4 * BATCH scalar multiplications of a round in step, in affine coordinates -------------------
// Each step adds one table point to every accumulator: lambda = (y2 - y) / (x2 - x), x3 = lambda^2 - x - x2,
// y3 = lambda (x - x3) - y. The 4 * BATCH divisions of a step share one inversion (Montgomery's trick), so
// an addition costs 5 multiplications and a square instead of 8 and 2, and no conversion at the end.
#define NP (4 * BATCH)
INLINE void ec_entry(u64 *p, const u64 *ectab, int curve, int d, uint v)
{
    ec_read(p, ectab + 8 * (curve * EC_CURVE) + 8 * ((ulong)EC_ROW * d), v);
}
BIG void ec_lockstep(u64 px[NP][4], u64 py[NP][4], const u64 *const *ks, const u64 *ectab)
{
    uint AX[NP][9], AY[NP][9], DEN[NP][9], NUM[NP][9], PR[NP][9];
    // per point: carry of the signed digits, whether the accumulator holds a point yet
    uint carry[NP], have[NP];
    u64 next[8];
    const uint zero[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    // digit 0: load the first point of every accumulator
    NOUNROLL
    for (int n = 0; n < NP; n++) {
        uint v, neg; carry[n] = 0;
        ec_digit(&v, &neg, &carry[n], ks[n], 0);
        ec_entry(next, ectab, n & 3, 0, v);
        secp_from(AX[n], next);
        secp_from(AY[n], next + 4);
        if (neg) secp_sub(AY[n], zero, AY[n]);
        have[n] = v != 0;
    }
    NOUNROLL
    for (int d = 1; d < ECD; d++) {
        uint acc[9];
        uint v, neg;
        ec_digit(&v, &neg, &carry[0], ks[0], d);
        ec_entry(next, ectab, 0, d, v);
        NOUNROLL
        for (int n = 0; n < NP; n++) {
            u64 pw[8];
            for (int i = 0; i < 8; i++) pw[i] = next[i];
            const uint cv = v, cneg = neg;
            if (n + 1 < NP) { ec_digit(&v, &neg, &carry[n + 1], ks[n + 1], d); ec_entry(next, ectab, (n + 1) & 3, d, v); }
            uint x2[9], y2[9];
            secp_from(x2, pw);
            secp_from(y2, pw + 4);
            if (cneg) secp_sub(y2, zero, y2);
            const uint add = have[n] & (cv != 0), load = (have[n] ^ 1) & (cv != 0);
            uint dn[9], nm[9];
            secp_sub(dn, x2, AX[n]);
            secp_sub(nm, y2, AY[n]);
            for (int i = 0; i < 9; i++) {
                // no addition: divide by one; a first point: take it as it is
                dn[i] = add ? dn[i] : (i == 0);
                AX[n][i] = load ? x2[i] : AX[n][i];
                AY[n][i] = load ? y2[i] : AY[n][i];
            }
            have[n] |= load;
            l_copy(DEN[n], dn, 9);
            l_copy(NUM[n], nm, 9);
            if (n == 0) l_copy(acc, dn, 9); else secp_mul(acc, acc, dn);
            l_copy(PR[n], acc, 9);
        }
        {
            u64 iv[4];
            secp_to(iv, acc);
            if (SKIP != 6) inv_plain(iv, iv, 1);
            secp_from(acc, iv);
        }
        NOUNROLL
        for (int n = NP - 1; n >= 0; n--) {
            uint zi[9], lam[9], t[9], w[9], x3[9];
            if (n) { secp_mul(zi, acc, PR[n - 1]); secp_mul(acc, acc, DEN[n]); } else l_copy(zi, acc, 9);
            secp_mul(lam, NUM[n], zi);
            // x3 = lam^2 - 2 x - (x2 - x)
            for (int i = 0; i < 9; i++) t[i] = SECP_B31[i] - 2 * AX[n][i] - DEN[n][i];
            secp_sqr_add(x3, lam, t);
            // y3 = lam (x - x3) - y
            for (int i = 0; i < 9; i++) t[i] = AX[n][i] + SECP_B30[i] - x3[i];
            secp_neg(w, AY[n]);
            secp_mul_wide_add(t, lam, t, w);
            // an accumulator that took no addition this step keeps its point (its DEN was one)
            const int moved = DEN[n][0] != 1 || (DEN[n][1] | DEN[n][2] | DEN[n][3] | DEN[n][4] | DEN[n][5] | DEN[n][6] | DEN[n][7] | DEN[n][8]);
            for (int i = 0; i < 9; i++) { AX[n][i] = moved ? x3[i] : AX[n][i]; AY[n][i] = moved ? t[i] : AY[n][i]; }
        }
    }
    NOUNROLL
    for (int n = 0; n < NP; n++) { secp_to(px[n], AX[n]); secp_to(py[n], AY[n]); }
}
#endif


// everything up to the 256-bit rounds, for one nonce. ring holds the last seven words of the 256-bit schedule
BIG void mix_start(const uchar *in, u64 *h1, u64 *h2, u64 ring[7][4], const u64 *pow64, const u64 *pow128)
{
    u64 m64[32], m128[16][2];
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
        for (int i = 0; i < 7; i++) { ring[i][0] = w[17 + i][0]; ring[i][1] = w[17 + i][1]; ring[i][2] = 0; ring[i][3] = 0; }
    }
    NOUNROLL
    for (int i = 0; i < (SKIP == 4 || SKIP == 11 ? 1 : 32); i++) {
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
    u64 f1[2] = {c5, c1}, f2[2] = {c6, c2}, f3[2] = {c7, c3}, f4[2] = {c8, c4};
    NOUNROLL
    for (int i = 0; i < (SKIP == 5 || SKIP == 11 ? 1 : 16); i++) {
        u64 t[2], u[2], a[2], b[2], c[2], d[2], n1[2], n2[2], n3[2], n4[2];
        f_beta(t, f3, 2); w_xor(t, t, f1, 2); powf_128(a, t);
        f_beta(t, f4, 2); w_xor(t, t, f2, 2); powf_128(b, t);
        w_xor(t, f2, f4, 2); f_sig0(u, t, 2); ADD(a, u, 2); f_ch(u, f2, f3, f4, 2); ADD(a, u, 2);
        w_xor(t, f1, f3, 2); f_sig1(u, t, 2); ADD(b, u, 2); f_maj(u, f1, f2, f3, 2); ADD(b, u, 2);
        w_not(n1, f1, 2); w_not(n2, f2, 2); w_not(n3, f3, 2); w_not(n4, f4, 2);
        w_rol(c, n1, 29, 2); w_ror(u, n2, 7, 2); ADD(c, u, 2); ADD(c, f3, 2); ADD(c, n4, 2); ADD(c, m128[i], 2);
        fixf_128(u, f3, pow128); ADD(c, u, 2);
        w_rol(d, n3, 29, 2); w_ror(u, f4, 7, 2); ADD(d, u, 2); ADD(d, f2, 2); ADD(d, n1, 2);
        u[0] = ROUND128[i][0]; u[1] = ROUND128[i][1]; ADD(d, u, 2);
        u64 nf4[2], nf2[2], nf1[2];
        w_add(nf4, f3, a, 2);
        f_beta(u, d, 2); w_add(nf2, f1, c, 2); ADD(nf2, u, 2);
        w_xor(t, a, c, 2); w_xor(t, t, d, 2); f_Sig0(u, t, 2); w_add(nf1, b, u, 2);
        w_copy(f4, nf4, 2); w_copy(f3, f2, 2); w_copy(f2, nf2, 2); w_copy(f1, nf1, 2);
    }
    h1[0] = f3[0]; h1[1] = f3[1]; h1[2] = f1[0]; h1[3] = f1[1];
    h2[0] = f4[0]; h2[1] = f4[1]; h2[2] = f2[0]; h2[3] = f2[1];
}

// the powers of one 256-bit round
BIG void round_powers(const u64 *h1, const u64 *h2, int i, u64 ring[7][4], u64 *j1, u64 *j2, u64 *j3, u64 *j4)
{
    u64 t[4], u[4], q[4], m[4];
    // next word of the schedule: beta of the words 7, 6, 2 and 1 back
    f_beta(m, ring[i % 7], 4);
    f_beta(u, ring[(i + 1) % 7], 4); ADD(m, u, 4);
    f_beta(u, ring[(i + 5) % 7], 4); ADD(m, u, 4);
    f_beta(u, ring[(i + 6) % 7], 4); ADD(m, u, 4);
    w_copy(ring[i % 7], m, 4);
    w_rol(t, h1, 11, 4); w_xor(t, t, h2, 4); powf_256(j1, t);
    w_xor(t, h1, h2, 4); f_beta(u, t, 4); ADD(j1, u, 4);
    w_not(t, h2, 4); f_beta(u, t, 4); w_xor(t, u, h1, 4); powf_256(j2, t);
    f_gamma(u, h1, h2, 4); ADD(j2, u, 4);
    powf_256(q, j1);
    f_gamma(j3, j1, j2, 4); ADD(j3, q, 4);
    for (int k = 0; k < 4; k++) u[k] = ROUND256[i][k];
    ADD(j3, u, 4);
    powf_256(q, j2);
    f_beta(t, h2, 4); f_gamma(j4, j3, t, 4); ADD(j4, q, 4); ADD(j4, m, 4);
    f_ch(u, j1, j2, j3, 4); ADD(j4, u, 4);
}
// the end of the round, once the points (px, py) of h1, h2, j1, j3 are known
BIG void round_finish(u64 *h1, u64 *h2, const u64 *j1, const u64 *j2, const u64 *j3, const u64 *j4, u64 px[4][4], u64 py[4][4])
{
    u64 u[4], t[4], nh1[4], nh2[4];
    f_gamma(u, j1, j3, 4); w_add(nh2, h1, u, 4);
    f_maj(u, j2, j3, j4, 4); ADD(nh2, u, 4);
    ADD(nh2, px[0], 4); ADD(nh2, py[1], 4);
    f_ch(u, j1, py[0], px[1], 4); ADD(nh2, u, 4);
    f_beta(u, py[2], 4); ADD(nh2, u, 4);
    ADD(nh2, px[3], 4);
    f_beta(nh1, j2, 4);
    f_gamma(u, j3, j4, 4); ADD(nh1, u, 4);
    uint a[9], b[9];
    m256_from(a, j1); m256_from(b, j2); m256_mul(a, a, b); m256_to(t, a);
    f_Sig1(u, t, 4); ADD(nh1, u, 4);
    f_maj(u, px[1], py[0], px[0], 4); ADD(nh1, u, 4);
    f_Sig0(u, px[2], 4); ADD(nh1, u, 4);
    ADD(nh1, py[3], 4);
    w_copy(h1, nh1, 4); w_copy(h2, nh2, 4);
}

// BC3Mix512 of BATCH inputs of 64 bytes
DEVICE void mix_batch(uchar pre[BATCH][64], uchar out[BATCH][32], const u64 *pow64, const u64 *pow128, const u64 *pow256, const u64 *ectab)
{
    u64 h1[BATCH][4], h2[BATCH][4], ring[BATCH][7][4];
    NOUNROLL
    for (int b = 0; b < BATCH; b++) mix_start(pre[b], h1[b], h2[b], ring[b], pow64, pow128);
    {
        u64 j1[BATCH][4], j2[BATCH][4], j3[BATCH][4], j4[BATCH][4];
#ifdef AFFINE
        NOUNROLL
        for (int i = 0; i < (SKIP == 7 || SKIP >= 10 ? 1 : 16); i++) {
            NOUNROLL
            for (int b = 0; b < BATCH; b++) round_powers(h1[b], h2[b], i, ring[b], j1[b], j2[b], j3[b], j4[b]);
            const u64 *ks[NP];
            for (int b = 0; b < BATCH; b++) { ks[4 * b] = h1[b]; ks[4 * b + 1] = h2[b]; ks[4 * b + 2] = j1[b]; ks[4 * b + 3] = j3[b]; }
            u64 PX[NP][4], PY[NP][4];
            if (SKIP == 2) { for (int n = 0; n < NP; n++) { w_copy(PX[n], ks[n], 4); w_copy(PY[n], ks[n], 4); } }
            else ec_lockstep(PX, PY, ks, ectab);
            NOUNROLL
            for (int b = 0; b < BATCH; b++) round_finish(h1[b], h2[b], j1[b], j2[b], j3[b], j4[b], (u64 (*)[4])PX[4 * b], (u64 (*)[4])PY[4 * b]);
        }
    }
#else
        uint X[4 * BATCH][9], Y[4 * BATCH][9], ZZ[4 * BATCH][9], ZZZ[4 * BATCH][9], pr[4 * BATCH][9];
        NOUNROLL
        for (int i = 0; i < (SKIP == 7 || SKIP >= 10 ? 1 : 16); i++) {
            NOUNROLL
            for (int b = 0; b < BATCH; b++) round_powers(h1[b], h2[b], i, ring[b], j1[b], j2[b], j3[b], j4[b]);
            uint acc[9];
            NOUNROLL
            for (int n = 0; n < 4 * BATCH; n++) {
                const int b = n >> 2, c = n & 3;
                const u64 *s = c == 0 ? h1[b] : c == 1 ? h2[b] : c == 2 ? j1[b] : j3[b];
                u64 k[4];
                w_copy(k, s, 4);
                ecf_mul(X[n], Y[n], ZZ[n], ZZZ[n], k, c, ectab);
                if (n == 0) l_copy(acc, ZZZ[0], 9); else secp_mul(acc, acc, ZZZ[n]);
                l_copy(pr[n], acc, 9);
            }
            u64 iv[4];
            secp_to(iv, acc);
            if (SKIP != 6) inv_plain(iv, iv, 1);
            secp_from(acc, iv);
            NOUNROLL
            for (int b = BATCH - 1; b >= 0; b--) {
                u64 px[4][4], py[4][4];
                NOUNROLL
                for (int c = 3; c >= 0; c--) {
                    const int n = 4 * b + c;
                    uint zi[9], t[9];
                    if (n) { secp_mul(zi, acc, pr[n - 1]); secp_mul(acc, acc, ZZZ[n]); } else l_copy(zi, acc, 9);
                    secp_mul(t, Y[n], zi); secp_to(py[c], t);
                    secp_mul(t, ZZ[n], zi); secp_sqr(t, t); secp_mul(t, X[n], t); secp_to(px[c], t);
                }
                round_finish(h1[b], h2[b], j1[b], j2[b], j3[b], j4[b], px, py);
            }
        }
    }
#endif
    {
        u64 k1[BATCH][4], k2[BATCH][4];
        uint z[BATCH][9], pr[BATCH][9];
        NOUNROLL
        for (int i = 0; i < (SKIP == 3 || SKIP >= 10 ? 1 : 64); i++) {
            uint acc[9];
            NOUNROLL
            for (int b = 0; b < BATCH; b++) {
                u64 u[4], u1[4], u2[4], a[4], c[4];
                w_copy(u1, h1[b], 4); w_copy(u2, h2[b], 4);
                fixf_256x2(a, c, u1, u2, pow256); f_beta(u, u2, 4); ADD(a, u, 4);
                f_gamma(u, u1, u2, 4); ADD(c, u, 4);
                f_ch(u, a, u2, u1, 4); ADD(c, u, 4);
                w_copy(k1[b], a, 4); w_copy(k2[b], c, 4);
                uint zz[9];
                f256_from(zz, c);
                l_copy(z[b], zz, 9);
                if (b == 0) l_copy(acc, zz, 9); else f256_mul(acc, acc, zz);
                l_copy(pr[b], acc, 9);
            }
            u64 iv[4];
            f256_to(iv, acc);
            if (SKIP != 6) inv_plain(iv, iv, 0);
            f256_from(acc, iv);
            NOUNROLL
            for (int b = BATCH - 1; b >= 0; b--) {
                uint zi[9];
                if (b) { f256_mul(zi, acc, pr[b - 1]); f256_mul(acc, acc, z[b]); } else l_copy(zi, acc, 9);
                u64 k3[4], t[4], u[4], fc[4], a[4], c[4], u1[4], u2[4], n1[4], n2[4];
                f256_to(k3, zi);
                w_copy(a, k1[b], 4); w_copy(c, k2[b], 4); w_copy(u1, h1[b], 4); w_copy(u2, h2[b], 4);
                for (int k = 0; k < 4; k++) fc[k] = FINAL256[i][k];
                f_beta(u, u1, 4); ADD(k3, u, 4);
                w_xor(t, u2, a, 4); w_xor(t, t, fc, 4); f_beta(u, t, 4); ADD(k3, u, 4);
                w_xor(n2, a, u1, 4); f_maj(u, a, c, u2, 4); ADD(n2, u, 4); f_beta(u, k3, 4); ADD(n2, u, 4);
                f_beta(n1, a, 4); ADD(n1, c, 4);
                w_copy(h1[b], n1, 4); w_copy(h2[b], n2, 4);
            }
        }
    }
    for (int b = 0; b < BATCH; b++) {
        u64 t[4], r[4];
        f_beta(t, h2[b], 4); w_add(r, h1[b], t, 4);
        for (int i = 0; i < 4; i++) for (int j = 0; j < 8; j++) out[b][i * 8 + j] = (uchar)(r[3 - i] >> (56 - 8 * j));
    }
}

BIG void hash_pre(const uchar *hdr, uchar *pre)
{
    if (SKIP == 9) { for (int i = 0; i < 64; i++) pre[i] = hdr[16 + i]; return; }
    uchar buf[160];
    int n = put_tag(buf, SFX_SHA3_512, 9);
    for (int i = 0; i < 80; i++) buf[n + i] = hdr[i];
    sha3(buf, n + 80, 64, pre);
}
// the other five hashes of the header and the final SHA3-256
BIG void hash_post(const uchar *hdr, const uchar *mix, uchar *out)
{
    if (SKIP == 9) { for (int i = 0; i < 32; i++) out[i] = mix[i]; return; }
    uchar buf[160], fin[320], ps[8], pb[16];
    for (int i = 0; i < 8; i++) ps[i] = PERSON_S[i];
    for (int i = 0; i < 16; i++) pb[i] = PERSON_B[i];
    int f = put_tag(fin, SFX_SHA3_256, 9), n;
    n = put_tag(buf, SFX_SHA3_384, 9); for (int i = 0; i < 80; i++) buf[n + i] = hdr[i];
    sha3(buf, n + 80, 48, fin + f); f += 48;
    for (int i = 0; i < 32; i++) fin[f++] = mix[i];
    n = put_tag(buf, SFX_SHA512, 8); for (int i = 0; i < 80; i++) buf[n + i] = hdr[i];
    sha512(buf, n + 80, fin + f); f += 64;
    n = put_tag(buf, SFX_RMD, 11); for (int i = 0; i < 80; i++) buf[n + i] = hdr[i];
    ripemd160(buf, n + 80, fin + f); f += 20;
    n = put_tag(buf, SFX_B2S, 8); for (int i = 0; i < 80; i++) buf[n + i] = hdr[i];
    blake2s(buf, n + 80, ps, fin + f); f += 32;
    n = put_tag(buf, SFX_B2B, 8); for (int i = 0; i < 80; i++) buf[n + i] = hdr[i];
    blake2b(buf, n + 80, pb, fin + f); f += 64;
    sha3(fin, f, 32, out);
}

// BATCH headers per thread in, BATCH hashes out
KERNEL void fast_test(const uchar *in, uchar *out, const u64 *pow64, const u64 *pow128, const u64 *pow256, const u64 *ectab)
{
    size_t g = get_global_id(0);
    uchar hdr[BATCH][80], pre[BATCH][64], mix[BATCH][32], o[32];
    for (int b = 0; b < BATCH; b++) { for (int i = 0; i < 80; i++) hdr[b][i] = in[(g * BATCH + b) * 80 + i]; hash_pre(hdr[b], pre[b]); }
    mix_batch(pre, mix, pow64, pow128, pow256, ectab);
    for (int b = 0; b < BATCH; b++) { hash_post(hdr[b], mix[b], o); for (int i = 0; i < 32; i++) out[(g * BATCH + b) * 32 + i] = o[i]; }
}

// as `search`, but thread g tries the BATCH nonces from start + g * BATCH
KERNEL void fast_search(const uchar *header76, uint start, const u64 *target, uint *found, uint maxfound,
                        const u64 *pow64, const u64 *pow128, const u64 *pow256, const u64 *ectab)
{
    const uint base = start + (uint)get_global_id(0) * BATCH;
    uchar a[80], pre[BATCH][64], mix[BATCH][32], o[32];
    for (int i = 0; i < 76; i++) a[i] = header76[i];
    NOUNROLL
    for (int b = 0; b < BATCH; b++) {
        const uint nonce = base + b;
        a[76] = (uchar)nonce; a[77] = (uchar)(nonce >> 8); a[78] = (uchar)(nonce >> 16); a[79] = (uchar)(nonce >> 24);
        hash_pre(a, pre[b]);
    }
    mix_batch(pre, mix, pow64, pow128, pow256, ectab);
    NOUNROLL
    for (int b = 0; b < BATCH; b++) {
        const uint nonce = base + b;
        a[76] = (uchar)nonce; a[77] = (uchar)(nonce >> 8); a[78] = (uchar)(nonce >> 16); a[79] = (uchar)(nonce >> 24);
        hash_post(a, mix[b], o);
        int below = 1;
        for (int l = 3; l >= 0; l--) {
            u64 v = 0;
            for (int j = 7; j >= 0; j--) v = (v << 8) | o[8 * l + j];
            if (v < target[l]) break;
            if (v > target[l]) { below = 0; break; }
        }
        if (below) { uint slot = atomic_inc(found); if (slot < maxfound) found[1 + slot] = nonce; }
    }
}
