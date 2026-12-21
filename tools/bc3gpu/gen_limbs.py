"""Field arithmetic for the fast BC3 kernel, on limbs a little shorter than 32 bits (9 x 29 bits for 256-bit
fields, 5 x 26 for 128-bit ones). A column of limb products then fits a 64-bit sum with no carry handling, so
one multiply-add instruction does each product, where full 32-bit limbs need about three instructions.

Values are lazy: congruent to the true value, limbs a little over their nominal width. The generator tracks
the largest value every sum can reach and refuses to write code that could overflow 64 bits."""
import os, re, sys

def field(name, n, w, mod, folds, lim):
    """folds: 2^(n w) = sum folds[j] * 2^(w j) (mod); lim: bound on the limbs of a reduced value"""
    assert (1 << (n * w)) % mod == sum(f << (w * j) for j, f in enumerate(folds)) % mod
    return dict(name=name, n=n, w=w, mod=mod, folds=folds, lim=lim)

KARATSUBA = os.environ.get('KARATSUBA', '0') == '1'
DUPB = os.environ.get('DUPB', '0') == '1'
DUP_PAR = {k: int(v) for k, v in (x.split('=') for x in os.environ.get('DUP_PAR', '').split(',') if x)}
KARATSUBA_SQR = os.environ.get('KARATSUBA_SQR', '0') == '1'
CARRY_HIGH = os.environ.get('CARRY_HIGH', '1') == '1'

C = lambda bits, c: (1 << bits) - c
FIELDS = [
    field('m256', 9, 29, C(256, 189), [189 << 5], 1 << 29),
    field('f256', 9, 29, C(256, 36113), [36113 << 5], (1 << 29) + (1 << 28)),
    field('secp', 9, 29, C(256, 0x1000003D1), [977 << 5, 256], (1 << 29) + (1 << 21)),
    field('m128', 5, 26, C(128, 159), [159 << 2], (1 << 26) + (1 << 21)),
    field('f128', 5, 26, C(128, 15449), [15449 << 2], (1 << 26) + (1 << 21)),
]
FIELDS[0]['lim'] = (1 << 29) + (1 << 20)

def bias(f, bits):
    """a multiple of the modulus with every limb in [2^bits, 2^bits + 2^w)"""
    s = sum(1 << (bits + f['w'] * i) for i in range(f['n']))
    d = -s % f['mod']
    l = [(1 << bits) + ((d >> (f['w'] * i)) & ((1 << f['w']) - 1)) for i in range(f['n'])]
    assert sum(x << (f['w'] * i) for i, x in enumerate(l)) % f['mod'] == 0
    return l

def product(f, kind, suffix='', amax=None, bmax=None, addmax=0):
    n, w, F = f['n'], f['w'], f['folds']; M = (1 << w) - 1
    amax = amax or f['lim']; bmax = bmax or f['lim']
    sqr = kind == 'sqr'
    if sqr: bmax = amax
    o = []; bound = [0] * (2 * n); terms_of = {}
    sig = 'DEVICE void %s_%s%s(uint *r, const uint *a%s%s)' % (f['name'], kind, suffix, '' if sqr else ', const uint *b', ', const uint *add' if addmax else '')
    o.append('// limbs of a below 2^%.2f%s' % (__import__('math').log2(amax), '' if sqr else ', b below 2^%.2f' % __import__('math').log2(bmax)))
    o.append(sig + '\n{')
    if sqr and not (n == 9 and KARATSUBA and KARATSUBA_SQR and 2 * amax < 1 << 32): o.append('    const uint ' + ', '.join('d%d = a[%d] << 1' % (i, i) for i in range(n - 1)) + ';'); assert 2 * amax < 1 << 32
    def col(k):
        t = []
        for i in range(n):
            j = k - i
            if not 0 <= j < n: continue
            if sqr:
                if i > j: continue
                t.append(('a[%d]' % i if i == j else 'd%d' % i, 'a[%d]' % j)); bound[k] += amax * amax * (1 if i == j else 2)
            else: t.append(('a[%d]' % i, ('e%d' if DUPB and n == 9 and (i + j) % 2 == DUP_PAR.get(f['name'], 1) else 'b[%d]') % j)); bound[k] += amax * bmax
        terms_of[k] = t
        return t
    def chain(var, terms, start=None):
        for m, (x, y) in enumerate(terms):
            if m == 0 and start is None: o.append('    %s = (u64)%s * %s;' % (var, x, y))
            else: o.append('    %s += (u64)%s * %s;' % (var, x, y))
    dup = DUPB and not sqr and n == 9
    if dup: o.append('    const uint ' + ', '.join('e%d = b[%d] + KZERO' % (j, j) for j in range(n)) + ';')
    o.append('    u64 ' + ', '.join('c%d' % k for k in range(2 * n - 1)) + (', e = 0' if len(F) > 1 and not CARRY_HIGH else '') + ';')
    # exact size of every column of the plain product
    for k in range(2 * n - 1):
        col(k); assert bound[k] < 1 << 64
    kara = n == 9 and KARATSUBA and (not sqr or KARATSUBA_SQR) and 2 * amax < 1 << 32 and 2 * bmax < 1 << 32
    if kara:
        # three-way Karatsuba on blocks of 3 limbs: 54 products instead of 81 (squares: 36 instead of 45) for
        # some extra additions. Wide products are the card's scarce resource; additions run beside them.
        def block(dst, x, y, init):
            """dst[0..4] = init[i] + the 5 columns of the 3 x 3 limb product x * y"""
            for i in range(5):
                t = [(u, i - u) for u in range(3) if 0 <= i - u < 3]
                if sqr: t = [(u, v) for u, v in t if u <= v]
                terms = [((x[u] if u == v or not sqr else '(%s << 1)' % x[u]), y[v]) for u, v in t]
                if init[i] is None: chain(dst[i], terms)
                else:
                    if init[i] != dst[i]: o.append('    %s = %s;' % (dst[i], init[i]))
                    chain(dst[i], terms, True)
        A = lambda i: ['a[%d]' % (3 * i + u) for u in range(3)]
        B = lambda i: A(i) if sqr else ['b[%d]' % (3 * i + u) for u in range(3)]
        o.append('    u64 ' + ', '.join('p%d%d' % (i, u) for i in range(3) for u in range(5)) + ';')
        P = lambda i: ['p%d%d' % (i, u) for u in range(5)]
        for i in range(3): block(P(i), A(i), B(i), [None] * 5)
        for i, j in ((0, 1), (0, 2), (1, 2)):
            o.append('    const uint ' + ', '.join(['x%d%d%d = a[%d] + a[%d]' % (i, j, u, 3 * i + u, 3 * j + u) for u in range(3)] + ([] if sqr else ['y%d%d%d = b[%d] + b[%d]' % (i, j, u, 3 * i + u, 3 * j + u) for u in range(3)])) + ';')
        X = lambda i, j: ['x%d%d%d' % (i, j, u) for u in range(3)]
        Y = lambda i, j: X(i, j) if sqr else ['y%d%d%d' % (i, j, u) for u in range(3)]
        c = lambda k, cnt=5: ['c%d' % (k + u) for u in range(cnt)]
        for u in range(3): o.append('    c%d = p0%d;' % (u, u))
        # cross terms: (Ai + Aj)(Bi + Bj) - Ai Bi - Aj Bj; the middle one also takes A1 B1
        block(c(3), X(0, 1), Y(0, 1), [('p0%d - ' % (3 + u) if u < 2 else '0 - ') + '(p0%d + p1%d)' % (u, u) for u in range(5)])
        block(c(6), X(0, 2), Y(0, 2), [('c%d + ' % (6 + u) if u < 2 else '') + 'p1%d - (p0%d + p2%d)' % (u, u, u) for u in range(5)])
        block(c(9), X(1, 2), Y(1, 2), [('c%d + ' % (9 + u) if u < 2 else '') + ('p2%d' % (u - 3) if u > 2 else '0') + ' - (p1%d + p2%d)' % (u, u) for u in range(5)])
        for u in range(2, 5): o.append('    c%d = p2%d;' % (12 + u, u))
    else:
        for k in range(2 * n - 1): chain('c%d' % k, terms_of[k])
    extra = {k: [] for k in range(n + 1)}
    top = 0
    if n == 9 and CARRY_HIGH:
        # carry through the high columns first, then fold clean limbs: half the fold products
        for k in range(n + 1, 2 * n - 1): o.append('    c%d += c%d >> %d;' % (k, k - 1, w)); bound[k] += bound[k - 1] >> w; assert bound[k] < 1 << 64
        for k in range(n, 2 * n):
            v, m = ('LO32(c%d) & 0x%xu' % (k, M), M) if k < 2 * n - 1 else ('(uint)(c%d >> %d)' % (2 * n - 2, w), bound[2 * n - 2] >> w)
            assert m < 1 << 32
            o.append('    const uint h%d = %s;' % (k - n, v))
            for j, x in enumerate(F):
                if k - n + j < n: extra[k - n + j].append(('h%d' % (k - n), '%uu' % x, m * x))
                else: top = m * x; assert x == 256
    else:
        for k in range(n, 2 * n - 1):
            hmax = bound[k] >> 32
            for j, x in enumerate(F):
                extra[k - n + j].append(('(uint)c%d' % k, '%uu' % x, ((1 << 32) - 1) * x))
                y = x << (32 - w); assert y < 1 << 32
                extra[k - n + j + 1].append(('(uint)(c%d >> 32)' % k, '%uu' % y, hmax * y))
        if len(F) > 1:
            eb = 0
            for x, y, b in extra[n]: o.append('    e += (u64)%s * %s;' % (x, y)); eb += b
            assert eb < 1 << 64
            for j, x in enumerate(F):
                extra[j].append(('(uint)e', '%uu' % x, ((1 << 32) - 1) * x)); extra[j + 1].append(('(uint)(e >> 32)', '%uu' % (x << (32 - w)), (eb >> 32) * (x << (32 - w))))
        else: assert not extra[n]
    for k in range(n):
        for x, y, b in extra[k]: o.append('    c%d += (u64)%s * %s;' % (k, x, y)); bound[k] += b
        if addmax: o.append('    c%d += add[%d];' % (k, k)); bound[k] += addmax
    out = []
    for k in range(n):
        if k: o.append('    c%d += c%d >> %d;' % (k, k - 1, w)); bound[k] += bound[k - 1] >> w
        assert bound[k] < 1 << 64, (f['name'], kind, suffix, k, bound[k] / 2**64)
        out.append(M)
    tb = (bound[n - 1] >> w) + top
    o.append('    const u64 t = %sc%d >> %d;' % ('' if not top else '(u64)h8 * 256u + (', n - 1, w) if not top else '    const u64 t = (c%d >> %d) + (u64)h%d * 256u;' % (n - 1, w, n - 1))
    o.append('    u64 v = (u64)(uint)t * %uu + ((uint)c0 & 0x%xu);' % (F[0], M)); vb = min(tb, (1 << 32) - 1) * F[0] + M
    o.append('    r[0] = (uint)v & 0x%xu;' % M)
    hi = '(uint)(t >> 32) * %uu' % (F[0] << (32 - w)); hb = (tb >> 32) * (F[0] << (32 - w))
    if len(F) == 1:
        b1 = M + (vb >> w) + hb; assert b1 <= f['lim'], (f['name'], kind, suffix, b1 / 2**w)
        o.append('    r[1] = ((uint)c1 & 0x%xu) + (uint)(v >> %d)%s;' % (M, w, ' + ' + hi if hb else ''))
        for k in range(2, n): o.append('    r[%d] = (uint)c%d & 0x%xu;' % (k, k, M))
    else:
        o.append('    v = (v >> %d) + ((uint)c1 & 0x%xu) + (t << 8) + %s;' % (w, M, hi)); assert F[1] == 256
        vb = (vb >> w) + M + (tb << 8) + hb
        o.append('    r[1] = (uint)v & 0x%xu;' % M)
        o.append('    r[2] = ((uint)c2 & 0x%xu) + (uint)(v >> %d);' % (M, w)); assert M + (vb >> w) <= f['lim']
        for k in range(3, n): o.append('    r[%d] = (uint)c%d & 0x%xu;' % (k, k, M))
    o.append('}')
    return explicit('\n'.join(o)) + '\n'

def explicit(t):
    """write each product as one MADW / MULW (the compiler turns some of the plain C ones into 64-bit multiplies)"""
    t = re.sub(r'\(uint\)\((\w+) >> 32\)', r'HI32(\1)', t)
    t = re.sub(r'\(uint\)(c\d+|t|e|v)\b', r'LO32(\1)', t)
    t = re.sub(r'(\w+) \+= \(u64\)([^;]*?) \* ([^;]*?);', r'\1 = MADW(\2, \3, \1);', t)
    t = re.sub(r'(\w+) = \(u64\)([^;+]*?) \* ([^;+]*?);', r'\1 = MULW(\2, \3);', t)
    t = re.sub(r'\b(256|2048)u\b', r'K\1', t)
    t = re.sub(r'u64 v = \(u64\)LO32\(t\) \* (\w+) \+ \((.*?)\);', r'u64 v = MADW(LO32(t), \1, (u64)(\2));', t)
    return t

MACROS = '''#ifdef BC3_MADC
// powers of two kept where the assembler cannot see them: it would trade one multiply-add for a shift, a
// multiply and an add
extern "C" { __attribute__((constant, used)) uint bc3_k256 = 256, bc3_k2048 = 2048; }
INLINE uint k256() { uint r; asm("ld.const.u32 %0, [bc3_k256];" : "=r"(r)); return r; }
INLINE uint k2048() { uint r; asm("ld.const.u32 %0, [bc3_k2048];" : "=r"(r)); return r; }
#define K256 k256()
extern "C" { __attribute__((constant, used)) uint bc3_k0 = 0; }
INLINE uint kzero() { uint r; asm("ld.const.u32 %0, [bc3_k0];" : "=r"(r)); return r; }
#define KZERO kzero()
#define K2048 k2048()
INLINE u64 MADW(uint a, uint b, u64 c) { u64 r; asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(r) : "r"(a), "ri"(b), "l"(c)); return r; }
INLINE u64 MULW(uint a, uint b) { u64 r; asm("mul.wide.u32 %0, %1, %2;" : "=l"(r) : "r"(a), "ri"(b)); return r; }
INLINE uint LO32(u64 x) { uint l, h; asm("mov.b64 %{%0, %1%}, %2;" : "=r"(l), "=r"(h) : "l"(x)); return l; }
INLINE uint HI32(u64 x) { uint l, h; asm("mov.b64 %{%0, %1%}, %2;" : "=r"(l), "=r"(h) : "l"(x)); return h; }
#else
#define K256 256u
#define KZERO 0u
#define K2048 2048u
#define MADW(a, b, c) ((u64)(a) * (b) + (c))
#define MULW(a, b) ((u64)(a) * (b))
#define LO32(x) ((uint)(x))
#define HI32(x) ((uint)((x) >> 32))
#endif
'''

def convert(f):
    n, w = f['n'], f['w']; L = 4 if n == 9 else 2; M = (1 << w) - 1; nm = f['name']; bits = 64 * L
    c = (1 << bits) - f['mod']; topw = bits - w * (n - 1)
    o = ['INLINE void %s_from(uint *r, const u64 *a)\n{' % nm]
    for i in range(n):
        q, s = divmod(i * w, 64)
        e = '(uint)(a[%d] >> %d)' % (q, s) if s else '(uint)a[%d]' % q
        if s + w > 64 and q + 1 < L: e = '((uint)(a[%d] >> %d) | (uint)(a[%d] << %d))' % (q, s, q + 1, 64 - s)
        o.append('    r[%d] = %s & 0x%xu;' % (i, e, M))
    o.append('}\n// the plain 64-bit words, below 2^%d (a value within %s of 2^%d may stay unreduced: 1 in 2^200 or 2^110)' % (bits, 'C', bits))
    o.append('INLINE void %s_to(u64 *r, const uint *a)\n{\n    uint x[%d], c = 0;' % (nm, n))
    def carry(): return ['    c += %s; x[%d] = c & 0x%xu; c >>= %d;' % ('%s[%d]', 0, 0, 0)]
    for i in range(n): o.append('    c += a[%d]; x[%d] = c & 0x%xu; c >>= %d;' % (i, i, M, w))
    o.append('    c = (c << %d) | (x[%d] >> %d); x[%d] &= 0x%xu;' % (w - topw, n - 1, topw, n - 1, (1 << topw) - 1))
    if c >> 32: o.append('    x[1] += c * 8u; c *= 977u;'); assert w == 29
    else: o.append('    c *= %uu;' % c)
    for i in range(n): o.append('    c += x[%d]; x[%d] = c & 0x%xu; c >>= %d;' % (i, i, M, w) if i < n - 1 else '    x[%d] += c;' % i)
    for q in range(L):
        t = []
        for i in range(n):
            s = i * w - 64 * q
            if s >= 64 or s + w <= 0: continue
            t.append('((u64)x[%d] << %d)' % (i, s) if s >= 0 else '((u64)x[%d] >> %d)' % (i, -s))
        o.append('    r[%d] = %s;' % (q, ' | '.join(t)))
    o.append('}\n')
    return '\n'.join(o)

def header():
    o = '// generated by tools/bc3gpu/gen_limbs.py\n' + MACROS
    for f in FIELDS:
        o += product(f, 'mul') + product(f, 'sqr') + convert(f)
    s = FIELDS[2]; b30, b31 = bias(s, 30), bias(s, 31)
    t = (1 << 30) + (1 << 29) + s['lim']     # a limb of x + bias30 - y
    o += product(s, 'mul', '_wide', bmax=t) + product(s, 'mul', '_add', addmax=(1 << 32) - 1) + product(s, 'mul', '_wide_add', bmax=t, addmax=(1 << 32) - 1) + product(s, 'sqr', '_add', addmax=(1 << 32) - 1)
    o += 'static const uint SECP_B30[9] = {%s};\nstatic const uint SECP_B31[9] = {%s};\n' % tuple(', '.join('%uu' % x for x in b) for b in (b30, b31))
    return o

if __name__ == '__main__': sys.stdout.write(header())
