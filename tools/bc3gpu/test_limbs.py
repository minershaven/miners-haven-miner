"""Checks every routine of gen_limbs.py on the processor against Python integers: random values, values at the
limb bounds the generator assumes, and values near the moduli. usage: test_limbs.py [cases]"""
import ctypes, os, random, subprocess, sys, tempfile
import gen_limbs as G
n_cases = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
d = tempfile.mkdtemp()
src = '''typedef unsigned long u64; typedef unsigned int uint;
#define DEVICE static inline
#define INLINE static inline
''' + G.header()
calls = []
for f in G.FIELDS:
    for op in ('mul', 'sqr'): calls.append((f, op, ''))
s = G.FIELDS[2]
calls += [(s, 'mul', '_wide'), (s, 'mul', '_add'), (s, 'mul', '_wide_add'), (s, 'sqr', '_add')]
for f, op, suf in calls:
    nm = '%s_%s%s' % (f['name'], op, suf)
    args = 'uint *r, const uint *a' + ('' if op == 'sqr' else ', const uint *b') + (', const uint *c' if 'add' in suf else '')
    pas = 'r, a' + ('' if op == 'sqr' else ', b') + (', c' if 'add' in suf else '')
    src += 'void t_%s(%s) { %s(%s); }\n' % (nm, args, nm, pas)
for f in G.FIELDS:
    src += 'void t_%s_to(u64 *r, const uint *a) { %s_to(r, a); }\nvoid t_%s_from(uint *r, const u64 *a) { %s_from(r, a); }\n' % (f['name'], f['name'], f['name'], f['name'])
open(d + '/l.c', 'w').write(src)
subprocess.run(['gcc', '-O1', '-shared', '-fPIC', '-w', '-o', d + '/l.so', d + '/l.c'], check=True)
L = ctypes.CDLL(d + '/l.so')
rnd = random.Random(11)
U = lambda n: (ctypes.c_uint * n)
def limbs(v, n): return U(n)(*v)
def val(l, w): return sum(x << (w * i) for i, x in enumerate(l))
def pick(n, w, mx):
    r = rnd.random()
    if r < 0.15: return [mx - 1] * n
    if r < 0.3: return [rnd.choice([0, 1, mx - 1, (1 << w) - 1, 1 << w, mx >> 1]) for _ in range(n)]
    if r < 0.45: return [mx - 1 - rnd.getrandbits(8) for _ in range(n)]
    return [rnd.randrange(mx) for _ in range(n)]
bad = 0
for f, op, suf in calls:
    n, w, mod, lim = f['n'], f['w'], f['mod'], f['lim']
    nm = '%s_%s%s' % (f['name'], op, suf)
    fn = getattr(L, 't_' + nm)
    wide = (1 << 30) + (1 << 29) + lim if 'wide' in suf else lim
    for _ in range(n_cases):
        a = pick(n, w, lim); b = pick(n, w, wide); c = pick(n, w, 1 << 32)
        r = U(n)()
        args = [r, limbs(a, n)] + ([] if op == 'sqr' else [limbs(b, n)]) + ([limbs(c, n)] if 'add' in suf else [])
        fn(*args)
        want = val(a, w) * (val(a, w) if op == 'sqr' else val(b, w)) + (val(c, w) if 'add' in suf else 0)
        ok = val(list(r), w) % mod == want % mod and all(x <= lim for x in r)
        if not ok:
            bad += 1
            if bad < 5: print('WRONG', nm, a, b, list(r), max(r) / (1 << w))
    # conversion to plain words: exact and reduced except within C of 2^bits
    to, fr = getattr(L, 't_%s_to' % f['name']), getattr(L, 't_%s_from' % f['name'])
    words = 4 if n == 9 else 2
    for _ in range(n_cases // 10):
        a = pick(n, w, lim); r = (ctypes.c_ulong * words)()
        to(r, limbs(a, n))
        v = val(list(r), 64)
        if v % mod != val(a, w) % mod or v >= 1 << (64 * words): bad += 1; print('WRONG to', f['name'], a)
        back = U(n)(); fr(back, r)
        if val(list(back), w) != v: bad += 1; print('WRONG from', f['name'])
    print('%-14s ok' % nm if not bad else '%-14s %d wrong so far' % (nm, bad))
print('all routines agree with Python integers' if not bad else 'FAILURES: %d' % bad)
sys.exit(bad != 0)
