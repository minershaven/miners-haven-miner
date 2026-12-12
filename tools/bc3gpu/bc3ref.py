"""Plain-integer reference model of BC3Mix512 (BitcoinIII proof of work), written from the node's
src/crypto/bc3 (uint.hpp, constants.hpp, mix.cpp). Checked against the node code with check_ref.py.
It is the oracle for the OpenCL kernel: every stage can be dumped and compared."""
import re

import os
SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'native', 'bc3hash', 'bc3', 'constants.hpp')
_txt = open(SRC).read()


def _array(name):
    m = re.search(r'\b%s\s*=\s*\{(.*?)\};' % name, _txt, re.S)
    return [int(h, 16) for h in re.findall(r'hex\("([0-9a-f]+)"\)', m.group(1))]


def _one(name):
    return int(re.search(r'\b%s\s*=\s*\w+(?:<\d>)?::hex\("([0-9a-f]+)"\)' % name, _txt).group(1), 16)


BASE, ROUND64, ROUND128, ROUND256, FINAL = (_array(n) for n in ('base', 'round64', 'round128', 'round256', 'final'))
E64, G64, E128, G128, E256, G256 = (_one(n) for n in ('E64', 'g64', 'E128', 'g128', 'E256', 'g256'))
CURVE = [(_one(a + '_x'), _one(a + '_y')) for a in 'HJKL']
INVALID = (_one('INVALID_POINT_x'), _one('INVALID_POINT_y'))
assert (len(BASE), len(ROUND64), len(ROUND128), len(ROUND256), len(FINAL)) == (8, 32, 16, 16, 64)

M64, M128, M256 = 2**64 - 59, 2**128 - 159, 2**256 - 189
F64, F128, F256 = 2**64 - 1469, 2**128 - 15449, 2**256 - 36113

# rotation tables per limb count (1, 2, 4)
SIG0U = {64: (28, 34, 39), 128: (57, 63, 92), 256: (113, 146, 171)}
SIG1U = {64: (14, 18, 41), 128: (35, 44, 51), 256: (88, 97, 201)}
SIG0L = {64: (1, 8, 7), 128: (42, 83, 20), 256: (131, 57, 56)}
SIG1L = {64: (19, 61, 6), 128: (24, 119, 18), 256: (53, 247, 26)}
BETA_ROL = {64: 51, 128: 54, 256: 81}
GAMMA = {64: (30, 38, 12), 128: (48, 99, 22), 256: (58, 183, 32)}


def ror(x, n, w):
    n %= w
    return ((x >> n) | (x << (w - n))) & ((1 << w) - 1) if n else x


def rol(x, n, w):
    return ror(x, w - n % w, w)


def Sig0(x, w): a, b, c = SIG0U[w]; return ror(x, a, w) ^ ror(x, b, w) ^ ror(x, c, w)
def Sig1(x, w): a, b, c = SIG1U[w]; return ror(x, a, w) ^ ror(x, b, w) ^ ror(x, c, w)
def sig0(x, w): a, b, c = SIG0L[w]; return ror(x, a, w) ^ ror(x, b, w) ^ (x >> c)
def sig1(x, w): a, b, c = SIG1L[w]; return ror(x, a, w) ^ ror(x, b, w) ^ (x >> c)
def beta(x, w): return x ^ Sig0(x, w) ^ Sig1(x, w) ^ sig0(x, w) ^ sig1(x, w) ^ rol(x, BETA_ROL[w], w)


def gamma(x, y, w):
    r, l, s = GAMMA[w]
    return x ^ beta(y, w) ^ ror(y, r, w) ^ rol(sig1(x, w), l, w) ^ (y >> s)


def ch(x, y, z): return z ^ (x & (y ^ z))
def maj(x, y, z): return (x & y) | (z & (x | y))


# secp256k1
P = 2**256 - 2**32 - 977
N = 0xfffffffffffffffffffffffffffffffebaaedce6af48a03bbfd25e8cd0364141


def ec_add(a, b):
    if a is None: return b
    if b is None: return a
    (x1, y1), (x2, y2) = a, b
    if x1 == x2:
        if (y1 + y2) % P == 0: return None
        l = 3 * x1 * x1 * pow(2 * y1, -1, P) % P
    else:
        l = (y2 - y1) * pow(x2 - x1, -1, P) % P
    x3 = (l * l - x1 - x2) % P
    return x3, (l * (x1 - x3) - y1) % P


def ec_mul(k, pt):
    r = None
    while k:
        if k & 1: r = ec_add(r, pt)
        pt = ec_add(pt, pt)
        k >>= 1
    return r


def curve(i, k):
    if k >= N: k -= N
    if k == 0: return INVALID
    return ec_mul(k, CURVE[i])


def mix512(data, folded=0, trace=None):
    """data: 64 bytes -> 32-byte digest. trace: optional dict that receives the state after each stage."""
    assert len(data) == 64
    W1, W2, W4 = (1 << 64) - 1, (1 << 128) - 1, (1 << 256) - 1
    m64 = [int.from_bytes(data[8 * i:8 * i + 8], 'big') for i in range(8)]
    c = [m64[i] ^ BASE[i] for i in range(8)]
    for i in range(8, 32):
        m64.append((gamma(m64[i - 8], m64[i - 4], 64) + gamma(m64[i - 7], m64[i - 3], 64) + gamma(m64[i - 6], m64[i - 2], 64) + gamma(m64[i - 5], m64[i - 1], 64)) & W1)
    m128 = [0] * 48
    for i in range(24, 32): m128[i] = m64[i]
    for i in range(32, 48):
        m128[i] = (beta(m128[i - 8], 128) + beta(m128[i - 7], 128) + beta(m128[i - 4], 128) + beta(m128[i - 3], 128)) & W2
    m256 = [0] * 64
    for i in range(41, 48): m256[i] = m128[i]
    for i in range(48, 64):
        m256[i] = (beta(m256[i - 7], 256) + beta(m256[i - 6], 256) + beta(m256[i - 2], 256) + beta(m256[i - 1], 256)) & W4
    c1, c2, c3, c4, c5, c6, c7, c8 = c
    for i in range(32):
        p1 = pow(c1 ^ sig0(c2, 64), E64, M64)
        p2 = pow(c3 ^ sig1(c4, 64), E64, M64)
        d1 = (p1 + ror(c6, 7, 64) + rol(c5, 13, 64)) & W1
        d2 = (p2 + ch(c5, c6, c7) + maj(c1, c4, c8)) & W1
        d3 = (c8 + Sig0(c7, 64) + ROUND64[i]) & W1
        d4 = (c5 + Sig1(c1, 64) + d1 + m64[i] + pow(G64, d3, F64)) & W1
        c8 = (c7 + folded) & W1
        c7 = (c6 + d1 + sig0(d1 * d3 % M64, 64)) & W1
        c6 = (c5 + sig1(d2 ^ d3, 64)) & W1
        c5 = c4
        c4 = (c3 + d4) & W1
        c3 = c2
        c2 = c1 ^ d3
        c1 = (gamma(d1, d2, 64) + (d3 ^ d4) + beta(d2 * d4 % M64, 64)) & W1
    if trace is not None: trace['c'] = [c1, c2, c3, c4, c5, c6, c7, c8]
    f1, f2, f3, f4 = (c1 << 64) | c5, (c2 << 64) | c6, (c3 << 64) | c7, (c4 << 64) | c8
    for i in range(16):
        p1 = pow(f1 ^ beta(f3, 128), E128, M128)
        p2 = pow(f2 ^ beta(f4, 128), E128, M128)
        a = (p1 + sig0(f2 ^ f4, 128) + ch(f2, f3, f4)) & W2
        b = (p2 + sig1(f1 ^ f3, 128) + maj(f1, f2, f3)) & W2
        cc = (rol(~f1 & W2, 29, 128) + ror(~f2 & W2, 7, 128) + f3 + (~f4 & W2) + m128[32 + i] + pow(G128, f3, F128)) & W2
        d = (rol(~f3 & W2, 29, 128) + ror(f4, 7, 128) + f2 + (~f1 & W2) + ROUND128[i]) & W2
        f4 = (f3 + a) & W2
        f3 = f2
        f2 = (f1 + cc + beta(d, 128)) & W2
        f1 = (b + Sig0(a ^ cc ^ d, 128)) & W2
    if trace is not None: trace['f'] = [f1, f2, f3, f4]
    h1, h2 = (f1 << 128) | f3, (f2 << 128) | f4
    if trace is not None: trace['h'] = []
    for i in range(16):
        j1 = (pow(rol(h1, 11, 256) ^ h2, E256, M256) + beta(h1 ^ h2, 256)) & W4
        j2 = (pow(h1 ^ beta(~h2 & W4, 256), E256, M256) + gamma(h1, h2, 256)) & W4
        q1, q2 = pow(j1, E256, M256), pow(j2, E256, M256)
        j3 = (gamma(j1, j2, 256) + q1 + ROUND256[i]) & W4
        j4 = (gamma(j3, beta(h2, 256), 256) + q2 + m256[48 + i] + ch(j1, j2, j3)) & W4
        j5, j6 = curve(0, h1)
        j7, j8 = curve(1, h2)
        j9, j10 = curve(2, j1)
        j11, j12 = curve(3, j3)
        h2n = (h1 + gamma(j1, j3, 256) + maj(j2, j3, j4) + j5 + j8 + ch(j1, j6, j7) + beta(j10, 256) + j11) & W4
        h1 = (beta(j2, 256) + gamma(j3, j4, 256) + Sig1(j1 * j2 % M256, 256) + maj(j7, j6, j5) + Sig0(j9, 256) + j12) & W4
        h2 = h2n
        if trace is not None: trace['h'].append((h1, h2))
    u1, u2 = h1, (h2 + folded) & W4
    if trace is not None: trace['u'] = []
    for fc in FINAL:
        k1 = (pow(G256, u1, F256) + beta(u2, 256)) & W4
        k2 = (pow(G256, u2, F256) + gamma(u1, u2, 256) + ch(k1, u2, u1)) & W4
        k2n = k2 % F256
        inv = pow(k2n, -1, F256) if k2n else 0
        k3 = (inv + beta(u1, 256) + beta(u2 ^ k1 ^ fc, 256)) & W4
        u2n = ((k1 ^ u1) + maj(k1, k2, u2) + beta(k3, 256)) & W4
        u1 = (beta(k1, 256) + k2) & W4
        u2 = u2n
        if trace is not None: trace['u'].append((u1, u2))
    return ((u1 + beta(u2, 256)) & W4).to_bytes(32, 'big')
