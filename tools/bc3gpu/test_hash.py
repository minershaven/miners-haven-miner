import os, sys, time, ctypes, struct, numpy as np, pyopencl as cl
L = ctypes.CDLL('./liboracle.so'); o = ctypes.create_string_buffer(32)
def oracle(b): L.o_hash(b, ctypes.c_ulong(len(b)), o); return o.raw
ctx = cl.create_some_context(interactive=False); q = cl.CommandQueue(ctx)
src = open('bc3_mix.cl').read() + '\n' + open('bc3_hash.cl').read()
t = time.time(); prg = cl.Program(ctx, src).build(options=['-I', os.getcwd()]); print('build %.1fs' % (time.time() - t))
mf = cl.mem_flags
bufs = [cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=np.load(n + '.npy')) for n in ('pow64', 'pow128', 'pow256', 'ectab')]
real = ["000800209219cef2cf201ada2bce40a334827e0994a32ed3f3253b8bcc080000000000006b865962c670dd6108a7f88c031cb83e59bfd29de69395d32ea557ff5025ac97b236cc6af0ff0f1cab155b28",
        "000800204cf59463fea98c59387e0807efd537a75872a4d768c17196696af50c000000003c6832ea60f6025b7d5c69d7c1593c7327f52580b3ca017021de07600e13457263e71c6bb8a61f1c3ab3946c"]
ins = [bytes.fromhex(h) for h in real] + [bytes(80)] + [os.urandom(80) for _ in range(int(sys.argv[1]) if len(sys.argv) > 1 else 13)]
inb = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=np.frombuffer(b''.join(ins), dtype=np.uint8))
out = np.zeros(32 * len(ins), dtype=np.uint8); outb = cl.Buffer(ctx, mf.WRITE_ONLY, out.nbytes)
t = time.time(); prg.hash_test(q, (len(ins),), None, inb, outb, *bufs); cl.enqueue_copy(q, out, outb); q.finish(); dt = time.time() - t
bad = sum(1 for i, b in enumerate(ins) if out[32 * i:32 * i + 32].tobytes() != oracle(b))
print('hash cases', len(ins), 'mismatches', bad, '%.2fs' % dt, 'block 72891:', out[32:64].tobytes()[::-1].hex()[:24])
# search: block 72891's own nonce must be found in a window around it, and nothing else at that target
hdr = ins[1]; nonce = struct.unpack('<I', hdr[76:])[0]; nbits = struct.unpack('<I', hdr[72:76])[0]
target = (nbits & 0x7fffff) << (8 * ((nbits >> 24) - 3))
tb = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=np.array([(target >> (64 * i)) & (2**64 - 1) for i in range(4)], dtype=np.uint64))
hb = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=np.frombuffer(hdr[:76], dtype=np.uint8))
found = np.zeros(9, dtype=np.uint32); fb = cl.Buffer(ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=found)
start = (nonce - 37) & 0xffffffff
prg.search(q, (64,), None, hb, np.uint32(start), tb, fb, np.uint32(8), *bufs); cl.enqueue_copy(q, found, fb); q.finish()
print('search found', found[0], ['%08x' % x for x in found[1:1 + found[0]]], 'want %08x' % nonce)
