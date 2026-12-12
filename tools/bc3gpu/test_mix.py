import os, sys, time, ctypes, numpy as np, pyopencl as cl
L = ctypes.CDLL('./liboracle.so'); o = ctypes.create_string_buffer(32)
def oracle(b): L.o_mix512(b, o); return o.raw
ctx = cl.create_some_context(interactive=False); q = cl.CommandQueue(ctx)
t = time.time(); prg = cl.Program(ctx, open('bc3_mix.cl').read()).build(options=['-I', os.getcwd()]); print('build %.1fs' % (time.time() - t))
mf = cl.mem_flags
bufs = [cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=np.load(n + '.npy')) for n in ('pow64', 'pow128', 'pow256', 'ectab')]
n = int(sys.argv[1]) if len(sys.argv) > 1 else 6
ins = [bytes(64), bytes(range(64)), b'\xff' * 64] + [os.urandom(64) for _ in range(max(0, n - 3))]
inb = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=np.frombuffer(b''.join(ins), dtype=np.uint8))
out = np.zeros(32 * len(ins), dtype=np.uint8); outb = cl.Buffer(ctx, mf.WRITE_ONLY, out.nbytes)
t = time.time(); prg.mix_test(q, (len(ins),), None, inb, outb, *bufs); cl.enqueue_copy(q, out, outb); q.finish(); dt = time.time() - t
bad = sum(1 for i, b in enumerate(ins) if out[32 * i:32 * i + 32].tobytes() != oracle(b))
print('cases', len(ins), 'mismatches', bad, '%.2fs total' % dt)
if bad: print(out[:32].tobytes().hex()); print(oracle(ins[0]).hex())
