import ctypes, os, time, bc3ref
L = ctypes.CDLL('./liboracle.so'); o = ctypes.create_string_buffer(32)
def oracle(b): L.o_mix512(b, o); return o.raw
ins = [bytes(64), bytes(range(64)), b'\xff' * 64] + [os.urandom(64) for _ in range(40)]
t = time.time(); bad = 0
for b in ins:
    if bc3ref.mix512(b) != oracle(b): bad += 1
print('cases', len(ins), 'mismatches', bad, '%.2fs each' % ((time.time() - t) / len(ins)))
