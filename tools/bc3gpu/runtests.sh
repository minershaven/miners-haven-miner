#!/bin/bash
# usage: runtests.sh "<opencl options>"   (needs liboracle.so and the tables; builds them if missing)
cd "$(dirname "$0")"
N=../../native/bc3hash
if [ ! -f liboracle.so ]; then
  S="-O2 -fPIC -w -I$N/secp256k1 -I$N/secp256k1/include -I$N/secp256k1/src -DECMULT_WINDOW_SIZE=15 -DCOMB_BLOCKS=43 -DCOMB_TEETH=6"
  gcc $S -c $N/secp256k1/src/secp256k1.c -o /tmp/o1.o && gcc $S -c $N/secp256k1/src/precomputed_ecmult.c -o /tmp/o2.o && gcc $S -c $N/secp256k1/src/precomputed_ecmult_gen.c -o /tmp/o3.o
  g++ -O2 -std=c++20 -fPIC -shared -I$N/bc3 -I$N/bc3/include -I$N/secp256k1/include oracle.cpp $N/bc3/hash.cpp $N/bc3/mix.cpp $N/bc3/standard_hashes.cpp /tmp/o1.o /tmp/o2.o /tmp/o3.o -o liboracle.so
fi
python3 gen_tables.py >/dev/null
sed "s#options=\['-I', os.getcwd()\]#options=['-I', os.getcwd()] + '$1'.split()#" test_hash.py > _th.py
PYOPENCL_CTX=0 python3 _th.py ${2:-21} 2>&1 | grep -E "^hash|^search|rror|^build" | tail -4
rm -f _th.py *.npy bc3_consts.h; rm -rf __pycache__
