#!/bin/bash
# usage: cputest_fast.sh [curve window] [power window] [batch] [rounds]
set -e
cd "$(dirname "$0")"; N=../../native/bc3hash; T=${TMPDIR:-/tmp}/bc3fast; mkdir -p $T
S="-O2 -w -I$N/secp256k1 -I$N/secp256k1/include -I$N/secp256k1/src -DECMULT_WINDOW_SIZE=15 -DCOMB_BLOCKS=43 -DCOMB_TEETH=6"
[ -f $T/o3.o ] || { gcc $S -c $N/secp256k1/src/secp256k1.c -o $T/o1.o; gcc $S -c $N/secp256k1/src/precomputed_ecmult.c -o $T/o2.o; gcc $S -c $N/secp256k1/src/precomputed_ecmult_gen.c -o $T/o3.o; }
python3 make_cuda.py body > $T/body.h
clang++ -std=c++20 -O1 -w -fbracket-depth=1024 -I$T -I$N/bc3 -I$N/bc3/include -I$N/secp256k1/include -DBC3_FAST -DSAFEGCD30_INV -DPOW_LOOP $CPUOPTS -DECW=${1:-10} -DFPW=${2:-10} -DBATCH=${3:-8} \
  cputest_fast.cpp $N/bc3/hash.cpp $N/bc3/mix.cpp $N/bc3/standard_hashes.cpp $T/o1.o $T/o2.o $T/o3.o -o $T/cputest
$T/cputest ../../assets/bc3 ${4:-20}
