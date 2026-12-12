BC3Hash on the GPU: development tools

- bc3ref.py      plain-integer model of BC3Mix512, written from the node's src/crypto/bc3
- check_ref.py   checks the model against the node code (liboracle.so, built from oracle.cpp + native/bc3hash)
- gen_tables.py  constants header and the lookup tables (assets/bc3/*.bin)
- bc3_mix.cl, bc3_hash.cl   the kernel sources; kernels/bc3.cl is the two joined with the constants inlined
- test_mix.py, test_hash.py  run the kernels on any OpenCL device (PoCL works) and compare with the node code
