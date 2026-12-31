# Miners Haven Miner

One miner for CPU and GPU coins, made for [theminershaven.org](https://theminershaven.org) and written in Rust.
Windows desktop app plus the `mhminer` command line for Windows and Linux.

**0% dev fee on Miners Haven pools.**

[Download the latest release](https://github.com/minershaven/miners-haven-miner/releases/latest) ·
[Website](https://theminershaven.org) · [Discord](https://discord.gg/qwyVDDS9J)

## Coins

| Coin | Algorithm | Hardware |
| --- | --- | --- |
| Pearl (PRL) | Pearl | NVIDIA RTX 30-series or newer |
| Quantus (QTC) | QPoW | GPU or CPU |
| ABRS | KawPoW | GPU |
| FiloPOW (FPOW) | KawPoW | GPU |
| SealNet (SLNT) | KawPoW | GPU |
| Epic Cash (EPIC) | ProgPoW (Epic) as `epic-progpow`, RandomX (Epic) as `epic`, both taking turns as `epic-both` | GPU / CPU |
| BitcoinZ (BTCZ) | Equihash 144,5 (Zhash) | NVIDIA GPU with 3 GB or more |
| Ycash (YEC) | Equihash 192,7 | NVIDIA RTX 20 / GTX 16 series or newer with 4 GB or more |
| Veil (VEIL) | ProgPoW (Veil) | GPU with 4 GB or more |
| Nember (NEMB) | EmberPow | GPU with 4 GB or more (fixed 2.5 GB DAG) |
| Q512 (Q512) | RandomX (rx/q512) | CPU |
| Qubitcoin (QBTC here, QTC on exchanges) | qhash | GPU |
| Firo (FIRO) | FiroPoW | GPU |
| Zano (ZANO) | ProgPowZ | GPU |
| QRL | RandomX | CPU |
| TrueNorth (NORTH) | RandomNorth (RandomX v2) | CPU |
| Scash (SCASH) | RandomX (Scash) | CPU |
| Ergo (ERG) | Autolykos2 | GPU with 8 GB or more |
| Bitcoin Knots Cash (XBTC) | BLAKE2b | GPU (low-difficulty GPU port; BLAKE2b ASICs use the pool directly) |
| Ethereum Classic (ETC) | Etchash | GPU with 6 GB or more |
| Mercatura (MCA) | MercaHash V2 | GPU (16 MB of graphics memory per hash in flight) and CPU |
| NEB | nebhash | NVIDIA GPU (RTX 20 / GTX 16 series or newer) and CPU |

The Veil pool runs on the EU server only for now.
Epic Cash wallets are Epicbox addresses (52 characters starting with `es`, optionally `@domain`); the Epic pools run on the EU server only. Epic blocks take turns between RandomX and ProgPoW; `epic-both` mines each block with the hardware that can find it, and the single modes rest during the other algorithm's blocks.

NEB mines over the NEB pool protocol (`neb-pool/1`): `mhminer --coin neb --wallet neb1...` for the Miners Haven pool (EU server only), or `-o POOL:PORT` for another pool. The card does the work: about 250 MH/s on an RTX 5060 Ti at 125 W since 2.32.0 (pool-measured; the rate follows how far the network's models are trained). The card screens every nonce, evaluates by table lookup the attempts in which at most two samples per model have a non-zero gradient, and skips the others; the tables are rebuilt on the card for every block (about 5 s on that card, mining goes on meanwhile). Needs about 1 GB of card memory. `--threads N` adds processor threads, which use the same lookup method: about 0.3 MH/s per thread on a desktop processor (5.7 MH/s on 19 threads; they build their pair tables together at the start of each block, about 8 s there; a processor too slow for that mines without them at about 65 kH/s per thread). The lookup needs about 0.5 GB of memory. The network's data file `neb-datasets.bin` ships in the release packages and must stay next to the program (or give its place with `--neb-dataset`); it is the file of the NEB project's release, and the miner refuses a pool whose dataset hash differs. The kernels and the reference code are the NEB project's own (Apache-2.0, https://github.com/SilasEigen/neb); each card is checked against the reference at start and every hit is checked again on the processor before it is sent.

DigiByte Skein and Qubit (GPU) are still in the miner for other pools; Miners Haven no longer runs those two pools.

GPU coins need the normal NVIDIA or AMD graphics driver (it includes OpenCL).

## Dev fee

- Miners Haven pools: **none**.
- Any other pool: 1.5% of the time (90 seconds in every 100 minutes, the first after 15 minutes).
  The log shows when the dev fee starts and ends, and shares found in that time are not counted in your totals.

## Features

- Desktop app: pick a coin, paste your wallet, press Start. Settings are remembered.
- Picks the right Miners Haven pool and port for you; SOLO or PPLNS.
- Region: auto (fastest), US (St. Louis) or EU (Germany), with the other server as backup.
- Per-GPU speed, temperature, fan and power, plus the processor temperature.
- Huge pages for RandomX, RandomNorth and Scash (about 10-20% faster).
- Mines on other pools too: choose the algorithm and fill in pool, wallet and password.

## Command line

```
mhminer --coin erg --wallet YOUR_ERGO_ADDRESS --worker rig1
mhminer --coin qrl --wallet YOUR_ADDRESS --solo
mhminer --coin prl --bench 20        # Pearl speed test, NVIDIA RTX
mhminer --coin north --wallet YOUR_NORTH_ADDRESS --worker rig1
mhminer --coin qrl --bench 20        # CPU speed test
mhminer --coin erg --bench 20        # Ergo speed test (builds the table first)
mhminer --coin xbtc --wallet YOUR_XBTC_ADDRESS --worker rig1
```

| Option | Meaning |
| --- | --- |
| `--coin X` | qrl, qtc, abrs, fpow, slnt, epic, epic-progpow, epic-both, btcz, yec, veil, nemb, q512, qbtc, firo, zano, prl, erg, xbtc, north, scash (dgb-skein, dgb-qubit with `--pool` only) |
| `--solo` | mine SOLO instead of PPLNS |
| `--region X` | auto, us or eu (default auto) |
| `--large` | high-difficulty port for big rigs and rentals |
| `--threads N` | CPU threads (CPU coins) |
| `--gpu N` | graphics card to use (repeat for more) |
| `--pool HOST:PORT` | another pool (`stratum+ssl://HOST:PORT` for SSL) |
| `--user` / `--pass` | login and password for other pools |

Windows Defender may warn about a crypto miner; that is expected for an unsigned miner.

## Build

Rust 1.85+, CMake and a C++ compiler:

```
cargo build --release
```

Windows .exe from Linux (mingw-w64):

```
mkdir -p win-static && cp $(x86_64-w64-mingw32-g++ -print-file-name=libstdc++.a) win-static/libstdc++.dll.a
cargo build --release --target x86_64-pc-windows-gnu
```

RandomX uses the official reference library by tevador (BSD-3-Clause) through the `randomx-rs` crate.
The DigiByte Skein and Qubit hashes (CPU and OpenCL) are built from sphlib by Thomas Pornin, Projet RNRT SAPHIR (MIT).
VerusHash 2.2 (Verus) is built from the Verus developers' code in native/verushash (MIT).
BC3Hash (BitcoinIII) is built from the BitcoinIII node's own code in native/bc3hash, with the copy of libsecp256k1 it uses (both MIT).
Its graphics-card kernel (kernels/bc3.cl) is our own, written from that code; tools/bc3gpu has the reference model and the tests that compare it with the node.
Etchash (Ethereum Classic) is our own: the search kernel in src/gpu/kernel.rs and the CPU reference in src/gpu/etchash.rs, tested to give the same results as libetchash, the library the pool uses to check shares.
MercaHash V2 (Mercatura) is ported from Mercatura Core's src/crypto/mercahash_v2.cpp (MIT): the CPU reference is src/mca.rs, tested against real mainnet block headers. The graphics-card kernel (kernels/mca.cl, generated by tools/gen_mca_kernel.py) is our own: one thread per hash for the fill and mix phases, and a group of 32 threads per hash for the bind phase, where 24 of them fetch the three source lines of 8 lines at once so the hash waits for memory once per 8 lines instead of 24 times.
Equihash 144,5 (ExchangeCoin, EXCC, and BitcoinZ, BTCZ) runs on NVIDIA cards with the ExchangeCoin project's own CUDA solver (for BitcoinZ's 140-byte headers we added a hashing path to its first stage), from their miner (https://github.com/EXCCoin/gominer, GPLv3): the kernel sources are in tools/exccgpu/eqcuda1445 (built to kernels/excc_eq1445.ptx by tools/exccgpu/build.sh with clang), the host side in native/excceq and src/cuda/excc_gpu.rs.
Equihash 192,7 (Ycash, YEC) is our own: the CUDA solver in kernels/eq1927.cu (built to kernels/eq1927.ptx by tools/eq1927/build.sh with clang) and the CPU check in native/excceq/eq1927_host.cpp, tested against real Ycash blocks. Every solution is checked on the processor before it is sent.
NVIDIA cards run the same kernel through CUDA (kernels/bc3_w16.ptx and bc3_w12.ptx, built by tools/bc3gpu/make_cuda.py with clang; the multi-word arithmetic is generated by tools/bc3gpu/gen_madc.py).

## License

GNU General Public License v3 (see LICENSE). The miner includes the ExchangeCoin project's Equihash solver, which is GPLv3, so from version 2.19.0 the whole program is distributed under that license. The parts listed above keep their own notices (BSD-3-Clause, MIT, CC0).
