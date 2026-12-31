Miners Haven Miner 2.34  -  theminershaven.org
=============================================

NEW IN 2.34
  Ycash (YEC, Equihash 192,7) on NVIDIA graphics cards, with our own solver. Pick "YEC" in the app, or
      mhminer.exe --coin yec --wallet s1...youraddress        (START-YEC.bat; add --solo for SOLO)
  and the miner picks the Miners Haven pool and port for you (4031 PPLNS, 4041 SOLO, EU and US
  servers). An RTX 5060 Ti does about 38 Sol/s. Needs an RTX 20 series, GTX 16 series or newer card
  with 4 GB of graphics memory or more; it uses about 3 GB of it.

NEW IN 2.33
  Scash (SCASH) on the processor: RandomX with Scash's own settings. Pick "SCASH" in the app, or
      mhminer.exe --coin scash --wallet scash1...youraddress      (START-SCASH.bat; add --solo for SOLO)
  and the miner picks the Miners Haven pool and port for you (4011 PPLNS, 4021 SOLO, 2% fee, EU and
  US servers). About 3.9 kH/s on 8 threads of a desktop processor in fast mode, measured on the
  pool. Like RandomX it wants 2 GB of memory (--light uses 256 MB and is several times slower) and
  runs faster with huge pages. For another Scash pool: -o POOL:PORT, or "Other pool" in the app
  with the algorithm "RandomX (Scash)".

NEW IN 2.32
  NEB on NVIDIA cards is about 450 times faster: an RTX 5060 Ti now does about 250 MH/s at 125 W
  (it did 0.55 MH/s in 2.31), level with the dedicated NEB miners on that card. Measured by the
  pool over a five-minute run. The speed follows how far the network's models are trained.
  Nothing to set: START-NEB.bat or "NEB" in the app. The card needs about 1 GB of free memory.
  Processors are about 50 times faster too: 5.7 MH/s on 19 threads of a desktop processor (it
  was about 0.11 MH/s). Add --threads N to mine NEB on N processor threads next to the card.
  AMD cards: not supported for NEB yet.

NEW IN 2.31.1
  The Miners Haven NEB pool is open (EU server, 2% fee, PPLNS and SOLO). Pick "NEB" in the app, or
      mhminer.exe --coin neb --wallet neb1...youraddress        (START-NEB.bat; add --solo for SOLO)
  and the miner picks the pool and port for you (theminershaven.org:3971 PPLNS, 3981 SOLO).
  Your NVIDIA card does the mining; add --threads N to mine on N processor threads as well.

NEW IN 2.31
  NEB (nebhash) on NVIDIA graphics cards and on the processor, for pools that speak the NEB pool
  protocol (neb-pool/1). (2.31 was slow on NEB: see NEW IN 2.32.) Needs an RTX 20 series, GTX 16 series or newer NVIDIA card (AMD cards: processor only).
  For another pool: in the app pick "Other pool" and the algorithm "nebhash"; on the command line
      mhminer.exe --coin neb -o POOL:PORT -w neb1...youraddress
  The card does the mining; add --threads N to mine on N processor threads as well. The file
  neb-datasets.bin (the network's data, in this folder) must stay next to the program. Every
  card is checked against the network's own reference code when it starts, and every share a
  card finds is checked on the processor before it is sent.

NEW IN 2.30
  Epic Cash on the processor and the graphics cards together. Epic blocks take turns between
  RandomX (processor) and ProgPoW (graphics card), and only the right hardware can find each
  block. Pick "Epic Cash (CPU + GPU)" in the app or use --coin epic-both (START-EPIC-BOTH.bat):
  the processor mines the RandomX blocks, the cards mine the ProgPoW blocks, and each one rests
  while the block belongs to the other. One Epicbox address for both. The single modes (epic,
  epic-progpow) now also rest during the other algorithm's blocks, because that work could
  never find a block.

NEW IN 2.29
  Qubitcoin (qhash) on your graphics card: an RTX 5060 Ti does about 570 MH/s. Pick "Qubitcoin"
  in the app or use --coin qbtc, and log in with your Qubitcoin address (bc1...). This is the coin
  exchanges list as QTC; the miner and the pool call it QBTC because Quantus already uses QTC
  here. Every share is checked on the processor before it is sent.

NEW IN 2.28
  BitcoinIII (BC3) is about 50% faster on NVIDIA graphics cards: an RTX 5060 Ti now does about
  835 kH/s (558 kH/s before). This is for RTX 20 / GTX 16 series cards and newer; older cards mine
  at the same speed as before. Cards with 4 GB of memory or more use about 2 GB of it for lookup
  tables, and smaller cards get smaller tables automatically. The card takes a few seconds longer
  to get ready, and every share is still checked on the processor before it is sent.

NEW IN 2.25
  BitcoinZ (BTCZ, Equihash 144,5 "Zhash") on NVIDIA graphics cards: an RTX 5060 Ti does about
  55 Sol/s. Needs 3 GB of graphics memory or more. Use a BitcoinZ wallet address (t1...).
  Veil (VEIL, ProgPoW) on graphics cards: an RTX 5060 Ti does about 24 MH/s; the first DAG is
  about 2.7 GB. The Veil pool runs on the EU server only for now.

NEW IN 2.22
  A new look that matches theminershaven.org: the site's dark backdrop and glass panels, the
  Miners Haven logo, each coin's icon in the coin list, a large hashrate figure with a chart,
  and a roomier settings panel. Mining itself is unchanged.

NEW IN 2.21
  Mercatura (MCA, MercaHash V2) on graphics cards and processors. Every hash needs 16 MB of
  memory, so a card works on as many hashes at once as its memory holds: an RTX 5060 Ti 16 GB
  does about 3.9 kH/s. Processor threads can mine too: around 100 H/s per thread, up to what the
  computer's memory can deliver (about 700 H/s on a 20-core desktop, reached with 8 threads).
  With a graphics card the processor is off unless you pick threads. MCA addresses start with
  mca1. Pick "Mercatura" in the coin list, or on the command line:
  mhminer --coin mca --wallet mca1...   (add --threads 8 to use the processor as well)
  Every share a card finds is computed again on the processor before it is sent.

NEW IN 2.20
  Ethereum Classic (ETC, Etchash) on graphics cards with 6 GB of memory or more (the ETC DAG is
  4.7 GB). An RTX 5060 Ti does about 50 MH/s, close to the most its memory can deliver without
  an overclock. ETC addresses start with 0x. Pick "Ethereum Classic" in the coin list, or on the
  command line: mhminer --coin etc --wallet 0x...  The card takes about 5 seconds to build the DAG
  when you start, and every share is checked on the processor before it is sent.

NEW IN 2.19
  ExchangeCoin (EXCC, Equihash 144,5) on NVIDIA graphics cards: RTX 20 / GTX 16 series or newer
  with 3 GB of graphics memory or more. An RTX 5060 Ti does about 59 Sol/s. It uses the
  ExchangeCoin project's own solver, so the miner is now open source under the GPL v3 (see the
  end of this file). EXCC addresses start with 22. AMD cards cannot mine EXCC with this miner.

NEW IN 2.18
  BitcoinIII (BC3) is about twice as fast on NVIDIA graphics cards: an RTX 5060 Ti now does about
  600 kH/s (305 kH/s in 2.17). NVIDIA cards now run BC3 through CUDA, which comes with the graphics
  driver, so there is nothing to install. The card is also ready in a few seconds instead of half a
  minute. Other cards keep using OpenCL, which is about 10% faster than before (measured on the
  NVIDIA card; AMD cards are still not tested).

NEW IN 2.17
  BitcoinIII (BC3) is about 65% faster on graphics cards: an RTX 5060 Ti now does about 305 kH/s
  (185 kH/s in 2.16). Cards with 3 GB of memory or more use bigger lookup tables (about 300 MB).
  The first start after updating takes about half a minute while the card prepares.

NEW IN 2.16
  BitcoinIII (BC3) on your graphics card. An RTX 5060 Ti does about 185 kH/s, many times what a
  processor does. Tested on NVIDIA; AMD cards use the same code but are not tested yet. The card
  takes about 20 seconds to get ready each time you start, and every share it finds is checked on
  the processor before it is sent. Add --threads N to mine on the processor as well.

NEW IN 2.15
  BitcoinIII (BC3, BC3Hash) on your processor. Use an address from a BitcoinIII wallet: BC3
  addresses look like Bitcoin addresses (bc1...), and BC3 sent to an exchange's Bitcoin address is
  lost.

NEW IN 2.14
  Verus switched to VerusHash 2.3 on Dec 4 2026 (Verus v1.3.0). Older versions of this miner
  hash Verus with 2.2, which the network no longer accepts: update before mining VRSC.

COINS
  On your processor (CPU):    QRL (RandomX)   NORTH (TrueNorth, RandomNorth)   SCASH (Scash, RandomX)   VRSC (Verus, VerusHash 2.3)
  Epic Cash (EPIC):           processor: epic (Epic's RandomX)   graphics card: epic-progpow (ProgPoW)
                              both, taking turns block by block: epic-both
                              Wallet: your Epicbox address (es..., optionally @domain). EU server only.
  On your graphics card (GPU): BC3 (BitcoinIII, BC3Hash) - also runs on the processor
  On your NVIDIA graphics card: NEB (nebhash) - also runs on the processor. EU server only.
  On your NVIDIA graphics card: EXCC (ExchangeCoin, Equihash 144,5) - needs 3 GB of graphics memory or more
  On your NVIDIA graphics card: BTCZ (BitcoinZ, Equihash 144,5 Zhash) - needs 3 GB of graphics memory or more
  On your NVIDIA graphics card: YEC (Ycash, Equihash 192,7) - needs 4 GB of graphics memory or more
  On your graphics card (GPU): VEIL (Veil, ProgPoW) - needs 4 GB of graphics memory or more; EU server only
  On your graphics card (GPU): NEMB (Nember, EmberPow) - the DAG stays at 2.5 GB, so 4 GB cards work
  On your processor (CPU): Q512 (RandomX rx/q512) - same 2 GB of RAM as other RandomX coins
  On your graphics card (GPU): QBTC (Qubitcoin, qhash) - the coin exchanges list as QTC; log in with its bc1... address
  On your graphics card (GPU): ABRS (KawPoW)  FPOW (KawPoW)  SLNT (KawPoW)  FIRO (FiroPoW)  ZANO (ProgPowZ)
  On your graphics card (GPU): EVR (Evrmore, EvrProgPoW) - needs 6 GB of graphics memory or more
  On your graphics card (GPU): ERG (Ergo, Autolykos2) - needs 8 GB of graphics memory or more
  On GPU and/or CPU:           QTC (QPoW)
  On your graphics card (GPU): DGB Skein / Qubit - other pools only (Miners Haven closed those pools)
  On your graphics card (GPU): XBTC (Bitcoin Knots Cash, BLAKE2b) - uses the pool's GPU port
  On an NVIDIA RTX card:       PRL (Pearl) - RTX 30 series or newer; much slower on a CPU
  GPU coins need the normal NVIDIA or AMD graphics driver (it includes OpenCL).

DESKTOP APP
  Double-click MinersHavenMiner.exe. Pick a coin, paste your wallet address and press
  START MINING. For GPU coins, tick the graphics cards to use. Settings are remembered.
  Pool: "Miners Haven" picks the right port for you. "Other pool" mines anywhere: choose the
  algorithm, then fill in the pool address, your wallet (or username) and the password.

PROFIT SWITCHING (new in 2.12)
  In the app pick "Profit switch" instead of "One coin", paste payout addresses for the coins you want, and
  press START MINING. The miner checks prices every 5 minutes and mines whichever coin pays the most on your
  hardware; it moves when another coin pays at least 5% more and the current one has run 10 minutes.
  "Each device on its own": the processor and every graphics card pick their own coin.
  "Whole rig, one coin": the whole computer mines the same coin.
  The first start runs a short speed test (20 s) per algorithm and device; results are saved in bench.json
  next to the settings and improved from the real speed while mining.
  Coins without a market price (ABRS, FPOW, SLNT, XBTC, NORTH) are not switched to. Exchange account (ticker:address)
  is used for coins without an address on the pools that pay exchange accounts.
  Command line: mhminer.exe --switch --addr qrl=Q... --addr zano=Z... --addr firo=a... --worker rig1
                (add --switch-mode rig for one coin on the whole computer, --exchange btc:bc1q... optional)

DEV FEE
  Mining on Miners Haven pools is free: no dev fee at all.
  On any other pool the miner works for the developer for 1.5% of the time (90 seconds
  in every 100 minutes, the first after 15 minutes). The log shows "dev fee" lines when
  it starts and ends, and shares found in that time are not counted in your totals.
  Location: Auto (fastest), US (St. Louis) or EU (Germany); the other server is the backup.
  GPU coins show each card's speed, temperature, fan and power. The processor temperature is shown
  for every coin (on Windows it comes from the motherboard's thermal sensor; some boards don't report one).

  Huge pages (RandomX, RandomNorth and Scash, about 10-20% faster): right-click MinersHavenMiner.exe >
  Run as administrator (or press "Restart as administrator" in the app). The first time,
  sign out of Windows and back in (or restart) once afterwards.

COMMAND LINE (mhminer.exe)
  mhminer.exe --coin erg --wallet YOUR_ERGO_ADDRESS --worker rig1
  mhminer.exe --coin zano --bench 20        (GPU speed test)
  mhminer.exe --coin prl --bench 20         (Pearl speed test, NVIDIA RTX)
  mhminer.exe --coin north --wallet YOUR_NORTH_ADDRESS --worker rig1
  mhminer.exe --coin vrsc --wallet YOUR_VERUS_ADDRESS --worker rig1
  mhminer.exe --coin bc3 --wallet YOUR_BC3_ADDRESS --worker rig1
  mhminer.exe --coin bc3 --bench 15         (BC3 speed test, graphics card and processor)
  mhminer.exe --coin excc --wallet YOUR_EXCC_ADDRESS --worker rig1
  mhminer.exe --coin excc --bench 15        (EXCC speed test, NVIDIA graphics card)
  mhminer.exe --coin qrl --bench 20         (CPU speed test)

  Options:
    --switch      profit switching (see above); --addr coin=address (repeat), --switch-mode devices|rig,
                  --exchange ticker:address
    --coin X      qrl, qtc, abrs, fpow, slnt, epic, epic-progpow, epic-both, btcz, yec, veil, nemb, q512, qbtc, firo, evr, zano, prl, erg, xbtc, north, scash, vrsc, bc3, excc
    --solo        mine SOLO instead of PPLNS
    --region X    auto, us or eu (default auto: the faster server, other one as backup)
    --large       high-difficulty port for big rigs / rentals
    --threads 4   CPU threads (CPU coins)
    --gpu 0       which graphics card(s) to use (GPU coins; repeat for more)
    --pool HOST:PORT   another pool (stratum+ssl://HOST:PORT for SSL)
    --user / --pass    login and password for other pools

Windows Defender may warn about a crypto miner; that is expected for an unsigned miner.

LICENSE AND SOURCE CODE
  This program is free software under the GNU General Public License version 3. It comes with no
  warranty. The full source code, with the license text, is at
  https://github.com/minershaven/miners-haven-miner
  The ExchangeCoin solver in it comes from https://github.com/EXCCoin/gominer (GPL v3).
