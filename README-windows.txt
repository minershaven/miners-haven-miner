Miners Haven Miner 2.17  -  theminershaven.org
=============================================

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
  On your processor (CPU):    QRL (RandomX)   NORTH (TrueNorth, RandomNorth)   VRSC (Verus, VerusHash 2.3)
  On your graphics card (GPU): BC3 (BitcoinIII, BC3Hash) - also runs on the processor
  On your graphics card (GPU): ABRS (KawPoW)  FPOW (KawPoW)  FIRO (FiroPoW)  ZANO (ProgPowZ)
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
  Coins without a market price (ABRS, FPOW, XBTC, NORTH) are not switched to. Exchange account (ticker:address)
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

  Huge pages (RandomX and RandomNorth, about 10-20% faster): right-click MinersHavenMiner.exe >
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
  mhminer.exe --coin qrl --bench 20         (CPU speed test)

  Options:
    --switch      profit switching (see above); --addr coin=address (repeat), --switch-mode devices|rig,
                  --exchange ticker:address
    --coin X      qrl, qtc, abrs, fpow, firo, evr, zano, prl, erg, xbtc, north, vrsc
    --solo        mine SOLO instead of PPLNS
    --region X    auto, us or eu (default auto: the faster server, other one as backup)
    --large       high-difficulty port for big rigs / rentals
    --threads 4   CPU threads (CPU coins)
    --gpu 0       which graphics card(s) to use (GPU coins; repeat for more)
    --pool HOST:PORT   another pool (stratum+ssl://HOST:PORT for SSL)
    --user / --pass    login and password for other pools

Windows Defender may warn about a crypto miner; that is expected for an unsigned miner.
