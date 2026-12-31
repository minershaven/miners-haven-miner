//! Miners Haven Miner (command line). The desktop app is MinersHavenMiner.exe.

use clap::Parser;
use mhminer::engine::{self, hr, Config, Engine, Log};
use mhminer::{gpu, hugepages, qtcminer, rx, rxminer};
use std::sync::Arc;

#[derive(Parser, Debug)]
#[command(name = "mhminer", version, about = "Miners Haven Miner - RandomX CPU miner for theminershaven.org")]
struct Args {
    /// Coin to mine: qrl, qtc, abrs, fpow, slnt, epic (Epic Cash, processor), epic-progpow (Epic Cash, graphics cards), epic-both (Epic Cash, processor and graphics cards taking turns block by block), nemb (Nember, EmberPow), q512 (Q512, processor), qbtc (Qubitcoin, graphics cards), neb (NEB, NVIDIA graphics cards and processor; keep neb-datasets.bin next to the program), firo, zano, prl, erg, xbtc, north, scash, vrsc, bc3, excc, etc, btcz, yec (Ycash, NVIDIA graphics cards), mca, havn (KawPoW, graphics cards) or havn-yespower (Yespower, processor). Picks the Miners Haven pool and port for you.
    /// With --pool, any coin of the same algorithm works (e.g. qrl for Monero, abrs for Ravencoin);
    /// dgb-skein and dgb-qubit work with --pool only.
    #[arg(long, default_value = "qrl")]
    coin: String,

    /// Your wallet address (where the pool pays you)
    #[arg(long, short = 'w')]
    wallet: Option<String>,

    /// Worker / rig name shown on the pool dashboard
    #[arg(long, default_value = "rig")]
    worker: String,

    /// Mine solo (whole block reward to you when you find one) instead of PPLNS
    #[arg(long)]
    solo: bool,

    /// Server location: auto (fastest), us or eu. The other one is used as a backup.
    #[arg(long, default_value = "auto")]
    region: String,

    /// Use a "large CPU / rental" port with a higher starting difficulty
    #[arg(long)]
    large: bool,

    /// Pool to use instead of Miners Haven: host:port, or stratum+ssl://host:port for TLS. Repeat for failover.
    #[arg(long, short = 'o')]
    pool: Vec<String>,

    /// Login to send instead of wallet.worker; other pools carry a 1.5% dev fee (none on Miners Haven)
    /// (for other pools that want an account name)
    #[arg(long, short = 'u')]
    user: Option<String>,

    /// Password to send to the pool (many pools use it as the worker name)
    #[arg(long, short = 'p', default_value = "x")]
    pass: String,

    /// Mining threads (default: one per CPU core, minus one when you have more than 4)
    #[arg(long, short = 't')]
    threads: Option<usize>,

    /// GPUs to use for GPU coins, e.g. --gpu 0 --gpu 1 (default: all)
    #[arg(long = "gpu")]
    gpus: Vec<usize>,

    /// Profit switching: mine whichever Miners Haven coin pays the most, from the coins you give addresses for
    /// (--addr) or your exchange account (--exchange). --coin and --wallet are then not needed.
    #[arg(long)]
    switch: bool,

    /// With --switch: "devices" lets the processor and each graphics card pick their own coin, "rig" mines one
    /// coin on the whole computer
    #[arg(long, default_value = "devices")]
    switch_mode: String,

    /// With --switch: a payout address for a coin, e.g. --addr qrl=Q0105... --addr zano=ZxD... (repeat)
    #[arg(long = "addr")]
    addrs: Vec<String>,

    /// With --switch: exchange account "ticker:address" (e.g. btc:bc1q...), paid through ChangeNOW on the pools that
    /// support it, for coins you gave no address for
    #[arg(long)]
    exchange: Option<String>,

    /// Light mode: 256 MB instead of 2 GB RAM, but several times slower
    #[arg(long)]
    light: bool,

    /// Benchmark for this many seconds without a pool, then exit
    #[arg(long)]
    bench: Option<u64>,

    /// Check that this machine computes RandomX, RandomNorth, Scash, BC3Hash, Yespower and Epic Cash hashes correctly, then exit
    #[arg(long)]
    selftest: bool,

    /// NEB: the network's dataset file, when neb-datasets.bin is not next to the program
    #[arg(long = "neb-dataset")]
    neb_dataset: Option<std::path::PathBuf>,

    /// NEB: processor engine (table, avx512, reference), for tests
    #[arg(long = "neb-engine", hide = true)]
    neb_engine: Option<String>,

    /// NEB development: check the lookup-table tickets against the reference and measure them (-o POOL -w ADDRESS for the live models), then exit
    #[arg(long = "neb-fastcheck", hide = true)]
    neb_fastcheck: bool,

    /// NEB development: the lookup kernels on the graphics cards, on the pool's live models (-o POOL -w ADDRESS), then exit
    #[arg(long = "neb-fastbench", hide = true)]
    neb_fastbench: bool,

    /// NEB development: print how sparse the current models' gradients are (needs -o POOL and -w ADDRESS), then exit
    #[arg(long = "neb-stats", hide = true)]
    neb_stats: bool,

    /// Development check of the NVIDIA tensor-core path, then exit
    #[arg(long, hide = true)]
    cuda_probe: bool,
}

fn main() {
    let args = Args::parse();
    banner();
    if let Some(p) = &args.neb_dataset {
        mhminer::nebminer::set_dataset_path(p.clone());
    }
    if let Some(e) = &args.neb_engine {
        if let Err(e) = mhminer::nebminer::set_engine(e) {
            println!(" --neb-engine: {e}");
            return;
        }
    }
    let log: Log = Arc::new(|m: &str| println!("[{}] {m}", engine::timestamp()));

    if let Ok(p) = std::env::var("MH_PTX_BENCH") {
        if let Err(e) = mhminer::cuda::ptxbench::run(&p) {
            println!(" kernel timing failed: {e}");
        }
        return;
    }
    if args.cuda_probe && std::env::var("MH_MMA_BENCH").is_ok() {
        match mhminer::cuda::bench::run() {
            Ok(t) => print!("{t}"),
            Err(e) => println!(" benchmark failed: {e}"),
        }
        return;
    }
    if args.cuda_probe {
        match mhminer::cuda::probe::run() {
            Ok(report) => println!("{report}"),
            Err(e) => println!(" CUDA probe failed: {e}"),
        }
        return;
    }
    if args.selftest {
        let mut res = rxminer::selftest();
        res.extend(mhminer::northminer::selftest());
        res.extend(mhminer::scashminer::selftest());
        res.extend(mhminer::bc3::selftest());
        res.extend(mhminer::yespowerminer::selftest());
        res.extend(mhminer::epicminer::selftest());
        for (input, pass) in &res {
            println!(" selftest {:<28} {}", format!("\"{input}\""), if *pass { "OK" } else { "FAILED" });
        }
        let ok = res.iter().all(|r| r.1);
        println!("{}", if ok { " RandomX, RandomNorth, Scash, BC3Hash, Yespower and Epic Cash (RandomX, ProgPoW) are computing correct hashes on this machine." } else { " self-test FAILED." });
        std::process::exit(if ok { 0 } else { 1 });
    }

    let hp = hugepages::setup();
    if args.switch {
        run_switch(&args, log);
        return;
    }
    if args.neb_fastbench {
        let pool = args.pool.first().cloned().unwrap_or_else(|| "theminershaven.org:3971".into());
        if let Err(e) = mhminer::nebminer::fastbench_gpu(&pool, args.wallet.as_deref().unwrap_or(""), &args.gpus, args.bench.unwrap_or(20)) {
            println!(" neb-fastbench: {e}");
        }
        return;
    }
    if args.neb_fastcheck {
        let t = args.threads.unwrap_or_else(num_cpus::get).max(1);
        if let Err(e) = mhminer::nebminer::fastcheck(args.pool.first().map(|s| s.as_str()), args.wallet.as_deref().unwrap_or(""), t, 300) {
            println!(" neb-fastcheck: {e}");
        }
        return;
    }
    if args.neb_stats {
        let pool = args.pool.first().cloned().unwrap_or_else(|| "theminershaven.org:3971".into());
        if let Err(e) = mhminer::nebminer::stats(&pool, args.wallet.as_deref().unwrap_or("")) {
            println!(" neb-stats: {e}");
        }
        return;
    }
    let cpu = rx::cpu_flags();
    let cores = num_cpus::get();
    // Quantus on a PC with a GPU: the GPU does the work unless --threads asks for CPU threads too
    let qtc_gpu = engine::coin(&args.coin).map(|c| matches!(c.algo, engine::Algo::QPow | engine::Algo::Bc3Hash | engine::Algo::MercaHash)).unwrap_or(false) && !gpu::list_gpus().is_empty();
    // NEB with an NVIDIA card: the card does the work unless --threads asks for processor threads too
    let qtc_gpu = qtc_gpu || (engine::coin(&args.coin).map(|c| c.algo == engine::Algo::NebHash).unwrap_or(false) && !mhminer::nebminer::cards(&args.gpus).is_empty());
    let threads = match args.threads {
        Some(t) => if qtc_gpu { t } else { t.max(1) },
        None if qtc_gpu && args.bench.is_none() => 0,
        None => engine::default_threads(),
    };

    let Some(coin) = engine::coin(&args.coin) else {
        eprintln!("Unknown coin '{}'. Choose one of: {}", args.coin,
            engine::COINS.iter().filter(|c| c.mh).map(|c| c.id).collect::<Vec<_>>().join(", "));
        std::process::exit(2);
    };

    if let Some(secs) = args.bench {
        match coin.algo {
            engine::Algo::RandomX | engine::Algo::EpicRandomX | engine::Algo::RxQ512 => {
                println!(" {}", hp.describe());
                let rate = rxminer::bench_algo(if coin.algo == engine::Algo::RxQ512 { coin.algo } else { engine::Algo::RandomX }, threads, args.light, secs, log);
                println!(" benchmark RandomX: {} with {threads} threads ({} mode)", hr(rate), if args.light { "light" } else { "fast" });
            }
            engine::Algo::Bc3Hash => {
                let g = mhminer::bc3miner::bench_gpu(&args.gpus, secs, log.clone());
                let rate = if args.threads == Some(0) { 0.0 } else { mhminer::bc3miner::bench(threads.max(1), secs, log) };
                println!(" benchmark BC3Hash: CPU {} with {} threads, GPU {}", hr(rate), threads.max(1), hr(g));
            }
            engine::Algo::MercaHash => {
                let g = mhminer::mcaminer::bench_gpu(&args.gpus, secs, log.clone());
                let rate = if args.threads == Some(0) { 0.0 } else { mhminer::mcaminer::bench(threads.max(1), secs, log) };
                println!(" benchmark MercaHash V2: CPU {} with {} threads, GPU {}", hr(rate), threads.max(1), hr(g));
            }
            engine::Algo::NebHash => {
                if !mhminer::nebminer::cards(&args.gpus).is_empty() {
                    match mhminer::nebminer::bench_gpu(&args.gpus, secs, log.clone()) {
                        Ok(rate) => println!(" benchmark nebhash (NEB): GPU {}", hr(rate)),
                        Err(e) => println!(" benchmark nebhash (NEB), GPU: {e}"),
                    }
                }
                if threads > 0 {
                    match mhminer::nebminer::bench(threads, secs, log) {
                        Ok(rate) => println!(" benchmark nebhash (NEB): CPU {} with {threads} threads", hr(rate)),
                        Err(e) => println!(" benchmark nebhash (NEB), CPU: {e}"),
                    }
                }
            }
            engine::Algo::Yespower => {
                let rate = mhminer::yespowerminer::bench(threads, secs, log);
                println!(" benchmark Yespower (Havenite): {} with {threads} threads", hr(rate));
            }
            engine::Algo::Equihash1927 => {
                engine::SOLUTIONS.store(true, std::sync::atomic::Ordering::Relaxed);
                let rate = mhminer::btczminer::bench_gpu(&mhminer::btczminer::YEC, &args.gpus, secs, log);
                println!(" benchmark Equihash 192,7 (Ycash): {rate:.1} Sol/s");
            }
            engine::Algo::Zhash => {
                engine::SOLUTIONS.store(true, std::sync::atomic::Ordering::Relaxed);
                let rate = mhminer::btczminer::bench_gpu(&mhminer::btczminer::BTCZ, &args.gpus, secs, log);
                println!(" benchmark Equihash 144,5 (BitcoinZ): {rate:.1} Sol/s");
            }
            engine::Algo::Equihash1445 => {
                engine::SOLUTIONS.store(true, std::sync::atomic::Ordering::Relaxed);
                let rate = mhminer::exccminer::bench_gpu(&args.gpus, secs, log);
                println!(" benchmark Equihash 144,5: {rate:.1} Sol/s");
            }
            engine::Algo::VerusHash => {
                let rate = mhminer::verusminer::bench(threads, secs, log);
                println!(" benchmark VerusHash: {} with {threads} threads (AES-NI path: {})", hr(rate), if mhminer::verus::optimized() { "yes" } else { "no" });
            }
            engine::Algo::RandomXScash => {
                println!(" {}", hp.describe());
                let rate = mhminer::scashminer::bench(threads, args.light, secs, log);
                println!(" benchmark RandomX (Scash): {} with {threads} threads ({} mode)", hr(rate), if args.light { "light" } else { "fast" });
            }
            engine::Algo::RandomNorth => {
                println!(" {}", hp.describe());
                let rate = mhminer::northminer::bench(threads, args.light, secs, log);
                println!(" benchmark RandomNorth: {} with {threads} threads ({} mode)", hr(rate), if args.light { "light" } else { "fast" });
            }
            engine::Algo::QPow => {
                let g = gpu::bench_qpow(&args.gpus, secs, log.clone());
                let rate = if args.threads == Some(0) { 0.0 } else { qtcminer::bench(threads.max(1), secs) };
                println!(" benchmark QPoW: CPU {} with {threads} threads, GPU {}", hr(rate), hr(g));
            }
            engine::Algo::Pearl => {
                let cards = mhminer::cuda::devices();
                for d in &cards {
                    println!(" GPU{}  {}  {:.1} GB", d.index, d.name, d.memory as f64 / 1073741824.0);
                    match mhminer::pearlminer::bench_gpu(d.index, secs, &log) {
                        Ok(rate) => println!(" benchmark pearlhash: GPU{} {}", d.index, hr(rate)),
                        Err(e) => println!(" GPU{}: {e}", d.index),
                    }
                }
                if cards.is_empty() || args.threads.is_some() {
                    let rate = mhminer::pearlminer::bench(threads.max(1), secs);
                    println!(" benchmark pearlhash: CPU {} with {threads} threads", hr(rate));
                }
            }
            engine::Algo::Autolykos => {
                for g in gpu::list_gpus() {
                    println!(" GPU{}  {}  {:.1} GB", g.index, g.name, g.memory as f64 / 1073741824.0);
                }
                let rate = mhminer::ergominer::bench(&args.gpus, secs, log);
                println!(" benchmark Autolykos2: {}", hr(rate));
            }
            engine::Algo::QHash => {
                let rate = mhminer::qhashminer::bench(&args.gpus, secs, log);
                println!(" benchmark qhash: {}", hr(rate));
            }
            engine::Algo::Blake2b => {
                let rate = mhminer::blake2bminer::bench(&args.gpus, secs, log);
                println!(" benchmark BLAKE2b: {}", hr(rate));
            }
            a @ (engine::Algo::Skein | engine::Algo::Qubit) => {
                let rate = mhminer::dgbminer::bench(a, &args.gpus, secs, log);
                println!(" benchmark {}: {}", a.name(), hr(rate));
            }
            a => {
                for g in gpu::list_gpus() {
                    println!(" GPU{}  {}  {:.1} GB", g.index, g.name, g.memory as f64 / 1073741824.0);
                }
                let rate = gpu::bench(a, &args.gpus, secs, log);
                println!(" benchmark {}: {}", a.name(), hr(rate));
            }
        }
        return;
    }

    let Some(wallet) = args.wallet.clone() else {
        eprintln!("Please give your wallet address with --wallet <address>  (see --help)");
        std::process::exit(2);
    };
    if args.pool.is_empty() && !coin.mh {
        eprintln!("Miners Haven does not run a {} pool at the moment; use --pool to mine it on another pool.", coin.name);
        std::process::exit(2);
    }
    let pools = if args.pool.is_empty() {
        let region = engine::Region::parse(&args.region);
        let (pe, pu) = engine::ping_regions(coin.id);
        let ms = |p: Option<u32>| p.map(|v| format!("{v} ms")).unwrap_or_else(|| "-".into());
        println!(" ping      EU {}   US {}", ms(pe), if coin.us { ms(pu) } else { "(not on US server)".into() });
        engine::pool_list(coin.id, args.solo, args.large, region, Some((pe, pu)))
    } else {
        args.pool.clone()
    };

    println!(" coin      {} - {}  ({})", coin.symbol, coin.algo.name(), if args.solo { "SOLO" } else { "PPLNS" });
    println!(" pool      {}", pools.join(", "));
    if matches!(coin.algo, engine::Algo::RandomX | engine::Algo::RandomNorth | engine::Algo::RandomXScash | engine::Algo::EpicRandomX | engine::Algo::EpicBoth | engine::Algo::RxQ512) {
        println!(" threads   {threads} of {cores} cores, {} mode", if args.light { "light (256 MB)" } else { "fast (2 GB)" });
        println!(" cpu       JIT {}  AES {}", yes(cpu & rx::FLAG_JIT != 0), yes(cpu & rx::FLAG_HARD_AES != 0));
        println!(" memory    {}", hp.describe());
    } else if !coin.algo.gpu() {
        println!(" threads   {threads} of {cores} cores");
    }
    println!();

    let login = match &args.user {
        Some(u) => u.clone(),
        None if args.pool.is_empty() => engine::worker_login(coin.algo, &wallet, &args.worker),
        None => wallet.clone(),
    };
    let cfg = Config { algo: coin.algo, pools, login, pass: args.pass.clone(), threads, light: args.light, gpus: args.gpus.clone() };
    let _engine = Engine::start(cfg, log);
    loop {
        std::thread::sleep(std::time::Duration::from_secs(3600));
    }
}

fn run_switch(args: &Args, log: Log) {
    use mhminer::switcher::{Mode, SwitchConfig, Switcher};
    let mut wallets = std::collections::BTreeMap::new();
    for a in &args.addrs {
        let Some((coin, addr)) = a.split_once('=') else {
            eprintln!("--addr wants coin=address, e.g. --addr qrl=Q0105...  (got '{a}')");
            std::process::exit(2);
        };
        let Some(c) = engine::coin(coin.trim()).filter(|c| c.mh) else {
            eprintln!("--addr: unknown coin '{coin}'");
            std::process::exit(2);
        };
        wallets.insert(c.id.to_string(), addr.trim().to_string());
    }
    if let (Some(w), Some(c)) = (&args.wallet, engine::coin(&args.coin)) {
        wallets.entry(c.id.to_string()).or_insert_with(|| w.clone());
    }
    if wallets.is_empty() && args.exchange.is_none() {
        eprintln!("Profit switching needs payout addresses: --addr coin=address (repeat), and/or --exchange ticker:address");
        std::process::exit(2);
    }
    let threads = args.threads.unwrap_or_else(engine::default_threads);
    let mode = Mode::parse(&args.switch_mode);
    println!(" profit switching: {}", if mode == Mode::Rig { "one coin for the whole computer" } else { "processor and each graphics card on their own" });
    println!(" checks prices every 5 minutes; switches when another coin pays 5% more and the current one has run 10 minutes");
    println!();
    let cfg = SwitchConfig {
        mode, wallets, exchange: args.exchange.clone(), worker: args.worker.clone(), solo: args.solo, large: args.large,
        region: engine::Region::parse(&args.region), threads, light: args.light, gpus: args.gpus.clone(),
    };
    let _sw = Switcher::start(cfg, log);
    loop {
        std::thread::sleep(std::time::Duration::from_secs(3600));
    }
}

fn yes(b: bool) -> &'static str { if b { "yes" } else { "no" } }

fn banner() {
    println!();
    println!("  __  __ _                    _   _                        ");
    println!(" |  \\/  (_)_ __   ___ _ __ ___| | | | __ ___   _____ _ __  ");
    println!(" | |\\/| | | '_ \\ / _ \\ '__/ __| |_| |/ _` \\ \\ / / _ \\ '_ \\ ");
    println!(" | |  | | | | | |  __/ |  \\__ \\  _  | (_| |\\ V /  __/ | | |");
    println!(" |_|  |_|_|_| |_|\\___|_|  |___/_| |_|\\__,_| \\_/ \\___|_| |_|");
    println!("  Miners Haven Miner {}  -  theminershaven.org", env!("CARGO_PKG_VERSION"));
    println!();
}
