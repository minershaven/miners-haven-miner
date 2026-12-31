//! Miners Haven Miner - desktop app.

#![cfg_attr(windows, windows_subsystem = "windows")]

use eframe::egui::{self, Color32, CornerRadius, FontFamily, FontId, Margin, RichText, Stroke};
use mhminer::engine::{self, hr, Config, Engine, Log};
use mhminer::hugepages::{self, Status};
use mhminer::switcher::{self, Switcher};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::Duration;

// theminershaven.org palette (css/theme-neo.css)
const BG: Color32 = Color32::from_rgb(0x02, 0x04, 0x0a);
const SURFACE: Color32 = Color32::from_rgb(0x08, 0x0e, 0x1e);
const RAISED: Color32 = Color32::from_rgb(0x0d, 0x16, 0x30);
/// the site's "edge": rgba(140, 170, 255, .16), premultiplied
const BORDER: Color32 = Color32::from_rgba_premultiplied(22, 27, 41, 41);
const EDGE_2: Color32 = Color32::from_rgba_premultiplied(39, 48, 71, 71);
const TEXT: Color32 = Color32::from_rgb(0xec, 0xf3, 0xff);
const SOFT: Color32 = Color32::from_rgb(0xa9, 0xb8, 0xd8);
const MUTED: Color32 = Color32::from_rgb(0x72, 0x83, 0xa8);
const ACCENT: Color32 = Color32::from_rgb(0x3f, 0xe0, 0xff);
const ACCENT_FILL: Color32 = Color32::from_rgb(0x1a, 0x6c, 0xf0);
const FILL_2: Color32 = Color32::from_rgb(0x2b, 0x83, 0xff);
const VIOLET: Color32 = Color32::from_rgb(0xa4, 0x8b, 0xff);
const GREEN: Color32 = Color32::from_rgb(0x34, 0xd3, 0x99);
const RED: Color32 = Color32::from_rgb(0xfb, 0x71, 0x85);
const STOP_FILL: Color32 = Color32::from_rgb(0xbe, 0x12, 0x3c);
const WARN: Color32 = Color32::from_rgb(0xf5, 0x9e, 0x0b);
const INPUT: Color32 = Color32::from_rgb(0x05, 0x09, 0x16);
const PLACEHOLDER: Color32 = Color32::from_rgb(0x4a, 0x58, 0x78);

/// Algorithms offered for other pools: (settings id, algorithm, label)
const ALGOS: [(&str, engine::Algo, &str); 29] = [
    ("randomx", engine::Algo::RandomX, "RandomX  -  CPU  (Monero, QRL)"),
    ("kawpow", engine::Algo::KawPow, "KawPoW  -  GPU  (Ravencoin, Neoxa)"),
    ("firopow", engine::Algo::FiroPow, "FiroPoW  -  GPU  (Firo)"),
    ("evrprogpow", engine::Algo::EvrProgPow, "EvrProgPoW  -  GPU  (Evrmore)"),
    ("progpowz", engine::Algo::ProgPowZ, "ProgPowZ  -  GPU  (Zano)"),
    ("qpow", engine::Algo::QPow, "QPoW  -  GPU + CPU  (Quantus)"),
    ("pearl", engine::Algo::Pearl, "pearlhash  -  NVIDIA RTX or CPU  (Pearl)"),
    ("skein", engine::Algo::Skein, "Skein  -  GPU  (DigiByte)"),
    ("qubit", engine::Algo::Qubit, "Qubit  -  GPU  (DigiByte)"),
    ("autolykos", engine::Algo::Autolykos, "Autolykos2  -  GPU  (Ergo)"),
    ("blake2b", engine::Algo::Blake2b, "BLAKE2b  -  GPU  (Bitcoin Knots Cash)"),
    ("qhash", engine::Algo::QHash, "qhash  -  GPU  (Qubitcoin)"),
    ("randomnorth", engine::Algo::RandomNorth, "RandomNorth  -  CPU  (TrueNorth)"),
    ("randomxscash", engine::Algo::RandomXScash, "RandomX (Scash)  -  CPU  (Scash)"),
    ("verushash", engine::Algo::VerusHash, "VerusHash  -  CPU  (Verus)"),
    ("bc3hash", engine::Algo::Bc3Hash, "BC3Hash  -  GPU + CPU  (BitcoinIII)"),
    ("equihash1445", engine::Algo::Equihash1445, "Equihash 144,5  -  NVIDIA GPU  (ExchangeCoin)"),
    ("etchash", engine::Algo::Etchash, "Etchash  -  GPU  (Ethereum Classic)"),
    ("mercahash", engine::Algo::MercaHash, "MercaHash V2  -  GPU + CPU  (Mercatura)"),
    ("yespower", engine::Algo::Yespower, "Yespower  -  CPU  (Havenite)"),
    ("nebhash", engine::Algo::NebHash, "nebhash  -  NVIDIA GPU + CPU  (NEB)"),
    ("epic-randomx", engine::Algo::EpicRandomX, "RandomX  -  CPU  (Epic Cash)"),
    ("epic-progpow", engine::Algo::EpicProgPow, "ProgPoW  -  GPU  (Epic Cash)"),
    ("epic-both", engine::Algo::EpicBoth, "RandomX + ProgPoW  -  CPU + GPU, taking turns  (Epic Cash)"),
    ("zhash", engine::Algo::Zhash, "Equihash 144,5 Zhash  -  NVIDIA GPU  (BitcoinZ)"),
    ("equihash1927", engine::Algo::Equihash1927, "Equihash 192,7  -  NVIDIA GPU  (Ycash)"),
    ("veil-progpow", engine::Algo::VeilProgPow, "ProgPoW  -  GPU  (Veil)"),
    ("emberpow", engine::Algo::EmberPow, "EmberPow  -  GPU  (Nember)"),
    ("rx-q512", engine::Algo::RxQ512, "RandomX rx/q512  -  CPU  (Q512)"),
];

/// Outfit Medium: labels, buttons, emphasis.
fn sb(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name("md".into()))
}

/// Oxanium SemiBold: the brand, headings and figures (the website's display face).
fn disp(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name("disp".into()))
}

const SITE: &str = "https://theminershaven.org";

#[derive(Serialize, Deserialize, Clone)]
#[serde(default)]
struct Settings {
    coin: String,
    solo: bool,
    wallet_qrl: String,
    wallet_xmr: String,
    /// wallet address per coin id
    wallets: BTreeMap<String, String>,
    worker: String,
    threads: usize,
    large: bool,
    light: bool,
    custom_pool: String,
    start_on_open: bool,
    /// "mh" = Miners Haven pools, "other" = any other RandomX pool
    pool_mode: String,
    other_pool: String,
    other_user: String,
    other_pass: String,
    /// GPU indexes to mine with (empty = all)
    gpus: Vec<usize>,
    /// "auto", "us" or "eu"
    region: String,
    /// algorithm id (see ALGOS) used with "Other pool"
    other_algo: String,
    /// profit switching between the Miners Haven coins instead of one coin
    switch: bool,
    /// "devices" (processor and each card pick their own coin) or "rig" (one coin for the whole computer)
    switch_mode: String,
    /// exchange account "ticker:address" for coins without an address (pools that pay exchange accounts)
    exchange: String,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            coin: "qrl".into(),
            solo: false,
            wallet_qrl: String::new(),
            wallet_xmr: String::new(),
            wallets: BTreeMap::new(),
            worker: hostname(),
            threads: engine::default_threads(),
            large: false,
            light: false,
            custom_pool: String::new(),
            start_on_open: false,
            pool_mode: "mh".into(),
            other_pool: String::new(),
            other_user: String::new(),
            other_pass: String::new(),
            gpus: Vec::new(),
            region: "auto".into(),
            other_algo: String::new(),
            switch: false,
            switch_mode: "devices".into(),
            exchange: String::new(),
        }
    }
}

fn hostname() -> String {
    std::env::var("COMPUTERNAME").or_else(|_| std::env::var("HOSTNAME")).map(|h| h.to_lowercase()).unwrap_or_else(|_| "rig".into())
}

fn settings_path() -> std::path::PathBuf {
    let base = std::env::var("APPDATA")
        .map(std::path::PathBuf::from)
        .or_else(|_| std::env::var("HOME").map(|h| std::path::Path::new(&h).join(".config")))
        .unwrap_or_else(|_| std::path::PathBuf::from("."));
    base.join("MinersHavenMiner").join("settings.json")
}

impl Settings {
    fn load() -> Settings {
        let mut s: Settings =
            std::fs::read_to_string(settings_path()).ok().and_then(|s| serde_json::from_str(&s).ok()).unwrap_or_default();
        // the old "custom pool" box became the "Other pool" option
        if !s.custom_pool.trim().is_empty() && s.other_pool.is_empty() {
            s.other_pool = std::mem::take(&mut s.custom_pool);
            s.pool_mode = "other".into();
        }
        // wallets used to be one field per coin
        for (id, w) in [("qrl", std::mem::take(&mut s.wallet_qrl)), ("xmr", std::mem::take(&mut s.wallet_xmr))] {
            if !w.is_empty() {
                s.wallets.entry(id.into()).or_insert(w);
            }
        }
        if !engine::coin(&s.coin).map(|c| c.mh).unwrap_or(false) {
            s.coin = "qrl".into();
        }
        if s.pool_mode != "other" {
            s.pool_mode = "mh".into();
        }
        // "Other pool" used to borrow the coin picker and the coin's wallet box
        if !ALGOS.iter().any(|a| a.0 == s.other_algo) {
            let algo = engine::coin(&s.coin).map(|c| c.algo).unwrap_or(engine::Algo::RandomX);
            s.other_algo = ALGOS.iter().find(|a| a.1 == algo).map(|a| a.0).unwrap_or("randomx").into();
        }
        if s.other_user.trim().is_empty() {
            s.other_user = s.wallets.get(&s.coin).cloned().unwrap_or_default();
        }
        s
    }
    fn other(&self) -> bool {
        self.pool_mode == "other"
    }
    fn switching(&self) -> bool {
        !self.other() && self.switch
    }
    fn save(&self) {
        let p = settings_path();
        if let Some(d) = p.parent() {
            let _ = std::fs::create_dir_all(d);
        }
        if let Ok(s) = serde_json::to_string_pretty(self) {
            let _ = std::fs::write(p, s);
        }
    }
    fn wallet(&self) -> &str {
        self.wallets.get(&self.coin).map(|s| s.as_str()).unwrap_or("")
    }
    fn wallet_mut(&mut self) -> &mut String {
        self.wallets.entry(self.coin.clone()).or_default()
    }
    fn pool_id(&self) -> String {
        engine::pool_id(&self.coin, self.solo)
    }
    fn coin(&self) -> &'static engine::Coin {
        engine::coin(&self.coin).unwrap_or(&engine::COINS[0])
    }
    /// The algorithm to mine: the coin's on Miners Haven, the chosen one on other pools.
    fn algo(&self) -> engine::Algo {
        if self.other() {
            ALGOS.iter().find(|a| a.0 == self.other_algo).map(|a| a.1).unwrap_or(engine::Algo::RandomX)
        } else {
            self.coin().algo
        }
    }
}

struct App {
    s: Settings,
    engine: Option<Engine>,
    switcher: Option<Switcher>,
    /// last profit.json, for notes in the payout address list
    profit: Arc<Mutex<Option<std::collections::HashMap<String, switcher::Profit>>>>,
    logs: Arc<Mutex<VecDeque<String>>>,
    hp: Status,
    cores: usize,
    gpus: Vec<mhminer::gpu::cl::GpuInfo>,
    /// numbers of the listed cards that can mine Pearl (NVIDIA RTX 30 series and newer)
    pearl_cards: Vec<usize>,
    /// last ping results: (coin id, EU ms, US ms)
    pings: Arc<Mutex<Option<(String, Option<u32>, Option<u32>)>>>,
    ping_coin: String,
    error: Option<String>,
    /// the Miners Haven logo and the coin icons from theminershaven.org
    logo: egui::TextureHandle,
    icons: std::collections::HashMap<&'static str, egui::TextureHandle>,
}

/// Coin icons, 64x64 RGBA, from the website's img/coins.
const COIN_ICONS: [(&str, &[u8]); 27] = [
    ("qrl", include_bytes!("../assets/coins/qrl.rgba")), ("qtc", include_bytes!("../assets/coins/qtc.rgba")),
    ("abrs", include_bytes!("../assets/coins/abrs.rgba")), ("fpow", include_bytes!("../assets/coins/fpow.rgba")),
    ("firo", include_bytes!("../assets/coins/firo.rgba")), ("evr", include_bytes!("../assets/coins/evr.rgba")),
    ("zano", include_bytes!("../assets/coins/zano.rgba")), ("prl", include_bytes!("../assets/coins/prl.rgba")),
    ("dgb", include_bytes!("../assets/coins/dgb.rgba")), ("erg", include_bytes!("../assets/coins/erg.rgba")),
    ("xbtc", include_bytes!("../assets/coins/xbtc.rgba")), ("north", include_bytes!("../assets/coins/north.rgba")), ("scash", include_bytes!("../assets/coins/scash.rgba")),
    ("vrsc", include_bytes!("../assets/coins/vrsc.rgba")), ("bc3", include_bytes!("../assets/coins/bc3.rgba")),
    ("excc", include_bytes!("../assets/coins/excc.rgba")), ("etc", include_bytes!("../assets/coins/etc.rgba")),
    ("mca", include_bytes!("../assets/coins/mca.rgba")), ("havn", include_bytes!("../assets/coins/havn.rgba")),
    ("slnt", include_bytes!("../assets/coins/slnt.rgba")), ("epic", include_bytes!("../assets/coins/epic.rgba")),
    ("btcz", include_bytes!("../assets/coins/btcz.rgba")), ("yec", include_bytes!("../assets/coins/yec.rgba")), ("veil", include_bytes!("../assets/coins/veil.rgba")),
    ("nemb", include_bytes!("../assets/coins/nemb.rgba")),
    ("q512", include_bytes!("../assets/coins/q512.rgba")), ("qbtc", include_bytes!("../assets/coins/qbtc.rgba")),
];

/// The icon for a coin id (both DigiByte algorithms share one).
fn icon_key(id: &str) -> &str {
    if id.starts_with("dgb") { "dgb" } else if id.starts_with("havn") { "havn" } else if id.starts_with("epic") { "epic" } else { id }
}

impl App {
    fn new(cc: &eframe::CreationContext<'_>) -> App {
        style(&cc.egui_ctx);
        let logs = Arc::new(Mutex::new(VecDeque::new()));
        let hp = hugepages::setup();
        let tex = |name: &str, rgba: &[u8], size: usize| cc.egui_ctx.load_texture(name,
            egui::ColorImage::from_rgba_unmultiplied([size, size], rgba), egui::TextureOptions::LINEAR);
        let logo = tex("logo", include_bytes!("../assets/logo-96.rgba"), 96);
        let icons = COIN_ICONS.iter().map(|(id, b)| (*id, tex(id, b, 64))).collect();
        let mut app = App {
            s: Settings::load(),
            engine: None,
            switcher: None,
            profit: Arc::new(Mutex::new(None)),
            logs,
            hp,
            cores: num_cpus::get(),
            gpus: mhminer::gpu::list_gpus(),
            pearl_cards: mhminer::pearlminer::cards().into_iter().filter_map(|(_, g)| g.map(|g| g.index)).collect(),
            pings: Arc::new(Mutex::new(None)),
            ping_coin: String::new(),
            error: None,
            logo,
            icons,
        };
        app.s.threads = app.s.threads.clamp(1, app.cores);
        app.log(&format!("Miners Haven Miner {} ready - {} CPU threads", env!("CARGO_PKG_VERSION"), app.cores));
        app.log(hp.describe());
        for g in &app.gpus {
            app.log(&format!("GPU{}  {}  ({:.1} GB)", g.index, g.name, g.memory as f64 / 1073741824.0));
        }
        if app.gpus.is_empty() {
            app.log("no OpenCL graphics card found (GPU coins need an NVIDIA or AMD driver)");
        }
        {
            let p = app.profit.clone();
            std::thread::spawn(move || {
                if let Ok(v) = switcher::fetch_profit() {
                    *p.lock().unwrap() = Some(v);
                }
            });
        }
        let autostart = std::env::args().any(|a| a == "--autostart");
        if autostart || app.s.start_on_open {
            app.start();
        }
        app
    }

    fn logger(&self) -> Log {
        let logs = self.logs.clone();
        Arc::new(move |m: &str| {
            let mut l = logs.lock().unwrap();
            l.push_back(format!("[{}] {m}", engine::timestamp()));
            while l.len() > 1000 {
                l.pop_front();
            }
        })
    }

    fn log(&self, m: &str) {
        (self.logger())(m)
    }

    fn start(&mut self) {
        self.error = None;
        if self.s.switching() {
            self.start_switching();
            return;
        }
        let algo = self.s.algo();
        let name = if self.s.other() { algo.name().to_string() } else { self.s.coin().symbol.to_string() };
        let (pools, login, pass): (Vec<String>, String, String) = if self.s.other() {
            let pools: Vec<String> = self.s.other_pool.split([',', ' ']).filter(|p| !p.is_empty()).map(String::from).collect();
            if pools.is_empty() {
                self.error = Some("Enter the pool address (host:port).".into());
                return;
            }
            if let Some(e) = pools.iter().find_map(|p| mhminer::stratum::parse_pool(p).err()) {
                self.error = Some(e);
                return;
            }
            let login = self.s.other_user.trim().to_string();
            if login.is_empty() {
                self.error = Some("Enter your wallet address (or the username the pool gave you).".into());
                return;
            }
            let pass = self.s.other_pass.trim();
            (pools, login, if pass.is_empty() { "x".into() } else { pass.to_string() })
        } else {
            let wallet = self.s.wallet().trim().to_string();
            if wallet.is_empty() {
                self.error = Some(format!("Enter your {name} wallet address first."));
                return;
            }
            if let Some(w) = wallet_warning(&self.s.coin, &wallet) {
                self.error = Some(w);
                return;
            }
            let worker = self.s.worker.trim().replace(['.', ' ', '#'], "-");
            let login = engine::worker_login(algo, &wallet, &worker);
            let pings = self.pings.lock().unwrap().clone().filter(|p| p.0 == self.s.coin).map(|p| (p.1, p.2));
            let pools = engine::pool_list(&self.s.coin, self.s.solo, self.s.large, engine::Region::parse(&self.s.region), pings);
            (pools, login, "x".into())
        };
        if algo.gpu() && self.gpus.is_empty() {
            self.error = Some(format!("{name} is mined on a graphics card, and no OpenCL GPU was found. Install the latest NVIDIA or AMD driver."));
            return;
        }
        // empty = all GPUs; [usize::MAX] = none ticked
        let none_ticked = self.s.gpus == vec![usize::MAX] || (!self.s.gpus.is_empty() && !self.s.gpus.iter().any(|i| self.gpus.iter().any(|g| g.index == *i)));
        if algo.gpu() && none_ticked {
            self.error = Some("Tick at least one graphics card.".into());
            return;
        }
        let gpu_capable = algo.gpu_capable() && !self.gpus.is_empty();
        if matches!(algo, engine::Algo::QPow | engine::Algo::Bc3Hash | engine::Algo::MercaHash | engine::Algo::NebHash) && (none_ticked || !gpu_capable) && self.s.threads == 0 {
            self.error = Some("Pick at least one CPU thread or a graphics card.".into());
            return;
        }
        let gpus: Vec<usize> = if none_ticked { vec![usize::MAX] } else { self.s.gpus.clone() };
        let cfg = Config { algo, pools: pools.clone(), login, pass, threads: self.s.threads, light: self.s.light, gpus };
        self.s.save();
        let what = if self.s.other() { "other pool".to_string() } else { if self.s.solo { "SOLO" } else { "PPLNS" }.to_string() };
        let dev = if algo.gpu() { "GPU".to_string() } else if gpu_capable { format!("GPU + {} CPU threads", self.s.threads) } else { format!("{} CPU threads", self.s.threads) };
        let detail = if self.s.other() { String::new() } else { format!(" - {}", algo.name()) };
        self.log(&format!("starting {name}{detail} ({what}) on {} with {dev}", pools.join(", ")));
        self.engine = Some(Engine::start(cfg, self.logger()));
    }

    fn start_switching(&mut self) {
        let wallets: BTreeMap<String, String> = self.s.wallets.iter()
            .filter(|(id, w)| !w.trim().is_empty() && engine::coin(id).map(|c| c.mh).unwrap_or(false))
            .map(|(id, w)| (id.clone(), w.trim().to_string())).collect();
        for (id, w) in &wallets {
            if let Some(e) = wallet_warning(id, w) {
                self.error = Some(e);
                return;
            }
        }
        let exchange = Some(self.s.exchange.trim().to_lowercase()).filter(|e| !e.is_empty());
        if let Some(e) = &exchange {
            let ok = e.split_once(':').map(|(t, a)| t.len() >= 2 && t.chars().all(|c| c.is_ascii_alphanumeric()) && a.len() >= 20).unwrap_or(false);
            if !ok {
                self.error = Some("The exchange account should look like ticker:address, e.g. btc:bc1q...".into());
                return;
            }
        }
        if wallets.is_empty() && exchange.is_none() {
            self.error = Some("Enter a wallet address for at least one coin.".into());
            return;
        }
        let none_ticked = self.s.gpus == vec![usize::MAX];
        let gpus: Vec<usize> = if none_ticked { vec![usize::MAX] } else { self.s.gpus.clone() };
        if self.s.threads == 0 && (none_ticked || self.gpus.is_empty()) {
            self.error = Some("Pick at least one CPU thread or a graphics card.".into());
            return;
        }
        let mode = switcher::Mode::parse(&self.s.switch_mode);
        let cfg = switcher::SwitchConfig {
            mode, wallets, exchange, worker: self.s.worker.clone(), solo: self.s.solo, large: self.s.large,
            region: engine::Region::parse(&self.s.region), threads: self.s.threads, light: self.s.light, gpus,
        };
        self.s.save();
        self.log(&format!("starting profit switching ({})", if mode == switcher::Mode::Rig { "whole rig" } else { "each device on its own" }));
        self.switcher = Some(Switcher::start(cfg, self.logger()));
    }

    fn stop(&mut self) {
        if let Some(mut e) = self.engine.take() {
            self.log("stopping...");
            e.stop();
            self.log("stopped");
        }
        if let Some(mut sw) = self.switcher.take() {
            self.log("stopping...");
            sw.stop();
            self.log("stopped");
        }
    }

    fn running(&self) -> bool {
        self.engine.is_some() || self.switcher.is_some()
    }
}

fn wallet_warning(coin: &str, w: &str) -> Option<String> {
    match coin {
        "qrl" if !w.starts_with('Q') => Some("That doesn't look like a QRL address (they start with Q).".into()),
        "havn" | "havn-yespower" if !w.starts_with('H') => Some("That doesn't look like a Havenite address (they start with H).".into()),
        "epic" | "epic-progpow" | "epic-both" if !(w.starts_with("es") && w.split('@').next().map(|k| k.len()) == Some(52)) =>
            Some("That doesn't look like an Epic Cash Epicbox address (52 characters starting with es, optionally followed by @domain).".into()),
        "neb" if !(w.starts_with("neb1") && w.len() >= 62) => Some("That doesn't look like a NEB address (they start with neb1).".into()),
        "slnt" if !(w.len() == 34 && w.starts_with('S')) => Some("That doesn't look like a SealNet address (they start with S).".into()),
        "nemb" if !(w.len() == 34 && w.starts_with('N')) => Some("That doesn't look like a Nember address (they start with N).".into()),
        "qbtc" if !w.starts_with("bc1") => Some("That doesn't look like a Qubitcoin address (they start with bc1).".into()),
        "q512" if !w.starts_with("q51") => Some("That doesn't look like a Q512 address (they start with q51).".into()),
        "mca" if !w.starts_with("mca1") => Some("That doesn't look like a Mercatura address (they start with mca1).".into()),
        "scash" if !w.starts_with("scash1") => Some("That doesn't look like a Scash address (they start with scash1).".into()),
        "north" if !w.starts_with("north1") => Some("That doesn't look like a TrueNorth address (they start with north1).".into()),
        "bc3" if !(w.starts_with("bc1") || w.starts_with('1') || w.starts_with('3')) => Some("That doesn't look like a BitcoinIII address (they start with bc1, 1 or 3, like Bitcoin). Use an address from a BitcoinIII wallet, never an exchange's Bitcoin address.".into()),
        "yec" if !(w.len() == 35 && w.starts_with("s1")) && !w.starts_with("ys1") => Some("That doesn't look like a Ycash address (they start with s1 or ys1).".into()),
        "excc" if !w.starts_with("22") => Some("That doesn't look like an ExchangeCoin address (they start with 22).".into()),
        "vrsc" if !w.starts_with('R') => Some("That doesn't look like a Verus address (they start with R).".into()),
        "erg" if !w.starts_with('9') || w.len() != 51 => Some("That doesn't look like an Ergo address (51 characters, starting with 9).".into()),
        _ => None,
    }
}

fn style(ctx: &egui::Context) {
    // the website's typefaces: Outfit for text (family "md" = Medium), Oxanium for the brand and figures ("disp")
    let mut fonts = egui::FontDefinitions::default();
    fonts.font_data.insert("outfit".into(), Arc::new(egui::FontData::from_static(include_bytes!("../assets/fonts/Outfit-Regular.ttf"))));
    fonts.font_data.insert("outfit-md".into(), Arc::new(egui::FontData::from_static(include_bytes!("../assets/fonts/Outfit-Medium.ttf"))));
    fonts.font_data.insert("oxanium".into(), Arc::new(egui::FontData::from_static(include_bytes!("../assets/fonts/Oxanium-SemiBold.ttf"))));
    fonts.families.entry(FontFamily::Proportional).or_default().insert(0, "outfit".into());
    let fallback = fonts.families.get(&FontFamily::Proportional).cloned().unwrap_or_default();
    for (family, face) in [("md", "outfit-md"), ("disp", "oxanium")] {
        let mut v = vec![face.to_string()];
        v.extend(fallback.clone());
        fonts.families.insert(FontFamily::Name(family.into()), v);
    }
    ctx.set_fonts(fonts);

    let mut v = egui::Visuals::dark();
    v.panel_fill = Color32::TRANSPARENT;
    v.window_fill = RAISED;
    v.window_stroke = Stroke::new(1.0, BORDER);
    v.window_corner_radius = CornerRadius::same(10);
    v.menu_corner_radius = CornerRadius::same(10);
    v.extreme_bg_color = INPUT;
    v.faint_bg_color = SURFACE;
    v.override_text_color = Some(TEXT);
    v.selection.bg_fill = ACCENT_FILL;
    v.selection.stroke = Stroke::new(1.0, ACCENT);
    v.hyperlink_color = ACCENT;
    let r = CornerRadius::same(8);
    v.widgets.noninteractive.bg_stroke = Stroke::new(1.0, BORDER);
    v.widgets.noninteractive.corner_radius = r;
    v.widgets.inactive.bg_fill = RAISED;
    v.widgets.inactive.weak_bg_fill = RAISED;
    v.widgets.inactive.bg_stroke = Stroke::new(1.0, BORDER);
    v.widgets.inactive.corner_radius = r;
    v.widgets.hovered.bg_fill = Color32::from_rgb(0x14, 0x20, 0x3f);
    v.widgets.hovered.weak_bg_fill = Color32::from_rgb(0x14, 0x20, 0x3f);
    v.widgets.hovered.bg_stroke = Stroke::new(1.0, EDGE_2);
    v.widgets.hovered.corner_radius = r;
    v.widgets.active.bg_fill = ACCENT_FILL;
    v.widgets.active.weak_bg_fill = ACCENT_FILL;
    v.widgets.active.bg_stroke = Stroke::new(1.0, ACCENT);
    v.widgets.active.corner_radius = r;
    v.widgets.open.weak_bg_fill = RAISED;
    v.widgets.open.bg_stroke = Stroke::new(1.0, ACCENT);
    v.widgets.open.corner_radius = r;
    ctx.set_theme(egui::Theme::Dark);
    ctx.set_visuals_of(egui::Theme::Dark, v);
    ctx.all_styles_mut(|s| {
        s.spacing.item_spacing = egui::vec2(8.0, 7.0);
        s.spacing.button_padding = egui::vec2(12.0, 7.0);
        s.spacing.interact_size.y = 32.0;
        s.spacing.icon_width = 18.0;
        s.spacing.combo_height = 320.0;
        s.text_styles.insert(egui::TextStyle::Body, FontId::proportional(14.0));
        s.text_styles.insert(egui::TextStyle::Button, FontId::proportional(14.0));
        s.text_styles.insert(egui::TextStyle::Small, FontId::proportional(12.0));
        s.text_styles.insert(egui::TextStyle::Monospace, FontId::monospace(12.5));
    });
}

/// Label above a group of controls (sentence case, like the website's form labels).
fn section(ui: &mut egui::Ui, title: &str) {
    ui.add_space(7.0);
    ui.label(RichText::new(title).font(sb(13.0)).color(SOFT));
    ui.add_space(-2.0);
}

/// Small grey help text under a control.
fn hint(ui: &mut egui::Ui, text: &str) {
    ui.add_space(-3.0);
    ui.label(RichText::new(text).size(12.0).color(MUTED));
}

/// A full-width one-line text box.
fn input(ui: &mut egui::Ui, text: &mut String, placeholder: &str) -> egui::Response {
    ui.add(egui::TextEdit::singleline(text).desired_width(f32::INFINITY).margin(Margin::symmetric(10, 8))
        .hint_text(RichText::new(placeholder).color(PLACEHOLDER)))
}

/// A row of equal-width choices, one selected. Labels may have a second line.
fn segmented<T: PartialEq + Clone>(ui: &mut egui::Ui, value: &mut T, items: &[(T, String, bool)], height: f32) {
    egui::Frame::new().fill(INPUT).stroke(Stroke::new(1.0, BORDER)).corner_radius(CornerRadius::same(9)).inner_margin(Margin::same(3))
        .show(ui, |ui| {
            let gap = 3.0;
            let w = ((ui.available_width() - gap * (items.len() as f32 - 1.0)) / items.len() as f32).floor();
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = gap;
                for (id, label, enabled) in items {
                    let sel = value == id;
                    let text = RichText::new(label).font(if sel { sb(13.5) } else { FontId::proportional(13.5) })
                        .color(if sel { Color32::WHITE } else { SOFT });
                    let b = egui::Button::new(text).fill(if sel { ACCENT_FILL } else { Color32::TRANSPARENT })
                        .stroke(Stroke::NONE).corner_radius(CornerRadius::same(7)).min_size(egui::vec2(w, height));
                    let r = ui.add_enabled(*enabled, b);
                    if sel {
                        // the website's selected-tab glow: a light top edge on the blue
                        let rr = r.rect.shrink2(egui::vec2(6.0, 0.0));
                        ui.painter().line_segment([egui::pos2(rr.left(), r.rect.top() + 0.5), egui::pos2(rr.right(), r.rect.top() + 0.5)],
                            Stroke::new(1.0, Color32::from_rgba_premultiplied(70, 90, 110, 110)));
                    }
                    if r.clicked() {
                        *value = id.clone();
                    }
                }
            });
        });
}

/// The glass behind a card: the website's smoked panel with light coming over the top edge.
fn glass_shape(rect: egui::Rect, radius: u8, strong: bool) -> egui::Shape {
    let cr = CornerRadius::same(radius);
    let top = CornerRadius { nw: radius, ne: radius, sw: 0, se: 0 };
    let band = egui::Rect::from_min_max(rect.min, egui::pos2(rect.max.x, rect.min.y + (rect.height() * 0.5).min(110.0)));
    let rr = radius as f32;
    // gloss: white light fading out downwards (a gradient, so it has no hard lower edge)
    let g = if strong { 12.0 } else { 7.0 };
    let mut m = egui::Mesh::default();
    let inset = rr * 0.3;
    let gl = |k: f32| Color32::from_rgba_premultiplied((g * 0.7 * k) as u8, (g * 0.75 * k) as u8, (g * 0.9 * k) as u8, (g * k) as u8);
    m.colored_vertex(egui::pos2(band.left() + inset, band.top() + rr * 0.6), gl(1.0));
    m.colored_vertex(egui::pos2(band.right() - inset, band.top() + rr * 0.6), gl(1.0));
    m.colored_vertex(egui::pos2(band.left() + 1.0, band.bottom()), gl(0.0));
    m.colored_vertex(egui::pos2(band.right() - 1.0, band.bottom()), gl(0.0));
    m.add_triangle(0, 1, 2);
    m.add_triangle(1, 3, 2);
    egui::Shape::Vec(vec![
        egui::Shape::rect_filled(rect, cr, if strong { Color32::from_rgb(0x09, 0x10, 0x23) } else { Color32::from_rgb(0x06, 0x0b, 0x19) }),
        egui::Shape::rect_filled(egui::Rect::from_min_max(band.min, egui::pos2(band.max.x, band.min.y + rr * 0.6)), top, gl(1.0)),
        egui::Shape::Mesh(Arc::new(m)),
        egui::Shape::rect_stroke(rect, cr, Stroke::new(1.0, if strong { EDGE_2 } else { BORDER }), egui::StrokeKind::Inside),
        egui::Shape::line_segment([egui::pos2(rect.left() + rr, rect.top() + 1.0), egui::pos2(rect.right() - rr, rect.top() + 1.0)],
            Stroke::new(1.0, Color32::from_rgba_premultiplied(30, 32, 36, 40))),
    ])
}

/// A glass card around `add`.
fn glass<R>(ui: &mut egui::Ui, margin: Margin, strong: bool, add: impl FnOnce(&mut egui::Ui) -> R) -> egui::InnerResponse<R> {
    let slot = ui.painter().add(egui::Shape::Noop);
    let r = egui::Frame::new().inner_margin(margin).show(ui, add);
    ui.painter().set(slot, glass_shape(r.response.rect, 14, strong));
    r
}

/// A small figure: label above, value in the display face, one line that never wraps.
fn card(ui: &mut egui::Ui, label: &str, value: String, color: Color32) {
    glass(ui, Margin::symmetric(16, 11), false, |ui| {
        ui.set_min_width(ui.available_width());
        ui.spacing_mut().item_spacing.y = 2.0;
        ui.label(RichText::new(label).size(12.5).color(MUTED));
        // shrink the font when the value is wider than the card, so cards never jump between one and two lines
        let w = ui.available_width().max(20.0);
        let mut size = 21.0;
        let wide = |sz: f32| ui.painter().layout_no_wrap(value.clone(), disp(sz), color).size().x;
        while size > 12.0 && wide(size) > w {
            size -= 1.0;
        }
        ui.add(egui::Label::new(RichText::new(value).font(disp(size)).color(color)).wrap_mode(egui::TextWrapMode::Truncate));
    });
}

/// A soft radial glow (ellipse), as a mesh fading from `color` at the centre to nothing at the edge.
fn glow(p: &egui::Painter, center: egui::Pos2, radius: egui::Vec2, color: Color32) {
    let mut m = egui::Mesh::default();
    let n = 64;
    let rings = [(0.0f32, 1.0f32), (0.35, 0.72), (0.65, 0.32), (1.0, 0.0)];
    let fade = |k: f32| Color32::from_rgba_premultiplied((color.r() as f32 * k) as u8, (color.g() as f32 * k) as u8, (color.b() as f32 * k) as u8, (color.a() as f32 * k) as u8);
    for (ri, (r, k)) in rings.iter().enumerate() {
        for i in 0..n {
            let a = i as f32 / n as f32 * std::f32::consts::TAU;
            m.colored_vertex(center + egui::vec2(a.cos() * radius.x * r, a.sin() * radius.y * r), fade(*k));
        }
        if ri > 0 {
            let (b0, b1) = (((ri - 1) * n) as u32, (ri * n) as u32);
            for i in 0..n as u32 {
                let j = (i + 1) % n as u32;
                m.add_triangle(b0 + i, b1 + i, b1 + j);
                m.add_triangle(b0 + i, b1 + j, b0 + j);
            }
        }
    }
    p.add(m);
}

/// The website's backdrop: black glass, cyan and violet light over the top edge, and a faint grid that
/// fades out away from the top.
fn backdrop(ctx: &egui::Context) {
    let rect = ctx.content_rect();
    let p = ctx.layer_painter(egui::LayerId::background());
    p.rect_filled(rect, 0.0, BG);
    glow(&p, egui::pos2(rect.left() + rect.width() * 0.18, rect.top() - 40.0), egui::vec2(620.0, 330.0), Color32::from_rgba_premultiplied(9, 32, 37, 40));
    glow(&p, egui::pos2(rect.left() + rect.width() * 0.88, rect.top() - 50.0), egui::vec2(580.0, 330.0), Color32::from_rgba_premultiplied(20, 15, 42, 44));
    glow(&p, egui::pos2(rect.center().x, rect.bottom() + 120.0), egui::vec2(820.0, 420.0), Color32::from_rgba_premultiplied(3, 9, 18, 18));
    let step = 56.0;
    let fade = |pos: egui::Pos2| {
        let dx = (pos.x - rect.center().x) / 1100.0;
        let dy = (pos.y - rect.top()) / 560.0;
        (1.0 - (dx * dx + dy * dy).sqrt()).clamp(0.0, 1.0)
    };
    let line = |a: egui::Pos2, b: egui::Pos2| {
        let k = fade(a.lerp(b, 0.5)) * 0.11;
        if k > 0.004 {
            let c = Color32::from_rgba_premultiplied((120.0 * k) as u8, (160.0 * k) as u8, (255.0 * k) as u8, (255.0 * k) as u8);
            p.line_segment([a, b], Stroke::new(1.0, c));
        }
    };
    let mut y = rect.top();
    while y < rect.bottom() {
        let mut x = rect.left();
        while x < rect.right() {
            line(egui::pos2(x, y), egui::pos2(x + step, y));
            line(egui::pos2(x, y), egui::pos2(x, y + step));
            x += step;
        }
        y += step;
    }
}

/// A line that runs through the website's beam colours, cyan to blue to violet.
fn beam(t: f32) -> Color32 {
    let (a, b, k) = if t < 0.55 { (ACCENT, Color32::from_rgb(0x5b, 0x8c, 0xff), t / 0.55) } else { (Color32::from_rgb(0x5b, 0x8c, 0xff), VIOLET, (t - 0.55) / 0.45) };
    let mix = |x: u8, y: u8| (x as f32 + (y as f32 - x as f32) * k) as u8;
    Color32::from_rgb(mix(a.r(), b.r()), mix(a.g(), b.g()), mix(a.b(), b.b()))
}

fn usd(v: f64) -> String {
    if v <= 0.0 { "-".into() } else if v >= 1.0 { format!("${v:.2}") } else if v >= 0.01 { format!("${v:.3}") } else if v >= 0.0001 { format!("${v:.4}") } else { "<$0.0001".into() }
}

fn uptime(d: Duration) -> String {
    let s = d.as_secs();
    if s >= 3600 { format!("{}h {:02}m", s / 3600, (s / 60) % 60) } else { format!("{}m {:02}s", s / 60, s % 60) }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        ctx.request_repaint_after(Duration::from_millis(500));
        // measure EU / US latency for the selected coin in the background
        if self.ping_coin != self.s.coin {
            self.ping_coin = self.s.coin.clone();
            let (coin, out, c2) = (self.s.coin.clone(), self.pings.clone(), ctx.clone());
            std::thread::spawn(move || {
                let (e, u) = engine::ping_regions(&coin);
                *out.lock().unwrap() = Some((coin, e, u));
                c2.request_repaint();
            });
        }
        let running = self.running();

        // ---------- header ----------
        backdrop(&ctx);
        let header = egui::Panel::top("header")
            .frame(egui::Frame::new().fill(Color32::from_rgba_premultiplied(2, 4, 10, 184)).inner_margin(Margin::symmetric(20, 12)))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 8.0;
                    ui.add(egui::Image::new((self.logo.id(), egui::vec2(30.0, 30.0))));
                    ui.label(RichText::new("MINERS HAVEN").font(disp(19.0)).color(TEXT).extra_letter_spacing(1.9));
                    ui.label(RichText::new("Miner").font(sb(16.0)).color(ACCENT));
                    ui.add_space(2.0);
                    ui.label(RichText::new(format!("v{}", env!("CARGO_PKG_VERSION"))).size(12.0).color(MUTED));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let (txt, col) = match &self.engine {
                            None if self.switcher.is_some() => {
                                let st = self.switcher.as_ref().unwrap().status.lock().unwrap().phase.clone();
                                let col = if st == "mining" { GREEN } else { WARN };
                                (format!("Profit switching: {st}"), col)
                            }
                            None => ("Stopped".to_string(), MUTED),
                            Some(e) => {
                                let st = e.stats.status.lock().unwrap().clone();
                                let col = if st == "mining" { GREEN } else { WARN };
                                (capitalize(&st), col)
                            }
                        };
                        egui::Frame::new().fill(Color32::from_rgba_premultiplied(5, 9, 22, 200)).stroke(Stroke::new(1.0, EDGE_2)).corner_radius(CornerRadius::same(20))
                            .inner_margin(Margin::symmetric(13, 6))
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    let (r, _) = ui.allocate_exact_size(egui::vec2(8.0, 8.0), egui::Sense::hover());
                                    if col != MUTED {
                                        ui.painter().circle_filled(r.center(), 7.0, col.gamma_multiply(0.18));
                                    }
                                    ui.painter().circle_filled(r.center(), 4.0, col);
                                    ui.label(RichText::new(txt).font(sb(13.0)).color(col));
                                });
                            });
                        if hugepages::is_admin() {
                            ui.add_space(6.0);
                            ui.label(RichText::new("Administrator").size(11.5).color(MUTED));
                        }
                    });
                });
            });

        {
            // the website's light seam under the top bar
            let r = header.response.rect;
            let mut m = egui::Mesh::default();
            let n = 40;
            for i in 0..=n {
                let t = i as f32 / n as f32;
                let edge = (1.0 - ((t - 0.45).abs() / 0.5)).clamp(0.0, 1.0);
                let c = beam(t).gamma_multiply(0.75 * edge);
                let x = r.left() + r.width() * t;
                m.colored_vertex(egui::pos2(x, r.bottom() - 0.5), c);
                m.colored_vertex(egui::pos2(x, r.bottom() + 0.5), c);
                if i > 0 {
                    let k = (2 * i) as u32;
                    m.add_triangle(k - 2, k - 1, k);
                    m.add_triangle(k - 1, k + 1, k);
                }
            }
            ui.painter().add(m);
        }

        // ---------- settings ----------
        egui::Panel::left("settings")
            .exact_size(368.0)
            .resizable(false)
            .frame(egui::Frame::new().fill(Color32::from_rgba_premultiplied(4, 7, 15, 200))
                .stroke(Stroke::new(1.0, BORDER)).inner_margin(Margin { left: 22, right: 12, top: 6, bottom: 16 }))
            .show(ui, |ui| {
                // the start button stays pinned to the bottom; the settings scroll above it
                egui::Panel::bottom("start").frame(egui::Frame::new().inner_margin(Margin { left: 0, right: 8, top: 10, bottom: 0 })).show(ui, |ui| {
                    let (label, fill, fill2, glow_c) = if running {
                        ("Stop mining", STOP_FILL, Color32::from_rgb(0xe1, 0x1d, 0x48), Color32::from_rgba_premultiplied(40, 4, 14, 40))
                    } else {
                        ("Start mining", ACCENT_FILL, FILL_2, Color32::from_rgba_premultiplied(8, 28, 52, 52))
                    };
                    let (rect, resp) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 50.0), egui::Sense::click());
                    let hover = resp.hovered();
                    let p = ui.painter();
                    // the website's button: blue gradient, light top edge, soft glow under it
                    for i in 1..=4 {
                        let g = rect.expand(i as f32 * 2.5).translate(egui::vec2(0.0, 3.0));
                        p.rect_filled(g, CornerRadius::same(12 + i * 2), glow_c.gamma_multiply(if hover { 0.6 } else { 0.4 } / i as f32));
                    }
                    let rr = 11.0;
                    let k = if hover { 1.12 } else { 1.0 };
                    let (c1, c2) = (fill.gamma_multiply(k), fill2.gamma_multiply(k));
                    // rounded ends in the end colours, the gradient in between
                    p.rect_filled(egui::Rect::from_min_max(rect.min, egui::pos2(rect.left() + 2.0 * rr, rect.bottom())),
                        CornerRadius { nw: 11, sw: 11, ne: 0, se: 0 }, c1);
                    p.rect_filled(egui::Rect::from_min_max(egui::pos2(rect.right() - 2.0 * rr, rect.top()), rect.max),
                        CornerRadius { nw: 0, sw: 0, ne: 11, se: 11 }, c2);
                    let mut m = egui::Mesh::default();
                    let (x0, x1) = (rect.left() + rr, rect.right() - rr);
                    m.colored_vertex(egui::pos2(x0, rect.top()), c1);
                    m.colored_vertex(egui::pos2(x0, rect.bottom()), c1);
                    m.colored_vertex(egui::pos2(x1, rect.top()), c2);
                    m.colored_vertex(egui::pos2(x1, rect.bottom()), c2);
                    m.add_triangle(0, 1, 2);
                    m.add_triangle(1, 3, 2);
                    p.add(m);
                    p.line_segment([egui::pos2(rect.left() + 10.0, rect.top() + 1.0), egui::pos2(rect.right() - 10.0, rect.top() + 1.0)],
                        Stroke::new(1.0, Color32::from_rgba_premultiplied(60, 70, 80, 90)));
                    p.text(rect.center(), egui::Align2::CENTER_CENTER, label, disp(16.5), Color32::WHITE);
                    if resp.on_hover_cursor(egui::CursorIcon::PointingHand).clicked() {
                        if running { self.stop() } else { self.start() }
                    }
                    if let Some(e) = &self.error {
                        ui.label(RichText::new(e).color(RED));
                    }
                    let wallet = self.s.wallet().trim();
                    if !wallet.is_empty() && !self.s.other() && !self.s.switching() {
                        let url = format!("{SITE}/#/miner/{}/{}", self.s.pool_id(), wallet);
                        ui.vertical_centered(|ui| {
                            if ui.link(RichText::new("View my stats on theminershaven.org").size(13.0).color(ACCENT)).clicked() {
                                ctx.open_url(egui::OpenUrl::new_tab(url));
                            }
                        });
                    }
                });
                egui::CentralPanel::default().frame(egui::Frame::new()).show(ui, |ui| {
                    egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                        // keep the content clear of the scroll bar
                        ui.set_width(ui.available_width() - 10.0);
                        ui.add_enabled_ui(!running, |ui| self.settings_ui(ui));
                        ui.add_space(8.0);
                    });
                });
            });

        // ---------- dashboard ----------
        egui::CentralPanel::default()
            .frame(egui::Frame::new().inner_margin(Margin::same(20)))
            .show(ui, |ui| if self.switcher.is_some() { self.switch_dashboard_ui(ui) } else { self.dashboard_ui(ui) });
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.stop();
        self.s.save();
    }
}

fn capitalize(s: &str) -> String {
    let mut c = s.chars();
    match c.next() {
        Some(f) => f.to_uppercase().collect::<String>() + c.as_str(),
        None => String::new(),
    }
}

impl App {
    fn settings_ui(&mut self, ui: &mut egui::Ui) {
        section(ui, "Pool");
        segmented(ui, &mut self.s.pool_mode, &[("mh".to_string(), "Miners Haven".to_string(), true), ("other".to_string(), "Other pool".to_string(), true)], 28.0);

        if self.s.other() {
            self.other_pool_ui(ui);
        } else {
            section(ui, "What to mine");
            segmented(ui, &mut self.s.switch, &[(false, "One coin".to_string(), true), (true, "Profit switch".to_string(), true)], 28.0);
            if self.s.switch {
                self.switch_ui(ui);
            } else {
                self.our_pool_ui(ui);
            }
        }

        if self.s.switching() {
            self.switch_devices_ui(ui);
            return;
        }

        let algo = self.s.algo();
        // the cards this algorithm can use
        let cards: Vec<_> = self.gpus.iter().filter(|g| algo != engine::Algo::Pearl || self.pearl_cards.contains(&g.index)).cloned().collect();
        let ticked = |sel: &Vec<usize>, i: usize| sel.is_empty() || (sel.contains(&i) && *sel != vec![usize::MAX]);
        // Pearl on a card keys its work on a few processor threads of its own
        let pearl_on_card = algo == engine::Algo::Pearl && cards.iter().any(|g| ticked(&self.s.gpus, g.index));
        if !algo.gpu() && !pearl_on_card {
            let min = if algo.gpu_capable() && !cards.is_empty() { 0 } else { 1 };
            self.s.threads = self.s.threads.max(min);
            section(ui, &format!("Processor threads  ({} available)", self.cores));
            ui.spacing_mut().slider_width = ui.available_width() - 56.0;
            ui.add(egui::Slider::new(&mut self.s.threads, min..=self.cores));
            if min == 0 {
                hint(ui, "Your graphics card does most of the work; 0 leaves the processor free.");
            }
        }
        if algo.gpu_capable() {
            section(ui, "Graphics cards");
            if algo == engine::Algo::Pearl {
                if cards.is_empty() {
                    ui.label(RichText::new("No NVIDIA RTX card found (30 series or newer) - Pearl will run on the processor, which is slow.").color(WARN));
                } else if pearl_on_card {
                    hint(ui, "The card does the work; a few processor threads prepare it.");
                }
            } else if cards.is_empty() {
                ui.label(RichText::new("No OpenCL GPU found - install the latest NVIDIA or AMD driver.").color(WARN));
            }
            for g in cards.clone() {
                let mut on = ticked(&self.s.gpus, g.index);
                if ui.checkbox(&mut on, format!("GPU{}  {}  ({:.0} GB)", g.index, g.name, g.memory as f64 / 1073741824.0)).changed() {
                    let mut sel: Vec<usize> = if self.s.gpus.is_empty() { self.gpus.iter().map(|x| x.index).collect() } else { self.s.gpus.clone() };
                    sel.retain(|x| *x != usize::MAX);
                    if on { if !sel.contains(&g.index) { sel.push(g.index); } } else { sel.retain(|x| *x != g.index); }
                    sel.sort();
                    // all selected is stored as "all", so new cards get used too
                    self.s.gpus = if sel.len() == self.gpus.len() { vec![] } else if sel.is_empty() { vec![usize::MAX] } else { sel };
                }
            }
        }

        ui.add_space(10.0);
        ui.checkbox(&mut self.s.start_on_open, "Start mining when the app opens");
        let large = !self.s.other();
        let light = matches!(algo, engine::Algo::RandomX | engine::Algo::RandomNorth | engine::Algo::RandomXScash | engine::Algo::EpicRandomX | engine::Algo::EpicBoth | engine::Algo::RxQ512);
        if large || light {
            egui::CollapsingHeader::new(RichText::new("Advanced").color(SOFT))
                .default_open(self.s.large || self.s.light)
                .show(ui, |ui| {
                    if large {
                        ui.checkbox(&mut self.s.large, "Large rig / rental port (higher start difficulty)");
                    }
                    if light {
                        ui.checkbox(&mut self.s.light, "Light mode: 256 MB RAM instead of 2 GB (much slower)");
                    }
                });
        }
    }

    /// Miners Haven: pick a coin and everything else is filled in.
    fn our_pool_ui(&mut self, ui: &mut egui::Ui) {
        section(ui, "Coin");
        let cur = self.s.coin();
        let icons = &self.icons;
        let icon = |id: &str| icons.get(icon_key(id)).map(|t| t.id());
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 10.0;
            if let Some(t) = icon(cur.id) {
                ui.add(egui::Image::new((t, egui::vec2(34.0, 34.0))));
            }
            let mut job = egui::text::LayoutJob::default();
            job.append(cur.symbol, 0.0, egui::TextFormat::simple(disp(15.0), TEXT));
            if !cur.name.eq_ignore_ascii_case(cur.symbol) {
                job.append(&format!("   {}", cur.name), 0.0, egui::TextFormat::simple(FontId::proportional(13.5), SOFT));
            }
            egui::ComboBox::from_id_salt("coin")
                .selected_text(job)
                .width(ui.available_width())
                .height(520.0)
                .show_ui(ui, |ui| {
                    ui.spacing_mut().item_spacing.y = 2.0;
                    for c in engine::COINS.iter().filter(|c| c.mh) {
                        let tag = if c.algo.gpu() { "GPU" } else if c.algo.gpu_capable() { "GPU + CPU" } else { "CPU" };
                        ui.horizontal(|ui| {
                            if let Some(t) = icon(c.id) {
                                ui.add(egui::Image::new((t, egui::vec2(22.0, 22.0))));
                            }
                            let mut job = egui::text::LayoutJob::default();
                            job.append(c.symbol, 0.0, egui::TextFormat::simple(disp(14.0), TEXT));
                            let name = if c.name.eq_ignore_ascii_case(c.symbol) { String::new() } else { format!("  {}", c.name) };
                            job.append(&format!("{name}   "), 0.0, egui::TextFormat::simple(FontId::proportional(13.5), SOFT));
                            job.append(&format!("{} · {tag}", c.algo.name()), 0.0, egui::TextFormat::simple(FontId::proportional(12.0), MUTED));
                            if ui.add(egui::Button::selectable(self.s.coin == c.id, job).min_size(egui::vec2(0.0, 28.0))).clicked() {
                                self.s.coin = c.id.into();
                            }
                        });
                    }
                });
        });
        let c = self.s.coin();
        let on = if c.algo.gpu() { "graphics card" } else if c.algo.gpu_capable() { "graphics card and processor" } else { "processor" };
        hint(ui, &format!("{}, mined on your {on}", c.algo.name()));

        section(ui, "Location");
        let pings = self.pings.lock().unwrap().clone().filter(|p| p.0 == c.id);
        let ms = |v: Option<u32>| v.map(|x| format!("{x} ms")).unwrap_or_else(|| if pings.is_some() { "offline".into() } else { "...".into() });
        let (pe, pu) = pings.as_ref().map(|p| (p.1, p.2)).unwrap_or((None, None));
        if self.s.region == "us" && !c.us {
            self.s.region = "eu".into();
        }
        segmented(ui, &mut self.s.region, &[
            ("auto".to_string(), "Auto\nfastest".to_string(), true),
            ("us".to_string(), format!("US\n{}", if c.us { ms(pu) } else { "n/a".into() }), c.us),
            ("eu".to_string(), format!("EU\n{}", ms(pe)), true),
        ], 38.0);
        if !c.us {
            hint(ui, &format!("{} runs on the EU server only.", c.symbol));
        }

        section(ui, "Payout");
        segmented(ui, &mut self.s.solo, &[(false, "PPLNS".to_string(), true), (true, "Solo".to_string(), true)], 28.0);
        hint(ui, if self.s.solo { "You keep the whole block when you find one." } else { "Steady payouts, shared with the other miners." });

        section(ui, &format!("Your {} wallet address", self.s.coin().symbol));
        ui.add(egui::TextEdit::multiline(self.s.wallet_mut()).desired_rows(2).desired_width(f32::INFINITY).margin(Margin::symmetric(10, 8))
            .hint_text(RichText::new("Paste the address the pool should pay").color(PLACEHOLDER)));

        section(ui, "Worker name");
        input(ui, &mut self.s.worker, "rig1");
    }

    /// Profit switching: payout addresses for the coins to switch between, and how to split the computer.
    fn switch_ui(&mut self, ui: &mut egui::Ui) {
        hint(ui, "Mines whichever coin pays the most on your hardware, checking prices every 5 minutes.");

        section(ui, "Switch");
        segmented(ui, &mut self.s.switch_mode, &[
            ("devices".to_string(), "Each device\non its own".to_string(), true),
            ("rig".to_string(), "Whole rig\none coin".to_string(), true),
        ], 42.0);
        hint(ui, if self.s.switch_mode == "rig" {
            "The whole computer mines one coin at a time."
        } else {
            "The processor and every graphics card pick their own best coin."
        });

        section(ui, "Payout addresses");
        hint(ui, "Only coins with an address are mined. Leave a coin empty to skip it.");
        let profit = self.profit.lock().unwrap().clone();
        for c in engine::COINS.iter().filter(|c| c.mh) {
            let tag = if c.algo.gpu() || c.algo.gpu_capable() { "GPU" } else { "CPU" };
            let name = if c.name.eq_ignore_ascii_case(c.symbol) { String::new() } else { format!("  ·  {}", c.name) };
            ui.add_space(2.0);
            ui.horizontal(|ui| {
                ui.label(RichText::new(format!("{}{name}  ({tag})", c.symbol)).size(12.0).color(SOFT));
                if let Some(why) = profit.as_ref().and_then(|p| p.get(c.id)).and_then(|p| p.excluded.clone()) {
                    ui.label(RichText::new(format!("- {why}, skipped for now")).size(11.0).color(MUTED));
                }
            });
            let w = self.s.wallets.entry(c.id.to_string()).or_default();
            input(ui, w, "address (optional)");
        }

        section(ui, "Exchange account (optional)");
        input(ui, &mut self.s.exchange, "btc:bc1q...");
        hint(ui, "Paid in another coin through ChangeNOW, on the pools that support it, for coins without an address above.");

        section(ui, "Location");
        segmented(ui, &mut self.s.region, &[
            ("auto".to_string(), "Auto".to_string(), true),
            ("us".to_string(), "US".to_string(), true),
            ("eu".to_string(), "EU".to_string(), true),
        ], 30.0);

        section(ui, "Payout");
        segmented(ui, &mut self.s.solo, &[(false, "PPLNS".to_string(), true), (true, "SOLO".to_string(), true)], 30.0);

        section(ui, "Worker name");
        input(ui, &mut self.s.worker, "rig1");
    }

    /// Processor threads and cards for profit switching.
    fn switch_devices_ui(&mut self, ui: &mut egui::Ui) {
        section(ui, &format!("Processor threads  ({} available)", self.cores));
        ui.spacing_mut().slider_width = ui.available_width() - 56.0;
        ui.add(egui::Slider::new(&mut self.s.threads, 0..=self.cores));
        hint(ui, "0 leaves the processor out.");
        section(ui, "Graphics cards");
        if self.gpus.is_empty() {
            ui.label(RichText::new("No OpenCL GPU found - only processor coins will be mined.").color(WARN));
        }
        let ticked = |sel: &Vec<usize>, i: usize| sel.is_empty() || (sel.contains(&i) && *sel != vec![usize::MAX]);
        for g in self.gpus.clone() {
            let mut on = ticked(&self.s.gpus, g.index);
            if ui.checkbox(&mut on, format!("GPU{}  {}  ({:.0} GB)", g.index, g.name, g.memory as f64 / 1073741824.0)).changed() {
                let mut sel: Vec<usize> = if self.s.gpus.is_empty() { self.gpus.iter().map(|x| x.index).collect() } else { self.s.gpus.clone() };
                sel.retain(|x| *x != usize::MAX);
                if on { if !sel.contains(&g.index) { sel.push(g.index); } } else { sel.retain(|x| *x != g.index); }
                sel.sort();
                self.s.gpus = if sel.len() == self.gpus.len() { vec![] } else if sel.is_empty() { vec![usize::MAX] } else { sel };
            }
        }
        ui.add_space(10.0);
        ui.checkbox(&mut self.s.start_on_open, "Start mining when the app opens");
        egui::CollapsingHeader::new(RichText::new("Advanced").color(SOFT))
            .default_open(self.s.large || self.s.light)
            .show(ui, |ui| {
                ui.checkbox(&mut self.s.large, "Large rig / rental ports (higher start difficulty)");
                ui.checkbox(&mut self.s.light, "Light mode for RandomX coins: 256 MB RAM instead of 2 GB (much slower)");
            });
    }

    /// While profit switching: what each part of the computer mines and earns.
    fn switch_dashboard_ui(&mut self, ui: &mut egui::Ui) {
        let st = self.switcher.as_ref().map(|s| s.status.lock().unwrap().clone()).unwrap_or_default();
        let total: f64 = st.slots.iter().map(|s| s.usd_day).sum();
        let (acc, rej) = st.slots.iter().filter_map(|s| s.stats.as_ref())
            .fold((0, 0), |a, s| (a.0 + s.accepted.load(Ordering::Relaxed), a.1 + s.rejected.load(Ordering::Relaxed)));
        let coins: Vec<String> = st.slots.iter().filter(|s| !s.symbol.is_empty()).map(|s| s.symbol.clone()).collect();
        let mut uniq = coins.clone();
        uniq.dedup();
        ui.spacing_mut().item_spacing = egui::vec2(12.0, 12.0);
        ui.columns(4, |c| {
            card(&mut c[0], "Earning (est.)", if total > 0.0 { format!("{} /day", usd(total)) } else { "-".into() }, ACCENT);
            card(&mut c[1], "Accepted", acc.to_string(), GREEN);
            card(&mut c[2], "Rejected", rej.to_string(), if rej > 0 { RED } else { TEXT });
            card(&mut c[3], "Mining", if uniq.is_empty() { st.phase.clone() } else { uniq.join(" + ") }, TEXT);
        });
        glass(ui, Margin::symmetric(18, 14), true, |ui| {
                ui.set_min_width(ui.available_width());
                ui.label(RichText::new("Profit switching").font(disp(17.0)).color(TEXT));
                if st.slots.is_empty() {
                    ui.label(RichText::new(capitalize(&st.phase)).color(SOFT));
                }
                egui::Grid::new("slots").num_columns(5).spacing(egui::vec2(18.0, 6.0)).show(ui, |ui| {
                    for h in ["Device", "Mining", "Hashrate", "Earning /day", "Next best"] {
                        ui.label(RichText::new(h).size(11.5).color(MUTED));
                    }
                    ui.end_row();
                    for s in &st.slots {
                        let rate = s.stats.as_ref().map(|x| *x.hashrate.lock().unwrap()).unwrap_or(0.0);
                        let next = s.table.iter().find(|x| x.0 != s.symbol).map(|x| format!("{} {}", x.0, usd(x.1))).unwrap_or_else(|| "-".into());
                        ui.label(RichText::new(capitalize(&s.name)).font(sb(13.5)).color(TEXT));
                        ui.label(RichText::new(if s.symbol.is_empty() { "-".to_string() } else { s.symbol.clone() }).font(disp(14.0)).color(ACCENT));
                        ui.label(RichText::new(hr(rate)).monospace().color(SOFT));
                        ui.label(RichText::new(usd(s.usd_day)).monospace().color(GREEN));
                        ui.label(RichText::new(next).size(12.0).color(MUTED));
                        ui.end_row();
                    }
                });
                if let Some(t) = st.last_check {
                    let left = switcher::CHECK_EVERY.saturating_sub(t.elapsed());
                    ui.add_space(4.0);
                    ui.label(RichText::new(format!("Next price check in {}:{:02}. Switches when another coin pays 5% more and the current one has run 10 minutes.",
                        left.as_secs() / 60, left.as_secs() % 60)).size(11.5).color(MUTED));
                }
            });
        glass(ui, Margin::symmetric(18, 12), false, |ui| {
                ui.set_min_width(ui.available_width());
                ui.set_min_height(ui.available_height());
                ui.label(RichText::new("Activity").font(sb(13.0)).color(SOFT));
                egui::ScrollArea::vertical().stick_to_bottom(true).auto_shrink([false, false]).show(ui, |ui| {
                    let logs = self.logs.lock().unwrap();
                    for l in logs.iter() {
                        let col = if l.contains("accepted") { GREEN } else if l.contains("rejected") || l.contains("lost") || l.contains("could not") {
                            RED
                        } else if l.contains("switching") || l.contains("benchmark") { ACCENT } else { SOFT };
                        ui.label(RichText::new(l).monospace().size(12.0).color(col));
                    }
                });
            });
    }

    /// Any other pool: only what the pool asks for.
    fn other_pool_ui(&mut self, ui: &mut egui::Ui) {
        section(ui, "Algorithm");
        let current = ALGOS.iter().find(|a| a.0 == self.s.other_algo).unwrap_or(&ALGOS[0]);
        egui::ComboBox::from_id_salt("algo")
            .selected_text(RichText::new(current.2).font(sb(13.5)))
            .width(ui.available_width())
            .show_ui(ui, |ui| {
                for (id, _, label) in ALGOS {
                    if ui.selectable_label(self.s.other_algo == id, label).clicked() {
                        self.s.other_algo = id.into();
                    }
                }
            });

        section(ui, "Pool address");
        input(ui, &mut self.s.other_pool, "host:port");
        hint(ui, "For SSL ports use stratum+ssl://host:port. Add backups with commas.");

        section(ui, "Wallet address or username");
        input(ui, &mut self.s.other_user, "as the pool asks for it, e.g. wallet.rig1");

        section(ui, "Password");
        input(ui, &mut self.s.other_pass, "x");

        ui.add_space(4.0);
        ui.label(RichText::new(format!("Dev fee on other pools: {}% of mining time. No fee on Miners Haven.", mhminer::fee::FEE_PERCENT))
            .size(11.5).color(MUTED));
    }

    fn dashboard_ui(&mut self, ui: &mut egui::Ui) {
        // huge pages notice
        if matches!(self.hp, Status::NeedsAdmin | Status::GrantedSignOutNeeded | Status::Failed) {
            egui::Frame::new()
                .fill(Color32::from_rgba_premultiplied(36, 24, 2, 150))
                .stroke(Stroke::new(1.0, Color32::from_rgb(0x6b, 0x4a, 0x0b)))
                .corner_radius(CornerRadius::same(12))
                .inner_margin(Margin::symmetric(14, 10))
                .show(ui, |ui| {
                    ui.set_min_width(ui.available_width());
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("⚡").size(18.0).color(WARN));
                        ui.label(RichText::new(capitalize(self.hp.describe())).color(WARN));
                        if self.hp == Status::NeedsAdmin && cfg!(windows) {
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if ui.button(RichText::new("Restart as administrator").strong()).clicked() {
                                    let was_running = self.running();
                                    self.s.save();
                                    if hugepages::relaunch_as_admin(if was_running { "--autostart" } else { "" }) {
                                        self.stop();
                                        ui.ctx().send_viewport_cmd(egui::ViewportCommand::Close);
                                    } else {
                                        self.log("restart as administrator was cancelled");
                                    }
                                }
                            });
                        }
                    });
                });
            ui.add_space(10.0);
        }

        let (rate, acc, rej, diff, height, up, conn, pool, huge) = match &self.engine {
            Some(e) => {
                let s = &e.stats;
                (*s.hashrate.lock().unwrap(), s.accepted.load(Ordering::Relaxed), s.rejected.load(Ordering::Relaxed),
                 s.difficulty.load(Ordering::Relaxed), s.height.load(Ordering::Relaxed), s.started.elapsed(),
                 s.connected.load(Ordering::Relaxed), s.pool.lock().unwrap().clone(), s.huge_pages.load(Ordering::Relaxed))
            }
            None => (0.0, 0, 0, 0, 0, Duration::ZERO, false, String::new(), false),
        };
        let dash = |v: u64| if v == 0 { "-".to_string() } else { v.to_string() };
        let (diff_text, devices) = match &self.engine {
            Some(e) => (e.stats.diff_text.lock().unwrap().clone(), e.stats.devices.lock().unwrap().clone()),
            None => (String::new(), vec![]),
        };
        let gpu_coin = self.s.algo().gpu() || (self.s.algo().gpu_capable() && !devices.is_empty());

        let running = self.running();
        let coin = self.s.coin();
        ui.spacing_mut().item_spacing = egui::vec2(12.0, 12.0);

        // ---- the hashrate panel ----
        glass(ui, Margin::symmetric(22, 18), true, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 12.0;
                if !self.s.other() {
                    if let Some(t) = self.icons.get(icon_key(coin.id)) {
                        ui.add(egui::Image::new((t.id(), egui::vec2(42.0, 42.0))));
                    }
                }
                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 1.0;
                    let (title, sub) = if self.s.other() {
                        (self.s.algo().name().to_string(), "Other pool".to_string())
                    } else {
                        let name = if coin.name.eq_ignore_ascii_case(coin.symbol) { coin.symbol.to_string() } else { format!("{}  {}", coin.symbol, coin.name) };
                        (name, format!("{}  ·  {}", coin.algo.name(), if self.s.solo { "Solo" } else { "PPLNS" }))
                    };
                    ui.label(RichText::new(title).font(disp(19.0)).color(TEXT));
                    let line = if conn { format!("{sub}  ·  {pool}") } else if running { format!("{sub}  ·  connecting...") } else { sub };
                    ui.label(RichText::new(line).size(13.0).color(if conn { SOFT } else { MUTED }));
                });
            });
            ui.add_space(6.0);
            let text = hr(rate);
            let (num, unit) = text.rsplit_once(' ').map(|(a, b)| (a.to_string(), b.to_string())).unwrap_or((text.clone(), String::new()));
            let live = running && rate > 0.0;
            // drawn directly, so the big number and the two counters never squeeze each other
            let (row, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 66.0), egui::Sense::hover());
            let p = ui.painter();
            let big = p.layout_no_wrap(num, disp(56.0), if live { TEXT } else { MUTED });
            let base = row.bottom() - 4.0;
            let bw = big.size().x;
            p.galley(egui::pos2(row.left() - 2.0, base - big.size().y + 6.0), big, TEXT);
            p.text(egui::pos2(row.left() + bw + 6.0, base - 4.0), egui::Align2::LEFT_BOTTOM, unit, disp(22.0), if live { ACCENT } else { MUTED });
            let mut x = row.right();
            for (label, v, col) in [("Rejected", rej, if rej > 0 { RED } else { SOFT }), ("Accepted", acc, if acc > 0 { GREEN } else { SOFT })] {
                let g = p.layout_no_wrap(v.to_string(), disp(30.0), col);
                let lw = p.layout_no_wrap(label.to_string(), FontId::proportional(12.5), MUTED).size().x;
                let w = g.size().x.max(lw);
                p.text(egui::pos2(x - w, base - 36.0), egui::Align2::LEFT_BOTTOM, label, FontId::proportional(12.5), MUTED);
                p.galley(egui::pos2(x - w, base - g.size().y + 4.0), g, col);
                x -= w + 36.0;
            }
            ui.add_space(6.0);

            // chart: the last 30 minutes in the website's beam colours
            let (rect, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 132.0), egui::Sense::hover());
            let p = ui.painter_at(rect.expand(4.0));
            for i in 0..=3 {
                let y = rect.top() + rect.height() * i as f32 / 3.0;
                p.line_segment([egui::pos2(rect.left(), y), egui::pos2(rect.right(), y)], Stroke::new(1.0, if i == 3 { EDGE_2 } else { BORDER }));
            }
            let hist: Vec<f64> = match &self.engine {
                Some(e) => e.stats.history.lock().unwrap().iter().copied().chain(std::iter::once(rate)).collect(),
                None => vec![],
            };
            if hist.len() >= 2 {
                let max = hist.iter().cloned().fold(1.0, f64::max) * 1.18;
                let n = 360.0f32;
                let pts: Vec<egui::Pos2> = hist.iter().enumerate().map(|(i, v)| {
                    let x = rect.right() - (hist.len() - 1 - i) as f32 / n * rect.width();
                    let y = rect.bottom() - (*v / max) as f32 * rect.height();
                    egui::pos2(x.max(rect.left()), y)
                }).collect();
                // the colour runs cyan to violet along the line itself, however much of the chart it covers
                let (x0, x1) = (pts[0].x, pts.last().unwrap().x);
                let tcol = |x: f32| beam(((x - x0) / (x1 - x0).max(1.0)).clamp(0.0, 1.0));
                // light falling from the line to the floor
                let mut m = egui::Mesh::default();
                for (i, q) in pts.iter().enumerate() {
                    let c = tcol(q.x);
                    m.colored_vertex(*q, Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), 46));
                    m.colored_vertex(egui::pos2(q.x, rect.bottom()), Color32::TRANSPARENT);
                    if i > 0 {
                        let k = (2 * i) as u32;
                        m.add_triangle(k - 2, k - 1, k);
                        m.add_triangle(k - 1, k + 1, k);
                    }
                }
                p.add(m);
                for w in pts.windows(2) {
                    let c = tcol(w[1].x);
                    p.line_segment([w[0], w[1]], Stroke::new(6.0, Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), 28)));
                }
                for w in pts.windows(2) {
                    p.line_segment([w[0], w[1]], Stroke::new(2.2, tcol(w[1].x)));
                }
                let last = *pts.last().unwrap();
                p.circle_filled(last, 7.0, tcol(last.x).gamma_multiply(0.25));
                p.circle_filled(last, 3.5, tcol(last.x));
                p.text(rect.left_top() + egui::vec2(2.0, 3.0), egui::Align2::LEFT_TOP, hr(max / 1.18), FontId::proportional(11.5), MUTED);
                p.text(rect.left_bottom() + egui::vec2(2.0, -3.0), egui::Align2::LEFT_BOTTOM, "30 min ago", FontId::proportional(11.5), MUTED);
                p.text(rect.right_bottom() + egui::vec2(-2.0, -3.0), egui::Align2::RIGHT_BOTTOM, "now", FontId::proportional(11.5), MUTED);
            } else {
                p.text(rect.center(), egui::Align2::CENTER_CENTER,
                    if running { "Collecting the first numbers..." } else { "Press Start mining to see your hashrate here" },
                    FontId::proportional(14.0), MUTED);
            }
            if !devices.is_empty() {
                ui.add_space(4.0);
                for d in &devices {
                    ui.label(RichText::new(d).monospace().size(12.0).color(SOFT));
                }
            }
        });

        // ---- the smaller figures ----
        let temp_col = |t: u64, warm: u64, hot: u64| if t == 0 { MUTED } else if t >= hot { RED } else if t >= warm { WARN } else { GREEN };
        let temp_text = |t: u64| if t == 0 { "-".to_string() } else { format!("{t}°C") };
        let (cpu_t, gpu_t) = match &self.engine {
            Some(e) => (e.stats.cpu_temp.load(Ordering::Relaxed), e.stats.gpu_temp.load(Ordering::Relaxed)),
            None => (0, 0),
        };
        ui.columns(4, |c| {
            card(&mut c[0], "Share difficulty", if diff_text.is_empty() { dash(diff) } else { diff_text.clone() }, TEXT);
            card(&mut c[1], "Block height", dash(height), TEXT);
            card(&mut c[2], "Uptime", if running { uptime(up) } else { "-".into() }, TEXT);
            if gpu_coin {
                card(&mut c[3], "Graphics card", temp_text(gpu_t), temp_col(gpu_t, 75, 85));
            } else if cpu_t > 0 || !running {
                card(&mut c[3], "Processor", temp_text(cpu_t), temp_col(cpu_t, 80, 90));
            } else {
                card(&mut c[3], "Huge pages", if huge { "On".into() } else { "Off".into() }, if huge { GREEN } else { MUTED });
            }
        });

        // ---- activity ----
        glass(ui, Margin::symmetric(18, 12), false, |ui| {
            ui.set_min_width(ui.available_width());
            ui.set_min_height(ui.available_height());
            ui.label(RichText::new("Activity").font(sb(13.0)).color(SOFT));
            egui::ScrollArea::vertical().stick_to_bottom(true).auto_shrink([false, false]).show(ui, |ui| {
                ui.spacing_mut().item_spacing.y = 3.0;
                let logs = self.logs.lock().unwrap();
                for l in logs.iter() {
                    let col = if l.contains("accepted") { GREEN } else if l.contains("rejected") || l.contains("lost") || l.contains("could not") {
                        RED
                    } else if l.contains("huge pages") || l.contains("DAG") || l.contains("epoch") { WARN } else { SOFT };
                    ui.label(RichText::new(l).monospace().size(12.0).color(col));
                }
            });
        });
    }
}

fn main() -> eframe::Result {
    let icon = egui::IconData { rgba: include_bytes!("../assets/icon-64.rgba").to_vec(), width: 64, height: 64 };
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Miners Haven Miner")
            .with_inner_size([1200.0, 820.0])
            .with_min_inner_size([1000.0, 680.0])
            .with_icon(Arc::new(icon)),
        ..Default::default()
    };
    eframe::run_native("Miners Haven Miner", options, Box::new(|cc| Ok(Box::new(App::new(cc)))))
}
