//! Developer fee. Mining on a Miners Haven pool is free. On any other pool the miner spends
//! `FEE_PERCENT` of its time mining for the developer: on the same pool and coin when we have a
//! wallet for that coin, otherwise on the Miners Haven pool for the same algorithm.

use crate::engine::{Algo, Config, HOST_EU, HOST_US, Log, Stats, coin};
use crate::stratum::parse_pool;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::Duration;

pub const FEE_PERCENT: f64 = 1.5;
/// One fee slice per cycle.
const CYCLE_SECS: u64 = 100 * 60;
const FEE_SECS: u64 = (CYCLE_SECS as f64 * FEE_PERCENT / 100.0) as u64;
/// Mining time before the first fee slice.
const FIRST_AFTER_SECS: u64 = 15 * 60;

const QRL: &str = "Q01060085ef725491a30a63cdd9d3ae52cc11ef7f35dc8721779b7b4ce785b308986290edb56f5b";
const QTC: &str = "qzqBDrirxC9y8AmPUx8CreWKhJ8mT8EGxYV7b4APHZBx138dk";
const ABRS: &str = "APL5jSXm4vZdTfRaWK8KcNdMkeu6PCZvRm";
const FPOW: &str = "FseVxFXB47UwCgH3gPdxGTNqmC9qsBYdzC";
const RVN: &str = "RPNk54Fk17yCCgL29LUAxU2Fu4GUE3mPTb";
const FIRO: &str = "aJeARzGqsmjL6v7vCcwkE9CXd5EqGxBnV1";
/// the Miners Haven Evrmore pool's own wallet
const EVR: &str = "EV9tvWhsi8xBJMdGJ2SRrz7cRuP1U15TJF";
const PRL: &str = "prl1p452xtmqawkthddjpz55jdadkzykqf7pnlfwtwpcxdjmvuvd869hqcweyld";
const DGB: &str = "DGiCzYeifUgssFvYrqCeB837F8qnNWinwJ";
const ERG: &str = "9fUPRxJEzXGsNQDjT95NU9P2EZf4PXE3xFsE2SAzydMsKGKD6iM";
const NORTH: &str = "north1za3mvf9qjy27xcw6u20vg0e60akt7g7xcmyh5p2ge6q936dv3mezqey0s07";
/// Scash: an address in the Miners Haven Scash pool wallet
const SCASH: &str = "scash1qgqml5zpxeyrxeq5xqu9cgtx4qylzqyazacqte7";
/// Ycash: the miner fee address in the Miners Haven Ycash pool wallet
const YEC: &str = "s1Y1RKCDg5oUB1AFW6nFqcXVbYJNo7VaXXG";
const XBTC: &str = "15X1HLqR3b5YJSRGmPf2XdmDezi63mFzDn";
/// Verus: the Miners Haven VRSC pool wallet
pub(crate) const VRSC: &str = "RLQRnyRXCLF1yRJPjsCjLduNrcskU9LKFF";
/// BitcoinIII: the Miners Haven BC3 pool wallet
const BC3: &str = "bc1q00rnjdyeq5295x6uql5clnwd9ynck4m43724et";
/// ExchangeCoin: the Miners Haven EXCC pool wallet
const EXCC: &str = "22u3GQowUoyUQAA23TxucCkuhHDdkFVZqbA9";
/// Mercatura: the Miners Haven MCA pool wallet
const MCA: &str = "mca1zxu5nak8rkgl5g8yu7wu5fss2l2aj6d3xgq56kwfzmmvnuze3l49q29ex5w";
/// Qubitcoin: the Miners Haven Qubitcoin pool wallet
const QBTC: &str = "bc1qnjfh0mr8qhwnqzxehnq3mxyjhdr2v6a32fhply";
/// Ethereum Classic: the Miners Haven ETC pool wallet
const ETC: &str = "0xDF887190A220473Ea425a7C43dBbB0557FcDA87f";
/// Nember: the Miners Haven NEMB pool wallet
const NEMB: &str = "NZGZtgdqESPGQUVB3y46gEtifuHgkRth8u";
/// Q512: the Miners Haven Q512 pool wallet
const Q512: &str = "q51qyqsr582vlmf533j0nwdh2kvxcvdtf3f7uv5mqm08ge3ncfyvqe4ja49ze8jak";
const ZANO: &str = "ZxC6oSspTSvh3LGMwKwSwjcrrMokfK1UwHyW9N2tBM9V7ynwYJ28aeJgdNUjUmeRfFQSWtVGPiyuKd7e9vzQJBiv2sgivyeeb";

/// Where to connect and who to log in as.
#[derive(Clone, Debug, PartialEq)]
pub struct Dest {
    pub pools: Vec<String>,
    pub login: String,
    pub pass: String,
}

/// The destination the pool connection should be using right now. The connection re-reads it
/// (and reconnects) whenever `generation` changes.
pub struct Route {
    user: Dest,
    fee: Option<Dest>,
    on_fee: AtomicBool,
    generation: AtomicU64,
    current: RwLock<Dest>,
}

impl Route {
    pub fn new(cfg: &Config) -> Arc<Route> {
        let user = Dest { pools: cfg.pools.clone(), login: cfg.login.clone(), pass: cfg.pass.clone() };
        Arc::new(Route { fee: plan(cfg), on_fee: AtomicBool::new(false), generation: AtomicU64::new(0), current: RwLock::new(user.clone()), user })
    }

    pub fn generation(&self) -> u64 {
        self.generation.load(Ordering::SeqCst)
    }

    pub fn current(&self) -> (u64, Dest) {
        let d = self.current.read().unwrap().clone();
        (self.generation(), d)
    }

    pub fn has_fee(&self) -> bool {
        self.fee.is_some()
    }

    fn switch(&self, fee: bool) {
        let d = if fee { self.fee.clone().unwrap_or_else(|| self.user.clone()) } else { self.user.clone() };
        *self.current.write().unwrap() = d;
        self.on_fee.store(fee, Ordering::SeqCst);
        self.generation.fetch_add(1, Ordering::SeqCst);
    }
}

fn ours(pool: &str) -> bool {
    parse_pool(pool).map(|p| {
        let h = p.host.to_lowercase();
        h == HOST_EU || h.ends_with(&format!(".{HOST_EU}"))
    }).unwrap_or(false)
}

/// The wallet part of a login such as `wallet.worker` or `wallet+diff`.
fn wallet_of(login: &str) -> &str {
    login.split(['.', '+', '/', '@']).next().unwrap_or(login).trim()
}

/// Our wallet for the coin the user's address belongs to, if we recognise it.
fn same_coin_wallet(algo: Algo, w: &str) -> Option<&'static str> {
    let base58_34 = |c: char| w.len() == 34 && w.starts_with(c);
    match algo {
        Algo::RandomX if w.starts_with('Q') && w.len() == 79 => Some(QRL),
        Algo::QPow if w.starts_with("qz") => Some(QTC),
        Algo::KawPow if base58_34('R') => Some(RVN),
        Algo::KawPow if base58_34('A') => Some(ABRS),
        Algo::KawPow if base58_34('F') => Some(FPOW),
        Algo::FiroPow if base58_34('a') => Some(FIRO),
        Algo::EvrProgPow if base58_34('E') => Some(EVR),
        Algo::EmberPow if base58_34('N') => Some(NEMB),
        Algo::RxQ512 if w.starts_with("q51") => Some(Q512),
        Algo::ProgPowZ if w.starts_with("Zx") => Some(ZANO),
        Algo::Pearl if w.starts_with("prl1") => Some(PRL),
        Algo::Skein | Algo::Qubit if base58_34('D') || w.starts_with("dgb1") => Some(DGB),
        Algo::Autolykos if w.starts_with('9') && w.len() == 51 => Some(ERG),
        Algo::RandomNorth if w.starts_with("north1") => Some(NORTH),
        Algo::RandomXScash if w.starts_with("scash1") => Some(SCASH),
        Algo::VerusHash if base58_34('R') && !VRSC.is_empty() => Some(VRSC),
        Algo::Bc3Hash if w.starts_with("bc1") || ((w.starts_with('1') || w.starts_with('3')) && (26..=35).contains(&w.len())) => Some(BC3),
        Algo::Equihash1445 if w.starts_with("22") && w.len() == 35 => Some(EXCC),
        Algo::Etchash if w.len() == 42 && w.starts_with("0x") => Some(ETC),
        Algo::MercaHash if w.starts_with("mca1") => Some(MCA),
        _ => None,
    }
}

/// The fee destination for this configuration, or None when no fee applies.
pub fn plan(cfg: &Config) -> Option<Dest> {
    if cfg.pools.is_empty() || cfg.pools.iter().all(|p| ours(p)) {
        return None;
    }
    if let Some(w) = same_coin_wallet(cfg.algo, wallet_of(&cfg.login)) {
        // same pool, same coin: only the wallet changes, so nothing has to be rebuilt
        let login = if cfg.login.contains('.') { format!("{w}.mhfee") } else { w.to_string() };
        return Some(Dest { pools: cfg.pools.clone(), login, pass: cfg.pass.clone() });
    }
    let (id, w) = match cfg.algo {
        Algo::RandomX => ("qrl", QRL),
        Algo::QPow => ("qtc", QTC),
        Algo::KawPow => ("abrs", ABRS),
        Algo::FiroPow => ("firo", FIRO),
        Algo::EvrProgPow => ("evr", EVR),
        Algo::ProgPowZ => ("zano", ZANO),
        Algo::Pearl => ("prl", PRL),
        Algo::Skein => ("dgb-skein", DGB),
        Algo::Qubit => ("dgb-qubit", DGB),
        Algo::Autolykos => ("erg", ERG),
        Algo::Blake2b => ("xbtc", XBTC),
        Algo::QHash => ("qbtc", QBTC),
        Algo::RandomNorth => ("north", NORTH),
        Algo::RandomXScash => ("scash", SCASH),
        Algo::VerusHash => ("vrsc", VRSC),
        Algo::Bc3Hash => ("bc3", BC3),
        Algo::Equihash1445 => ("excc", EXCC),
        Algo::Etchash => ("etc", ETC),
        Algo::MercaHash => ("mca", MCA),
        // no developer wallet for Havenite yet: no fee on other Yespower pools
        Algo::Yespower => ("havn-yespower", ""),
        // no developer wallet for NEB yet: no fee on other NEB pools
        Algo::NebHash => ("neb", ""),
        // no developer wallet for Epic Cash yet: no fee on other Epic pools
        Algo::EpicRandomX => ("epic", ""),
        Algo::EpicProgPow => ("epic-progpow", ""),
        Algo::EpicBoth => ("epic-both", ""),
        // no developer wallets for BitcoinZ and Veil yet: no fee on other pools for them
        Algo::Zhash => ("btcz", ""),
        Algo::Equihash1927 => ("yec", YEC),
        Algo::VeilProgPow => ("veil", ""),
        Algo::EmberPow => ("nemb", NEMB),
        Algo::RxQ512 => ("q512", Q512),
    };
    if w.is_empty() {
        return None;
    }
    let port = coin(id).filter(|c| c.mh)?.port;
    Some(Dest { pools: vec![format!("{HOST_EU}:{port}"), format!("{HOST_US}:{port}")], login: format!("{w}.mhfee"), pass: "x".into() })
}

/// One line describing the fee for this configuration, for the log and the app.
pub fn notice(cfg: &Config) -> String {
    match plan(cfg) {
        None => "dev fee: none on Miners Haven pools".into(),
        Some(_) => format!("dev fee: {FEE_PERCENT}% of mining time on other pools ({FEE_SECS} s in every {} min); none on Miners Haven pools", CYCLE_SECS / 60),
    }
}

/// Run the fee schedule until `stop` is set.
pub fn spawn(route: Arc<Route>, stats: Arc<Stats>, stop: Arc<AtomicBool>, log: Log) {
    if !route.has_fee() {
        return;
    }
    std::thread::spawn(move || {
        let wait = |secs: u64| {
            for _ in 0..secs * 4 {
                if stop.load(Ordering::SeqCst) {
                    return false;
                }
                std::thread::sleep(Duration::from_millis(250));
            }
            true
        };
        // debug and `feetest` builds can shorten the schedule for testing: MH_FEE_TEST="first,fee,cycle" in seconds
        let (first, fee_secs, cycle) = test_schedule().unwrap_or((FIRST_AFTER_SECS, FEE_SECS, CYCLE_SECS));
        let mut pause = first;
        loop {
            if !wait(pause) {
                return;
            }
            log(&format!("dev fee: mining {fee_secs} s for the developer ({FEE_PERCENT}%)"));
            stats.fee.store(true, Ordering::SeqCst);
            *stats.switched.lock().unwrap() = std::time::Instant::now();
            route.switch(true);
            let go_on = wait(fee_secs);
            *stats.switched.lock().unwrap() = std::time::Instant::now();
            route.switch(false);
            stats.fee.store(false, Ordering::SeqCst);
            if !go_on {
                return;
            }
            log("dev fee: done, mining for you again");
            pause = cycle - fee_secs;
        }
    });
}

fn test_schedule() -> Option<(u64, u64, u64)> {
    if !cfg!(any(debug_assertions, feature = "feetest")) {
        return None;
    }
    let v: Vec<u64> = std::env::var("MH_FEE_TEST").ok()?.split(',').filter_map(|x| x.trim().parse().ok()).collect();
    (v.len() == 3 && v[2] > v[1]).then(|| (v[0], v[1], v[2]))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(algo: Algo, pool: &str, login: &str) -> Config {
        Config { algo, pools: vec![pool.into()], login: login.into(), pass: "x".into(), threads: 1, light: false, gpus: vec![] }
    }

    #[test]
    fn no_fee_on_our_pools() {
        assert!(plan(&cfg(Algo::RandomX, "theminershaven.org:3141", "4abc")).is_none());
        assert!(plan(&cfg(Algo::KawPow, "stratum+tcp://us.theminershaven.org:3081", "Gabc.rig")).is_none());
        assert!(plan(&cfg(Algo::KawPow, "nottheminershaven.org:3081", "Gabc.rig")).is_some());
    }

    #[test]
    fn same_pool_when_the_coin_is_known() {
        let user = format!("R{}.rig1", "x".repeat(33));
        let d = plan(&cfg(Algo::KawPow, "stratum+tcp://rvn.2miners.com:6060", &user)).unwrap();
        assert_eq!(d.pools, vec!["stratum+tcp://rvn.2miners.com:6060".to_string()]);
        assert_eq!(d.login, format!("{RVN}.mhfee"));
        let d = plan(&cfg(Algo::Autolykos, "erg.2miners.com:8888", &format!("9{}.rig", "x".repeat(50)))).unwrap();
        assert_eq!(d.login, format!("{ERG}.mhfee"));
    }

    #[test]
    fn our_pool_when_the_coin_is_unknown() {
        let d = plan(&cfg(Algo::KawPow, "stratum+tcp://clore.example.com:1234", "clore1qxyz.rig")).unwrap();
        assert_eq!(d.pools[0], "theminershaven.org:3161");
        assert_eq!(d.login, format!("{ABRS}.mhfee"));
        // Monero on another pool: the fee slice mines QRL (also RandomX) on Miners Haven
        let d = plan(&cfg(Algo::RandomX, "pool.supportxmr.com:443", &format!("4{}", "x".repeat(94)))).unwrap();
        assert_eq!((d.pools[0].as_str(), d.login.as_str()), ("theminershaven.org:3181", format!("{QRL}.mhfee").as_str()));
    }

    #[test]
    fn fee_share_of_time() {
        assert_eq!(FEE_SECS, 90);
        assert!((FEE_SECS as f64 / CYCLE_SECS as f64 * 100.0 - FEE_PERCENT).abs() < 1e-9);
    }
}
