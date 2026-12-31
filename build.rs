// Embed the app icon and version info into the Windows .exe files.
fn main() {
    println!("cargo:rerun-if-changed=assets/icon.ico");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=native/sph");
    // sphlib (MIT, Projet RNRT SAPHIR): CPU reference for the DigiByte Skein and Qubit hashes
    cc::Build::new()
        .files(["mh_hashes.c", "sph_skein.c", "sph_luffa.c", "sph_cubehash.c", "sph_shavite.c", "sph_simd.c", "sph_echo.c"].map(|f| format!("native/sph/{f}")))
        .include("native/sph")
        .opt_level(3)
        .warnings(false)
        .compile("mhsph");
    build_randomnorth();
    build_randomx_scash();
    build_randomx_epic();
    build_verushash();
    build_bc3hash();
    build_excceq();
    build_yespower();
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    let out = std::path::PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let ver = std::env::var("CARGO_PKG_VERSION").unwrap();
    let nums = ver.replace('.', ",") + ",0";
    let rc = format!(r#"1 ICON "{icon}"
1 VERSIONINFO
FILEVERSION {nums}
PRODUCTVERSION {nums}
BEGIN
  BLOCK "StringFileInfo"
  BEGIN
    BLOCK "040904B0"
    BEGIN
      VALUE "CompanyName", "Miners Haven"
      VALUE "FileDescription", "Miners Haven Miner"
      VALUE "FileVersion", "{ver}"
      VALUE "ProductName", "Miners Haven Miner"
      VALUE "ProductVersion", "{ver}"
      VALUE "LegalCopyright", "theminershaven.org"
    END
  END
  BLOCK "VarFileInfo"
  BEGIN
    VALUE "Translation", 0x409, 1200
  END
END
"#, icon = std::env::current_dir().unwrap().join("assets/icon.ico").display());
    let rc_path = out.join("app.rc");
    std::fs::write(&rc_path, rc).unwrap();
    let obj = out.join("app-res.o");
    let windres = std::env::var("WINDRES").unwrap_or_else(|_| "x86_64-w64-mingw32-windres".into());
    let ok = std::process::Command::new(&windres).arg(&rc_path).arg("-O").arg("coff").arg("-o").arg(&obj).status()
        .map(|s| s.success()).unwrap_or(false);
    if ok {
        println!("cargo:rustc-link-arg-bins={}", obj.display());
    } else {
        println!("cargo:warning=windres failed; building without an icon");
    }
}

/// RandomNorth (TrueNorth, NORTH): RandomX v2 with TrueNorth's own Argon2 salt, built from the copy of
/// TrueNorth's RandomX in native/randomnorth (BSD-3), with every symbol prefixed `rn_`.
fn build_randomnorth() {
    build_rx_variant("native/randomnorth", "randomnorth", "rn_", None);
}

/// Scash's RandomX (SCASH): RandomX with Scash's Argon2 salt and the commitment function, built from the
/// copy of scashnetwork/RandomX in native/randomx-scash (BSD-3), with every symbol prefixed `rxs_`.
fn build_randomx_scash() {
    build_rx_variant("native/randomx-scash", "randomxscash", "rxs_", Some(SCASH_RENAMES));
}

/// Preprocessor renames for Scash's RandomX, for the same reason as Epic's below: its classes have the
/// standard RandomX's names, and on Windows the linker would merge their inline code and vtables with
/// the standard build's by section name.
const SCASH_RENAMES: &str = "-Drandomx=randomx_scash -Drandomx_vm=randomx_scash_vm -Drandomx_cache=randomx_scash_cache -Drandomx_dataset=randomx_scash_dataset -DfillAes1Rx4=scash_fillAes1Rx4 -DfillAes4Rx4=scash_fillAes4Rx4 -DhashAes1Rx4=scash_hashAes1Rx4 -DhashAndFillAes1Rx4=scash_hashAndFillAes1Rx4 -Dsoft_aesdec=scash_soft_aesdec -Dsoft_aesenc=scash_soft_aesenc -DloadDoublePortable=scash_loadDoublePortable -Dmulh=scash_mulh -Dsmulh=scash_smulh -Drotl=scash_rotl -Drotr=scash_rotr -Dcpuid=scash_cpuid";

/// Preprocessor renames for Epic's RandomX: its namespace, its C++ types with C names, and the
/// helper functions it defines outside the namespace.
const EPIC_RENAMES: &str = "-Drandomx=randomx_epic -Drandomx_vm=randomx_epic_vm -Drandomx_cache=randomx_epic_cache -Drandomx_dataset=randomx_epic_dataset -DfillAes1Rx4=epic_fillAes1Rx4 -DfillAes4Rx4=epic_fillAes4Rx4 -DhashAes1Rx4=epic_hashAes1Rx4 -DhashAndFillAes1Rx4=epic_hashAndFillAes1Rx4 -Dsoft_aesdec=epic_soft_aesdec -Dsoft_aesenc=epic_soft_aesenc -DloadDoublePortable=epic_loadDoublePortable -Dmulh=epic_mulh -Dsmulh=epic_smulh -Drotl=epic_rotl -Drotr=epic_rotr -Dcpuid=epic_cpuid";

/// Epic Cash's RandomX: RandomX with Epic's own instruction frequencies, built from the copy of
/// EpicCash/randomx in native/randomx-epic (BSD-3), with every symbol prefixed `erx_`. Its C++
/// namespace is renamed as well: on Windows the linker matches inline code and vtables by section
/// name, and Epic's classes have the same names as the standard RandomX's but a different layout.
fn build_randomx_epic() {
    build_rx_variant("native/randomx-epic", "randomxepic", "erx_", Some(EPIC_RENAMES));
}

/// A second (third, ...) build of RandomX next to the one randomx-rs links for QRL, so every symbol
/// it defines gets `prefix`. Its COMDAT groups are removed as well: objcopy renames symbols but not
/// group signatures, and a group with the same name as one in randomx-rs would make the linker keep
/// only one copy and leave the other's calls dangling. Without groups the inline functions stay weak,
/// so duplicates inside this library still link.
fn build_rx_variant(dir: &str, lib: &str, prefix: &str, cxxflag: Option<&str>) {
    println!("cargo:rerun-if-changed={dir}");
    let windows = std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows");
    let mut cfg = cmake::Config::new(dir);
    cfg.define("ARCH", "default").define("BUILD_SHARED_LIBS", "OFF").build_target("randomx");
    if let Some(f) = cxxflag {
        cfg.cxxflag(f);
    }
    let dst = cfg.build();
    let built = dst.join("build").join("librandomx.a");
    let out = std::path::PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let tool = |name: &str| if windows { format!("x86_64-w64-mingw32-{name}") } else { name.to_string() };
    let nm = std::process::Command::new(tool("nm")).args(["--defined-only", "--extern-only", "--format=posix"]).arg(&built)
        .output().expect("nm");
    let mut map = String::new();
    let mut seen = std::collections::HashSet::new();
    for line in String::from_utf8_lossy(&nm.stdout).lines() {
        // posix format: "<name> <type> <value> <size>"; archive member headers end with ':'
        let mut it = line.split_whitespace();
        let (Some(name), Some(kind)) = (it.next(), it.next()) else { continue };
        if name.ends_with(':') || kind.len() != 1 || !seen.insert(name.to_string()) {
            continue;
        }
        // with a renamed C++ namespace (Windows), the standard library's own symbols that the library
        // carries (std::bad_alloc's type info and the like) keep their names so they resolve to libstdc++
        // and C++ names (mangled `_Z...`) are left alone on Windows: the preprocessor already made them
        // unique, and there the linker merges inline code by section name, which objcopy doesn't change
        if windows && cxxflag.is_some() && (is_std_symbol(name) || name.starts_with("_Z") || name.starts_with(".refptr._Z")) {
            continue;
        }
        map.push_str(&format!("{name} {prefix}{name}\n"));
    }
    let map_path = out.join(format!("{lib}.syms"));
    std::fs::write(&map_path, map).unwrap();
    let renamed = out.join(format!("lib{lib}.a"));
    let ok = std::process::Command::new(tool("objcopy")).arg(format!("--redefine-syms={}", map_path.display())).args(["--remove-section=.group"]).arg(&built).arg(&renamed)
        .status().map(|s| s.success()).unwrap_or(false);
    assert!(ok, "objcopy failed renaming the symbols of {dir}");
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static={lib}");
}

/// A C++ standard library symbol (std::...), possibly behind MinGW's `.refptr.` indirection.
fn is_std_symbol(name: &str) -> bool {
    let n = name.strip_prefix(".refptr.").unwrap_or(name);
    ["_ZTISt", "_ZTVSt", "_ZTSSt", "_ZNSt", "_ZNKSt", "_ZSt", "_ZdlPv", "_ZdaPv", "_Znwy", "_Znay", "__cxa", "__gxx"].iter().any(|p| n.starts_with(p))
}

/// VerusHash 2.2 (Verus, VRSC) from the Verus developers' code in native/verushash (MIT). The AES-NI /
/// PCLMUL Haraka and clhash are built with those instruction sets enabled; everything else is built
/// for plain x86-64, and the code picks the fast or the portable path at run time, so the miner still
/// runs (slower) on a CPU without AES-NI or AVX.
fn build_verushash() {
    println!("cargo:rerun-if-changed=native/verushash");
    let dir = "native/verushash";
    let quiet = |b: &mut cc::Build| { b.include(dir).opt_level(3).warnings(false).flag_if_supported("-fpermissive").flag_if_supported("-Wno-narrowing"); };
    let fast = ["-maes", "-mpclmul", "-msse4.1", "-mssse3", "-mavx"];
    let mut b = cc::Build::new();
    quiet(&mut b);
    for f in fast { b.flag(f); }
    b.file(format!("{dir}/haraka.c")).compile("mhverus_fast_c");
    let mut b = cc::Build::new();
    quiet(&mut b);
    for f in fast { b.flag(f); }
    b.cpp(true).file(format!("{dir}/verus_clhash.cpp")).compile("mhverus_fast");
    let mut b = cc::Build::new();
    quiet(&mut b);
    b.file(format!("{dir}/haraka_portable.c")).compile("mhverus_port_c");
    let mut b = cc::Build::new();
    quiet(&mut b);
    b.cpp(true).files(["verus_clhash_portable.cpp", "verus_hash.cpp", "uint256.cpp", "utilstrencodings.cpp", "mh_verus.cpp"].map(|f| format!("{dir}/{f}")))
        .compile("mhverus");
}

/// BC3Hash (BitcoinIII, BC3) from the node's own code in native/bc3hash (MIT), with the copy of
/// libsecp256k1 it uses. Optimisation level 2 on purpose: g++ 13 at -O3 compiles bc3/mix.cpp into
/// code that gives wrong digests (the node's own self-test vector fails), and the miner checks
/// that vector before it mines.
fn build_bc3hash() {
    println!("cargo:rerun-if-changed=native/bc3hash");
    let dir = "native/bc3hash";
    let mut c = cc::Build::new();
    c.include(format!("{dir}/secp256k1")).include(format!("{dir}/secp256k1/include")).include(format!("{dir}/secp256k1/src"))
        .define("SECP256K1_STATIC", None).define("ECMULT_WINDOW_SIZE", "15").define("COMB_BLOCKS", "43").define("COMB_TEETH", "6")
        .opt_level(2).warnings(false)
        .files(["secp256k1.c", "precomputed_ecmult.c", "precomputed_ecmult_gen.c"].map(|f| format!("{dir}/secp256k1/src/{f}")))
        .compile("mhbc3_secp");
    let mut b = cc::Build::new();
    b.cpp(true).std("c++20").include(format!("{dir}/bc3")).include(format!("{dir}/bc3/include")).include(format!("{dir}/secp256k1/include")).include(dir)
        .define("SECP256K1_STATIC", None)
        .opt_level(2).warnings(false)
        .files(["bc3/hash.cpp", "bc3/mix.cpp", "bc3/standard_hashes.cpp", "mh_bc3.cpp"].map(|f| format!("{dir}/{f}")))
        .compile("mhbc3");
}

/// Host side of the ExchangeCoin (EXCC) Equihash (144,5) solver: the BLAKE2b the kernels' state
/// comes from and the solution packing, from the ExchangeCoin project's miner (GPLv3, see
/// native/excceq). Its BLAKE2b functions get an `mhexcc_` prefix so they cannot collide with the
/// other BLAKE2b copies linked into the miner.
fn build_excceq() {
    println!("cargo:rerun-if-changed=native/excceq");
    let mut b = cc::Build::new();
    b.cpp(true).std("c++17").include("native/excceq").opt_level(3).warnings(false);
    for f in ["blake2b_init", "blake2b_init_key", "blake2b_init_param", "blake2b_update", "blake2b_final", "blake2b_long", "blake2b"] {
        b.define(f, Some(format!("mhexcc_{f}").as_str()));
    }
    b.files(["native/excceq/excc_host.cpp", "native/excceq/eq1927_host.cpp", "native/excceq/blake/blake2b.cpp"]).compile("mhexcceq");
}

/// Havenite (HAVN) on the CPU: yespower 1.0 (Openwall, BSD-2), the same copy the Havenite node uses
/// (native/yespower), with a small wrapper holding Havenite's parameters.
fn build_yespower() {
    println!("cargo:rerun-if-changed=native/yespower");
    cc::Build::new()
        .files(["yespower-opt.c", "sha256.c", "mh_yespower.c"].map(|f| format!("native/yespower/{f}")))
        .include("native/yespower")
        .opt_level(3)
        .flag_if_supported("-msse2")
        .flag_if_supported("-fomit-frame-pointer")
        .warnings(false)
        .compile("mhyespower");
}
