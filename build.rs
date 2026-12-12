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
    build_verushash();
    build_bc3hash();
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
/// TrueNorth's RandomX in native/randomnorth (BSD-3). It is a second build of RandomX next to the one
/// randomx-rs links for QRL, so every symbol it defines gets an `rn_` prefix. Its COMDAT groups are
/// removed as well: objcopy renames symbols but not group signatures, and a group with the same name
/// as one in randomx-rs would make the linker keep only one copy and leave the other's calls dangling.
/// Without groups the inline functions stay weak, so duplicates inside this library still link.
fn build_randomnorth() {
    println!("cargo:rerun-if-changed=native/randomnorth");
    let windows = std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows");
    let dst = cmake::Config::new("native/randomnorth")
        .define("ARCH", "default")
        .define("BUILD_SHARED_LIBS", "OFF")
        .build_target("randomx")
        .build();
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
        map.push_str(&format!("{name} rn_{name}\n"));
    }
    let map_path = out.join("randomnorth.syms");
    std::fs::write(&map_path, map).unwrap();
    let renamed = out.join("librandomnorth.a");
    let ok = std::process::Command::new(tool("objcopy")).arg(format!("--redefine-syms={}", map_path.display())).args(["--remove-section=.group"]).arg(&built).arg(&renamed)
        .status().map(|s| s.success()).unwrap_or(false);
    assert!(ok, "objcopy failed renaming the RandomNorth symbols");
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=randomnorth");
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
