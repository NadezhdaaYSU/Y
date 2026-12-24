//! The Golay pair searches in `tools/golay/` rebuild the known counts, give
//! the same bits natively and on the GPU, and can fail.
//!
//! `tools/golay/` holds four searches for binary Golay pairs, written in Y:
//! `golay_search.ysu` (from both ends inwards), `golay_hv.ysu` (the quad method
//! of Borwein and Ferguson walked one quad at a time, with no arrays, so a GPU
//! thread runs it), `golay_elim.ysu` (the same method with Gaussian
//! elimination over GF(2), in two local arrays per call, which a GPU thread
//! holds since 2026-12-24) and `golay_aff.ysu` (the same walk keeping the
//! solutions V as an affine set, its work cut into slices). This test
//! compiles each with the compiler Cargo built, for small lengths, and asks:
//!
//! - is every count OEIS A208924's (and 0 at the lengths with no pair)?
//! - do `golay_hv`, `golay_elim` and `golay_aff` give the same packed sums (a
//!   count and a checksum of which pairs were found), and are those the sums
//!   `golay_hv_ref.py` computes by another method in plain Python? The sums
//!   are written below; python3 recomputes them when it is there.
//! - does `golay_aff` give the same sums however its work is cut into V and
//!   sign slices, and on the GPU when its prefixes give up and run again
//!   deeper and in slices?
//! - does the GPU give the same packed sums? (a CUDA device and numpy)
//! - does a search with its parity test, its exact sign test or its folding of
//!   v_0 changed, or `golay_aff` with its row update, its undo, a slice rule
//!   or its walk over the V choices changed, get some count wrong, so that
//!   the comparison can fail?
//!
//! The runs at larger lengths are recorded in
//! `docs/verification/golay_rebuild_2026-12-23/`, for the GPU in
//! `docs/verification/golay_gpu_2026-12-24/`, and for `golay_aff` in
//! `docs/verification/golay_aff_2026-12-24/`.
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::Command;

#[path = "common/pinned.rs"]
mod pinned;
#[path = "common/verification.rs"]
mod verification;

fn golay_dir() -> PathBuf {
    pinned::repo().join("tools/golay")
}

/// OEIS A208924 (ordered Golay pairs); every other even length below 64 has none.
fn known(n: u32) -> u64 {
    match n {
        2 => 8,
        4 => 32,
        8 => 192,
        10 => 128,
        16 => 1536,
        20 => 1088,
        26 => 64,
        32 => 15360,
        40 => 9728,
        52 => 512,
        _ => 0,
    }
}

/// The packed sums of `golay_hv` and `golay_elim` (low 32 bits: pairs with
/// h_0 = 0, v_0 = 1, s_0 = +1, an eighth of all) where there are pairs, as
/// `golay_hv_ref.py` computes them.
const QUAD_SUMS: [(u32, u64); 8] = [
    (4, 0x5c1ff63300000004),
    (8, 0xa7d6554f00000018),
    (10, 0x2ad6874700000010),
    (16, 0x70ef8f8d000000c0),
    (20, 0x04aaf75900000088),
    (26, 0x76b0820000000008),
    (32, 0x7b2cbd3c00000780),
    (40, 0xdbb404e6000004c0),
];

/// The packed sums of `golay_search` (low 20 bits: pairs with a_0 = b_0 = +1,
/// a quarter of all), as `golay_ref.py` computes them.
const PLAIN_SUMS: [(u32, u64); 6] = [
    (4, 0x88824ad6e9200008),
    (8, 0x777d259811600030),
    (10, 0x04ef653079400020),
    (16, 0xad3b64cde5c00180),
    (20, 0x6041cb9e21500110),
    (26, 0x5906e1cd2a100010),
];

fn expected(table: &[(u32, u64)], n: u32) -> u64 {
    table.iter().find(|(m, _)| *m == n).map_or(0, |(_, v)| *v)
}

/// The text of `fn name() -> T { return X; }` with X replaced.
fn set_return(text: &str, name: &str, value: i64) -> String {
    let head = format!("fn {name}() -> ");
    let i = text.find(&head).unwrap_or_else(|| panic!("no {head}"));
    let j = i + text[i..].find("return ").expect("return");
    let k = j + text[j..].find(';').expect(";");
    format!("{}return {value}{}", &text[..j], &text[k..])
}

/// Copies the search's files into a fresh pinned directory, applies `edit` to
/// file `edited`, sets the runner's lengths and depth, compiles the runner with
/// Cargo's compiler, runs it and returns n -> packed sum.
fn run_native(
    tag: &str,
    files: &[&str],
    runner: &str,
    lengths: (i64, i64, i64),
    edit: Option<(&str, &str, &str)>,
) -> BTreeMap<u32, u64> {
    run_native_with(tag, files, runner, lengths, edit, &[])
}

/// `run_native` with more of the runner's settings (`fn name() -> T`) set.
fn run_native_with(
    tag: &str,
    files: &[&str],
    runner: &str,
    (n_lo, n_hi, d): (i64, i64, i64),
    edit: Option<(&str, &str, &str)>,
    settings: &[(&str, i64)],
) -> BTreeMap<u32, u64> {
    let dir = pinned::pinned_scratch(tag, "8.9");
    for f in files {
        let mut text = std::fs::read_to_string(golay_dir().join(f)).unwrap_or_else(|e| panic!("{f}: {e}"));
        if let Some((target, from, to)) = edit {
            if *f == target {
                assert_eq!(text.matches(from).count(), 1, "{f}: `{from}` must occur once");
                text = text.replacen(from, to, 1);
            }
        }
        if *f == runner {
            text = set_return(&text, "n_lo", n_lo);
            text = set_return(&text, "n_hi", n_hi);
            text = set_return(&text, "d_fix", d);
            for (name, value) in settings {
                text = set_return(&text, name, *value);
            }
        }
        std::fs::write(dir.join(f), text).expect("write");
    }
    let out = Command::new(env!("CARGO_BIN_EXE_Y"))
        .arg(runner)
        .arg("-o")
        .arg("run")
        .current_dir(&dir)
        .output()
        .expect("run Y");
    let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    assert!(out.status.success() && dir.join("run").exists(), "{runner} did not compile:\n{text}");
    let run = Command::new(dir.join("run")).current_dir(&dir).output().expect("run the search");
    assert!(run.status.success(), "{runner} exited {:?}", run.status);
    let words: Vec<u64> = String::from_utf8_lossy(&run.stdout)
        .split_whitespace()
        .map(|w| w.parse().unwrap_or_else(|_| panic!("unexpected output word {w:?}")))
        .collect();
    assert_eq!(words.len() % 3, 0, "output is n, high half, low half per length");
    let sums: BTreeMap<u32, u64> = words.chunks(3).map(|c| (c[0] as u32, (c[1] << 32) | c[2])).collect();
    let lengths: Vec<u32> = (n_lo as u32..=n_hi as u32).step_by(2).collect();
    assert_eq!(sums.keys().copied().collect::<Vec<_>>(), lengths, "one line per length");
    let _ = std::fs::remove_dir_all(&dir);
    sums
}

const PLAIN: [&str; 3] = ["golay_bits.ysu", "golay_search.ysu", "golay_cpu.ysu"];
const HV: [&str; 3] = ["golay_bits.ysu", "golay_hv.ysu", "golay_hv_cpu.ysu"];
const ELIM: [&str; 4] = ["golay_bits.ysu", "golay_hv.ysu", "golay_elim.ysu", "golay_elim_cpu.ysu"];
const AFF: [&str; 5] = ["golay_bits.ysu", "golay_hv.ysu", "golay_elim.ysu", "golay_aff.ysu", "golay_aff_cpu.ysu"];

fn counts_wrong(sums: &BTreeMap<u32, u64>, bits: u32, factor: u64) -> Vec<u32> {
    sums.iter().filter(|(n, v)| factor * (*v & ((1u64 << bits) - 1)) != known(**n)).map(|(n, _)| *n).collect()
}

#[test]
fn the_three_searches_rebuild_the_known_counts_with_the_same_bits() {
    if !verification::clang_host() {
        return;
    }
    let plain = run_native("golay_plain", &PLAIN, "golay_cpu.ysu", (4, 26, 6), None);
    let hv = run_native("golay_hv", &HV, "golay_hv_cpu.ysu", (4, 36, 8), None);
    let elim = run_native("golay_elim", &ELIM, "golay_elim_cpu.ysu", (4, 44, 12), None);
    assert!(counts_wrong(&plain, 20, 4).is_empty(), "plain search counts: {plain:x?}");
    assert!(counts_wrong(&hv, 32, 8).is_empty(), "quad walk counts: {hv:x?}");
    assert!(counts_wrong(&elim, 32, 8).is_empty(), "elimination counts: {elim:x?}");
    for (n, v) in &plain {
        assert_eq!(*v, expected(&PLAIN_SUMS, *n), "plain search, length {n}");
    }
    for (n, v) in &hv {
        assert_eq!(*v, expected(&QUAD_SUMS, *n), "quad walk, length {n}");
        assert_eq!(*v, elim[n], "the quad walk and the elimination differ at length {n}");
    }
    // Past the quad walk's lengths here: 38 .. 44, with 9728 pairs at 40.
    for n in [38, 40, 42, 44] {
        assert_eq!(elim[&n], expected(&QUAD_SUMS, n), "elimination, length {n}");
    }
}

/// The affine search natively: the elimination's sums at 4 .. 44, and the
/// same sums with each prefix cut into 2^kv V slices times 2^ks sign slices
/// (every pair must fall in exactly one slice). Lengths 16, 20, 26 and 32
/// have complete H with free V choices and V with free signs, so both kinds
/// of slice take part.
#[test]
fn the_affine_search_gives_the_same_sums_in_any_slices() {
    if !verification::clang_host() {
        return;
    }
    let elim = run_native("golay_aff_elim", &ELIM, "golay_elim_cpu.ysu", (4, 44, 12), None);
    let aff = run_native("golay_aff", &AFF, "golay_aff_cpu.ysu", (4, 44, 12), None);
    assert_eq!(aff, elim, "the affine search and the elimination differ");
    assert!(counts_wrong(&aff, 32, 8).is_empty(), "affine search counts: {aff:x?}");
    for (n, v) in &aff {
        assert_eq!(*v, expected(&QUAD_SUMS, *n), "affine search, length {n}");
    }
    for (kv, ks) in [(0, 3), (2, 0), (2, 3), (5, 5)] {
        let sliced = run_native_with(&format!("golay_aff_{kv}_{ks}"), &AFF, "golay_aff_cpu.ysu", (4, 32, 8), None,
                                     &[("kv_fix", kv), ("ks_fix", ks)]);
        assert_eq!(sliced.len(), 15);
        for (n, v) in &sliced {
            assert_eq!(*v, expected(&QUAD_SUMS, *n), "2^{kv} V x 2^{ks} sign slices, length {n}");
        }
    }
}

#[test]
fn the_python_references_compute_the_same_sums() {
    if !verification::prerequisite_available(
        Command::new("python3").arg("--version").output().is_ok_and(|o| o.status.success()),
        "python3 on PATH",
    ) {
        return;
    }
    // golay_hv_ref.py: Gaussian elimination for every H (no symmetry used,
    // and it checks that all pairs are 8 times those it sums), brute force to 16.
    let lengths: Vec<String> = (4..=24).step_by(2).map(|n: u32| n.to_string()).collect();
    let out = Command::new("python3")
        .arg("golay_hv_ref.py")
        .args(&lengths)
        .current_dir(golay_dir())
        .output()
        .expect("python3");
    assert!(out.status.success(), "golay_hv_ref.py:\n{}", String::from_utf8_lossy(&out.stderr));
    let text = String::from_utf8_lossy(&out.stdout);
    let mut seen = 0;
    for line in text.lines() {
        let w: Vec<&str> = line.split_whitespace().collect();
        let n: u32 = w[0].parse().expect("length");
        let total: u64 = w[1].parse().expect("pairs");
        let packed = u64::from_str_radix(w[3], 16).expect("packed");
        assert_eq!(total, known(n), "golay_hv_ref.py count at {n}");
        assert_eq!(packed, expected(&QUAD_SUMS, n), "golay_hv_ref.py sum at {n}");
        seen += 1;
    }
    assert_eq!(seen, lengths.len());
    // golay_ref.py: brute force to 20 and its own search from both ends to 20.
    let out = Command::new("python3").args(["golay_ref.py", "20", "20"]).current_dir(golay_dir()).output().expect("python3");
    assert!(out.status.success(), "golay_ref.py:\n{}", String::from_utf8_lossy(&out.stderr));
    let text = String::from_utf8_lossy(&out.stdout);
    for line in text.lines().skip(1) {
        let w: Vec<&str> = line.split_whitespace().collect();
        let n: u32 = w[0].parse().expect("length");
        if n < 4 {
            continue;
        }
        assert_eq!(w[1].parse::<u64>().expect("pairs"), known(n), "golay_ref.py count at {n}");
        assert_eq!(u64::from_str_radix(w[5], 16).expect("packed"), expected(&PLAIN_SUMS, n), "golay_ref.py sum at {n}");
    }
}

fn cuda_device() -> bool {
    Command::new("python3")
        .args([
            "-I",
            "-c",
            "import ctypes, numpy\nc=ctypes.CDLL('libcuda.so.1')\nassert c.cuInit(0)==0\n\
             n=ctypes.c_int()\nassert c.cuDeviceGetCount(ctypes.byref(n))==0 and n.value>0",
        ])
        .output()
        .is_ok_and(|o| o.status.success())
}

/// The GPU's packed sums, from `run_golay.py METHOD gpu`, with Cargo's compiler
/// and a pinned profile.
fn run_gpu(method: &str, n_hi: u32, d: u32) -> BTreeMap<u32, u64> {
    run_gpu_with(method, n_hi, d, &[]).0
}

/// `run_gpu` with more options; also gives the output.
fn run_gpu_with(method: &str, n_hi: u32, d: u32, options: &[&str]) -> (BTreeMap<u32, u64>, String) {
    let dir = pinned::pinned_scratch("golay_gpu", "8.0");
    let out = Command::new("python3")
        .arg(golay_dir().join("run_golay.py"))
        .args([method, "gpu", "4", &n_hi.to_string(), &d.to_string()])
        .args(options)
        .env("Y_BIN", env!("CARGO_BIN_EXE_Y"))
        .env("Y_GOLAY_PROFILE", dir.join(".ysu_hw_profile"))
        .env("TMPDIR", &dir)
        .output()
        .expect("python3");
    let text = String::from_utf8_lossy(&out.stdout).to_string();
    assert!(out.status.success() && text.contains("all as known"), "run_golay.py {method} gpu:\n{text}\n{}", String::from_utf8_lossy(&out.stderr));
    let sums = text
        .lines()
        .filter(|l| !l.starts_with('#') && l.contains("known="))
        .map(|l| {
            let w: Vec<&str> = l.split_whitespace().collect();
            (w[0].parse().expect("length"), u64::from_str_radix(w[2], 16).expect("packed"))
        })
        .collect();
    let _ = std::fs::remove_dir_all(&dir);
    (sums, text)
}

#[test]
fn the_gpu_gives_the_same_bits() {
    if !verification::prerequisite_available(cuda_device(), "a CUDA device and numpy for python3") {
        return;
    }
    let hv = run_gpu("hv", 32, 8);
    assert_eq!(hv.len(), 15);
    for (n, v) in &hv {
        assert_eq!(*v, expected(&QUAD_SUMS, *n), "quad walk on the GPU, length {n}");
    }
    let elim = run_gpu("elim", 32, 8);
    assert_eq!(elim.len(), 15);
    for (n, v) in &elim {
        assert_eq!(*v, expected(&QUAD_SUMS, *n), "elimination on the GPU, length {n}");
    }
    // --launch-times 0 prints every launch: the 2^6 prefixes of length 20 in
    // launches of 16 threads are four, from prefixes 0, 16, 32 and 48, and the
    // sum is the same as in one launch.
    let dir = pinned::pinned_scratch("golay_gpu_launches", "8.0");
    let out = Command::new("python3")
        .arg(golay_dir().join("run_golay.py"))
        .args(["elim", "gpu", "20", "20", "6", "--chunk", "16", "--launch-times", "0"])
        .env("Y_BIN", env!("CARGO_BIN_EXE_Y"))
        .env("Y_GOLAY_PROFILE", dir.join(".ysu_hw_profile"))
        .env("TMPDIR", &dir)
        .output()
        .expect("python3");
    let text = String::from_utf8_lossy(&out.stdout).to_string();
    assert!(out.status.success() && text.contains("launches=4"), "run_golay.py --launch-times:\n{text}");
    let firsts: Vec<&str> = text
        .lines()
        .filter_map(|l| l.trim().strip_prefix("launch: first prefix "))
        .map(|r| r.split(',').next().unwrap_or(""))
        .collect();
    assert_eq!(firsts, ["0", "16", "32", "48"], "{text}");
    assert!(text.contains(&format!("{:016x}", expected(&QUAD_SUMS, 20))), "{text}");
    let _ = std::fs::remove_dir_all(&dir);
    // The affine search: with the default budget, and with a budget so small
    // that prefixes give up and run again deeper and in V and sign slices.
    let aff = run_gpu("aff", 32, 8);
    assert_eq!(aff.len(), 15);
    for (n, v) in &aff {
        assert_eq!(*v, expected(&QUAD_SUMS, *n), "affine search on the GPU, length {n}");
    }
    let (small, text) = run_gpu_with("aff", 32, 8, &["--budget", "400", "--split", "2"]);
    assert_eq!(small.len(), 15);
    for (n, v) in &small {
        assert_eq!(*v, expected(&QUAD_SUMS, *n), "affine search on the GPU, budget 400, length {n}");
    }
    let sliced = |vs: bool| {
        text.lines().any(|l| {
            l.split("split: ").nth(1).is_some_and(|r| {
                r.split(", ").any(|p| {
                    let w: Vec<&str> = p.split_whitespace().collect();
                    // "C at d=D in 2^aV x 2^bS"
                    w.len() == 7 && if vs { w[4] != "2^0V" } else { w[6] != "2^0S" }
                })
            })
        })
    };
    assert!(sliced(true) && sliced(false), "budget 400 must cut some prefix into V slices and some into sign slices:\n{text}");
    assert!(text.lines().any(|l| l.contains(" at d=") && !l.contains(" at d=8 ")), "and run some deeper:\n{text}");
    // Parts of a length add like prefixes.
    let dir = pinned::pinned_scratch("golay_gpu_parts", "8.0");
    let mut total = (0u64, 0u64);
    for part in ["0:100", "100:256"] {
        let out = Command::new("python3")
            .arg(golay_dir().join("run_golay.py"))
            .args(["aff", "gpu", "20", "20", "8", "--prefixes", part])
            .env("Y_BIN", env!("CARGO_BIN_EXE_Y"))
            .env("Y_GOLAY_PROFILE", dir.join(".ysu_hw_profile"))
            .env("TMPDIR", &dir)
            .output()
            .expect("python3");
        let text = String::from_utf8_lossy(&out.stdout).to_string();
        assert!(out.status.success(), "run_golay.py --prefixes {part}:\n{text}");
        let line = text.lines().find(|l| l.contains(" part ")).unwrap_or_else(|| panic!("no part line:\n{text}"));
        let w: Vec<&str> = line.split_whitespace().collect();
        let packed = u64::from_str_radix(w[6], 16).expect("packed");
        total = (total.0 + (packed & 0xffff_ffff), (total.1 + (packed >> 32)) & 0xffff_ffff);
    }
    assert_eq!((total.1 << 32) | total.0, expected(&QUAD_SUMS, 20), "two parts of length 20");
    let _ = std::fs::remove_dir_all(&dir);
    let plain = run_gpu("plain", 20, 5);
    assert_eq!(plain.len(), 9);
    for (n, v) in &plain {
        assert_eq!(*v, expected(&PLAIN_SUMS, *n), "plain search on the GPU, length {n}");
    }
}

/// Each change must get some count wrong at lengths 4 .. 26 (a comparison
/// that cannot fail would pass these searches whatever they computed). The
/// quad walk's parity test only prunes: a weaker one must give the same sums,
/// a stricter one must lose pairs.
#[test]
fn a_changed_test_in_a_search_gets_counts_wrong() {
    if !verification::clang_host() {
        return;
    }
    type Case<'a> = (&'a str, &'a [&'a str], &'a str, (&'a str, &'a str, &'a str));
    let cases: [Case; 5] = [
        // The parity of the long shifts asked modulo 8: it cuts branches with pairs.
        ("hv_parity", &HV, "golay_hv_cpu.ysu", ("golay_hv.ysu", "if (ends & 3) == 0 {", "if (ends & 7) == 0 {")),
        // The exact test of the short shifts' signs weakened to an inequality.
        ("hv_signs", &HV, "golay_hv_cpu.ysu", ("golay_hv.ysu", "if unequal2 * 2 != pairs2 {", "if unequal2 * 2 > pairs2 {")),
        // v_0 = 1 not folded into the parity rows.
        ("elim_v0", &ELIM, "golay_elim_cpu.ysu", ("golay_elim.ysu", "    if zero_is_one == 1 {", "    if zero_is_one == 2 {")),
        // The sign rows' constant dropped.
        ("elim_half", &ELIM, "golay_elim_cpu.ysu", ("golay_elim.ysu", "fold0(mask, half, 0)", "fold0(mask, 0, 0)")),
        // The plain search's quad rule turned around (an even number of -1s).
        ("plain_quad", &PLAIN, "golay_cpu.ysu", ("golay_search.ysu", "let yb: U64 = one ^ xa ^ xb ^ ya;\n                let kk", "let yb: U64 = xa ^ xb ^ ya;\n                let kk")),
    ];
    let mut missed = Vec::new();
    for (tag, files, runner, edit) in cases {
        let sums = run_native(tag, files, runner, (4, 26, 6), Some(edit));
        let (bits, factor) = if runner == "golay_cpu.ysu" { (20, 4) } else { (32, 8) };
        if counts_wrong(&sums, bits, factor).is_empty() {
            missed.push(format!("{tag}: {sums:x?}"));
        }
    }
    assert!(missed.is_empty(), "changed searches that still got every count right:\n{}", missed.join("\n"));
    // The parity asked modulo 2 only: more of the tree is walked, the same pairs found.
    let weaker = run_native("hv_parity_weaker", &HV, "golay_hv_cpu.ysu", (4, 26, 6),
                            Some(("golay_hv.ysu", "if (ends & 3) == 0 {", "if (ends & 1) == 0 {")));
    for (n, v) in &weaker {
        assert_eq!(*v, expected(&QUAD_SUMS, *n), "a weaker parity test changed the result at {n}");
    }
    // The affine search, run in 2^2 V x 2^3 sign slices so that the slices'
    // rules are used too.
    let aff_cases: [(&str, &str, &str); 5] = [
        // A row false at V0 that does not move V0.
        ("aff_v0", "nv[63] = v0 ^ p;", "nv[63] = v0;"),
        // Taking the walk back without putting P back in its slot.
        ("aff_undo", "        nv[i0 & 63] = p;\n", "        // (P not put back)\n"),
        // A V slice that also takes the V of the next slice.
        ("aff_vslice", "if g >= 0 && (sv >> skv) == 0 {", "if g >= 0 && (sv >> skv) <= 1 {"),
        // A sign slice that also takes the signs of the next one.
        ("aff_sslice", "        if (spat >> ks) != 0 {\n            mine = 0;", "        if (spat >> ks) > 1 {\n            mine = 0;"),
        // The Gray code over the V choices starting at choice 0, not at kv.
        ("aff_gray", "let ix: I32 = kv + (bit as I32);", "let ix: I32 = bit as I32;"),
    ];
    let mut missed = Vec::new();
    for (tag, from, to) in aff_cases {
        let sums = run_native_with(tag, &AFF, "golay_aff_cpu.ysu", (4, 26, 6), Some(("golay_aff.ysu", from, to)),
                                   &[("kv_fix", 2), ("ks_fix", 3)]);
        if counts_wrong(&sums, 32, 8).is_empty() {
            missed.push(format!("{tag}: {sums:x?}"));
        }
    }
    assert!(missed.is_empty(), "changed affine searches that still got every count right:\n{}", missed.join("\n"));
    // Taking the walk back without moving the last free word home changes
    // nothing in this walk: every row is added just after a new unit word is
    // put on top, and every undo is followed by dropping the top word, which
    // is the word that line moves. aff_undo keeps the line so that it undoes
    // aff_add in general; here it must give the same sums without it.
    let moved = run_native_with("aff_undo_move", &AFF, "golay_aff_cpu.ysu", (4, 26, 6),
                                Some(("golay_aff.ysu", "        nv[(f1 - 1) & 63] = nv[i0 & 63];\n", "        // (not moved back)\n")),
                                &[("kv_fix", 2), ("ks_fix", 3)]);
    for (n, v) in &moved {
        assert_eq!(*v, expected(&QUAD_SUMS, *n), "the undo without its move back changed the result at {n}");
    }
}
