#!/usr/bin/env python3
"""Deliberate breaks of the portable-executables change, one at a time.

Usage: breaks.py TREE OUT_DIR KNOWN_AVX_BINARY [--check] [ID ...]

TREE is the Y source tree. Each break replaces pieces of text, then runs its check, writes the
original text back (a fresh write, so the next build sees it), and records whether the check
failed:
  cargo    cargo test of TESTS (a break that does not build counts as not built)
  package  solver/package.sh into a fresh folder (caught when it exits nonzero)
  scan     solver/package/avx_scan.py on KNOWN_AVX_BINARY, a build with AVX in its own code
           (caught when the scan no longer exits 1)
  portfolio  cargo test --release --test cdcl portfolio (the two portfolio tests)
Each run has a time limit. Results go to OUT_DIR/results.json and OUT_DIR/log.txt.
--check only checks that every text to replace occurs exactly once.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

MN = "src/main.rs"
LX = "src/llvm_emitter.rs"
BS = "solver/package/build.sh"
SC = "solver/package/avx_scan.py"
PF = "solver/portfolio.sh"
RS = "solver/package/NamingFeltTooHard"

TESTS = ["portable_binaries", "unknown_flags_are_rejected", "cpu_jit_cli"]

BREAKS = [
    ("X1", "cargo", [(LX, "            .filter(|f| GUI_SYMBOLS.contains(&f.as_str()) && !self.defined_functions.contains(f))",
                      "            .filter(|f| false && GUI_SYMBOLS.contains(&f.as_str()) && !self.defined_functions.contains(f))")],
     "x11: no program counts as calling the GUI surface"),
    ("X2", "cargo", [(MN, "        let clang_result = if gui_calls.is_empty() {\n            std::process::Command::new(\"clang\")\n                .args(&base)\n                .arg(\"-DY_NO_X11\")",
                      "        let clang_result = if gui_calls.is_empty() {\n            std::process::Command::new(\"clang\")\n                .args(&base)\n                .arg(\"-lX11\")")],
     "x11: a program that draws nothing is linked -lX11 (as before)"),
    ("X3", "cargo", [(MN, "        let clang_result = if gui_calls.is_empty() {\n            std::process::Command::new(\"clang\")\n                .args(&base)\n                .arg(\"-DY_NO_X11\")",
                      "        let clang_result = if gui_calls.is_empty() {\n            std::process::Command::new(\"clang\")\n                .args(&base)\n                .arg(\"-DY_NO_X11_\")")],
     "x11: a program that draws nothing gets the real GUI surface without libX11"),
    ("X4", "cargo", [(LX, '    "get_recording_state",\n    "get_replay_duration",\n    "get_replay_duration_idx",\n    "get_voice_recording_state",\n    "init_shadowplay_gui",\n    "is_overlay_visible",\n    "print_microphone_label",\n    "update_shadowplay_gui",\n];\n\npub struct LlvmEmitter',
                      '    "get_replay_duration",\n    "get_replay_duration_idx",\n    "get_voice_recording_state",\n    "init_shadowplay_gui",\n    "is_overlay_visible",\n    "print_microphone_label",\n    "update_shadowplay_gui",\n];\n\npub struct LlvmEmitter')],
     "x11: get_recording_state is left off the GUI list"),
    ("S1", "cargo", [(MN, "        if static_link {\n            base.push(\"-static\");\n        }\n", "")],
     "static: -static is not passed to clang"),
    ("S2", "cargo", [(MN, "        if static_link && !gui_calls.is_empty() {", "        if false && static_link && !gui_calls.is_empty() {")],
     "static: a program calling the GUI surface is not refused (it falls back to the stubs)"),
    ("S3", "cargo", [(MN, "            NOT_LLVM.contains(&a.as_str()) || matches!(a.as_str(), \"--emit-llvm\" | \"--target=llvm\")",
                      "            matches!(a.as_str(), \"--emit-llvm-never\")")],
     "static: accepted beside backends that write no executable"),
    ("S4", "cargo", [(MN, '                        | "--portable"\n                        | "--static"\n                        | "--autotune"',
                      '                        | "--portable"\n                        | "--autotune"')],
     "static: --jit does not refuse it"),
    ("S5", "cargo", [(MN, '        "--portable",\n        "--static",\n        "--autotune",', '        "--portable",\n        "--autotune",')],
     "static: not a known option"),
    ("P1", "cargo", [(LX, "        if !self.host_avx512 {\n            return crate::cpu_gemm::ExactGemmPlan::Unavailable(",
                      "        if false && !self.host_avx512 {\n            return crate::cpu_gemm::ExactGemmPlan::Unavailable(")],
     "portable: the exact GEMM asks this machine for VNNI again"),
    ("P2", "cargo", [(LX, "        self.host_avx512 = profile.has_avx512;\n\n        // Phase 1:", "\n        // Phase 1:")],
     "portable: the target's AVX-512 is set after the bodies (the fast path is lost everywhere)"),
    ("P3", "cargo", [(MN, "        hw_profile.has_avx = false;\n        hw_profile.has_avx512 = false;\n", "        hw_profile.has_avx = false;\n")],
     "portable: --portable leaves AVX-512 on"),
    ("K1", "package", [(BS, '    if ! "$Y" "$s.ysu" --static --portable -O2 -o "$s" > "$s.log" 2>&1; then',
                        '    if ! "$Y" "$s.ysu" --static -O2 -o "$s" > "$s.log" 2>&1; then')],
     "package: the solver is built for this machine's CPU"),
    ("K2", "package", [(BS, '    if ! "$Y" "$s.ysu" --static --portable -O2 -o "$s" > "$s.log" 2>&1; then',
                        '    if ! "$Y" "$s.ysu" --portable -O2 -o "$s" > "$s.log" 2>&1; then')],
     "package: the solver is linked dynamically"),
    ("K3", "scan", [(SC, "            bad = True\n", "            pass\n")],
     "scan: AVX outside glibc's dispatched copies is listed but not failed"),
    ("K4", "scan", [(SC, 'GLIBC_VARIANT = re.compile(r"(avx|evex|_rtm\\b|x86_64_v[34])", re.I)',
                     'GLIBC_VARIANT = re.compile(r"(avx|evex|_rtm\\b|x86_64_v[34]|.)", re.I)')],
     "scan: every function counts as one of glibc's dispatched copies"),
    ("F1", "portfolio", [(PF, '    pf=$W/p$i.lrat\n    if [ $PROOFS = off ]; then pf=/dev/null; fi\n', '    pf=$W/p$i.lrat\n')],
     "proofs: off is ignored, every copy writes its proof"),
    ("F2", "portfolio", [(PF, 'exec "$B/cdcl" "$W/r$i.cnf" "$pf" 0 >', 'exec "$B/cdcl" "$W/r$i.cnf" "$W/p$i.lrat" 0 >')],
     "proofs: the raw copy keeps its proof when proofs are off"),
    ("F3", "portfolio", [(PF, '        pf=$W/p$i.lrat\n        if [ $PROOFS = off ]; then pf=-; fi\n', '        pf=$W/p$i.lrat\n')],
     "proofs: winner.txt names a proof file that was never written"),
    ("F4", "portfolio", [(PF, '    *) echo "portfolio.sh: NTFH_PROOFS is on or off, not', '    *) PROOFS=on ;;\n    x) echo "portfolio.sh: NTFH_PROOFS is on or off, not')],
     "proofs: an unknown value counts as on"),
    ("F5", "portfolio", [(PF, 'case "${NTFH_PROOFS:-on}" in', 'case "${NTFH_PROOFS:-off}" in')],
     "proofs: off by default"),
    ("F6", "portfolio", [(RS, 'answer=$(NTFH_BIN="$here" NTFH_PROOFS=off "$here/portfolio.sh"', 'answer=$(NTFH_BIN="$here" "$here/portfolio.sh"')],
     "command: proofs left on"),
    ("F7", "portfolio", [(RS, "trap 'rm -rf \"$w\"' EXIT\n", "")],
     "command: the temporary folder is left behind"),
    ("F8", "portfolio", [(RS, '    *) echo "NamingFeltTooHard: the portfolio printed \'$answer\'" >&2; exit 2 ;;\nesac\nexit 0',
                          '    *) echo "NamingFeltTooHard: the portfolio printed \'$answer\'" >&2; exit 2 ;;\nesac\nexit $rc')],
     "command: exits with the portfolio's code instead of 0"),
    ("F9", "portfolio", [(RS, 'for p in bvblast cdcl portfolio.sh; do', 'for p in bvblast portfolio.sh; do')],
     "command: a missing cdcl is not noticed (the answer is unknown, not an error)"),
]


def run(cmd, cwd, log, limit):
    t = time.time()
    try:
        p = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=limit, text=True)
        out, code = p.stdout, p.returncode
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or b"").decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
        code = "timeout"
    log.write(f"$ {' '.join(cmd)}  [{code}, {time.time() - t:.1f} s]\n")
    return code, out


def failed_tests(out):
    return sorted({l.split()[1] for l in out.splitlines() if l.startswith("test ") and l.rstrip().endswith("FAILED")})


def main():
    args = sys.argv[1:]
    check_only = "--check" in args
    args = [a for a in args if a != "--check"]
    tree, out_dir, known_avx = args[0], args[1], args[2]
    only = set(args[3:])
    bad = 0
    for bid, _, edits, _ in BREAKS:
        for rel, old, new in edits:
            n = open(os.path.join(tree, rel)).read().count(old)
            if n != 1:
                print(f"{bid}: the text to break occurs {n} times in {rel}")
                bad += 1
            if old == new:
                print(f"{bid}: changes nothing")
                bad += 1
    if bad or check_only:
        print(f"{len(BREAKS)} breaks, {bad} with a problem")
        sys.exit(1 if bad else 0)
    os.makedirs(out_dir, exist_ok=True)
    rpath = os.path.join(out_dir, "results.json")
    results = json.load(open(rpath)) if os.path.exists(rpath) else []
    done = {r["id"] for r in results}
    log = open(os.path.join(out_dir, "log.txt"), "a")
    tests = []
    for t in TESTS:
        tests += ["--test", t]
    for bid, kind, edits, what in BREAKS:
        if (only and bid not in only) or (not only and bid in done):
            continue
        originals = {rel: open(os.path.join(tree, rel)).read() for rel, _, _ in edits}
        changed = dict(originals)
        for rel, old, new in edits:
            changed[rel] = changed[rel].replace(old, new)
        log.write(f"\n=== {bid}: {what}\n")
        log.flush()
        t0 = time.time()
        for rel, text in changed.items():
            with open(os.path.join(tree, rel), "w") as f:
                f.write(text)
        built, fails = True, []
        try:
            if kind == "cargo":
                code, out = run(["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=16G", "-p", "MemorySwapMax=0",
                                 "cargo", "test", "--no-fail-fast"] + tests, tree, log, 1800)
                built = "error: could not compile" not in out
                fails = failed_tests(out)
                log.write("\n".join(l for l in out.splitlines()
                                    if "FAILED" in l or "test result" in l or l.startswith("error")
                                    or "Running tests/" in l or "panicked at" in l) + "\n")
                caught = bool(fails)
            elif kind == "package":
                tmp = tempfile.mkdtemp(prefix="brk_pkg_", dir=out_dir)
                code, out = run(["bash", "solver/package.sh", tmp], tree, log, 2400)
                log.write("\n".join(l for l in out.splitlines() if "CHECK FAILED" in l or "OTHER" in l[:9] or "instructions;" in l) + "\n")
                caught = code != 0
                fails = sorted({l.strip()[:120] for l in out.splitlines() if "CHECK FAILED" in l})
                shutil.rmtree(tmp, ignore_errors=True)
            elif kind == "portfolio":
                code, out = run(["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=16G", "-p", "MemorySwapMax=0",
                                 "cargo", "test", "--release", "--test", "cdcl", "portfolio"], tree, log, 900)
                built = "error: could not compile" not in out
                fails = failed_tests(out)
                log.write("\n".join(l for l in out.splitlines()
                                    if "FAILED" in l or "test result" in l or l.startswith("error") or "panicked at" in l) + "\n")
                caught = bool(fails)
            else:
                code, out = run(["python3", "-I", SC, known_avx], tree, log, 300)
                log.write(out[-600:] + "\n")
                caught = code != 1
                fails = [f"scan exit {code}"] if caught else []
        finally:
            for rel, text in originals.items():
                with open(os.path.join(tree, rel), "w") as f:
                    f.write(text)
        results = [r for r in results if r["id"] != bid]
        results.append({"id": bid, "kind": kind, "files": sorted(originals), "what": what, "built": built,
                        "exit": code, "failed": fails, "caught": caught, "seconds": round(time.time() - t0, 1)})
        log.write(f"--> {bid}: {'CAUGHT' if caught else 'MISSED'} built={built} {fails}\n")
        log.flush()
        with open(rpath, "w") as f:
            json.dump(results, f, indent=1)
    print(sum(r["caught"] for r in results), "of", len(results), "caught")


if __name__ == "__main__":
    main()
