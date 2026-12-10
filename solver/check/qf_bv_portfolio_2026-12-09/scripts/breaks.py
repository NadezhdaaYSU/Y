"""Deliberate breaks of cdcl's setting and of portfolio.sh, one at a time: each applied to the
repository's file, then tests/cdcl.rs run (all of it for a break of cdcl.ysu; the three tests of the
setting and the portfolio for a break of portfolio.sh, the only tests that run it), then the file
written back (a fresh write, so a fresh mtime). Prints one line per break: caught or SURVIVED, and
which tests failed.

    python3 -I breaks.py REPO OUT.txt
"""
import os, re, subprocess, sys
repo, out = sys.argv[1:3]
B = [
    ("solver/cdcl.ysu", "setting 1 ignored", "    if cfg == 1 {\n        stable = 1;", "    if cfg == 1 {\n        stable = 0;"),
    ("solver/cdcl.ysu", "every run starts stable", "    if cfg == 1 {\n        stable = 1;", "    if cfg <= 1 {\n        stable = 1;"),
    ("solver/cdcl.ysu", "any digit accepted", "if cfg < 0 || cfg > 1 {", "if cfg < 0 || cfg > 9 {"),
    ("solver/cdcl.ysu", "the setting's length unchecked", "if cs.len() != 1 {", "if cs.len() < 1 {"),
    ("solver/cdcl.ysu", "a third argument refused", "if args_len() != 2 && args_len() != 3 {", "if args_len() != 2 {"),
    ("solver/cdcl.ysu", "a fourth argument accepted", "if args_len() != 2 && args_len() != 3 {", "if args_len() < 2 {"),
    ("solver/cdcl.ysu", "setting 1 read as 0", "        cfg = (cs[0] as I64) - 48;", "        cfg = (cs[0] as I64) - 49;"),
    ("solver/portfolio.sh", "losers not stopped", '        for pid in "${!who[@]}"; do kill -KILL -- "-$pid" 2> /dev/null; done\n', ""),
    ("solver/portfolio.sh", "a loser's process stopped, not its group", 'kill -KILL -- "-$pid"', 'kill -KILL -- "$pid"'),
    ("solver/portfolio.sh", "the main copy limited too", '    if [ "$i" -gt 0 ]; then lim=$HELPER_KB; fi', "    lim=$HELPER_KB"),
    ("solver/portfolio.sh", "helpers not limited", '    if [ "$i" -gt 0 ]; then lim=$HELPER_KB; fi\n', ""),
    ("solver/portfolio.sh", "never the main copy alone", 'if [ "$size" -gt "$SOLO" ]; then', "if false; then"),
    ("solver/portfolio.sh", "alone at NTFH_SOLO_BYTES itself", 'if [ "$size" -gt "$SOLO" ]; then', 'if [ "$size" -ge "$SOLO" ]; then'),
    ("solver/portfolio.sh", "a raw winner named with the main CNF and map", "cnf=$W/r$i.cnf; map=$W/r$i.map; else", "cnf=$W/f.cnf; map=$W/f.map; else"),
    ("solver/portfolio.sh", "the winner's files deleted too", 'if [ "$j" != "$i" ]; then rm', "if true; then rm"),
    ("solver/portfolio.sh", "any copy that ends wins", "    if [ $rc -eq 10 ] || [ $rc -eq 20 ]; then", "    if true; then"),
    ("solver/portfolio.sh", "sat and unsat swapped", "if [ $rc -eq 10 ]; then answer=sat; else answer=unsat; fi", "if [ $rc -eq 20 ]; then answer=sat; else answer=unsat; fi"),
    ("solver/portfolio.sh", "no answer exits 0 (as before)", 'if [ "$answer" = unknown ]; then code=$main_rc; fi\n', ""),
    ("solver/portfolio.sh", "no answer exits with the last copy's code", '    if [ "$i" -eq 0 ]; then main_rc=$rc; fi', "    main_rc=$rc"),
    ("solver/portfolio.sh", "bvblast's failure not passed on", "    echo unknown\n    exit $rc\n", "    echo unknown\n    exit 0\n"),
    ("solver/portfolio.sh", "the raw copy solves the main CNF", 'exec "$B/cdcl" "$W/r$i.cnf"', 'exec "$B/cdcl" "$W/f.cnf"'),
    ("solver/portfolio.sh", "the raw copy blasted with the rules", '"$B/bvblast" -raw "$P"', '"$B/bvblast" "$P"'),
    ("solver/portfolio.sh", "every copy given setting 0", 'exec "$B/cdcl" "$W/f.cnf" "$W/p$i.lrat" "$s"', 'exec "$B/cdcl" "$W/f.cnf" "$W/p$i.lrat" 0'),
    ("solver/portfolio.sh", "a copy's output not kept", '"$W/p$i.lrat" "$s" > "$W/o$i.txt"', '"$W/p$i.lrat" "$s" > /dev/null'),
    ("solver/portfolio.sh", "the default settings one copy", "SETTINGS=${NTFH_SETTINGS:-0 raw 1}", "SETTINGS=${NTFH_SETTINGS:-0}"),
    ("solver/portfolio.sh", "the default helper limit changed", "HELPER_KB=${NTFH_HELPER_KB:-1400000}", "HELPER_KB=${NTFH_HELPER_KB:-1000000}"),
]
only = sys.argv[3:] 
lines = []
for k, (rel, name, old, new) in enumerate(B, 1):
    if only and str(k) not in only:
        continue
    path = os.path.join(repo, rel)
    orig = open(path).read()
    assert orig.count(old) == 1, (k, name, orig.count(old))
    open(path, "w").write(orig.replace(old, new))
    try:
        filt = [] if rel.endswith(".ysu") else ["a_setting", "the_portfolio"]
        cmd = ["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=16G", "-p", "MemorySwapMax=0",
               "-p", "OOMPolicy=continue", "nice", "-n", "10", "cargo", "test", "--release", "--test", "cdcl",
               "--", "--test-threads=4"] + filt
        p = subprocess.run(cmd, cwd=repo, capture_output=True, text=True, timeout=3600)
        failed = re.findall(r"^test (\S+) \.\.\. FAILED", p.stdout, re.M)
        res = re.search(r"test result: \w+\. (\d+) passed; (\d+) failed", p.stdout)
        verdict = "caught" if failed or p.returncode != 0 else "SURVIVED"
        line = f"{k:2d} {verdict:8s} {rel} | {name} | failed: {', '.join(failed) or '-'}" + \
               (f" ({res.group(1)} passed, {res.group(2)} failed)" if res else " (no result line)")
    except subprocess.TimeoutExpired:
        line = f"{k:2d} TIMEOUT  {rel} | {name}"
    finally:
        open(path, "w").write(orig)
    print(line, flush=True)
    lines.append(line)
open(out, "a").write("\n".join(lines) + "\n")
