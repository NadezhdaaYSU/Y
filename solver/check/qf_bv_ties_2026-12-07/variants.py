"""Makes the experimental cdcl.ysu versions of this record from commit ca0bd80's solver/cdcl.ysu.

    python3 -I variants.py REPO OUTDIR

Each version is ca0bd80's source with the replacements below (each text must occur once).
Build each with `target/release/Y NAME.ysu -o NAME`. S: stable phases only. F: focused
only. S_*: S with one part of stable mode off. S_chk: S printing, every 1000th decision,
how many free variables have a higher activity than the one decided. S_tie, T: S and the
full solver with the tie rule of this commit. T1, T2, T8: T with three of the breaks
(breaks.py) that the first test did not catch.
"""
import os, subprocess, sys

REPO, OUT = sys.argv[1], sys.argv[2]
src = subprocess.run(["git", "show", "ca0bd80:solver/cdcl.ysu"], cwd=REPO, capture_output=True, check=True,
                     text=True).stdout
H = "4000000000000000000"
STABLE = [("let mut stable: I64 = 0;", "let mut stable: I64 = 1;"),
          ("let mut mode_end: I64 = 1000;", f"let mut mode_end: I64 = {H};")]
UP_OLD = "        if act[pv] >= act[v] {"
UP_NEW = "        if act[pv] > act[v] || (act[pv] == act[v] && pv < v) {"
CH_OLD = "            if act[heap[ch + 1] as I64] > act[heap[ch] as I64] {"
CH_NEW = ("            let ca: I64 = heap[ch + 1] as I64;\n            let cb: I64 = heap[ch] as I64;\n"
          "            if act[ca] > act[cb] || (act[ca] == act[cb] && ca < cb) {")
ST_OLD = "        if act[cv] <= act[v] {"
ST_NEW = "        if act[cv] < act[v] || (act[cv] == act[v] && cv > v) {"
TIE = [(UP_OLD, UP_NEW), (CH_OLD, CH_NEW), (ST_OLD, ST_NEW)]
REPH = """                    if rk == 1 {
                        phase[rv] = 1;
                    }
                    if rk == 3 {
                        phase[rv] = 0;
                    }"""
CHK_AT = """            @invariant(true)
            while heap.len() > 0 && d < 0 {
                let v: I64 = heap_pop(&mut heap, &mut pos, &act);
                if lv[2 * v] == 0 && elim[v] == 0 {
                    d = v;
                }
            }
"""
CHK = CHK_AT + """            if d >= 0 && dfix < 0 && g[3] % 1000 == 0 {
                let mut hb: I64 = 0;
                let mut hf: I64 = 0;
                let mut hv: I64 = 1;
                @invariant(hv >= 1)
                while hv <= nvb {
                    if lv[2 * hv] == 0 && elim[hv] == 0 && hv != d {
                        hf = hf + 1;
                        if act[hv] > act[d] {
                            hb = hb + 1;
                        }
                    }
                    hv = hv + 1;
                }
                print("c heapcheck decision ");
                print_int(g[3]);
                print(" free ");
                print_int(hf);
                print(" higher ");
                print_int(hb);
                println("");
            }
"""
V = {
    "S": STABLE,
    "F": STABLE[1:],
    "S_noreph": STABLE + [("let mut rph_lim: I64 = 1000;", f"let mut rph_lim: I64 = {H};"),
                          ("rph_lim = g[2] + 1000 * (rph_n + 1);", f"rph_lim = {H};")],
    "S_notgt": STABLE + [("if stable == 1 && tgt[d] >= 0 {", "if stable == 7 && tgt[d] >= 0 {")],
    "S_ph0": STABLE + [("phase.push(1);", "phase.push(0);"),
                       (REPH, REPH.replace("phase[rv] = 1;", "phase[rv] = 7;").replace("phase[rv] = 0;", "phase[rv] = 1;")
                        .replace("phase[rv] = 7;", "phase[rv] = 0;"))],
    "S_nosimp": STABLE + [("simp_next = g[2] + 2000 * simp_n;", "simp_next = 0;")],
    "S_noreduce": STABLE + [("reduce_at = g[2] + 2000 + 300 * reduces;", f"reduce_at = {H};"),
                            ("let mut reduce_at: I64 = 2000;", f"let mut reduce_at: I64 = {H};")],
    "S_chk": STABLE + [(CHK_AT, CHK)],
    "S_tie": STABLE + TIE,
    "T": TIE,
    "T1": TIE + [(UP_NEW, UP_OLD)],
    "T2": TIE + [(UP_NEW, "        if act[pv] > act[v] {")],
    "T8": TIE + [(ST_NEW, "        if act[cv] < act[v] {")],
}
os.makedirs(OUT, exist_ok=True)
for name, reps in V.items():
    s = src
    for old, new in reps:
        assert s.count(old) == 1, f"{name}: {old[:50]!r} occurs {s.count(old)} times"
        s = s.replace(old, new)
    open(os.path.join(OUT, name + ".ysu"), "w").write(s)
    print(name)
