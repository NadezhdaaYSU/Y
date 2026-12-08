"""STAT: HEAD's cdcl.ysu printing statistics every 10,000 conflicts and stopping at LIMIT conflicts.
    python3 -I make_stats.py SRC OUT LIMIT"""
import sys
src, out, limit = sys.argv[1], sys.argv[2], int(sys.argv[3])
s = open(src).read()
reps = [
 ("    let mut reduces: I64 = 0;\n",
  "    let mut reduces: I64 = 0;\n    let mut st_pre: I64 = 0;\n    let mut st_lits: I64 = 0;\n    let mut st_lbd: I64 = 0;\n    let mut st_sw: I64 = 0;\n"),
 ("            @invariant(true)\n            while lem.len() > mw {",
  "            st_pre = st_pre + lem.len();\n            @invariant(true)\n            while lem.len() > mw {"),
 ("            let lbf: F64 = lb as F64;\n",
  "            let lbf: F64 = lb as F64;\n            st_lits = st_lits + lem.len();\n            st_lbd = st_lbd + lb;\n"),
 ("                stable = 1 - stable;\n", "                stable = 1 - stable;\n                st_sw = st_sw + 1;\n"),
 ("            g[2] = g[2] + 1;\n",
  "            g[2] = g[2] + 1;\n"
  "            if g[2] % 10000 == 0 {\n"
  "                print(\"c stat conflicts \");\n                print_int(g[2]);\n"
  "                print(\" decisions \");\n                print_int(g[3]);\n"
  "                print(\" props \");\n                print_int(g[4]);\n"
  "                print(\" restarts \");\n                print_int(g[8]);\n"
  "                print(\" reduces \");\n                print_int(reduces);\n"
  "                print(\" switches \");\n                print_int(st_sw);\n"
  "                print(\" stable \");\n                print_int(stable);\n"
  "                print(\" learnt_live \");\n                print_int(lrn.len());\n"
  "                print(\" pre_x100 \");\n                print_int(100 * st_pre / (g[2] - 1));\n"
  "                print(\" size_x100 \");\n                print_int(100 * st_lits / (g[2] - 1));\n"
  "                print(\" lbd_x100 \");\n                print_int(100 * st_lbd / (g[2] - 1));\n"
  "                print(\" simp \");\n                print_int(simp_n);\n"
  "                print(\" lvl0 \");\n                print_int(g[6]);\n"
  "                println(\"\");\n"
  f"                if g[2] >= {limit} {{\n                    return 0;\n                }}\n"
  "            }\n"),
]
for a, b in reps:
    assert s.count(a) == 1, a
    s = s.replace(a, b)
open(out, "w").write(s)
