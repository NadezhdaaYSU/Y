"""FIFO watch lists: a new or moved watch goes to the END of its literal's list (CaDiCaL's
order), not the front. Tails live in head[nl + lit] (head is made twice as long).
    python3 -I fifo.py IN.ysu OUT.ysu"""
import sys
s = open(sys.argv[1]).read()
reps = [
 ("        mark.push(0);\n        i = i + 1;\n    }\n",
  "        mark.push(0);\n        i = i + 1;\n    }\n    i = 0;\n    @invariant(i >= 0)\n    while i < nl {\n        head.push(0 - 1);\n        i = i + 1;\n    }\n"),
 ("    nxt.push(head[l0]);\n    head[l0] = (2 * c) as I32;\n    nxt.push(head[l1]);\n    head[l1] = (2 * c + 1) as I32;\n",
  "    let hn: I64 = head.len() / 2;\n    nxt.push(0 - 1);\n    nxt.push(0 - 1);\n"
  "    let t0: I64 = head[hn + l0] as I64;\n    if t0 >= 0 {\n        nxt[t0] = (2 * c) as I32;\n    } else {\n        head[l0] = (2 * c) as I32;\n    }\n"
  "    head[hn + l0] = (2 * c) as I32;\n"
  "    let t1: I64 = head[hn + l1] as I64;\n    if t1 >= 0 {\n        nxt[t1] = (2 * c + 1) as I32;\n    } else {\n        head[l1] = (2 * c + 1) as I32;\n    }\n"
  "    head[hn + l1] = (2 * c + 1) as I32;\n"),
 ("             tpos: &mut Vec<I64>, g: &mut Vec<I64>) -> I64 {\n    @invariant(true)\n    while g[0] < trail.len() {\n",
  "             tpos: &mut Vec<I64>, g: &mut Vec<I64>) -> I64 {\n    let hn: I64 = head.len() / 2;\n    @invariant(true)\n    while g[0] < trail.len() {\n"),
 ("                if prev < 0 {\n                    head[fl] = nx as I32;\n                } else {\n                    nxt[prev] = nx as I32;\n                }\n                s = nx;\n",
  "                if prev < 0 {\n                    head[fl] = nx as I32;\n                } else {\n                    nxt[prev] = nx as I32;\n                }\n                if nx < 0 {\n                    head[hn + fl] = prev as I32;\n                }\n                s = nx;\n"),
 ("                        nxt[s] = head[x];\n                        head[x] = s as I32;\n",
  "                        if nx < 0 {\n                            head[hn + fl] = prev as I32;\n                        }\n"
  "                        nxt[s] = 0 - 1;\n                        let tx: I64 = head[hn + x] as I64;\n"
  "                        if tx >= 0 {\n                            nxt[tx] = s as I32;\n                        } else {\n                            head[x] = s as I32;\n                        }\n"
  "                        head[hn + x] = s as I32;\n"),
]
for a, b in reps:
    assert s.count(a) == 1, (a[:60], s.count(a))
    s = s.replace(a, b)
open(sys.argv[2], "w").write(s)
