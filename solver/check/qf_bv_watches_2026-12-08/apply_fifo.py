"""The watch-order change as committed: solver/cdcl.ysu of a3c7922 in, the new one out.
    python3 -I apply_fifo.py IN.ysu OUT.ysu"""
import sys
s = open(sys.argv[1]).read()
reps = [
 ("// first two positions; cid[c] its LRAT id. Watch lists are linked lists of\n// slots 2c + w through head[l] and nxt[slot].\n",
  "// first two positions; cid[c] its LRAT id. Watch lists are linked lists of\n"
  "// slots 2c + w through head[l] and nxt[slot]; head has two halves, the\n"
  "// second holding each list's last slot (head[hn + l], hn = head.len() / 2,\n"
  "// -1 for an empty list). A new or moved watch goes to the end of its list,\n"
  "// as CaDiCaL does, so propagation visits a literal's watches oldest first.\n"
  "// Where a moved watch goes is what counts: put at the front, the learnt\n"
  "// clauses grew long (on SMT-COMP's brummayerbiere3/minxor016, 29.2 literals\n"
  "// at 30,000 conflicts against 24.9 now, 37.6 by 200,000) and no answer came\n"
  "// in 600 s, against 34,457 conflicts now. New clauses' place matters little.\n"),
 ("// Adds clause `lem` (at least two literals, watched at 0 and 1) with id.\n",
  "// Adds clause `lem` (at least two literals, watched at 0 and 1) with id,\n// each watch at the end of its literal's list.\n"),
 ("    nxt.push(head[l0]);\n    head[l0] = (2 * c) as I32;\n    nxt.push(head[l1]);\n    head[l1] = (2 * c + 1) as I32;\n",
  "    let hn: I64 = head.len() / 2;\n    nxt.push(0 - 1);\n    nxt.push(0 - 1);\n"
  "    let t0: I64 = head[hn + l0] as I64;\n    if t0 >= 0 {\n        nxt[t0] = (2 * c) as I32;\n    } else {\n        head[l0] = (2 * c) as I32;\n    }\n"
  "    head[hn + l0] = (2 * c) as I32;\n"
  "    let t1: I64 = head[hn + l1] as I64;\n    if t1 >= 0 {\n        nxt[t1] = (2 * c + 1) as I32;\n    } else {\n        head[l1] = (2 * c + 1) as I32;\n    }\n"
  "    head[hn + l1] = (2 * c + 1) as I32;\n"),
 ("             tpos: &mut Vec<I64>, g: &mut Vec<I64>) -> I64 {\n    @invariant(true)\n    while g[0] < trail.len() {\n",
  "             tpos: &mut Vec<I64>, g: &mut Vec<I64>) -> I64 {\n    let hn: I64 = head.len() / 2;\n    @invariant(true)\n    while g[0] < trail.len() {\n"),
 ("                // a deleted clause: unlink its slot\n                if prev < 0 {\n                    head[fl] = nx as I32;\n                } else {\n                    nxt[prev] = nx as I32;\n                }\n                s = nx;\n",
  "                // a deleted clause: unlink its slot (and if it was the\n                // last, the one before it is now)\n"
  "                if prev < 0 {\n                    head[fl] = nx as I32;\n                } else {\n                    nxt[prev] = nx as I32;\n                }\n"
  "                if nx < 0 {\n                    head[hn + fl] = prev as I32;\n                }\n                s = nx;\n"),
 ("                        nxt[s] = head[x];\n                        head[x] = s as I32;\n",
  "                        if nx < 0 {\n                            head[hn + fl] = prev as I32;\n                        }\n"
  "                        // the watch moves to the end of x's list\n"
  "                        nxt[s] = 0 - 1;\n                        let tx: I64 = head[hn + x] as I64;\n"
  "                        if tx >= 0 {\n                            nxt[tx] = s as I32;\n                        } else {\n                            head[x] = s as I32;\n                        }\n"
  "                        head[hn + x] = s as I32;\n"),
 ("        mark.push(0);\n        i = i + 1;\n    }\n",
  "        mark.push(0);\n        i = i + 1;\n    }\n    // the second half of head: each list's last slot\n"
  "    i = 0;\n    @invariant(i >= 0)\n    while i < nl {\n        head.push(0 - 1);\n        i = i + 1;\n    }\n"),
]
for a, b in reps:
    assert s.count(a) == 1, (a[:70], s.count(a))
    s = s.replace(a, b)
open(sys.argv[2], "w").write(s)
