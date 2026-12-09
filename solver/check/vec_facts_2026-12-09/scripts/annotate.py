"""Annotate cdcl.ysu with @min_len/@elems facts (B, 2026-12-09). Same program:
vectors built by push loops become Vec::filled, a few functions take nvb."""
import sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
def rep(old, new, count=1):
    global s
    n = s.count(old)
    assert n == count, (old[:100], n)
    s = s.replace(old, new)

NVB = "@bounds(0, 1073741823) nvb: I64"
# enqueue
rep("""fn enqueue(l: I64, r: I64, lv: &mut Vec<I32>, level: &mut Vec<I32>, reason: &mut Vec<I32>,
           trail: &mut Vec<I32>, tpos: &mut Vec<I64>, g: &Vec<I64>) {""",
"""fn enqueue(@bounds(0, 2 * nvb + 1) l: I64, r: I64, @min_len(2 * nvb + 2) lv: &mut Vec<I32>,
           @min_len(nvb + 1) level: &mut Vec<I32>, @min_len(nvb + 1) reason: &mut Vec<I32>,
           @elems(0, 2 * nvb + 1) trail: &mut Vec<I32>, @min_len(nvb + 1) tpos: &mut Vec<I64>,
           @min_len(10) g: &Vec<I64>, """ + NVB + """) {""")
rep("enqueue(other, c, lv, level, reason, trail, tpos, g);", "enqueue(other, c, lv, level, reason, trail, tpos, g, nvb);")
rep("&mut trail, &mut tpos, &g);", "&mut trail, &mut tpos, &g, nvb);", 6)
# bump
rep("fn bump(v: I64, act: &mut Vec<F64>, fg: &mut Vec<F64>, heap: &mut Vec<I32>, pos: &mut Vec<I32>) {",
    "fn bump(@bounds(0, nvb) v: I64, @min_len(nvb + 1) act: &mut Vec<F64>, @min_len(5) fg: &mut Vec<F64>,\n        heap: &mut Vec<I32>, pos: &mut Vec<I32>, " + NVB + ") {")
rep("&mut act, &mut fg, &mut heap, &mut pos);", "&mut act, &mut fg, &mut heap, &mut pos, nvb);", 2)
# q_bump
rep("""fn q_bump(v: I64, qprev: &mut Vec<I32>, qnext: &mut Vec<I32>, qst: &mut Vec<I64>, qg: &mut Vec<I64>,
          lv: &Vec<I32>) {""",
"""fn q_bump(@bounds(0, nvb) v: I64, @min_len(nvb + 1) qprev: &mut Vec<I32>, @min_len(nvb + 1) qnext: &mut Vec<I32>,
          @min_len(nvb + 1) qst: &mut Vec<I64>, @min_len(4) qg: &mut Vec<I64>,
          @min_len(2 * nvb + 2) lv: &Vec<I32>, """ + NVB + """) {""")
rep("q_bump(qbl[qb], &mut qprev, &mut qnext, &mut qst, &mut qg, &lv);",
    "q_bump(qbl[qb], &mut qprev, &mut qnext, &mut qst, &mut qg, &lv, nvb);")
# attach
rep("""fn attach(lem: &Vec<I32>, id: I64, lits: &mut Vec<I32>, cs: &mut Vec<I64>, clen: &mut Vec<I32>,
          cid: &mut Vec<I64>, head: &mut Vec<I32>, nxt: &mut Vec<I32>) -> I64 {""",
"""fn attach(lem: &Vec<I32>, id: I64, @elems(0, 2 * nvb + 1) lits: &mut Vec<I32>, cs: &mut Vec<I64>, clen: &mut Vec<I32>,
          cid: &mut Vec<I64>, @min_len(4 * nvb + 4) head: &mut Vec<I32>, nxt: &mut Vec<I32>,
          """ + NVB + """) -> I64 {""")
rep("&mut lits, &mut cs, &mut clen, &mut cid, &mut head, &mut nxt);",
    "&mut lits, &mut cs, &mut clen, &mut cid, &mut head, &mut nxt, nvb);", 5)
# head.len() / 2 is 2 * nvb + 2: head is filled with 2 * nl entries and never grows
rep("    let hn: I64 = head.len() / 2;\n    nxt.push(0 - 1);", "    let hn: I64 = 2 * nvb + 2;\n    nxt.push(0 - 1);")
# propagate
rep("""fn propagate(lits: &mut Vec<I32>, cs: &Vec<I64>, clen: &Vec<I32>, dead: &Vec<I32>, head: &mut Vec<I32>, nxt: &mut Vec<I32>,
             lv: &mut Vec<I32>, level: &mut Vec<I32>, reason: &mut Vec<I32>, trail: &mut Vec<I32>,
             tpos: &mut Vec<I64>, g: &mut Vec<I64>) -> I64 {
    let hn: I64 = head.len() / 2;""",
"""fn propagate(@elems(0, 2 * nvb + 1) lits: &mut Vec<I32>, cs: &Vec<I64>, clen: &Vec<I32>, dead: &Vec<I32>,
             @min_len(4 * nvb + 4) head: &mut Vec<I32>, nxt: &mut Vec<I32>,
             @min_len(2 * nvb + 2) lv: &mut Vec<I32>, @min_len(nvb + 1) level: &mut Vec<I32>,
             @min_len(nvb + 1) reason: &mut Vec<I32>, @elems(0, 2 * nvb + 1) trail: &mut Vec<I32>,
             @min_len(nvb + 1) tpos: &mut Vec<I64>, @min_len(10) g: &mut Vec<I64>, """ + NVB + """) -> I64 {
    let hn: I64 = 2 * nvb + 2;""")
# emit_units
rep("""fn emit_units(lits: &Vec<I32>, cs: &Vec<I64>, clen: &Vec<I32>, cid: &Vec<I64>, reason: &Vec<I32>,
              trail: &Vec<I32>, uid: &mut Vec<I64>, g: &mut Vec<I64>, lem: &mut Vec<I32>, hints: &mut Vec<I64>,
              out: &mut Vec<U8>) {""",
"""fn emit_units(@elems(0, 2 * nvb + 1) lits: &Vec<I32>, cs: &Vec<I64>, clen: &Vec<I32>, cid: &Vec<I64>,
              @min_len(nvb + 1) reason: &Vec<I32>, @elems(0, 2 * nvb + 1) trail: &Vec<I32>,
              @min_len(nvb + 1) uid: &mut Vec<I64>, @min_len(10) g: &mut Vec<I64>, lem: &mut Vec<I32>, hints: &mut Vec<I64>,
              out: &mut Vec<U8>, """ + NVB + """) {""")
rep("&mut uid, &mut g, &mut lem, &mut hints, &mut out);", "&mut uid, &mut g, &mut lem, &mut hints, &mut out, nvb);")
# sift / sort_by_tpos
rep("fn sift(mv: &mut Vec<I64>, tpos: &Vec<I64>, i0: I64, n: I64) {",
    "fn sift(@elems(0, nvb) mv: &mut Vec<I64>, @min_len(nvb + 1) tpos: &Vec<I64>, i0: I64, n: I64, " + NVB + ") {")
rep("fn sort_by_tpos(mv: &mut Vec<I64>, tpos: &Vec<I64>) {",
    "fn sort_by_tpos(@elems(0, nvb) mv: &mut Vec<I64>, @min_len(nvb + 1) tpos: &Vec<I64>, " + NVB + ") {")
rep("sift(mv, tpos, i, n);", "sift(mv, tpos, i, n, nvb);")
rep("sift(mv, tpos, 0, e);", "sift(mv, tpos, 0, e, nvb);")
rep("sort_by_tpos(&mut mv, &tpos);", "sort_by_tpos(&mut mv, &tpos, nvb);")
rep("sort_by_tpos(&mut qbl, &qst);", "sort_by_tpos(&mut qbl, &qst, nvb);")
# propagate's calls: add nvb as the last argument (the calls span lines)
import re
n_calls = 0
def add_nvb(m):
    global n_calls
    n_calls += 1
    return m.group(0)[:-2] + ", nvb);"
s = re.sub(r"propagate\(&mut lits,[^;]*?\);", add_nvb, s)
assert n_calls == 3, n_calls

# main: the arrays
rep("""    let nl: I64 = 2 * nv + 2;
    let mut lits: Vec<I32> = Vec::new();""", """    let nl: I64 = 2 * nvb + 2;
    @elems(0, nl - 1)
    let mut lits: Vec<I32> = Vec::new();""")
rep("""    let mut head: Vec<I32> = Vec::new();
    let mut nxt: Vec<I32> = Vec::new();
    let mut lv: Vec<I32> = Vec::new();
    let mut mark: Vec<I32> = Vec::new();
    let mut i: I64 = 0;
    @invariant(i >= 0)
    while i < nl {
        head.push(0 - 1);
        lv.push(0);
        mark.push(0);
        i = i + 1;
    }
    // the second half of head: each list's last slot
    i = 0;
    @invariant(i >= 0)
    while i < nl {
        head.push(0 - 1);
        i = i + 1;
    }
    let mut level: Vec<I32> = Vec::new();
    let mut reason: Vec<I32> = Vec::new();
    let mut uid: Vec<I64> = Vec::new();
    let mut seen: Vec<I32> = Vec::new();
    let mut act: Vec<F64> = Vec::new();
    let mut phase: Vec<I32> = Vec::new();
    let mut pos: Vec<I32> = Vec::new();
    i = 0;
    @invariant(i >= 0)
    while i <= nvb {
        level.push(0);
        reason.push(0 - 1);
        uid.push(0);
        seen.push(0);
        act.push(0.0);
        phase.push(1);
        pos.push(0 - 1);
        i = i + 1;
    }""", """    // head: each literal's first watch, then (the second half) its last
    @min_len(2 * nl)
    let mut head: Vec<I32> = Vec::filled(2 * nl, 0 - 1);
    let mut nxt: Vec<I32> = Vec::new();
    @min_len(nl)
    let mut lv: Vec<I32> = Vec::filled(nl, 0);
    let mut mark: Vec<I32> = Vec::filled(nl, 0);
    let mut i: I64 = 0;
    @min_len(nvb + 1)
    let mut level: Vec<I32> = Vec::filled(nvb + 1, 0);
    @min_len(nvb + 1)
    let mut reason: Vec<I32> = Vec::filled(nvb + 1, 0 - 1);
    @min_len(nvb + 1)
    let mut uid: Vec<I64> = Vec::filled(nvb + 1, 0);
    @min_len(nvb + 1)
    let mut seen: Vec<I32> = Vec::filled(nvb + 1, 0);
    @min_len(nvb + 1)
    let mut act: Vec<F64> = Vec::filled(nvb + 1, 0.0);
    @min_len(nvb + 1)
    let mut phase: Vec<I32> = Vec::filled(nvb + 1, 1);
    let mut pos: Vec<I32> = Vec::filled(nvb + 1, 0 - 1);""")
rep("""    let mut qprev: Vec<I32> = Vec::new();
    let mut qnext: Vec<I32> = Vec::new();
    let mut qst: Vec<I64> = Vec::new();
    let mut qg: Vec<I64> = Vec::new();
    let mut qbl: Vec<I64> = Vec::new();""", """    @min_len(nvb + 1)
    let mut qprev: Vec<I32> = Vec::filled(nvb + 1, 0 - 1);
    @min_len(nvb + 1)
    let mut qnext: Vec<I32> = Vec::filled(nvb + 1, 0 - 1);
    @min_len(nvb + 1)
    let mut qst: Vec<I64> = Vec::filled(nvb + 1, 0);
    @min_len(4)
    let mut qg: Vec<I64> = Vec::filled(4, 0);
    @elems(0, nvb)
    let mut qbl: Vec<I64> = Vec::new();""")
rep("""    let mut rsb: Vec<I64> = Vec::new();
    let mut bmk: Vec<I64> = Vec::new();
    qg.push(0 - 1);
    qg.push(0 - 1);
    qg.push(0);
    qg.push(0);
    i = 0;
    @invariant(i >= 0)
    while i <= nvb {
        qprev.push(0 - 1);
        qnext.push(0 - 1);
        qst.push(0);
        bmk.push(0 - 1);
        i = i + 1;
    }""", """    @elems(0, nvb)
    let mut rsb: Vec<I64> = Vec::new();
    @min_len(nvb + 1)
    let mut bmk: Vec<I64> = Vec::filled(nvb + 1, 0 - 1);
    qg[0] = 0 - 1;
    qg[1] = 0 - 1;""")
rep("""    let mut trail: Vec<I32> = Vec::new();
    let mut lim: Vec<I64> = Vec::new();
    let mut heap: Vec<I32> = Vec::new();
    let mut g: Vec<I64> = Vec::new();
    i = 0;
    @invariant(i >= 0)
    while i < 10 {
        g.push(0);
        i = i + 1;
    }
    g[7] = nv;
    // fg: 0 the activity increment, 1 10^100, 2 10^-100.
    let mut fg: Vec<F64> = Vec::new();
    fg.push(1.0);
    fg.push(1.0);
    fg.push(1.0);
    // 3, 4: fast and slow moving averages of the learnt clauses' LBD
    fg.push(0.0);
    fg.push(0.0);""", """    @elems(0, nl - 1)
    let mut trail: Vec<I32> = Vec::new();
    let mut lim: Vec<I64> = Vec::new();
    let mut heap: Vec<I32> = Vec::new();
    @min_len(10)
    let mut g: Vec<I64> = Vec::filled(10, 0);
    g[7] = nv;
    // fg: 0 the activity increment, 1 10^100, 2 10^-100.
    // 3, 4: fast and slow moving averages of the learnt clauses' LBD
    @min_len(5)
    let mut fg: Vec<F64> = Vec::filled(5, 1.0);
    fg[3] = 0.0;
    fg[4] = 0.0;""")
rep("""    let mut tpos: Vec<I64> = Vec::new();
    let mut mv: Vec<I64> = Vec::new();
    let mut mtouch: Vec<I64> = Vec::new();
    let mut dstack: Vec<I64> = Vec::new();
    i = 0;
    @invariant(i >= 0)
    while i <= nvb {
        tpos.push(0);
        i = i + 1;
    }""", """    @min_len(nvb + 1)
    let mut tpos: Vec<I64> = Vec::filled(nvb + 1, 0);
    @elems(0, nvb)
    let mut mv: Vec<I64> = Vec::new();
    @elems(0, nvb)
    let mut mtouch: Vec<I64> = Vec::new();
    @elems(0, nvb)
    let mut dstack: Vec<I64> = Vec::new();""")
# lem, the clause being learnt or added: literals, so what it gives lits,
# dstack and rsb is proved
rep("fn attach(lem: &Vec<I32>, id: I64,", "fn attach(@elems(0, 2 * nvb + 1) lem: &Vec<I32>, id: I64,")
rep("@min_len(10) g: &mut Vec<I64>, lem: &mut Vec<I32>, hints: &mut Vec<I64>,",
    "@min_len(10) g: &mut Vec<I64>, @elems(0, 2 * nvb + 1) lem: &mut Vec<I32>, hints: &mut Vec<I64>,")
rep("""    let mut lem: Vec<I32> = Vec::new();""", """    @elems(0, 2 * nvb + 1)
    let mut lem: Vec<I32> = Vec::new();""")
# the header: hn, and what the facts are for
rep("""// second holding each list's last slot (head[hn + l], hn = head.len() / 2,
// -1 for an empty list). A new or moved watch goes to the end of its list,
// as CaDiCaL does, so propagation visits a literal's watches oldest first.""",
"""// second holding each list's last slot (head[hn + l], hn = 2 * nvb + 2,
// half of head's length, -1 for an empty list). A new or moved watch goes
// to the end of its list, as CaDiCaL does, so propagation visits a
// literal's watches oldest first.""")
rep("""// g: 0 qhead, 1 next LRAT id, 2 conflicts, 3 decisions, 4 propagations,
//    5 decision level, 6 units emitted (trail index), 7 vars, 8 restarts.
""", """// g: 0 qhead, 1 next LRAT id, 2 conflicts, 3 decisions, 4 propagations,
//    5 decision level, 6 units emitted (trail index), 7 vars, 8 restarts.
//
// Range facts (@min_len, @elems, @bounds; nvb the number of variables):
// the arrays indexed by a variable have at least nvb + 1 entries, those
// indexed by a literal 2 * nvb + 2, and the vectors of literals (lits,
// trail, lem) hold only 0 to 2 * nvb + 1, those of variables (mv, qbl,
// ...) only 0 to nvb. (0 and 1 are the literals of the unused variable 0,
// which the solver decides on a formula with no variables.) The compiler
// proves most indexes in range from these and drops their checks; a value
// it cannot prove is checked when it is stored, so every read is still in
// range.
""")
open(dst, 'w').write(s)
print("ok")
