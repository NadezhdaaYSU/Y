"""lrat_check (Y) against ref_lrat.py on mutated proofs, and on formulas made
satisfiable (z3), where any VERIFIED is wrong whatever the reference says;
then hand-written cases of the rules, each refused by both.

usage: mutate.py CHECKER EXAMPLES_DIR [mutants per proof]

EXAMPLES_DIR: drat-trim's `examples/` (github.com/marijnheule/drat-trim),
whose ten .cnf/.lrat pairs are the proofs mutated. Needs z3's Python
module. Prints a count per kind of mutation and every disagreement."""
import os, random, subprocess, sys, tempfile
import z3
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ref_lrat

CHK, EX = sys.argv[1], sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 60
NAMES = ["example-4-vars", "example-5-vars", "uuf-30-1", "uuf-50-2", "uuf-50-3",
         "uuf-100-1", "uuf-100-2", "uuf-100-3", "uuf-100-4", "uuf-100-5"]
tmp = tempfile.mkdtemp(prefix="lratmut_")


def y_check(cnf, proof):
    a, b = os.path.join(tmp, "f.cnf"), os.path.join(tmp, "p.lrat")
    open(a, "w").write(cnf)
    open(b, "w").write(proof)
    r = subprocess.run([CHK, a, b], capture_output=True, text=True)
    ok = r.returncode == 0
    assert ok == ("s VERIFIED" in r.stdout and "NOT" not in r.stdout), r.stdout
    return ok, r.stdout.strip().splitlines()[0] if r.stdout.strip() else ""


def lines_of(p):
    return [l.split() for l in p.splitlines() if l.strip()]


def adds(ls):
    return [i for i, l in enumerate(ls) if l[1] != "d"]


def mutate(ls, rng):
    """One mutation of a parsed proof: (name, new lines)."""
    ls = [list(l) for l in ls]
    a = adds(ls)
    rat = [i for i in a if any(h.startswith("-") for h in ls[i][ls[i].index("0", 1) + 1:-1])]
    if rat and rng.random() < 0.3:
        i = rng.choice(rat)
        l = ls[i]
        z = l.index("0", 1)
        lits, hints = l[1:z], l[z + 1:-1]
        negs = [j for j, h in enumerate(hints) if h.startswith("-")]
        j = rng.choice(negs)
        k = j + 1
        while k < len(hints) and not hints[k].startswith("-"):
            k += 1
        kind = rng.choice(["rat_drop_last_hint", "rat_drop_group_hints", "rat_group_id", "rat_drop_group"])
        if kind == "rat_drop_last_hint" and k > j + 1:
            del hints[k - 1]
        elif kind == "rat_drop_group_hints":
            del hints[j + 1:k]
        elif kind == "rat_group_id":
            hints[j] = str(-rng.randint(1, int(l[0]) - 1))
        else:
            del hints[j:k]
        ls[i] = [l[0]] + lits + ["0"] + hints + ["0"]
        return kind, ls
    kind = rng.choice(["drop_hint", "change_hint", "flip_lit", "drop_line", "empty_no_hints",
                       "drop_last", "add_lit", "drop_lit", "dup_id", "swap_hints", "neg_hint",
                       "drop_rat_group", "delete_needed"])
    i = rng.choice(a)
    l = ls[i]
    z = l.index("0", 1)
    lits, hints = l[1:z], l[z + 1:-1]
    if kind == "drop_hint" and hints:
        del hints[rng.randrange(len(hints))]
    elif kind == "change_hint" and hints:
        j = rng.randrange(len(hints))
        h = int(hints[j])
        new = rng.randint(1, max(2, int(l[0]) - 1))
        hints[j] = str(-new if h < 0 else new)
    elif kind == "flip_lit" and lits:
        j = rng.randrange(len(lits))
        lits[j] = str(-int(lits[j]))
    elif kind == "drop_line":
        del ls[i]
        return kind, ls
    elif kind == "empty_no_hints":
        ls.insert(i, [str(int(l[0]) - 0), "0", "0"])
        del ls[i + 1]
        return kind, ls
    elif kind == "drop_last":
        return kind, ls[:a[-1]] + ls[a[-1] + 1:]
    elif kind == "add_lit":
        lits.insert(rng.randrange(len(lits) + 1), str(rng.choice([-1, 1]) * rng.randint(1, 30)))
    elif kind == "drop_lit" and lits:
        del lits[rng.randrange(len(lits))]
    elif kind == "dup_id" and i > 0:
        prev = [k for k in a if k < i]
        if prev:
            l[0] = ls[prev[-1]][0]
    elif kind == "swap_hints" and len(hints) > 1:
        j = rng.randrange(len(hints) - 1)
        hints[j], hints[j + 1] = hints[j + 1], hints[j]
    elif kind == "neg_hint" and hints:
        j = rng.randrange(len(hints))
        hints[j] = str(-int(hints[j]))
    elif kind == "drop_rat_group" and any(h.startswith("-") for h in hints):
        negs = [j for j, h in enumerate(hints) if h.startswith("-")]
        j = rng.choice(negs)
        k = j + 1
        while k < len(hints) and not hints[k].startswith("-"):
            k += 1
        del hints[j:k]
    elif kind == "delete_needed":
        # delete, just before line i, a clause it uses as a hint
        pos = [h for h in hints if not h.startswith("-")]
        if pos:
            ls.insert(i, [l[0], "d", rng.choice(pos), "0"])
            return kind, ls
    else:
        return None, None
    ls[i] = [l[0]] + lits + ["0"] + hints + ["0"]
    return kind, ls


def text(ls):
    return "\n".join(" ".join(l) for l in ls) + "\n"


def make_sat(cnf_text, rng):
    """Drop clauses at random until z3 finds the formula satisfiable."""
    nv, cl = ref_lrat.parse_cnf(cnf_text)
    cl = list(cl)
    while True:
        del cl[rng.randrange(len(cl))]
        s = z3.Solver()
        v = [None] + [z3.Bool(f"x{i}") for i in range(1, nv + 1)]
        for c in cl:
            s.add(z3.Or([v[x] if x > 0 else z3.Not(v[-x]) for x in c]))
        if s.check() == z3.sat:
            return f"p cnf {nv} {len(cl)}\n" + "".join(" ".join(map(str, c)) + " 0\n" for c in cl)


rng = random.Random(20261202)
agree = disagree = 0
counts = {}
bad = []
for name in NAMES:
    cnf = open(os.path.join(EX, name + ".cnf")).read()
    proof = open(os.path.join(EX, name + ".lrat")).read()
    y, _ = y_check(cnf, proof)
    r, _ = ref_lrat.check(cnf, proof)
    assert y and r, name
    ls = lines_of(proof)
    for _ in range(N):
        kind, m = None, None
        while kind is None:
            kind, m = mutate(ls, rng)
        t = text(m)
        y, yw = y_check(cnf, t)
        r, rw = ref_lrat.check(cnf, t)
        c = counts.setdefault(kind, [0, 0, 0])
        c[0] += 1
        c[1] += (not y)
        if y == r:
            agree += 1
        else:
            disagree += 1
            c[2] += 1
            bad.append((name, kind, y, yw, r, rw))
            open(os.path.join(tmp, f"bad{disagree}.lrat"), "w").write(t)
    # satisfiable formulas: nothing may verify
    for k in range(3):
        sat = make_sat(cnf, rng)
        for t in [proof] + [text(mutate(ls, rng)[1] or ls) for _ in range(5)]:
            y, yw = y_check(sat, t)
            if y:
                bad.append((name, "SAT FORMULA VERIFIED", y, yw, None, ""))
    print(f"{name}: done", flush=True)

# Hand-written cases of the rules, each NOT verified by both.
F4 = "p cnf 2 4\n1 2 0\n-1 2 0\n1 -2 0\n-1 -2 0\n"
GOOD = "5 2 0 -3 1 -4 2 0\n6 0 5 3 4 0\n"
RULES = [
    ("a RAT group naming a clause without the pivot's negation", F4, "5 2 0 -3 1 -4 2 -1 1 0\n6 0 5 3 4 0\n"),
    ("a RAT group without a conflict", F4, "5 2 0 -3 1 -4 0\n6 0 5 3 4 0\n"),
    ("a candidate left out", F4, "5 2 0 -3 1 0\n6 0 5 3 4 0\n"),
    ("the empty clause without hints", F4, "5 0 0\n"),
    ("the empty clause with hints that do not conflict", F4, "5 0 1 0\n"),
    ("a literal past the header's variables", "p cnf 2 4\n1 2 0\n-1 2 0\n1 -2 0\n-1 -3 0\n", GOOD),
    ("an unused clause with a literal past the header's variables", "p cnf 2 5\n1 2 0\n-1 2 0\n1 -2 0\n-1 -2 0\n3 0\n",
     "6 2 0 -3 1 -4 2 0\n7 0 6 3 4 0\n"),
    ("fewer clauses than the header says", "p cnf 2 5\n1 2 0\n-1 2 0\n1 -2 0\n-1 -2 0\n", GOOD),
    ("more clauses than the header says", "p cnf 2 3\n1 2 0\n-1 2 0\n1 -2 0\n-1 -2 0\n", GOOD),
    ("no header", "1 2 0\n-1 2 0\n1 -2 0\n-1 -2 0\n", GOOD),
    ("an id that does not increase", F4, "4 2 0 1 2 0\n6 0 4 3 4 0\n"),
    ("a hint to a deleted clause", F4, "5 d 1 0\n5 2 0 1 2 0\n6 0 5 3 4 0\n"),
    ("a hint to a clause not yet added", F4, "5 2 0 1 2 0\n6 0 7 3 4 0\n"),
    ("a hint with two free literals", F4, "5 2 0 3 0\n6 0 5 3 4 0\n"),
    ("a hint with two free literals before good ones", F4, "5 2 0 3 1 2 0\n6 0 5 3 4 0\n"),
]
y, _ = y_check(F4, GOOD)
r, _ = ref_lrat.check(F4, GOOD)
assert y and r, "the hand-written RAT proof"
for what, f, p in RULES:
    y, yw = y_check(f, p)
    r, rw = ref_lrat.check(f, p)
    if y or r:
        bad.append(("RULE", what, y, yw, r, rw))
        disagree += 1
print(f"rules: {len(RULES)} cases")
print(f"mutants: {agree + disagree}, same verdict {agree}, different {disagree}")
for k, (n, rej, d) in sorted(counts.items()):
    print(f"  {k:15s} {n:4d} made, {rej:4d} rejected by Y, {d} disagreements")
for b in bad[:20]:
    print("BAD", b)
if bad:
    print("the mutated proofs that disagree are in", tmp)
sys.exit(1 if bad else 0)
