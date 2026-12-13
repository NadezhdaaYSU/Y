#!/usr/bin/env python3
"""An UNSAT answer with its LRAT proof, as a Lean theorem.

    python3 tools/lrat_to_lean.py [--part-fields=N] FORMULA.cnf PROOF.lrat OUT.lean

`solver/cdcl.ysu` writes an LRAT proof of each UNSAT answer
(`cdcl FORMULA.cnf PROOF.lrat`). This writes OUT.lean, which states

    theorem unsat : ¬ ∃ a : Nat → Bool, ∀ c ∈ cnf, ∃ l ∈ c, a l.natAbs = decide (0 < l)

("no assignment satisfies every clause of the CNF") and proves it with the
checker of proofs/lean/YCert/Lrat.lean, proved sound once in Lean: Lean's
kernel runs it on the proof (`decide +kernel`). Check the file with
`python3 tools/lean_gate.py --cnf FORMULA.cnf OUT.lean`, which also checks
that `cnf` is the formula of FORMULA.cnf.

The theorem is about the CNF. A CNF that `solver/bvblast.ysu` wrote for a
QF_BV problem is not thereby proved equivalent to that problem: the
bit-blaster is not proved, so the theorem says nothing yet about the original
QF_BV problem.

The checker accepts RUP lemmas and deletions only; a RAT step (a negative
hint) is refused by name. The proof is checked in parts of about
PART_FIELDS numbers (--part-fields=N), each its own theorem, so that Lean's memory stays
bounded by one part; between two parts the file lists the clauses the later
parts use, as numbers of up to NUM_FIELDS 32-bit fields each (YCert/Lrat.lean,
"Reading the clauses passed between parts"); an id or literal of 2^32 or more
there is refused. Literals of the formula are written `.ofNat v` (v) and
`.negSucc k` (-(k + 1)), which Lean reads about 38 times faster than `-2`.
"""
import bisect
import sys

PART_FIELDS = 10000
NUM_FIELDS = 256


class Bad(Exception):
    pass


def read_cnf(path):
    nv = nc = None
    clauses, cur = [], []
    with open(path) as f:
        for n, line in enumerate(f, 1):
            t = line.split()
            if not t or t[0] == "c" or t[0] == "%":
                continue
            if t[0] == "p":
                if nv is not None or len(t) != 4 or t[1] != "cnf":
                    raise Bad(f"{path}:{n}: not a `p cnf VARS CLAUSES` header")
                nv, nc = int(t[2]), int(t[3])
                continue
            if nv is None:
                raise Bad(f"{path}:{n}: a clause before the header")
            for w in t:
                x = int(w)
                if x == 0:
                    clauses.append(cur)
                    cur = []
                elif abs(x) > nv:
                    raise Bad(f"{path}:{n}: literal {x} is past the header's {nv} variables")
                else:
                    cur.append(x)
    if nv is None:
        raise Bad(f"{path}: no header")
    if cur:
        raise Bad(f"{path}: the last clause has no closing 0")
    if nc != len(clauses):
        raise Bad(f"{path}: the header says {nc} clauses, the file has {len(clauses)}")
    return clauses


def read_lrat(path):
    steps = []
    with open(path) as f:
        for n, line in enumerate(f, 1):
            t = line.split()
            if not t or t[0] == "c":
                continue
            sid = int(t[0])
            if t[1] == "d":
                ids = [int(w) for w in t[2:]]
                if not ids or ids[-1] != 0:
                    raise Bad(f"{path}:{n}: a deletion without its closing 0")
                steps.append(("del", ids[:-1]))
                continue
            nums = [int(w) for w in t[1:]]
            if 0 not in nums:
                raise Bad(f"{path}:{n}: a lemma without the 0 after its literals")
            z = nums.index(0)
            lits, hints = nums[:z], nums[z + 1:]
            if not hints or hints[-1] != 0 or 0 in hints[:-1]:
                raise Bad(f"{path}:{n}: the hints must end with one 0")
            hints = hints[:-1]
            if any(h < 0 for h in hints):
                raise Bad(f"{path}:{n}: step {sid} is a RAT step (a negative hint); "
                          "the Lean checker accepts RUP steps only")
            steps.append(("add", sid, lits, hints))
            if not lits:
                return steps
    raise Bad(f"{path}: the proof never derives the empty clause")


def code(x):
    return 2 * abs(x) + (1 if x < 0 else 0)


def lit(x):
    return f".ofNat {x}" if x > 0 else f".negSucc {-x - 1}"


def nat_list(xs):
    return "[" + ", ".join(str(x) for x in xs) + "]"


def numbers(items, what):
    """Lean numbers holding the items (lists of fields), whole items each."""
    nums, cur, count = [], [], 0

    def flush():
        fields = [count] + cur
        v = 0
        for i, f in enumerate(fields):
            v |= f << (32 * i)
        nums.append(hex(v))

    for it in items:
        for f in it:
            if not 0 <= f < 1 << 32:
                raise Bad(f"{what}: {f} does not fit in 32 bits")
        if cur and len(cur) + len(it) > NUM_FIELDS:
            flush()
            cur, count = [], 0
        cur.extend(it)
        count += 1
    if cur:
        flush()
    return "[" + ",\n  ".join(nums) + "]"


def step_size(s):
    return 2 + len(s[1]) if s[0] == "del" else 3 + len(s[2]) + len(s[3])


def split(steps, part_fields):
    """The index of the first step of each part."""
    starts, cost = [0], 0
    for i, s in enumerate(steps):
        if cost >= part_fields:
            starts.append(i)
            cost = 0
        cost += step_size(s)
    return starts


def live_sets(clauses, steps, starts):
    """For each part after the first, the clauses (id, codes) it or a later
    part uses that exist when it starts."""
    born, body, dead, last = {}, {}, {}, {}
    for i, c in enumerate(clauses, 1):
        born[i], body[i] = -1, [code(x) for x in c]
    for k, s in enumerate(steps):
        if s[0] == "del":
            for i in s[1]:
                dead.setdefault(i, k)
        else:
            born[s[1]], body[s[1]] = k, [code(x) for x in s[2]]
            for h in s[3]:
                last[h] = k
    sets = [[] for _ in starts]
    for i, u in last.items():
        if i not in born:
            continue
        lo = born[i]
        hi = min(u, dead.get(i, u))
        # parts j >= 1 with lo < starts[j] <= hi
        j = bisect.bisect_right(starts, lo)
        while j < len(starts) and starts[j] <= hi:
            sets[j].append(i)
            j += 1
    return [[[i, len(body[i])] + body[i] for i in sorted(ids)] for ids in sets]


def write(out, cnf_name, clauses, steps, part_fields=PART_FIELDS):
    starts = split(steps, part_fields)
    lives = live_sets(clauses, steps, starts)
    out.write(f"-- {cnf_name} has no satisfying assignment: its LRAT proof, checked in Lean.\n")
    out.write(f"-- Check it with: python3 tools/lean_gate.py --cnf {cnf_name} THIS_FILE\n")
    out.write("import YCert.Lrat\n\n")
    out.write("set_option autoImplicit false\nset_option maxRecDepth 100000\nset_option maxHeartbeats 0\n\n")
    out.write("namespace YUnsat\nopen YLrat\n\n")
    body = ",\n  ".join("[" + ", ".join(lit(x) for x in c) + "]" for c in clauses)
    out.write(f"/-- The clauses of {cnf_name}, in order; `.ofNat v` is the literal v and\n"
              "`.negSucc k` is -(k + 1). -/\n")
    out.write(f"noncomputable def cnf : List (List Int) := [\n  {body}]\n\n")
    n = len(starts)
    for k in range(n):
        lo, hi = starts[k], starts[k + 1] if k + 1 < n else len(steps)
        text = []
        for s in steps[lo:hi]:
            if s[0] == "del":
                text.append(f".del {nat_list(s[1])}")
            else:
                text.append(f".add {s[1]} {nat_list(code(x) for x in s[2])} {nat_list(s[3])}")
        out.write(f"noncomputable def steps{k} : List Step := [\n  " + ",\n  ".join(text) + "]\n")
        if k + 1 < n:
            out.write(f"noncomputable def live{k + 1} : List (Nat × List Nat) := liveOf "
                      f"{numbers(lives[k + 1], 'a clause id or code')}\n")
        nxt = f"live{k + 1}" if k + 1 < n else "[(0, [])]"
        if k == 0:
            out.write(f"theorem part0 : firstOk cnf steps0 {nxt} = true := by decide +kernel\n\n")
        else:
            out.write(f"theorem part{k} : partOk live{k} steps{k} {nxt} = true := by decide +kernel\n\n")
    out.write("/-- No assignment satisfies every clause. -/\n")
    out.write("theorem unsat : ¬ ∃ a : Nat → Bool, ∀ c ∈ cnf, ∃ l ∈ c, a l.natAbs = decide (0 < l) := by\n")
    out.write("  intro ⟨a, ha⟩\n")
    out.write("  have h1 := first_sound part0 ha\n")
    for k in range(1, n):
        out.write(f"  have h{k + 1} := part_sound part{k} h{k}\n")
    out.write(f"  exact sat_empty h{n}\n\n")
    out.write("end YUnsat\n")
    return n


def main():
    args = sys.argv[1:]
    part_fields = PART_FIELDS
    if args and args[0].startswith("--part-fields="):
        v = args.pop(0).split("=", 1)[1]
        if not v.isdigit() or int(v) < 1:
            sys.exit("lrat_to_lean: --part-fields= takes a whole number 1 or more")
        part_fields = int(v)
    if len(args) != 3:
        sys.exit("usage: lrat_to_lean.py [--part-fields=N] FORMULA.cnf PROOF.lrat OUT.lean")
    cnf_path, lrat_path, out_path = args
    try:
        clauses = read_cnf(cnf_path)
        steps = read_lrat(lrat_path)
        name = "".join(ch if ch.isalnum() or ch in "._-" else "_"
                       for ch in cnf_path.replace("\\", "/").split("/")[-1])
        with open(out_path, "w") as out:
            parts = write(out, name, clauses, steps, part_fields)
    except (Bad, ValueError) as e:
        sys.exit(f"lrat_to_lean: {e}")
    print(f"{len(clauses)} clauses, {len(steps)} steps, {parts} parts -> {out_path}")


if __name__ == "__main__":
    main()
