"""A reference LRAT checker in plain Python, written from the format's rules
(not from lrat_check.ysu's code): RUP on the hints; otherwise RAT on the
first literal, every live clause holding its negation covered by a group of
hints ending in a conflict; tautologies valid; ids of added clauses
increasing; deleting an absent clause ignored. Returns (verified, reason)."""
import sys


def parse_cnf(text):
    toks = []
    nv = nc = None
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("c"):
            continue
        if s.startswith("p"):
            f = s.split()
            assert f[1] == "cnf"
            nv, nc = int(f[2]), int(f[3])
            continue
        toks += [int(t) for t in s.split()]
    clauses, cur = [], []
    for t in toks:
        if t == 0:
            clauses.append(cur)
            cur = []
        else:
            cur.append(t)
    assert not cur and len(clauses) == nc, (len(clauses), nc)
    for c in clauses:
        for x in c:
            assert 0 < abs(x) <= nv
    return nv, clauses


def check(cnf_text, proof_text):
    try:
        nv, clauses = parse_cnf(cnf_text)
    except Exception as e:
        return False, f"cnf {e}"
    db = {i + 1: list(c) for i, c in enumerate(clauses)}
    last = len(clauses)
    empty = False
    for ln, line in enumerate(proof_text.splitlines(), 1):
        s = line.strip()
        if not s or s.startswith("c"):
            continue
        f = s.split()
        try:
            cid = int(f[0])
        except ValueError:
            return False, f"line {ln}: id"
        if cid <= 0:
            return False, f"line {ln}: id"
        if f[1] == "d":
            ids = [int(t) for t in f[2:]]
            if not ids or ids[-1] != 0 or 0 in ids[:-1]:
                return False, f"line {ln}: deletion"
            for d in ids[:-1]:
                db.pop(d, None)
            continue
        nums = [int(t) for t in f[1:]]
        if nums.count(0) != 2 or nums[-1] != 0:
            return False, f"line {ln}: addition"
        z = nums.index(0)
        lem, hints = nums[:z], nums[z + 1:-1]
        if any(abs(x) >= 1 << 30 for x in lem):
            return False, f"line {ln}: literal"
        if cid <= last:
            return False, f"line {ln}: id does not increase"
        if not implied(db, lem, hints):
            return False, f"line {ln}: not implied"
        db[cid] = list(lem)
        last = cid
        if not lem:
            empty = True
    return empty, "ok" if empty else "no empty clause"


def propagate(db, assign, hints):
    """Unit propagation on the hints, in order, from the set of TRUE literals
    `assign`. 'conflict', 'fail' or 'open'."""
    for h in hints:
        if h not in db:
            return "fail"
        free = {x for x in db[h] if -x not in assign}
        if not free:
            return "conflict"
        if len(free) > 1:
            return "fail"
        (u,) = free
        assign.add(u)
    return "open"


def implied(db, lem, hints):
    assign = set()
    for x in lem:
        if x in assign:  # x and -x in the lemma
            return True
        assign.add(-x)
    pre = []
    i = 0
    while i < len(hints) and hints[i] > 0:
        pre.append(hints[i])
        i += 1
    r = propagate(db, assign, pre)
    if r == "conflict":
        return True
    if r == "fail" or not lem:
        return False
    p = lem[0]
    groups = {}
    while i < len(hints):
        c = -hints[i]
        i += 1
        g = []
        while i < len(hints) and hints[i] > 0:
            g.append(hints[i])
            i += 1
        groups.setdefault(c, []).append(g)
    for c, gs in groups.items():
        if c not in db or -p not in db[c]:
            return False
    for c, lits in db.items():
        if -p not in lits:
            continue
        if c not in groups:
            return False
        for g in groups[c]:
            a = set(assign)
            blocked = False
            for x in lits:
                if x == -p:
                    continue
                if x in a:
                    blocked = True
                a.add(-x) if -x not in a and x not in a else None
            if blocked:
                continue
            if propagate(db, a, g) != "conflict":
                return False
    return True


if __name__ == "__main__":
    ok, why = check(open(sys.argv[1]).read(), open(sys.argv[2]).read())
    print("s VERIFIED" if ok else f"s NOT VERIFIED ({why})")
    sys.exit(0 if ok else 1)
