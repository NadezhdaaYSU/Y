"""Step 1's table: each file ours-3 left unsolved, sorted by what stops us now.

    python3 -I table.py STEP1_CSV

solved now : the current solver (bvblast + cdcl at HEAD) solves it in 60 s.
memory     : ours ran out of 6 GB (bvblast or cdcl).
SAT gap    : not memory; CaDiCaL solves our CNF within the budget cdcl had.
CNF gap    : not the above; Bitwuzla-MachBV or Bitwuzla solved the problem in the race.
nobody     : none of the above.
A memory file that CaDiCaL also solves is counted under memory and listed apart.
"""
import collections, csv, sys

rows = list(csv.DictReader(open(sys.argv[1])))
SOLVED = ("sat", "unsat")


def kind(r):
    if r["ours"] in SOLVED:
        return "solved now"
    if r["ours"] == "memout":
        return "memory"
    if r["cadical"] in SOLVED:
        return "SAT gap"
    if r["bitwuzla_machbv"] in SOLVED or r["bitwuzla"] in SOLVED:
        return "CNF gap"
    return "nobody"


KINDS = ["solved now", "SAT gap", "CNF gap", "memory", "nobody"]
fam = collections.defaultdict(collections.Counter)
for r in rows:
    fam[r["family"]][kind(r)] += 1
tot = collections.Counter(kind(r) for r in rows)
print(f"{len(rows)} files")
print("| family | files | " + " | ".join(KINDS) + " |")
print("|---|---|" + "---|" * len(KINDS))
for f in sorted(fam, key=lambda f: (-sum(fam[f].values()), f)):
    print(f"| {f} | {sum(fam[f].values())} | " + " | ".join(str(fam[f][k] or "") for k in KINDS) + " |")
print(f"| all | {len(rows)} | " + " | ".join(str(tot[k]) for k in KINDS) + " |")

# checks: every answer against the status and the race's Bitwuzla answers
bad = []
for r in rows:
    for who in ("ours", "cadical"):
        a = r[who]
        if a in SOLVED:
            others = {r["status"], r["bitwuzla_machbv"], r["bitwuzla"], r["cvc5"]} & set(SOLVED)
            if others and others != {a}:
                bad.append((who, a, r["file"], others))
print("disagreements:", bad or "none")
print("ours checks:", collections.Counter(r["check"] for r in rows if r["ours"] in SOLVED))
mem_cad = [r["file"] for r in rows if kind(r) == "memory" and r["cadical"] in SOLVED]
print("memory files CaDiCaL solves on our CNF:", len(mem_cad))
print("where memory ran out:", collections.Counter(r["where"] for r in rows if r["ours"] == "memout"))
print("ours exits:", collections.Counter(r["ours"] for r in rows if r["ours"] not in SOLVED))
print("CaDiCaL on our CNF:", collections.Counter(r["cadical"] or "-" for r in rows))
gap = [r for r in rows if kind(r) == "SAT gap"]
print("SAT gap: CaDiCaL sat/unsat:", collections.Counter(r["cadical"] for r in gap),
      " CaDiCaL seconds under 10/30/60:",
      sum(float(r["cadical_s"]) < 10 for r in gap), sum(float(r["cadical_s"]) < 30 for r in gap), len(gap))
