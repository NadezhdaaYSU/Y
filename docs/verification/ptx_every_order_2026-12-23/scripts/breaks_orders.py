#!/usr/bin/env python3
"""Which rules of proofs/PtxBlock.v does proofs/PtxBlockOrders.v need?

    breaks_orders.py REPO WORK [IDS...]

PtxBlockOrders.v proves, for every kernel, that every order of a launch gives
the answer of the one order run_launch takes. That must depend on the rules
that refuse races and waits, and should not depend on what an add or a shift
computes. This takes breaks_block.py's list: the changes to what an instruction
computes (sem) and to the rules that refuse (rule), makes each one in a copy of
PtxBlock.v, and asks coqc whether PtxBlock.v's own lemmas and then
PtxBlockOrders.v still go through.

A refusal means that the proof as written does not go through. It does not by
itself mean that the theorem became false: a harmless change of shape can stop
a proof too. A break that still passes means that the theorem does not need
that rule (it holds, proved, with the rule gone).

Writes WORK/breaks.tsv. JOBS (default 8) run at a time; the caller caps memory.
A break whose old text is not in the file once is NOT APPLIED, never a result.
About a minute in all.
"""
import concurrent.futures
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import breaks_block as B  # noqa: E402

FILES = ("PtxSubset.v", "PtxBlock.v", "PtxBlockOrders.v")


def judge(repo, work, bid, old, new):
    d = os.path.join(work, bid)
    os.makedirs(d)
    for f in FILES:
        shutil.copy(os.path.join(repo, "proofs", f), d)
    p = os.path.join(d, "PtxBlock.v")
    text = open(p).read()
    if old is not None:
        text = B.once(text, old, new)
        open(p, "w").write(text)
    logs = ""
    for f in FILES:
        ok, log = B.coqc(d, f)
        logs += log
        open(os.path.join(d, "coqc.log"), "w").write(logs)
        if not ok:
            if f == "PtxSubset.v":
                return "ERROR", B.first_error(log)
            return "refused in " + f, B.first_error(log)
    closed = log.count("Closed under the global context")
    if "Axioms:" in log or closed == 0:
        return "ERROR", f"{closed} closed, an axiom or no Print Assumptions"
    return "still proved", f"{closed} results, no axioms"


def main():
    repo, work = (os.path.abspath(a) for a in sys.argv[1:3])
    only = set(sys.argv[3:])
    todo = [("none", "control", "nothing changed", None, None)]
    todo += [(b[0], "sem", *b[1:]) for b in B.SEM] + [(b[0], "rule", *b[1:]) for b in B.RULE]
    if only - {t[0] for t in todo}:
        sys.exit(f"no such break: {sorted(only - {t[0] for t in todo})}")
    todo = [t for t in todo if not only or t[0] in only]
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)

    def run(t):
        try:
            return judge(repo, work, t[0], t[3], t[4])
        except LookupError as e:
            return "NOT APPLIED", str(e)
        except Exception as e:  # not judged is not a result
            return "ERROR", repr(e)[:300]

    with concurrent.futures.ThreadPoolExecutor(int(os.environ.get("JOBS", "8"))) as pool:
        results = list(pool.map(run, todo))
    counts = {}
    with open(os.path.join(work, "breaks.tsv"), "w") as fh:
        fh.write("id\tkind\tbreak\tresult\tdetail\n")
        for t, r in zip(todo, results):
            fh.write("\t".join(x.replace("\t", " ").replace("\n", " ") for x in (*t[:3], *r)) + "\n")
            counts[t[1], r[0]] = counts.get((t[1], r[0]), 0) + 1
    for (kind, result), n in sorted(counts.items()):
        print(f"{kind}: {n} {result}")
    if any(r[0] in ("ERROR", "NOT APPLIED") for r in results):
        sys.exit("some breaks were not judged")


if __name__ == "__main__":
    main()
