"""The QF_BV files of SMT-COMP 2026's single-query track.

    python3 -I make_list.py results-sq-2026.json.gz > list.txt

results-sq-2026.json.gz is data/results-sq-2026.json.gz of
github.com/SMT-COMP/smt-comp.github.io. Prints each file once, as its path
in the SMT-LIB release (non-incremental/QF_BV/FAMILY.../NAME), sorted.
"""
import gzip, json, sys

paths = set()
for r in json.load(gzip.open(sys.argv[1]))["results"]:
    if r["file"]["logic"] == "QF_BV":
        paths.add("non-incremental/QF_BV/" + "/".join(r["file"]["family"]) + "/" + r["file"]["name"])
for p in sorted(paths):
    print(p)
