#!/usr/bin/env python3
"""ladder_table.py RESULTS.csv GATE_LOG_DIR: the ladder's rows as a markdown
table. A gate whose log says Lean exited with code 137 is reported as killed
at the memory cap (the scope's OOM killer; ladder.py's own label for it was
the gate's "lake build failed")."""
import csv, sys
from pathlib import Path


def label(row, logs):
    r = row["result"]
    if r == "OK":
        return "OK"
    log = Path(logs) / f"{row['problem']}.{row['statement']}.{row['split']}.gate.log"
    if row["kind"] == "lrat":
        log = Path(logs) / f"{row['problem']}.gate.log"
    text = log.read_text() if log.exists() else ""
    if "exited with code 137" in text:
        return "killed at the 12 GB cap"
    return r


def main(path, logs):
    rows = list(csv.DictReader(open(path)))
    lrat = rows and rows[0]["kind"] == "lrat"
    if lrat:
        print("| problem | LRAT lemmas | LRAT bytes | Lean bytes | parts | gate s | build s | replay s | peak RSS GiB | result |")
    else:
        print("| problem | statement, split | leaves | certificate bytes | Lean bytes | parts | gate s | build s | replay s | peak RSS GiB | result |")
    print("|" + "---|" * (10 if lrat else 11))
    for r in rows:
        gb = f"{int(r['max_rss_kb']) / 2**20:.2f}" if r["max_rss_kb"] else ""
        common = [r["lean_bytes"], r["parts"], r["gate_s"], r["lake_build_s"], r["leanchecker_s"], gb, label(r, logs)]
        if lrat:
            cells = [r["problem"], r["size"], r["source_bytes"]] + common
        else:
            cells = [r["problem"], f"{r['statement']}, {r['split']}", r["size"], r["source_bytes"]] + common
        print("| " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
