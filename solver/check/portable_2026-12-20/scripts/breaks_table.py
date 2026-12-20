#!/usr/bin/env python3
"""Write the breaks table (markdown) from breaks.py's results.json.

    breaks_table.py RESULTS.json > table.md
"""
import json
import sys

rows = json.load(open(sys.argv[1]))
order = {b: i for i, b in enumerate(r["id"] for r in rows)}
print("| Break | Check | What it breaks | Caught by |")
print("| :--- | :--- | :--- | :--- |")
for r in sorted(rows, key=lambda r: order[r["id"]]):
    by = ", ".join(f"`{f}`" for f in r["failed"]) if r["caught"] else "**missed**"
    print(f"| {r['id']} | {r['kind']} | {r['what']} | {by} |")
print()
print(f"{sum(r['caught'] for r in rows)} of {len(rows)} caught.")
