#!/usr/bin/env python3
"""time_blast.py <list> <smtlib root> <old dir> <new dir> <work> <rounds> <out csv>
Blasts each file of <list> (path,blast_s) with <old dir>/bvblast and <new
dir>/bvblast, the two in turn (old first in odd rounds, new first in even
ones), pinned to core 6, 6 GB of address space and 120 s each. Writes one
row per run: round, file, version, seconds (wall clock, perf_counter), exit
code, sha256 of the CNF and of the map."""
import csv, hashlib, os, resource, subprocess, sys, time
lst, root, old, new, work, rounds, out = sys.argv[1:8]
files = [l.split(',')[0] for l in open(lst) if l.strip()]
def limit():
    resource.setrlimit(resource.RLIMIT_AS, (6 << 30, 6 << 30))
def h(p):
    try:
        return hashlib.sha256(open(p, 'rb').read()).hexdigest()[:16]
    except OSError:
        return 'none'
os.makedirs(work, exist_ok=True)
w = csv.writer(open(out, 'w', newline=''))
w.writerow(['round', 'file', 'version', 'seconds', 'exit', 'cnf_sha', 'map_sha'])
for r in range(1, int(rounds) + 1):
    for f in files:
        order = [('old', old), ('new', new)] if r % 2 else [('new', new), ('old', old)]
        for v, d in order:
            cnf, mp = os.path.join(work, v + '.cnf'), os.path.join(work, v + '.map')
            for p in (cnf, mp):
                if os.path.exists(p):
                    os.remove(p)
            t0 = time.perf_counter()
            try:
                rc = subprocess.run(['taskset', '-c', '6', os.path.join(d, 'bvblast'), os.path.join(root, f), cnf, mp],
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, preexec_fn=limit, timeout=120).returncode
            except subprocess.TimeoutExpired:
                rc = 'timeout'
            dt = time.perf_counter() - t0
            w.writerow([r, f, v, f'{dt:.4f}', rc, h(cnf), h(mp)])
