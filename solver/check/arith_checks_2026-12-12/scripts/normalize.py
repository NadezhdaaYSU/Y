#!/usr/bin/env python3
"""normalize.py <module.ll>: print the module with the integer division and
shift checks of 2026-12-12 taken out (their branch, the comparisons feeding
it, the stopping block, the block that goes on, and the helpers with their
messages), blank lines dropped, and temporaries (per function) and labels renamed
in order of appearance, so an old module and a new one can be compared as text.
Also prints, to stderr, how many checks were taken out, by helper."""
import re, sys
from collections import Counter

lines = open(sys.argv[1]).read().split('\n')
removed = Counter()

# The helpers and their messages, at the end of the module.
out, skip = [], False
for l in lines:
    if re.match(r'@\.y_(div_zero|div_overflow|shift_range) = ', l):
        continue
    if re.match(r'define internal void @__y_(div_zero|div_overflow|shift_range)\(', l):
        skip = True
    if skip:
        if l == '}':
            skip = False
        continue
    out.append(l)
lines = out

# Each check: `br i1 X, label %arith_fail.N, label %arith_ok.M`.
br = re.compile(r'\s+br i1 (%\S+), label %(arith_fail\.\d+), label %(arith_ok\.\d+)$')
# Temporaries are numbered per function: (function, name) -> line.
defs, fn_of, fn = {}, {}, 0
for i, l in enumerate(lines):
    if l.startswith('define '):
        fn += 1
    fn_of[i] = fn
    m = re.match(r'\s+(%\S+) = ', l)
    if m:
        assert (fn, m.group(1)) not in defs, f'{m.group(1)} defined twice in one function'
        defs[(fn, m.group(1))] = i
drop = set()
fail_labels, ok_labels = set(), set()
for i, l in enumerate(lines):
    m = br.match(l)
    if not m:
        continue
    drop.add(i)
    fail_labels.add(m.group(2)); ok_labels.add(m.group(3))
    todo = [m.group(1)]
    while todo:
        v = todo.pop()
        j = defs[(fn_of[i], v)]
        drop.add(j)
        a = re.match(r'\s+%\S+ = and i1 (%\S+), (%\S+)$', lines[j])
        if a:
            todo += [a.group(1), a.group(2)]
        elif not re.match(r'\s+%\S+ = icmp (eq|uge) i(8|16|32|64) ', lines[j]):
            sys.exit(f'unexpected check condition: {lines[j]}')
infail = False
for i, l in enumerate(lines):
    lab = re.match(r'([\w.]+):$', l)
    if lab and lab.group(1) in fail_labels:
        infail = True
    if infail:
        drop.add(i)
        h = re.search(r'call void @__y_(div_zero|div_overflow|shift_range)\(', l)
        if h:
            removed[h.group(1)] += 1
        if l.strip() == 'unreachable':
            infail = False
        continue
    if lab and lab.group(1) in ok_labels:
        drop.add(i)
lines = [l for i, l in enumerate(lines) if i not in drop and l.strip() != '']

# Rename temporaries and labels in order of appearance, function by function
# (a function's labels in the order they are defined).
funcs, cur = [], []
for l in lines:
    if l.startswith('define ') and cur:
        funcs.append(cur); cur = []
    cur.append(l)
funcs.append(cur)
res = []
for body in funcs:
    labels, temps = {}, {}
    for l in body:
        lab = re.match(r'([A-Za-z_][\w.]*\.\d+):$', l)
        if lab:
            labels.setdefault(lab.group(1), f'L{len(labels)}')
    t = lambda m: temps.setdefault(m.group(0), f'%_t{len(temps)}')
    lb = lambda m: '%' + labels.get(m.group(1), m.group(1))
    for l in body:
        l = re.sub(r'%_t\d+\b', t, l)
        lab = re.match(r'([A-Za-z_][\w.]*\.\d+):$', l)
        if lab:
            l = labels[lab.group(1)] + ':'
        else:
            l = re.sub(r'%([A-Za-z_][\w.]*\.\d+)\b', lb, l)
        res.append(l)
print('\n'.join(res))
print(' '.join(f'{k}={v}' for k, v in sorted(removed.items())) or 'none', file=sys.stderr)
