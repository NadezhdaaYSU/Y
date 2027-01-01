#!/usr/bin/env python3
"""audit.py : is every listed case accepted by Y's lrat_check and by the Rocq-extracted checker?"""
import os,sys
here=os.path.dirname(os.path.abspath(__file__)); total=0; bad=0; hashes={}
def tier(f,line):
    k=int(line.split()[5][0]); return ('%d,10,5'%(11-k)) if f=='f1' else '10,13,0'
for f in ('b','f1','e'):
    want={l.split()[0]:l for l in open(f'{here}/{f}.txt') if l.strip()}
    ok={}
    p=f'{here}/log/{f}.log'
    for l in (open(p) if os.path.exists(p) else []):
        w=l.split()
        if 'UNSAT' not in w or 'Y=s_VERIFIED' not in w or 'Rocq16=s_VERIFIED' not in w: continue
        if w[0] not in want: sys.exit(f'unknown case {f} {w[0]}')
        if f!='b' and w[1] not in ('core',tier(f,want[w[0]])): sys.exit(f'wrong size for case {f} {w[0]}: {w[1]}')
        h=[x for x in w if x.startswith('cnf=')][0]
        if hashes.setdefault((f,w[0],w[1] if f!='b' else ''),h)!=h: sys.exit(f'two different formulas for {f} {w[0]}')
        ok[w[0]]=l
    miss=[i for i in want if i not in ok]; total+=len(want); bad+=len(miss)
    print(f'{f}: {len(ok)} of {len(want)} accepted by both checkers'+(f', first missing {miss[:5]}' if miss else ''))
print('ALL %d VERIFIED'%total if not bad else f'{bad} of {total} still open')
sys.exit(1 if bad else 0)
