#!/usr/bin/env python3
"""Verify local run records. Return 1 on incomplete runs or a failed check."""
import lzma
from run_local import *
from verify_inputs import compare

def sample(k,t,d):
    f,i=k
    tag=f+'.'+i+('' if f=='b' else '.'+t)
    with tempfile.TemporaryDirectory(dir='tmp') as td:
        folder=Path(td)
        txt,cnf=folder/'proof.lrat',folder/'formula.cnf'
        with lzma.open(Path('keep')/(tag+'.lrat.xz'),'rb') as inp,txt.open('wb') as out:
            while block:=inp.read(2**20): out.write(block)
        require(txt.stat().st_size==int(d['bytes']) and digest(txt)==d['proof'],(k,'sample digest'))
        cmd=['./rqb','gen','b.txt',i] if f=='b' else ['./rq16','gen',f+'.txt',i,t]
        with cnf.open('wb') as out: sp.run(cmd,stdout=out,check=True)
        require(digest(cnf)==d['cnf'],(k,'sample formula'))
        p=sp.run(['./checks/lrat-check',cnf,txt],capture_output=True,check=True)
        require(b'c VERIFIED' in p.stdout.splitlines(),(k,'third checker',p.stdout[-200:]))
        return tag

def audit():
    sp.run(['sha256sum','-c','--quiet','checks/inputs.sha256'],check=True)
    local=logs('log')
    missing=tiers.keys()-local.keys()
    for f,n in COUNTS.items():
        print(f'{f}: {sum(k[0]==f for k in local)} of {n} accepted by both checkers locally')
    if missing:
        print(len(missing),'of',len(tiers),'still open locally')
        return 1
    compare()
    samples=[k for k in local if int(k[1])%(26 if k[0]=='b' else 500)==7]
    require(len(samples)==28, len(samples))
    print('Checking',len(samples),'compressed proof samples with a third checker',flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        for tag in pool.map(lambda k:sample(k,*local[k]),samples):
            print('sample OK',tag,flush=True)
    require(not list(Path('tmp').glob('r3333*')), 'leftover case scratch files')
    print('ALL',len(local),'VERIFIED')
    return 0

if __name__=='__main__': sys.exit(audit())
