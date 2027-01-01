import subprocess as sp, os, sys, struct
from pathlib import Path
import tempfile
os.chdir(Path(__file__).resolve().parents[1])
os.environ['OCAMLRUNPARAM']='s=8M,o=200'
def check(cmd, good):
    p=sp.run(cmd,capture_output=True,timeout=180)
    accepted=(p.returncode==0 and p.stdout.splitlines()[-1:]==[b's VERIFIED'])
    if accepted!=good or (not good and p.returncode==0):
        raise RuntimeError((cmd,p.returncode,p.stdout[-400:],p.stderr[-400:]))
    print(cmd[0],cmd[-1].name,'accepted' if accepted else 'rejected', p.returncode,flush=True)
def verify(w, base, fam, i, tier):
    a=w/base
    cnf,raw,txt,binp=(a.with_suffix(ext) for ext in ('.cnf','.lrat','.trim','.bin'))
    with cnf.open('wb') as out:
        sp.run(['./rq16','gen',fam+'.txt',i,tier],stdout=out,check=True)
    solver=['./y_cdcl',cnf,raw,'2'] if tier=='core' else ['./cadical','-q','-n','--lrat','--no-binary',cnf,raw]
    if sp.run(solver,stdout=sp.DEVNULL,timeout=300).returncode!=20: raise RuntimeError(solver)
    with cnf.open('rb') as data: count=data.readline().split()[3]
    sp.run(['./trim2',raw,count,txt,binp],check=True)
    raw.unlink()
    y=['./y_lrat_check',a.with_suffix('.cnf')]
    r=['./rq16','check',fam+'.txt',i,tier]
    txt,binp=a.with_suffix('.trim'),a.with_suffix('.bin')
    check(y+[txt],True)
    check(r+[binp],True)
    p=sp.run(['./checks/lrat-check',y[1],txt],capture_output=True,timeout=180)
    print('third checker',base,p.stdout[-160:],p.returncode,flush=True)
    if b'c VERIFIED' not in p.stdout.splitlines() or p.returncode: raise RuntimeError(p)
    for nm in ['empty','truncated','no_hints','wrong_clause','wrong_case']:
        t=w/(nm+'.lrat')
        b=w/(nm+'.bin')
        if nm=='empty':
            t.write_bytes(b'')
            b.write_bytes(b'')
        elif nm=='truncated':
            with txt.open('rb') as src: t.write_bytes(src.read(1000000))
            with binp.open('rb') as src: b.write_bytes(src.read(1000000))
        elif nm in ('no_hints','wrong_clause'):
            with y[1].open('rb') as src: nc=int(src.readline().split()[-1])
            hints=[] if nm=='no_hints' else [1]
            t.write_text(f'{nc+1} 0 '+('1 ' if hints else '')+'0\n')
            b.write_bytes(struct.pack('<III'+'I'*len(hints),nc+1,0,len(hints),*hints))
        elif nm=='wrong_case':
            other='4' if i=='0' else '3128'
            with (w/'other.cnf').open('wb') as out:
                sp.run(['./rq16','gen',r[2],other,tier],stdout=out,check=True)
            y[1]=w/'other.cnf'
            r[3]=other
            t=txt
            b=binp
        check(y+[t],False)
        check(r+[b],False)
with tempfile.TemporaryDirectory(dir='tmp') as root:
    for args in [('f10','f1','0','core'),('f13127','f1','3127','6,10,5'),('e0','e','0','core')]:
        verify(Path(root),*args)
print('3 good proofs checked 3 ways, 15 paired negative tests passed')
