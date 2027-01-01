"""Fresh local R3333 run. Use only this run's verified records to resume."""
import sys, os, time, tempfile, resource, hashlib, subprocess as sp, re
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Semaphore
import fcntl

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
COUNTS = {'b':104,'f1':4132,'e':7344}
BAL = Semaphore(5)
TRIM = Semaphore(7)

def require(test, message):
    if not test:
        raise ValueError(message)

def read_cases():
    tiers = {}
    for f,n in COUNTS.items():
        rows = Path(f+'.txt').read_text().splitlines()
        require(len(rows)==n, f+' size')
        for i,l in enumerate(rows):
            a = l.split()
            require(a[0]==str(i), (f,i,'id'))
            tiers[f,str(i)] = '' if f=='b' else '10,13,0' if f=='e' else f'{11-int(a[5][0])},10,5'
    todo = [tuple(l.split()) for l in Path('todo.txt').read_text().splitlines()]
    require(len(todo)==len(set(todo)) and set(todo)=={k for k in tiers if k[0]!='b'}, 'todo coverage')
    return tiers,todo

def logs(folder, old=False):
    seen = {}
    for f in COUNTS:
        p = Path(folder)/(f+'.log')
        if not p.exists(): continue
        for row in p.read_text().splitlines():
            a = row.split()
            if old and 'Rocq=s_VERIFIED' in a: continue
            k = f,a[0]
            tier = '' if f=='b' else a[1]
            require(k in tiers and (tier==tiers[k] or (tier=='core' and f!='b')), (k,tier,'wrong id/tier'))
            require(k not in seen, (k,'duplicate'))
            require(a[1+(f!='b')]=='UNSAT', (k,'no UNSAT'))
            fields = [s.split('=',1) for s in a if '=' in s]
            d = dict(fields)
            require(len(fields)==len(d) and d['Y']==d['Rocq16']=='s_VERIFIED', (k,'checker'))
            require(int(d['bytes'])>0 and all(re.fullmatch('[a-f0-9]{64}',d[v]) for v in ('proof','cnf')), (k,'metadata'))
            seen[k] = (tier,d)
    return seen

def digest(path):
    with path.open('rb') as inp:
        return hashlib.file_digest(inp, 'sha256').hexdigest()

def verified(cmd):
    p=sp.run(cmd, capture_output=True, check=True)
    require(p.stdout.splitlines()[-1:]==[b's VERIFIED'],(cmd,p.stdout[-200:],p.stderr[-200:]))

def process(k):
    f,i = k
    bal = f=='b'
    start = time.monotonic()
    root = 'tmp' if bal else '/dev/shm'
    with tempfile.TemporaryDirectory(dir=root, prefix=f'r3333-{f}-{i}-') as td:
        w = Path(td)
        cnf,raw,txt,binp = (w/name for name in ('f.cnf','f.lrat','t.lrat','t.bin'))
        def generate(t):
            args = [f+'.txt',i]+([t] if t else [])
            exe = './rqb' if bal else './rq16'
            with cnf.open('wb') as out:
                sp.run([exe,'gen',*args],stdout=out,check=True)
            return [exe,'check',*args,binp]
        tier=tiers[k] if bal else 'core'
        rc=None
        if not bal:
            check = generate(tier)
            try:
                rc=sp.run(['./y_cdcl',cnf,raw,'2'],stdout=sp.DEVNULL,timeout=40).returncode
            except sp.TimeoutExpired:
                rc=124
            require(rc in (10,20,124), (k,'core solver',rc))
        if rc!=20:
            if not bal: raw.unlink(missing_ok=True)
            tier=tiers[k]
            check = generate(tier)
            # Keep the large fallback proofs off shared memory.
            rawdisk = Path('tmp')/(w.name+'.lrat')
            raw = rawdisk if not bal else raw
            try:
                p=sp.run(['./cadical','-q','-n','-t','20000','--lrat','--no-binary',cnf,raw],stdout=sp.DEVNULL)
                require(p.returncode==20, (k,tier,'cadical',p.returncode))
            except BaseException:
                raw.unlink(missing_ok=True)
                raise
        elapsed=time.monotonic()-start
        try:
            with cnf.open('rb') as inp:
                typ,fmt,nv,nc=inp.readline().split()
            require(typ==b'p' and fmt==b'cnf' and 0<int(nv)<32768 and 0<int(nc)<2**24, (k,'header'))
            h=digest(cnf)
            if k in old and old[k][0]==tier:
                require(h==old[k][1]['cnf'], (k,'old formula differs'))
            size=raw.stat().st_size
            with TRIM:
                p=sp.run(['./trim2',raw,nc,txt,binp],capture_output=True,check=True)
            stat=p.stderr.decode().strip().replace(' ','_')
        finally:
            raw.unlink(missing_ok=True)
        verified(['./y_lrat_check',cnf,txt])
        t0=time.monotonic()
        verified(check)
        tc=time.monotonic()-t0
        ph=digest(txt)
        if int(i)%(26 if bal else 500)==7:
            keep=Path('keep')/(f'{f}.{i}'+('' if bal else '.'+tier)+'.lrat.xz')
            with keep.with_suffix('.part').open('wb') as out:
                sp.run(['xz','-1','-T1','-c',txt],stdout=out,check=True)
            keep.with_suffix('.part').replace(keep)
        prefix=f'{i} UNSAT' if bal else f'{i} {tier} UNSAT by={"Y" if rc==20 else "cadical"} core_rc={rc}'
        return f'{prefix} solve={elapsed:.6f} Y=s_VERIFIED Rocq16=s_VERIFIED check={tc:.6f} raw={size} bytes={txt.stat().st_size} {stat} cnf={h} proof={ph}'

def work(k):
    if k[0]=='b':
        with BAL: return process(k)
    return process(k)

def note(s,log='progress.log'):
    with open(log,'a') as out: print(time.strftime('%F %T'),s,file=out,flush=True)

def main(jobs):
    lock=open('run.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    sp.run(['sha256sum','-c','--quiet','checks/inputs.sha256'],check=True)
    soft,hard=resource.getrlimit(resource.RLIMIT_STACK)
    resource.setrlimit(resource.RLIMIT_STACK,(hard,hard))
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    os.environ['OCAMLRUNPARAM']='s=8M,o=200'
    verified_here=logs('log')
    first=[k for k in todo if k not in old]
    replay=[k for k in todo if k in old]
    # Spread the largest cases out amongst the previously logged F1 replays.
    for j in reversed(range(COUNTS['b'])):
        replay.insert(j*10,('b',str(j)))
    queue=[k for k in first+replay if k not in verified_here]
    require(len(queue)==len(set(queue)) and set(queue)==tiers.keys()-verified_here.keys(), 'queue')
    note(f'start jobs={jobs} remaining={len(queue)} previously_open={len(set(first)-verified_here.keys())}')
    done=len(verified_here)
    fail=0
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures={pool.submit(work,k):k for k in queue}
        for future in as_completed(futures):
            k=futures[future]
            try:
                row=future.result()
            except Exception as exc:
                fail+=1
                note(f'{k} {exc!r} {getattr(exc,"stderr",None)!r}', 'errors.log')
                continue
            with open(f'log/{k[0]}.log','a') as out:
                print(row,file=out,flush=True)
                os.fsync(out.fileno())
            done+=1
            if done%50==0 or done==1: note(f'accepted={done} failed={fail}')
    good=logs('log')
    note(f'end accepted={len(good)} failed={fail} missing={len(tiers.keys()-good.keys())}')
    with open('audit-result.txt','w') as out:
        sp.run([sys.executable,'audit.py'],stdout=out,check=True)
    require(good.keys()==tiers.keys() and fail==0,'incomplete, inspect errors.log')

tiers,todo=read_cases()
old=logs('checks/original',True)
if __name__=='__main__':
    main(int(sys.argv[1]))
