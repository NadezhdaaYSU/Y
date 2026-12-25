"""exp1.py FORMULA CUBES: total conflicts of cdcl (env CD, setting env SET) over the pieces F + cube, one at a time."""
import sys, subprocess, time, re, os
F, C = sys.argv[1:3]; B=os.environ.get('CD','bin/cdcl')
L=open(F).read().split('\n'); nv,nc=map(int,L[0].split()[2:]); body='\n'.join(l for l in L[1:] if l)+'\n'
cubes=[[x for x in map(int,l.split()) if x] for l in open(C)]
tot=dict(conf=0,prop=0,t=0.0); mx=0
for i,c in enumerate(cubes):
    open("/tmp/fc%d.cnf"%os.getpid(),'w').write(f'p cnf {nv} {nc+len(c)}\n'+body+''.join(f'{x} 0\n' for x in c))
    t=time.time(); r=subprocess.run([B,"/tmp/fc%d.cnf"%os.getpid(),'/dev/null']+os.environ.get('SET','').split(),capture_output=True,text=True); t=time.time()-t
    m=re.search(r'conflicts (\d+)',r.stdout); p=re.search(r'propagations (\d+)',r.stdout)
    tot['conf']+=int(m.group(1)) if m else 0; tot['prop']+=int(p.group(1)) if p else 0; tot['t']+=t; mx=max(mx,t); assert r.returncode==20
print(F,len(cubes),tot,'max',round(mx,2))
