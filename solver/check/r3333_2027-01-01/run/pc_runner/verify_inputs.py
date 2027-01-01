"""Rebuild F1 and E DIMACS independently. Check balanced inputs and regenerate via rqb."""
from itertools import combinations, product, pairwise
from functools import lru_cache
import hashlib, os, sys, subprocess, resource
from pathlib import Path
from run_local import COUNTS, tiers, old, require, logs

def lit(u,v,c):
    if u>v: u,v=v,u
    require(0<=u<v and 0<=c<4, (u,v,c))
    return 4*(v*(v-1)//2+u)+c+1

def tcol(t,u,v):
    d=u^v
    c=0 if d in {1,8,10,12,15} else 1 if d in {2,3,7,11,13} else 2
    a,b={1,2,8,11},{5,6,12,15}
    if t=='T' and ((u in a and v in b) or (v in a and u in b)) and c:
        c=3-c
    return c

def group(t,n,o,skip):
    for u,v in combinations(range(n),2):
        c=tcol(t,u,v)
        yield u+o,v+o,c+(c>=skip)

def cycle(n,o,a,b):
    for u,v in combinations(range(n),2):
        yield u+o,v+o,a if v-u==1 or n==5 and v-u==4 else b

def decode(f,row):
    a=row.split()
    k=f,a[0]
    isb=f=='b'
    require(len(a)==(7 if isb else 10) and a[1] in ('T','U') and a[2] in ('T','U') and int(a[-1])>0,k)
    word=a[-2]
    require(set(word)<={'0','1','2'},k)
    if isb:
        n=int(a[3])
        require(n in (15,16), k)
        s=[range(5),range(5,10),[10+int(x) for x in a[4].split(',')]]
        require(len(set(s[2]))==len(s[2])==5 and set(s[2])<=set(range(10,10+n)),k)
        facts=[*cycle(5,0,1,2),*cycle(5,5,0,2),*group(a[1],n,10,2),*group(a[2],16,n+10,3)]
        q=26+n
    else:
        n,m=map(int,a[3:5])
        require(n==15 and m==(16 if f=='f1' else 15) and a[5] in (('455','545','554') if f=='f1' else ('455',)),k)
        size,x,y=map(int,a[5])
        q=size+n+m
        s=[range(size),[size+int(j) for j in a[6].split(',')],[size+n+int(j) for j in a[7].split(',')]]
        require(len(set(s[1]))==len(s[1])==x and len(set(s[2]))==len(s[2])==y,k)
        require(set(s[1])<=set(range(size,size+n)) and set(s[2])<=set(range(size+n,q)),k)
        facts=[*cycle(size,0,1,2),*group(a[1],n,size,1),*group(a[2],m,size+n,2)]
    pairs=[uv for a0,a1 in combinations(s,2) for uv in product(a0,a1)]
    facts.extend((u,v,int(c)) for (u,v),c in zip(pairs,word,strict=True))
    # Every fixed edge within the marked three-colour subgraph must agree with a triangle-free template.
    support=set().union(*s)
    colors={(u,v):c for u,v,c in facts if u in support and v in support}
    require(len(colors)==len(support)*(len(support)-1)//2 and set(colors.values())=={0,1,2}, k)
    require(all(not (colors[u,v]==colors[u,w]==colors[v,w]) for u,v,w in combinations(sorted(support),3)),(k,'triangle'))
    return q,support,[lit(*e) for e in facts]

def line(*xs):
    return (' '.join(map(str,xs))+' 0\n').encode()

@lru_cache(None)
def base(n):
    out=bytearray()
    for v in range(n):
        for u in range(v):
            first=lit(u,v,0)
            out.extend(line(*range(first,first+4)))
    for w in range(n):
        for v in range(w):
            for u in range(v):
                for c in range(4):
                    out.extend(line(-lit(u,v,c),-lit(u,w,c),-lit(v,w,c)))
    return bytes(out),out.count(10)

@lru_cache(None)
def order(q,tier):
    na,nb,ne=map(int,tier.split(','))
    r=q+1
    chunks=[]
    def compare(u,v,ref,prefix):
        if not ref: return
        x=ref[0]
        for high in range(4):
            for low in range(high):
                chunks.append(line(*prefix,-lit(x,u,high),-lit(x,v,low)))
        for a in range(4):
            compare(u,v,ref[1:],prefix+[-lit(x,u,a),-lit(x,v,a)])
    offset=q+2
    for size,ref in ((na,[0,q]),(nb,[0,q]),(ne,[r,0,q])):
        for u,v in pairwise(range(offset,offset+size)):
            compare(u,v,ref,[])
        offset+=size
    require(offset==59,(offset,tier))
    return b''.join(chunks),len(chunks)

def dimacs(q,s,units,tier):
    units=units[:]
    extra,count=b'',0
    n=q
    if tier!='core':
        p,r=q,q+1
        na,nb,ne=map(int,tier.split(','))
        n=q+2+na+nb+ne
        require(n==59, n)
        units.extend(lit(v,p,3)*(1 if v in s else -1) for v in range(q))
        units.extend(-lit(p,v,3) for v in range(r+1,n))
        units.append(lit(p,r,3))
        z=q-15-(16 if nb==10 else 15)
        units.extend(lit(v,r,0 if v<z else 1 if v<z+15 else 2) for v in range(q))
        units.extend(lit(r,v,0) for v in range(r+1,r+1+na))
        units.extend(lit(r,v,3) for v in range(r+1+na,n-ne))
        units.extend(-lit(r,v,c) for v in range(n-ne,n) for c in (1,2))
        extra,count=order(q,tier)
    common,num=base(n)
    h=hashlib.sha256(f'p cnf {2*n*(n-1)} {num+len(units)+count}\n'.encode())
    h.update(b''.join(str(x).encode()+b' 0\n' for x in units))
    h.update(extra)
    h.update(common)
    return h.hexdigest()

def balanced(i,q,s,units):
    b=subprocess.check_output(['./rqb','gen','b.txt',str(i)])
    header,body=b.split(b'\n',1)
    require(header.split()[:2]==[b'p',b'cnf'] and int(header.split()[3])==body.count(10) and int(header.split()[2])<32768,i)
    # In the balanced encoding p is one of the 16 vertices of the last group.
    p,r=q-1,q
    units.extend(lit(v,p,3)*(1 if v in s else -1) for v in range(q-16))
    units.extend(lit(v,r,0 if v<5 else 1 if v<10 else 2 if v<q-16 else 3) for v in range(q))
    require(body.startswith(b''.join(line(t) for t in units)), ('b units',i))
    require(body.endswith(base(q+1)[0]),('b graph clauses',i))
    return hashlib.sha256(b).hexdigest()

def generate():
    soft,hard=resource.getrlimit(resource.RLIMIT_STACK)
    resource.setrlimit(resource.RLIMIT_STACK,(hard,hard))
    os.environ['OCAMLRUNPARAM']='s=8M,o=200'
    for t in ('U','T'):
        require(all(not(tcol(t,u,v)==tcol(t,u,w)==tcol(t,v,w)) for u,v,w in combinations(range(16),3)),t)
    for f in ('f1','e','b'):
        rows=Path(f+'.txt').read_text().splitlines()
        require(len(set(' '.join(l.split()[1:-1]) for l in rows))==len(rows), f+' duplicate')
        target=Path('checks')/(f+'.formulas')
        with target.with_suffix('.partial').open('w') as out:
            for ix,row in enumerate(rows):
                k=f,str(ix)
                q,s,u=decode(f,row)
                if f=='b':
                    values={'':balanced(ix,q,s,u)}
                else:
                    values={t:dimacs(q,s,u,t) for t in ('core',tiers[k])}
                if k in old: require(old[k][1]['cnf']==values[old[k][0]],(k,'old formula',old[k][0]))
                for t,h in values.items(): print(ix,t or 'balanced',h,file=out)
                if ix%1000==0: print(f,ix,flush=True)
        target.with_suffix('.partial').replace(target)
        print(f,len(rows),'inputs OK',flush=True)

def compare():
    actual=logs('log')
    for f,n in COUNTS.items():
        p=Path('checks')/(f+'.formulas')
        formulas={}
        for l in p.read_text().splitlines():
            i,t,h=l.split()
            formulas[i,t]=h
        require(len(formulas)==n*(1 if f=='b' else 2), f)
        for folder in ['checks/original','log']:
            rows=Path(folder)/(f+'.log')
            if not rows.exists(): continue
            count=0
            for l in rows.read_text().splitlines():
                a=l.split()
                h=formulas[a[0],'balanced' if f=='b' else a[1]]
                require('cnf='+h in a,(folder,f,a[0],a[1],'formula digest'))
                count+=1
            print(folder,f,count,'formula hashes match')
    print(len(actual),'freshly verified IDs,',len(tiers.keys()-actual.keys()),'remaining')

if __name__=='__main__':
    if '--generate' in sys.argv: generate()
    compare()
