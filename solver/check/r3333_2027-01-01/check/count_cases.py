"""count_cases.py : count the case lists run/f1.txt, e.txt and b.txt again. For every choice of templates, shape and
representatives the list must have exactly one word from every orbit under the changes of reference order and the
automorphisms that keep the representatives."""
from lib import *
print('representatives cover every support')
def words(sh):
    n=1+sum(sh); W=set()
    for t in(0,1):
        for b in(range(n) if n==15 else [15]):
            cl=[[v for v in range(n) if v!=b and tcol(t,b,v)==i] for i in range(3)]
            if tuple(map(len,cl))!=sh: continue
            L=[sup(t,n,cl[i],sh[i],*[c for c in range(3) if c!=i]) for i in range(3)]
            for x,y,z in product(*L): W.add(tuple(tcol(t,p,q) for A,B in((x,y),(x,z),(y,z)) for p in A for q in B))
    return W
WD={sh:words(sh) for sh in((4,5,5),(5,4,5),(5,5,4),(5,5,5))}
def refaut(k): return [a for a in permutations(range(k)) if all(ref(k,a[i],a[j],0,1)==ref(k,i,j,0,1) for i,j in combinations(range(k),2))]
def stab(t,n,r):
    return list({tuple(r.index(g[x]) for x in r) for g in AU[t,n] if {g[x] for x in r}==set(r)})
def act(sh,w,a,b,c):
    k0,k1,k2=sh
    return tuple(w[a[i]*k1+b[j]] for i in range(k0) for j in range(k1))+tuple(w[k0*k1+a[i]*k2+c[j]] for i in range(k0) for j in range(k2))+tuple(w[k0*k1+k0*k2+b[i]*k2+c[j]] for i in range(k1) for j in range(k2))
def orbits(sh,A,B,C):
    rest=set(WD[sh]); out=[]
    while rest:
        w=next(iter(rest)); O={act(sh,w,a,b,c) for a in A for b in B for c in C}; assert O<=WD[sh]; rest-=O; out.append(O)
    return out
def load(f):
    D=collections.defaultdict(list)
    for l in open(ROOT+'/run/%s.txt'%f):
        w=l.split(); D[int(w[1]=='T'),int(w[2]=='T'),tuple(map(int,w[5])),tuple(map(int,w[6].split(','))),tuple(map(int,w[7].split(',')))].append(tuple(map(int,w[8])))
    return D
tot=0; F=load('f1')
for t1,t2 in product((0,1),(0,1)):
    for sh in((4,5,5),(5,4,5),(5,5,4)):
        s=0
        for r1 in reps[t1,15,sh[1]]:
            for r2 in reps[t2,16,sh[2]]:
                O=orbits(sh,refaut(sh[0]),stab(t1,15,r1),stab(t2,16,r2)); L=F.pop((t1,t2,sh,r1,r2)); s+=len(O)
                assert len(L)==len(O) and all(sum(w in o for w in L)==1 for o in O)
        tot+=s; print('F1','UT'[t1]+'UT'[t2],sh,s)
print('F1 total',tot,'left over groups',len(F))
E=load('e'); tot=0; sh=(4,5,5); seen=set()
for t1,t2 in product((0,1),(0,1)):
    for r1 in reps[t1,15,5]:
        for r2 in reps[t2,15,5]:
            k=(t1,t2,sh,r1,r2); k2=(t2,t1,sh,r2,r1)
            if k in E: pass
            elif k2 in E: continue
            else: print('MISSING',k)
            O=orbits(sh,refaut(4),stab(t1,15,r1),stab(t2,15,r2)); L=E[k]; assert len(L)==len(O) and all(sum(w in o for w in L)==1 for o in O); tot+=len(O); seen.add(k)
            if k2 in E and k2!=k: print('both orientations listed',k)
print('E total',tot,'groups',len(seen),'of',len(E))
c5=refaut(5); tot=0
B=collections.defaultdict(list)
for l in open(ROOT+'/run/b.txt'):
    w=l.split(); B[int(w[1]=='T'),int(w[2]=='T'),int(w[3]),tuple(map(int,w[4].split(',')))].append(tuple(map(int,w[5])))
for (t2,t3,n,q),L in sorted(B.items()):
    O=orbits((5,5,5),c5,c5,stab(t2,n,q)); assert len(O)==len(L) and all(sum(w in o for w in L)==1 for o in O); tot+=len(O)
assert {(a,c,d) for a,b,c,d in B}=={(t,n,r) for t in(0,1) for n in(15,16) for r in reps[t,n,5]}
print('balanced',tot)
for t in(0,1):
    for n in(15,16): print('guard sets','UT'[t],n,len({frozenset(s) for k in(4,5) for s in sup(t,n,range(n),k,0,1)}))
