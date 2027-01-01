"""lib.py : the two templates, their automorphisms and supports, and the encoding of the formulas, written from the
description in the paper and without the Rocq files. Only the list of representatives is read from rocq/Reps.v, and it is
checked that it has exactly one support from every orbit."""
import os,re,sys,collections,subprocess
from itertools import combinations,permutations,product
ROOT=os.environ.get('R3333',os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))  # folder with rocq/ and run/
BIN=os.environ.get('BIN',os.path.join(ROOT,'run'))  # folder with rq16 and rqb, made by run/build.sh
# templates: t = 0 is U, t = 1 is T
def tcol(t,x,y):
    d=x^y; c=0 if d in(1,8,10,12,15) else 1 if d in(2,3,7,11,13) else 2
    A={1,2,8,11};B={5,6,12,15}
    if t and ((x in A and y in B)or(y in A and x in B)): c=(0,2,1)[c]
    return c
def good(t,n): return all(not(tcol(t,a,b)==tcol(t,a,c)==tcol(t,b,c)) for a,b,c in combinations(range(n),3))

def auts(t,n):
    M=[[tcol(t,x,y) if x!=y else 9 for y in range(n)] for x in range(n)]; out=[]
    def go(a):
        if len(a)==n: out.append(tuple(a)); return
        k=len(a)
        for v in range(n):
            if v not in a and all(M[a[i]][v]==M[i][k] for i in range(k)): go(a+[v])
    go([]); return out
AU={(t,n):auts(t,n) for t in(0,1) for n in(15,16)}
def ref(k,i,j,lo,hi):
    d=abs(i-j); return lo if d==1 or(k==5 and d==4) else hi
def sup(t,n,V,k,lo,hi):
    out=[]
    def go(a):
        if len(a)==k: out.append(tuple(a)); return
        for v in V:
            if v not in a and all(tcol(t,a[i],v)==ref(k,i,len(a),lo,hi) for i in range(len(a))): go(a+[v])
    go([]); return out
reps={}
for m in re.finditer(r'eqb t (\w+) && \(n =\? (\d+)\) && \(k =\? (\d)\) then (\[.*?\]\]) else',open(ROOT+'/rocq/Reps.v').read()):
    reps[(m[1]=='true')*1,int(m[2]),int(m[3])]=[tuple(x) for x in eval(m[4].replace(';',','))]
# reps are a full set of orbit representatives?
for (t,n,k),L in reps.items():
    S={frozenset(s) for s in sup(t,n,range(n),k,0,1)}; U=set()
    for r in L: U|={frozenset(g[i] for i in r) for g in AU[t,n]}
    assert U==S and len({min(tuple(sorted(g[i] for i in r)) for g in AU[t,n]) for r in L})==len(L),(t,n,k)
# encoding: pal(i, c) is the c-th of the colours other than i; V(u, v, c) is the variable "edge uv has colour c"
def pal(i,c): return c if c<i else c+1
def V(u,v,c):
    u,v=min(u,v),max(u,v); return 4*(v*(v-1)//2+u)+c+1
def base(m):
    F=[[V(u,v,c) for c in range(4)] for v in range(m) for u in range(v)]
    F+=[[-V(u,v,c),-V(u,x,c),-V(v,x,c)] for x in range(m) for v in range(x) for u in range(v) for c in range(4)]
    return F
