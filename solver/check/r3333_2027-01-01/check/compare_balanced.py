"""compare_balanced.py : build the 104 balanced formulas from the description in the paper and compare them, clause by clause,
with the output of the program extracted from Rocq (run/rqb). Arguments: numbers of cases; without arguments all 104,
about ten minutes on four cores. The numbers of the extra variables are read from the formula."""
import contextlib,io,multiprocessing
from lib import *
TAB=[(0,[0,1,11,3,12],[2,4,5,6,7,8,9,10,13,14,15]),(1,[0,1,11,3,15],[2,4,6,5,7,8,9,10,13,14,12]),(1,[0,1,13,2,10],[3,6,4,5,7,12,14,15,11,9,8]),(1,[0,10,2,13,1],[7,14,4,9,3,12,6,8,11,5,15]),(1,[0,12,3,2,8],[13,9,5,4,11,1,14,15,7,6,10]),(1,[0,12,13,7,15],[8,5,9,14,1,10,6,2,3,4,11])]
# the tables: anchors are pentagons, and every ordered pentagon support of U and T is the image of exactly one of them
for t,a,rest in TAB: assert sorted(a+rest)==list(range(16)) and tuple(a) in sup(t,16,range(16),5,0,1)
allA=[(t,s) for t in(0,1) for s in sup(t,16,range(16),5,0,1)]; cov=[{(t,tuple(g[i] for i in a)) for g in AU[t,16]} for t,a,_ in TAB]
if __name__=='__main__': print('ordered anchors',len(allA),'covered',len(set(allA)&set().union(*cov)),'disjoint',sum(map(len,cov))==len(set().union(*cov)))
def av(i): return 7080+i+1
def amo(L): return [[-x,-y] for x,y in combinations(L,2)]
def check(idx):
  with contextlib.redirect_stdout(io.StringIO()) as out:
    compare(idx)
  return out.getvalue()
def compare(idx):
    w=open(ROOT+'/run/b.txt').read().split('\n')[idx].split(); t2,t3,n=int(w[1]=='T'),int(w[2]=='T'),int(w[3]); q=tuple(map(int,w[4].split(','))); word=list(map(int,w[5]))
    S0=list(range(5)); S1=list(range(5,10)); Y=[10+i for i in range(n)]; X=[10+n+i for i in range(16)]; p=X[15]; r=26+n; m=27+n; S2=[Y[i] for i in q]; S=S0+S1+S2
    K={}
    def kn(u,v,c): K[frozenset((u,v))]=c
    U=[]
    for i,j in combinations(range(5),2): kn(S0[i],S0[j],ref(5,i,j,1,2)); kn(S1[i],S1[j],ref(5,i,j,0,2))
    for i,j in combinations(range(n),2): kn(Y[i],Y[j],pal(2,tcol(t2,i,j)))
    for i,j in combinations(range(16),2): kn(X[i],X[j],pal(3,tcol(t3,i,j)))
    for (x,y),c in zip([(x,y) for A,B in((S0,S1),(S0,S2),(S1,S2)) for x in A for y in B],word): kn(x,y,c)
    for v in S: kn(v,p,3)
    for v in S0: kn(v,r,0)
    for v in S1: kn(v,r,1)
    for v in Y: kn(v,r,2)
    for v in X: kn(v,r,3)
    F=[[V(*sorted(e),c)] for e,c in K.items()]+[[-V(v,p,3)] for v in Y if v not in S2]
    F+=base(m)+[c for v in range(m) for u in range(v) for c in amo([V(u,v,k) for k in range(4)])]
    o=subprocess.run(['bash','-c','ulimit -s unlimited; OCAMLRUNPARAM=s=8M %s/rqb gen %s/run/b.txt %d'%(BIN,ROOT,idx)],capture_output=True,text=True).stdout.split('\n')
    G=collections.Counter(tuple(sorted(map(int,l.split()[:-1]))) for l in o[1:] if l); tot=sum(G.values())
    def take(C):
        C=collections.Counter(tuple(sorted(c)) for c in C)
        if any(G[c]<k for c,k in C.items()): return False
        for c,k in C.items(): G[c]-=k
        return True
    print('case',idx,o[0],'vertices',m,'facts+base+one colour',take(F),end=' ')
    # guards: selectors, order free
    g=0; gd=[(u,3,Y,t2,n) for u in X[:15]]+[(u,2,X,t3,16) for u in Y]; okg=True
    for g,(u,k,W,t,nn) in enumerate(gd):
        fam=sorted({frozenset(s) for z in(4,5) for s in sup(t,nn,range(nn),z,0,1)},key=sorted)
        # read which selector stands for which set from the formula, then check the clauses exactly
        sel=[av(120*g+i) for i in range(len(fam))]; okg&=take([sel])
        got={}
        for c in [c for c in G if len(c)==2 and -c[0] in sel and G[c]>0] : got.setdefault(-c[0],set()).add(c[1])
        okg&={frozenset(i for i in range(nn) if V(u,W[i],k) in got[s]) for s in sel}==set(fam)
        okg&=all(got[s]=={(V(u,W[i],k) if V(u,W[i],k) in got[s] else -V(u,W[i],k)) for i in range(nn)} for s in sel)
        okg&=take([[-s,l] for s in sel for l in got[s]])
    print('guards',len(gd),okg,end=' ')
    col=lambda a,b: None if a==b else K.get(frozenset((a,b)))
    cen=[(u,2,X,Y+S0+S1) for u in X]+[(u,3,Y,X) for u in Y]+[(u,2,[r]+S,X+[y for y in Y if y not in S2]) for u in S]
    nb=0; okb=True
    for b,(u,o_,own,cand) in enumerate(cen):
        A=[v for v in own if col(u,v)==o_]; orders=[a for a in permutations(A) if len(a)==5 and all(col(a[i],a[j])==pal(o_,ref(5,i,j,0,1)) for i,j in combinations(range(5),2))]
        if not orders: assert len(A)<5; continue
        nb+=1; W=[w_ for w_ in cand if w_!=u and col(u,w_) in(None,o_)]; T=[av(3720+300*b+286+k) for k in range(6)]; R=[[av(3720+300*b+11*i+j) for j in range(11)] for i in range(len(W))]
        C=[T]+amo(T)
        for i,w_ in enumerate(W): C+=[[-V(u,w_,o_)]+R[i]]+[[-R[i][j],V(u,w_,o_)] for j in range(11)]+amo(R[i])
        C+=[[-R[i][j],-R[k][j]] for i,k in combinations(range(len(W)),2) for j in range(11)]
        tc=lambda T_,x,y: pal(o_,tcol(T_[0],x,y))
        for (i,w_),(k,z) in combinations(enumerate(W),2):
            c=col(w_,z)
            if c is None or c==o_: continue
            for j in range(11):
                ls=[[j2 for j2 in range(11) if j2!=j and tc(T_,T_[2][j],T_[2][j2])==c] for T_ in TAB]
                if all(x==ls[0] for x in ls): C.append([-R[i][j],-V(u,z,o_)]+[R[k][j2] for j2 in ls[0]])
                else: C+=[[-T[x],-R[i][j],-V(u,z,o_)]+[R[k][j2] for j2 in ls[x]] for x in range(6)]
        hit=False
        for a in orders:
            D=[]
            for i,w_ in enumerate(W):
                for s,v in enumerate(a):
                    for j in range(11):
                        cs=[tc(T_,T_[1][s],T_[2][j]) for T_ in TAB]
                        if len(set(cs))==1: D.append([-R[i][j],V(v,w_,cs[0])])
                        else: D+=[[-R[i][j],-V(v,w_,c)] for c in range(4) if c not in cs]+[[-T[x],-R[i][j],V(v,w_,cs[x])] for x in range(6)]
            if take(C+D): hit=True; break
        okb&=hit
    print('blocks',nb,'of',len(cen),okb,'clauses left',sum(v for v in G.values() if v>0),'of',tot)
if __name__=='__main__':
    with multiprocessing.Pool() as P:
        for line in P.imap(check,map(int,sys.argv[1:] or range(104))): print(line,end='',flush=True)
