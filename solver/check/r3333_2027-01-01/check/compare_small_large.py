"""compare_small_large.py : build the formulas of the families F and E from the description in the paper and compare them,
clause by clause, with the output of the program extracted from Rocq (run/rq16).

Every formula of the run, as run/log says, small or large: about ten minutes on four cores.
Arguments: "both" compares the small and the large formula of every case; a number n takes only every n-th case."""
import multiprocessing
from lib import *
def small(t1,t2,n1,n2,k0,r1,r2,w):
    S0=list(range(k0)); R1=[k0+i for i in range(n1)]; R2=[k0+n1+i for i in range(n2)]; S1=[R1[i] for i in r1]; S2=[R2[i] for i in r2]
    U=[[V(i,j,ref(k0,i,j,1,2))] for i,j in combinations(S0,2)]
    U+=[[V(R1[i],R1[j],pal(1,tcol(t1,i,j)))] for i,j in combinations(range(n1),2)]+[[V(R2[i],R2[j],pal(2,tcol(t2,i,j)))] for i,j in combinations(range(n2),2)]
    P=[(x,y) for A,B in((S0,S1),(S0,S2),(S1,S2)) for x in A for y in B]
    U+=[[V(x,y,c)] for (x,y),c in zip(P,w)]
    return U,S0+S1+S2,R1,R2
def lex(a,b,K):  # a before b in lexicographic order of the colours to the vertices K
    out=[]
    def go(i,pre):
        if i==len(K): return
        for c in range(4):
            for d in range(c): out.append(pre+[-V(K[i],a,c),-V(K[i],b,d)])
        for c in range(4): go(i+1,pre+[-V(K[i],a,c),-V(K[i],b,c)])
    go(0,[]); return out
def large(c,a,b,e):
    U,S,R1,R2=small(*c); k0=c[4]; q=k0+len(R1)+len(R2); p=q; r=q+1; A=list(range(q+2,q+2+a)); B=list(range(q+2+a,q+2+a+b)); E=list(range(q+2+a+b,q+2+a+b+e))
    U=U+[[V(v,p,3) if v in S else -V(v,p,3)] for v in range(q)]+[[-V(v,p,3)] for v in A+B+E]+[[V(p,r,3)]]
    U+=[[V(v,r,0 if v<k0 else 1 if v in R1 else 2)] for v in range(q)]+[[V(v,r,0)] for v in A]+[[V(v,r,3)] for v in B]+[[-V(v,r,c)] for v in E for c in(1,2)]
    for L,K in((A,[0,p]),(B,[0,p]),(E,[r,0,p])):
        for x,y in zip(L,L[1:]): U+=lex(x,y,K)
    return U,q+2+a+b+e
class Norm(dict):   # text line or list of literals -> number of the clause, whatever the order of its literals
    def __init__(s): s.ids={}
    def __missing__(s,l): s[l]=k=s.num(map(int,l.split()[:-1])); return k
    def num(s,lits): return s.ids.setdefault(tuple(sorted(lits)),len(s.ids))
N=Norm(); B={}
def same(f,i,t,U,m):
    if m not in B: B[m]=collections.Counter(N.num(x) for x in base(m))
    o=subprocess.run([BIN+'/rq16','gen','%s/run/%s.txt'%(ROOT,f),i,t],capture_output=True,env={**os.environ,'OCAMLRUNPARAM':'s=8M'}).stdout.split(b'\n')
    lines=o[1:-1]; mine=B[m]+collections.Counter(N.num(x) for x in U)
    return o[-1]==b'' and o[0].split()==[b'p',b'cnf',b'%d'%(2*m*(m-1)),b'%d'%len(lines)] and collections.Counter(map(N.__getitem__,lines))==mine
def case(a):
    f,l=a; w=l.split(); c=(int(w[1]=='T'),int(w[2]=='T'),int(w[3]),int(w[4]),int(w[5][0]),tuple(map(int,w[6].split(','))),tuple(map(int,w[7].split(','))),tuple(map(int,w[8])))
    t=(11-c[4],10,5) if f=='f1' else (10,13,0); tier='%d,%d,%d'%t; a=b=None
    if BOTH or USED[f,w[0]]=='core': a=same(f,w[0],'core',small(*c)[0],c[4]+c[2]+c[3])
    if BOTH or USED[f,w[0]]==tier: L,M=large(c,*t); b=M==59 and same(f,w[0],tier,L,M)
    return f,w[0],a,b
BOTH='both' in sys.argv
USED={(f,l.split()[0]):l.split()[1] for f in('f1','e') for l in open(ROOT+'/run/log/%s.log'%f)}
if __name__=='__main__':
    todo=[(f,l) for f in('f1','e') for l in open(ROOT+'/run/%s.txt'%f).read().split('\n')[:-1]]
    for a in sys.argv[1:]:
        if a.isdigit(): todo=todo[::int(a)]   # only every a-th case
    R=[]
    with multiprocessing.Pool(int(os.environ.get('JOBS',4))) as P:
        for r in P.imap_unordered(case,todo,chunksize=20):
            R.append(r)
            if len(R)%500==0: print(len(R),'of',len(todo),file=sys.stderr,flush=True)
    for f in('f1','e'):
        r=[x for x in R if x[0]==f]; n=lambda k,v: sum(x[k] is v for x in r)
        print(f,len(r),'cases; small formulas equal:',n(2,True),'different:',n(2,False),'| large formulas equal:',n(3,True),'different:',n(3,False))
        assert all(x[2] is not None or x[3] is not None for x in r)
