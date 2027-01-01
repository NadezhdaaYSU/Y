"""damaged_proofs.py : change one place of the proof of case 0 of family F, 24 times, and see what the extracted checker says.
Needs the programs of run/build.sh and CaDiCaL."""
import random,struct,subprocess,os,tempfile
random.seed(11); R=os.environ.get('BIN',os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','run')); L=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','run','f1.txt'); T=tempfile.TemporaryDirectory(); B=T.name+'/'
def sh(c): return subprocess.run(['bash','-c','ulimit -s unlimited; '+c],capture_output=True,text=True).stdout.strip()
sh(f"{R}/rq16 gen {L} 0 core > {B}f.cnf; cadical -q -n --lrat --no-binary {B}f.cnf {B}f.lrat; {R}/trim2 {B}f.lrat $(head -1 {B}f.cnf | cut -d' ' -f4) {B}t.lrat {B}t.bin")
d=open(B+'t.bin','rb').read(); W=list(struct.unpack('<%di'%(len(d)//4),d)); i=0; st=[]
while i<len(W):
    if W[i]==0: n=W[i+1]; i+=2+n
    else:
        n=W[i+1]; m=W[i+2+n]; st.append((i,n,m)); i+=3+n+m
print('steps',len(st))
def run(w):
    open(B+'x.bin','wb').write(struct.pack('<%di'%len(w),*w))
    return sh(f'{R}/rq16 check {L} 0 core {B}x.bin')
res={}
for k in range(24):
    i,n,m=random.choice(st); w=W[:]
    kind=('drop a literal','flip a literal','wrong hint','last step missing')[k%4]
    if kind=='drop a literal':
        while n<2: i,n,m=random.choice(st)
        w[i+1]=n-1; del w[i+2]
    elif kind=='flip a literal':
        while n<1: i,n,m=random.choice(st)
        w[i+2]=-w[i+2]
    elif kind=='wrong hint': w[i+3+n+random.randrange(m)]=random.randrange(1,20000)
    else: w=w[:st[-1][0]]
    r=run(w); res.setdefault((kind,r),0); res[kind,r]+=1
print('undamaged:',run(W)); print(res)
