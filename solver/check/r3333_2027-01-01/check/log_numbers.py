"""log_numbers.py : the numbers of Section 7 of the paper, from the logs in run/, the hash tables and the lists of repeated cases.
"First computer" is the desktop computer of the run, "second computer" a cloud machine."""
import os,collections
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.join(HERE,'..','run','')
def read(d):
    out=collections.defaultdict(dict)
    for f in('b','f1','e'):
        p=ROOT+d+'/'+f+'.log'
        for l in(open(p) if os.path.exists(p) else []):
            w=l.split(); k=dict(x.split('=',1) for x in w if '=' in x); k['tier']=w[1] if f!='b' else '-'
            k['ok']='UNSAT' in w and k.get('Y')=='s_VERIFIED' and k.get('Rocq16')=='s_VERIFIED'; out[f].setdefault(w[0],[]).append(k)
    return out
N=read('log'); O=read('log_2026-12-26')
assert all(len(v)==1 and v[0]['ok'] for f in N for v in N[f].values())
rows=[('F small','f1',True),('F large','f1',False),('E small','e',True),('E large','e',False),('balanced','b',None)]; T=[0]*4
for nm,f,core in rows:
    K=[v[0] for v in N[f].values() if core is None or (v[0]['tier']=='core')==core]; s=[float(k['solve']) for k in K]; x=[len(K),sum(s)/3600,sum(float(k['check']) for k in K)/3600,sum(int(k['bytes']) for k in K)/1e9]; T=[a+b for a,b in zip(T,x)]
    print('%-9s %6d  solving %.1f h, longest %.0f s, checking %.1f h, proofs %.0f GB, solvers %s'%(nm,x[0],x[1],max(s),x[2],x[3],dict(collections.Counter(k.get('by') for k in K))))
print('total     %6d  solving %.1f h, checking %.1f h, proofs %.0f GB'%tuple(T))
print('distinct formulas',len({v[0]['cnf'] for f in N for v in N[f].values()}))
n=0
for l in open(os.path.join(HERE,'hashes.txt')):
    f,i,t,h=l.split(); k=N[f][i][0]; n+=h==k['cnf'] and(f=='b' or t==k['tier'])
print('formulas generated again on the second computer with the same hash',n)
# why the large formula was taken: the small one has a solution (code 10) or was not decided in 40 s (code 124)
print('large formulas: small one has a solution / not decided',*[sum(v[0].get('core_rc')==c for f in N for v in N[f].values()) for c in('10','124')])
# table of the separate program of the first computer (pc_runner/verify_inputs.py)
tab={(f,*l.split()[:2]):l.split()[2] for f in('f1','e') for l in open(ROOT+'pc_runner/checks/%s.formulas'%f)}
n=0
for l in open(os.path.join(HERE,'hashes.txt')):
    f,i,t,h=l.split(); n+= f!='b' and tab[f,i,t]==h
print('formulas of F and E with the same hash in the table of the first computer',n)
print('balanced cases solved in less than a minute',sum(float(v[0]['solve'])<60 for v in N['b'].values()))
dec={(f,i) for f in O for i,v in O[f].items() if any(k['ok'] for k in v)}
same=sum(any(k['ok'] and k['proof']==N['f1'][i][0]['proof'] for k in v) for i,v in O['f1'].items())
yy=[(i,k) for i,v in O['f1'].items() for k in v if k.get('by')=='Y' and N['f1'][i][0]['by']=='Y' and k['cnf']==N['f1'][i][0]['cnf']]   # in the order of the cases
L=[l.split()[0] for l in open(ROOT+'log_2026-12-26/f1.log') if 'by=Y' in l]; eq={i:k['proof']==N['f1'][i][0]['proof'] for i,k in yy}; order=[eq[i] for i in L if i in eq]
print('proofs by cdcl for the same formula on both',len(order),'the first',order.index(True),'differ, later ones that differ:',order[order.index(True):].count(False))
cad=[(f,k,N[f][i][0]) for f in O for i,v in O[f].items() for k in v if k['ok'] and k['cnf']==N[f][i][0]['cnf'] and(f=='b' or k['tier']!='core')]
print('December: solved and checked on the second computer',collections.Counter(f for f,_ in dec),'| identical proofs by cdcl',same,'| CaDiCaL cases with the same formula',len(cad),'of which identical proofs',sum(a['proof']==b['proof'] for _,a,b in cad))
done=set(dec); s1=s2=0
for l in open(os.path.join(HERE,'repeated_1.txt')):
    w=l.split(); assert 's VERIFIED' in l and 'formula_same_as_PC=yes' in l; done.add((w[0],w[1])); s1+=1
print('1 January, first sample',s1,'-> different cases so far',len(done))
p=HERE+'/repeated_2.txt'
if os.path.exists(p):
    c=collections.Counter()
    for l in open(p):
        w=l.split(); assert 'rc=20' in w and 'Rocq=s_VERIFIED' in w and 'same_formula_as_PC=yes' in w,l; assert (w[0],w[1]) not in done; done.add((w[0],w[1])); s2+=1; c[w[0],w[2]=='core']+=1
    print('1 January, second sample',s2,dict(c))
print('cases solved and checked on both computers',len(done),'| only on the first',11580-len(done))
