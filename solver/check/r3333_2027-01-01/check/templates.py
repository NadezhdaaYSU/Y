"""templates.py : finite facts about the two templates that the paper uses: the colour classes are connected, how many
vertices have four neighbours in a colour, the sizes of the automorphism groups, the orbits of the supports, the 600 words."""
from lib import *
for t in(0,1):
    print('UT'[t],'good16',good(t,16),'degrees',{tuple(sum(tcol(t,x,y)==c for y in range(16) if y!=x) for c in range(3)) for x in range(16)})
    for n in(15,16):
        for c in range(3):
            s={0};
            while 1:
                u=s|{y for x in s for y in range(n) if y!=x and tcol(t,x,y)==c}
                if u==s: break
                s=u
            deg=[sum(tcol(t,x,y)==c for y in range(n) if y!=x) for x in range(n)]
            print('  n',n,'colour',c,'connected',len(s)==n,'deg4',deg.count(4),'deg5',deg.count(5))
print({k:len(v) for k,v in AU.items()})
for t in(0,1):
    for n in(15,16):
        for k in(4,5):
            S={frozenset(s) for s in sup(t,n,range(n),k,0,1)}
            orb=0; rest=set(S)
            while rest:
                x=next(iter(rest)); rest-={frozenset(g[i] for i in x) for g in AU[t,n]}; orb+=1
            print('UT'[t],n,'supports of size',k,':',len(S),'orbits',orb)
# words
for sh in((4,5,5),(5,4,5),(5,5,4),(5,5,5)):
    n=1+sum(sh); W={0:set(),1:set()}
    for t in(0,1):
        for b in range(n) if n==15 else [15]:
            cl=[[v for v in range(n) if v!=b and tcol(t,b,v)==i] for i in range(3)]
            if tuple(map(len,cl))!=sh: continue
            L=[sup(t,n,cl[i],sh[i],*[c for c in range(3) if c!=i]) for i in range(3)]
            for x,y,z in product(*L): W[t].add(tuple(tcol(t,p,q) for A,B in((x,y),(x,z),(y,z)) for p in A for q in B))
    print(sh,len(W[0]),len(W[1]),len(W[0]|W[1]))
