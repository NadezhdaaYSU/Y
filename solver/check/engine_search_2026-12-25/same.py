import json,sys
A,B=sys.argv[1:3]
for f in ('a1b1r3','a1b2r3','a1b3r2'):
    x=json.load(open(f'{A}/{f}/perk_results.json')); y=json.load(open(f'{B}/{f}/perk_results.json')); bad=[]
    def key(r): return dict(k=r['k'],data=r['data'],inf={c:v['m'] for c,v in r['infinite'].items()},g=r.get('g'),U=r.get('U'),status=r.get('status'),upper_g=r.get('upper_g'),quasi=r.get('quasi'),sub=r.get('subclass'),exc=r.get('exceptions'),unk=r.get('unknown_c'),q=r.get('lower',{}).get('q'),minimal=r.get('upper',{}).get('minimal'),finer=[(t['g'],t['U'],t.get('ok')) for t in r.get('upper_finer',[])],cross=r.get('lower',{}).get('integer_cross_checks'))
    for p,q in zip(x,y):
        if json.dumps(key(p),sort_keys=True)!=json.dumps(key(q),sort_keys=True): bad.append((p['k'],{t:(key(p)[t],key(q)[t]) for t in key(p) if key(p)[t]!=key(q)[t]}))
    print(f,len(x),len(y),'same' if not bad and len(x)==len(y) else bad)
