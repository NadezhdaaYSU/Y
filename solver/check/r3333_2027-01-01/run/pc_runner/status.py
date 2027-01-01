from run_local import *
from collections import Counter
import datetime
here = logs('log')
for f,total in COUNTS.items():
    subset={k:v for k,v in here.items() if k[0]==f}
    print(f'{f:2} {len(subset):5} / {total:5} fresh, {sum(k not in old for k in subset):5} previously open')
print(f'{len(here):5} / {len(tiers)} freshly verified, {len(set(old)|set(here))} including the supplied records')
print('remaining to run:',len(tiers)-len(here), 'open including supplied records:',len(tiers.keys()-old.keys()-here.keys()))
print('solver outcomes:',dict(Counter(d.get("core_rc","balanced") for _,d in here.values())))
print('failures logged:',len(Path('errors.log').read_text().splitlines()) if Path('errors.log').exists() else 0)
print('latest milestone:',Path('progress.log').read_text().splitlines()[-1])
