"""sass_counts.py <cuobjdump -sass output>...: per kernel, the number of SASS
instructions, how many run on the FP64 unit (DMUL, DADD, DFMA, DSETP, DMNMX),
and the count of each of those and of selects and branches."""
import re, sys
from collections import Counter

for f in sys.argv[1:]:
    for part in re.split(r'\n\s+Function : ', open(f).read())[1:]:
        name = part.split('\n')[0].strip()
        ops = Counter()
        for l in part.split('\n'):
            m = re.search(r'/\*[0-9a-f]{4}\*/\s+(@!?U?P\w+\s+)?([A-Z][A-Z0-9_.]*)', l)
            if m:
                ops[m.group(2).split('.')[0]] += 1
        fp64 = sum(v for k, v in ops.items() if k in ('DMUL', 'DADD', 'DFMA', 'DSETP', 'DMNMX'))
        print(f"{name}: {sum(ops.values())} instructions; FP64 unit {fp64}: " +
              ", ".join(f"{k} {ops[k]}" for k in ('DMUL', 'DADD', 'DFMA', 'DSETP', 'DMNMX', 'FSEL', 'SEL', 'BRA') if ops[k]))
