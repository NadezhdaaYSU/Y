# callsite.py IN OUT: an LLVM module with `nobuiltin` taken off its `define`
# lines and put after each call of a function the module defines.
import re, sys
src = open(sys.argv[1]).read()
defined = set(re.findall(r'^define [^@]*@([\w.$]+)\(', src, re.M))
out = []
for line in src.split('\n'):
    if line.startswith('define '):
        line = line.replace(' nobuiltin #0', ' #0')
    m = re.search(r'\bcall [^@]*@([\w.$]+)\(', line)
    if m and m.group(1) in defined and line.rstrip().endswith(')'):
        line = line.rstrip() + ' nobuiltin'
    out.append(line)
open(sys.argv[2], 'w').write('\n'.join(out))
