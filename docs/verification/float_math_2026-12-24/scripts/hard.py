"""The F64 arguments that tools/float_math/oracle.py lists as HARD, one call
a line for `rate given`. usage: hard.py REPO"""
import re
import sys

text = open(sys.argv[1] + "/tools/float_math/oracle.py").read()
table = eval(re.search(r"^HARD = (\{[\s\S]*?^\})", text, re.M)[1])
for name, words in table.items():
    for w in words.split():
        print(name, w.replace(",", " "))
