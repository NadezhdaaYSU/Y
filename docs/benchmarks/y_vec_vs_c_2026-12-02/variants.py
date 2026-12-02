"""Variants of Y's emitted LLVM IR for dpll.ysu, to attribute its time:
no vector index checks, the solver's functions `internal` (inlinable as C's
`static` ones are), their vector parameters `noalias`."""
import re, sys
ll = open(sys.argv[1]).read()
def nocheck(s):
    return re.sub(r"(%_t\d+) = icmp ult i64 %[\w.]+, %[\w.]+(?=\n  br i1 \1, label %vec_in)", r"\1 = icmp ule i64 0, 0", s)
def internal(s):
    return re.sub(r"^define (i32|void) @(propagate|undo|assign|litval)\(", r"define internal \1 @\2(", s, flags=re.M)
def noalias(s):
    fix = lambda m: re.sub(r"ptr %(\w+)\.arg", r"ptr noalias %\1.arg", m.group(0))
    return re.sub(r"^define (internal )?(i32|void) @(propagate|undo|assign|litval)\([^)]*\)", fix, s, flags=re.M)
for name, f in (("nocheck", nocheck), ("internal", internal), ("nocheck_internal", lambda s: nocheck(internal(s))),
                ("nocheck_internal_noalias", lambda s: noalias(nocheck(internal(s))))):
    open(f"dpll_{name}.ll", "w").write(f(ll))
