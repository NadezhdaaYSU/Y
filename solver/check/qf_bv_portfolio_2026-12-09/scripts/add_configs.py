"""Give cdcl an optional third argument, a search setting 0 to 4 (0, or none, is the search as it is).

    python3 -I add_configs.py IN.ysu OUT.ysu

1: start in a stable phase instead of a focused one.
2: decide true first, and the two fixed rephase kinds swapped to match (initial sets 0, inverted 1).
3: the focused queue filled in reverse (variable 1 last, so decided first).
4: 1 and 2 together.
"""
import sys
s = open(sys.argv[1]).read()


def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (old, s.count(old))
    s = s.replace(old, new)


rep('''    if args_len() != 2 {
        println("usage: cdcl FORMULA.cnf PROOF.lrat");
        return 2;
    }
    let name: Vec<U8> = arg(0);
    let pname: Vec<U8> = arg(1);
''', '''    if args_len() != 2 && args_len() != 3 {
        println("usage: cdcl FORMULA.cnf PROOF.lrat [SETTING 0-4]");
        return 2;
    }
    let name: Vec<U8> = arg(0);
    let pname: Vec<U8> = arg(1);
    // The search setting: 0 (or none) as below; 1 starts in a stable phase;
    // 2 decides true first (the fixed rephase kinds swapped to match); 3
    // fills the focused queue in reverse; 4 is 1 and 2 together. Every
    // setting is the same search procedure from another start, so every
    // answer is checked and proved the same way.
    let mut cfg: I64 = 0;
    if args_len() == 3 {
        let cs: Vec<U8> = arg(2);
        if cs.len() != 1 {
            println("usage: cdcl FORMULA.cnf PROOF.lrat [SETTING 0-4]");
            return 2;
        }
        cfg = (cs[0] as I64) - 48;
        if cfg < 0 || cfg > 4 {
            println("usage: cdcl FORMULA.cnf PROOF.lrat [SETTING 0-4]");
            return 2;
        }
    }
    let mut ph_first: I32 = 1;
    if cfg == 2 || cfg == 4 {
        ph_first = 0;
    }
''')
rep('''        phase.push(1);
        pos.push(0 - 1);''', '''        phase.push(ph_first);
        pos.push(0 - 1);''')
rep('''    i = 1;
    @invariant(i >= 1)
    while i <= nvb {
        qprev[i] = qg[1] as I32;
        if qg[1] >= 0 {
            qnext[qg[1]] = i as I32;
        } else {
            qg[0] = i;
        }
        qg[1] = i;
        qg[3] = qg[3] + 1;
        qst[i] = qg[3];
        i = i + 1;
    }''', '''    i = 1;
    @invariant(i >= 1)
    while i <= nvb {
        let mut qv: I64 = i;
        if cfg == 3 {
            qv = nvb + 1 - i;
        }
        qprev[qv] = qg[1] as I32;
        if qg[1] >= 0 {
            qnext[qg[1]] = qv as I32;
        } else {
            qg[0] = qv;
        }
        qg[1] = qv;
        qg[3] = qg[3] + 1;
        qst[qv] = qg[3];
        i = i + 1;
    }''')
rep('''    let mut stable: I64 = 0;
    let mut mode_inc: I64 = 1000;''', '''    let mut stable: I64 = 0;
    if cfg == 1 || cfg == 4 {
        stable = 1;
    }
    let mut mode_inc: I64 = 1000;''')
rep('''                    if rk == 1 {
                        phase[rv] = 1;
                    }
                    if rk == 3 {
                        phase[rv] = 0;
                    }''', '''                    if rk == 1 {
                        phase[rv] = ph_first;
                    }
                    if rk == 3 {
                        phase[rv] = 1 - ph_first;
                    }''')
open(sys.argv[2], "w").write(s)
print("ok")
