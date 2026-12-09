"""Deliberate breaks of the vec-facts compiler code, one at a time: apply, build the compiler,
run the vec_facts tests, restore (written fresh, so the mtime moves on)."""
import os, subprocess, sys, glob
REPO = os.environ["Y_REPO"]  # the Y checkout
TGT = os.environ["Y_MUT_TARGET"]  # a cargo target dir of its own
EM, TC = "src/llvm_emitter.rs", "src/type_checker/vec_facts.rs"
M = [
 ("entry_never", EM, "let need = refs != handled + 1;", "let need = false;"),
 ("flag_ref_counted", EM, "if !bytes.get(end).is_some_and(|c| ident(*c)) {", "if true {"),
 ("impure_args_rerun", EM, "if !args.iter().all(Self::vf_pure_arg) {", "if false {"),
 ("unproven_not_checked", EM, "        if unproven.is_empty() {\n            return true;\n        }", "        if true {\n            return true;\n        }"),
 ("bounds_never_unproven", TC, "                if !ok {\n                    unproven.insert(p.name.clone());\n                }", "                if false {\n                    unproven.insert(p.name.clone());\n                }"),
 ("min_len_never_unproven", TC, "                        if !ok {\n                            unproven.insert(p.name.clone());\n                        }", "                        if false {\n                            unproven.insert(p.name.clone());\n                        }"),
 ("only_inverted", EM, "only.is_none_or(|o| o.contains(&p.name))", "only.is_none_or(|o| !o.contains(&p.name))"),
 ("every_call_handled", EM, "                if vf_handled {\n                    *self.vf_handled_calls", "                if true {\n                    *self.vf_handled_calls"),
 ("entry_branch_swapped", EM, 'writeln!(&mut self.output, "  br i1 {}, label %{}, label %{}", c, chk, done).unwrap();', 'writeln!(&mut self.output, "  br i1 {}, label %{}, label %{}", c, done, chk).unwrap();'),
 ("wrong_argument", EM, "subst.insert(p.name.clone(), a.clone());", "subst.insert(p.name.clone(), args[0].clone());"),
 ("index_off_by_one", TC, "let last = m.add(&Lin::konst(-1))?;", "let last = m.clone();"),
 ("shrink_allowed", TC, 'if info.min_len.is_some() && matches!(member, "pop" | "clear" | "free") {', "if false {"),
 ("store_always_proved", TC, "if self.vf_sym(value).is_some_and(|r| self.vf_within(&r, &w.lo, &w.hi)) {", "if true {"),
 ("let_len_always_proved", TC, "let proved = len.as_ref().is_some_and(|l| self.vf_ge(l, m))", "let proved = true || len.as_ref().is_some_and(|l| self.vf_ge(l, m))"),
 ("copies_allowed", TC, "            if allowed.contains(&(span.line, span.col)) {\n                continue;", "            if true {\n                continue;"),
 ("pop_has_no_range", TC, 'if member != "pop" {\n                    return None;', 'if member == "pop" {\n                    return None;'),
]
only = sys.argv[1:]
test_bin = [p for p in glob.glob(f"{TGT}/release/deps/vec_facts-*") if not p.endswith(".d")]
test_bin.sort(key=os.path.getmtime); test_bin = test_bin[-1]
env = dict(os.environ, CARGO_TARGET_DIR=TGT, Y_RUNTIME_C=f"{REPO}/c_src/runtime.c")
cap = ["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=16G", "-p", "MemorySwapMax=0", "-p", "OOMPolicy=continue", "nice", "-n", "10"]
def build():
    r = subprocess.run(cap + ["cargo", "build", "--release", "--bin", "Y"], cwd=REPO, env=env, capture_output=True, text=True)
    return r.returncode == 0, r.stderr[-2000:]
for name, f, old, new in M:
    if only and name not in only: continue
    path = os.path.join(REPO, f)
    orig = open(path).read()
    assert orig.count(old) == 1, (name, orig.count(old))
    open(path, "w").write(orig.replace(old, new))
    try:
        ok, err = build()
        if not ok:
            print(f"{name}: BUILD FAILED {err[-300:]!r}", flush=True); continue
        r = subprocess.run(cap + [test_bin], cwd=REPO, env=env, capture_output=True, text=True)
        failed = [l.split()[1] for l in r.stdout.splitlines() if l.startswith("test ") and l.endswith("FAILED")]
        print(f"{name}: {'caught by ' + ', '.join(failed) if failed else 'SURVIVED'}", flush=True)
    finally:
        open(path, "w").write(orig)
ok, err = build()
print("restored build:", "ok" if ok else err[-300:])
