"""Deliberate breaks of the loop-range and empty-index change, one at a time.

python3 breaks.py <repo root> <out.json> [ids...]

Each break replaces one piece of source text (the `nth` copy of it when it
occurs more than once; it must occur exactly `count` times), runs the tests
that cover the change, and writes the source back (a fresh mtime, so cargo
rebuilds). A break is caught when a test fails or the build does.
"""
import json, os, subprocess, sys, time

ROOT, OUT = sys.argv[1], sys.argv[2]
ONLY = sys.argv[3:]
TC, VF = "src/type_checker.rs", "src/type_checker/vec_facts.rs"
EMPTY_ARM = 'Some(iv) if iv.min > iv.max => Some(format!("the index\'s range here is [{}, {}]", iv.min, iv.max)),\n                        _ => self.empty_range_in(index),'
B = [
 # how the loop variable's range is made
 ("L1", "header values not converted to I32", TC,
  "        if iv.min >= lo && iv.max <= hi {\n            return iv;", "        if true {\n            return iv;", 0),
 ("L2", "a U32 of 2^31 or more read as any I32, not as its negative", TC,
  "if self.smt_integer_type(e) == Ok(SmtInt::U32) && iv.min > hi", "if false && self.smt_integer_type(e) == Ok(SmtInt::U32) && iv.min > hi", 0),
 ("L3", "a value outside I32 kept as written", TC,
  "        Interval { min: lo, max: hi, trust: iv.trust }\n    }", "        iv\n    }", 0),
 ("L4", "the start not converted", TC,
  "let start_iv = self.eval_interval(start).map(|iv| self.loop_header_i32(start, iv));", "let start_iv = self.eval_interval(start);", 0),
 ("L5", "the end not converted", TC,
  "let end_iv = self.eval_interval(end).map(|iv| self.loop_header_i32(end, iv));", "let end_iv = self.eval_interval(end);", 0),
 ("L6", "the step not converted", TC,
  "Some(e) => self.eval_interval(e).map(|iv| self.loop_header_i32(e, iv)),", "Some(e) => self.eval_interval(e),", 0),
 ("L7", "every loop's step taken as proved (the old rule)", TC,
  "let step_proved = !self.in_unsafe", "let step_proved = true || !self.in_unsafe", 0),
 ("L8", "an @unsafe loop's unchecked invariant taken as proving the step", TC,
  "let step_proved = !self.in_unsafe\n                    && invariant.is_some()", "let step_proved = invariant.is_some()", 0),
 ("L9", "a proof Y_ALLOW_UNVERIFIED_INVARIANTS may skip taken as proving the step", TC,
  '\n                    && std::env::var("Y_ALLOW_UNVERIFIED_INVARIANTS").is_err();', ";", 0),
 ("L10", "the step's sign read from its largest value", TC,
  "if s.min >= 1 && e.max - 1 + s.max", "if s.max >= 1 && e.max - 1 + s.max", 0),
 ("L11", "no wrap check", TC,
  "if s.min >= 1 && e.max - 1 + s.max <= i32::MAX as i64);", "if s.min >= 1);", 0),
 ("L12", "the wrap check one too strict", TC,
  "e.max - 1 + s.max <= i32::MAX as i64);", "e.max - 1 + s.max < i32::MAX as i64);", 0),
 ("L13", "the wrap check one too lax", TC,
  "e.max - 1 + s.max <= i32::MAX as i64);", "e.max - 1 + s.max <= i32::MAX as i64 + 1);", 0),
 # an index from a range no value lies in
 ("E1", "an array index's empty range not looked for", TC, EMPTY_ARM, "_ => None,", 0),
 ("E2", "only names' ranges looked at, not the array index's own", TC, EMPTY_ARM, "_ => self.empty_range_in(index),", 0),
 ("E3", "an array index proved from an empty range", TC,
  "array size {}).\",\n                                span.line, index_interval.max, size\n                            ));\n                        }\n                        if min_ok && max_ok && empty.is_none() {",
  "array size {}).\",\n                                span.line, index_interval.max, size\n                            ));\n                        }\n                        if min_ok && max_ok {", 0),
 ("E4", "a tile index's empty range not looked for", TC, EMPTY_ARM, "_ => None,", 1),
 ("E5", "a tile index proved from an empty range", TC,
  "tile size {}).\",\n                                span.line, index_interval.max, size\n                            ));\n                        }\n                        if min_ok && max_ok && empty.is_none() {",
  "tile size {}).\",\n                                span.line, index_interval.max, size\n                            ));\n                        }\n                        if min_ok && max_ok {", 0),
 ("E6", "no name's empty range found", VF,
  "self.lookup_interval(name).filter(|iv| iv.min > iv.max)", "self.lookup_interval(name).filter(|iv| iv.min > iv.max && false)", 0),
 ("E7", "a vector index proved where a name's range is empty", TC,
  "let proof = if empty.is_none() { self.vf_index(base, index, &span) } else { None };", "let proof = self.vf_index(base, index, &span);", 0),
 ("E8", "a name's empty range given to vector facts as numbers", VF,
  "let iv = entry.interval.filter(|iv| iv.min <= iv.max)?;", "let iv = entry.interval?;", 0),
 ("E9", "an atom's empty range used to bound a form", VF,
  "(b.0 <= b.1).then_some(b)", "Some(b)", 0),
 ("E10", "empty when any visit was, not every", TC,
  "Some(why) if site.empty_visits == site.visits => Some(why.clone()),", "Some(why) if site.empty_visits > 0 => Some(why.clone()),", 0),
 ("E11", "an empty visit not counted", TC,
  "            entry.empty_visits += 1;\n", "", 0),
 ("E12", "a vector index from an empty range reported as checked, not empty", TC,
  "                    _ if empty.is_some() => {", "                    _ if false => {", 0),
 ("E13", "an array index from an empty range reported as checked, not empty", TC,
  "} else if let (Some(n), Some(_)) = (size, &empty) {", "} else if let (Some(n), Some(_)) = (size.filter(|_| false), &empty) {", 0),
 ("E14", "no warning for an array index from an empty range", TC,
  "                let detail = empty_detail(&format!(\"the {} elements\", n));\n                println!(\"[Warning] Line {}: `{}`: {}.\", line, site.what, detail);\n",
  "                let detail = empty_detail(&format!(\"the {} elements\", n));\n", 0),
 ("E15", "a @bounds let from an empty range marked checked", TC,
  "Some(iv) if iv.min >= mn && iv.max <= mx && iv.min <= iv.max => {", "Some(iv) if iv.min >= mn && iv.max <= mx => {", 0),
 ("E16", "a @bounds let from an empty range said to exceed it", TC,
  "                                    Some(iv) if iv.min > iv.max => format!(", "                                    Some(iv) if false => format!(", 0),
]

def apply(text, old, new, nth):
    count = text.count(old)
    if count <= nth:
        return None, count
    i = -1
    for _ in range(nth + 1):
        i = text.index(old, i + 1)
    return text[:i] + new + text[i + len(old):], count

results = []
for bid, what, path, old, new, nth in B:
    if ONLY and bid not in ONLY:
        continue
    p = os.path.join(ROOT, path)
    orig = open(p).read()
    broken, count = apply(orig, old, new, nth)
    want = 2 if old == EMPTY_ARM else 1
    if broken is None or count != want:
        results.append({"id": bid, "what": what, "file": path, "error": f"old text found {count} times"})
        print(bid, "BAD ANCHOR", count, flush=True)
        continue
    open(p, "w").write(broken)
    try:
        cmd = ["cargo", "test", "--release", "--test", "for_loop_ranges", "--test", "empty_proofs", "--no-fail-fast"]
        t = time.time()
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        out = r.stdout + r.stderr
        failed = sorted({l.split()[1] for l in out.splitlines() if l.startswith("test ") and l.endswith("FAILED")})
        build_failed = "error[E" in out or "could not compile" in out
        res = {"id": bid, "what": what, "file": path, "exit": r.returncode, "failed_tests": failed,
               "build_failed": build_failed, "seconds": round(time.time() - t, 1)}
        results.append(res)
        print(bid, "caught" if r.returncode != 0 else "SURVIVED", failed, "(build failed)" if build_failed else "", flush=True)
    finally:
        open(p, "w").write(orig)
json.dump(results, open(OUT, "w"), indent=1)
