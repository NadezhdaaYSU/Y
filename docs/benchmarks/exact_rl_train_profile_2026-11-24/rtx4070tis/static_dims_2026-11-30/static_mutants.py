"""Mutants of the static marks in lora.py: each copy of python/y_lang changes
one mark, and test_exact_lora's Recompiles tests must fail on it (the
control, unchanged, must pass).
    python static_mutants.py REPO OUTDIR"""
import os, shutil, subprocess, sys

REPO, OUT = sys.argv[1], sys.argv[2]
LO = "y_lang/exact/lora.py"
TESTS = ["test_exact_lora.Recompiles.test_a_marked_size_is_a_constant_of_the_graph",
         "test_exact_lora.Recompiles.test_the_layer_calls_mark_only_the_models_sizes",
         "test_exact_lora.Recompiles.test_a_piece_of_one_row_compiles_nothing_new"]
MUTANTS = {
    "control": None,
    "the length of q/k/v marked": ("return _static(t, 1, 3) if t.dim() == 4", "return _static(t, 1, 2) if t.dim() == 4"),
    "the rows of an activation marked": ("else _static(t, -1)", "else _static(t, 0)"),
    "nothing marked": ("        torch._dynamo.mark_static(t, d % t.dim())", "        pass"),
    "the frozen weights' own tensors marked": ("tuple(_static(t.detach()) for t in (m.base.sw, *m._weight()))",
                                               "tuple(_static(t) for t in (m.base.sw, *m._weight()))"),
    "the norm's own weight marked": ("_static(n1.weight.detach()), n1.eps", "_static(n1.weight), n1.eps"),
    "h's rows marked": ("_run(ops, _layer_forward, _static(h.detach(), -1)", "_run(ops, _layer_forward, _static(h.detach(), 0)"),
}
bad = 0
for name, sub in MUTANTS.items():
    d = os.path.join(OUT, "m_" + "".join(c if c.isalnum() else "_" for c in name))
    shutil.rmtree(d, ignore_errors=True)
    shutil.copytree(os.path.join(REPO, "python", "y_lang"), os.path.join(d, "y_lang"), symlinks=True,
                    ignore=shutil.ignore_patterns("__pycache__"))
    if sub is not None:
        f = os.path.join(d, LO); s = open(f).read()
        assert s.count(sub[0]) == 1, (name, s.count(sub[0]))
        open(f, "w").write(s.replace(sub[0], sub[1]))
    env = dict(os.environ, PYTHONPATH=d, TRITON_CACHE_DIR=os.path.join(d, "tri"),
               TORCHINDUCTOR_CACHE_DIR=os.path.join(d, "ind"))
    r = subprocess.run([sys.executable, "-m", "unittest", *TESTS], env=env, cwd=os.path.join(REPO, "python", "tests"),
                       capture_output=True, text=True, timeout=3000)
    passed = r.returncode == 0
    why = "" if passed else next((l for l in r.stderr.splitlines() if l.startswith(("FAIL:", "ERROR:"))), "?")[:110]
    ok = passed if sub is None else not passed
    bad += not ok
    print(f"{'ok ' if ok else 'BAD'} {name:40} {'passed' if passed else 'failed: ' + why}", flush=True)
print("all mutants caught, control passed" if bad == 0 else f"{bad} wrong")
