"""y_lang.exact.attn_weights_kernel: the attention softmax's integers p and l,
formed in double float32 with a guard and a float64 fallback, are
`attention.exact_softmax_weights`' integers: exact ties, near ties, blocked
rows and random rows, under Triton's interpreter on the CPU and on a GPU;
the guard fires on near ties; on a GPU exact_softmax_weights gives the same
p, l with the kernel and without it, and compiled training calls it and
gives the CPU's adapters and p(target)s with it and without it. Other
dtypes and mask shapes keep the Python path, and without Triton the module
still imports. The folding kernel (W, its row scales and l in place of p) is
kv.fold_scale_into_weights of the same p on every case, on both of its
paths, and on W's rounding ties; exact_softmax_weights(fold=True) and the
attention output are the same with it, with the Python fold and with the
Python throughout; training calls it and is the CPU's. The ratio kernel (P =
p / l as float32 in place of p) is softmax_ratio of the same p and l on
every case, on both of its paths, and on rows where p * (1 / l) rounds the
other way; exact_softmax_weights(ratio=True) and lora.attention_weights are
the same with it and without it; training's backward calls it and is the
CPU's with it and with it and the fold off."""

import os
import subprocess
import sys
import unittest
from unittest import mock

import torch

PY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

COMPARE = r"""
import math
import torch
from y_lang.exact import attention as A
from y_lang.exact import attn_weights_kernel as K
from y_lang.exact import kv as KV

dev = DEVICE
table = A._table(dev)
gsv = torch.Generator().manual_seed(3)

def reference(s, a, sk, mask, Q, NH):
    # exact_softmax_weights' arithmetic on the flattened operands, in torch.
    R, T = s.shape
    logit = s.to(torch.float64) * a[:, None] * sk.to(torch.float64).repeat_interleave(Q, dim=0)
    if mask is not None:
        rows = torch.arange(R, device=s.device)
        blocked = mask[(rows // (NH * Q)) * Q + rows % Q] < -1.0
    else:
        blocked = torch.zeros_like(logit, dtype=torch.bool)
    m = torch.where(blocked, torch.full_like(logit, torch.finfo(torch.float64).min), logit).amax(-1, keepdim=True)
    tq = torch.round(m - logit)
    tq = torch.where(blocked, torch.full_like(tq, 1 << 30), tq).clamp(0, 1 << 30)
    p = A.exp2_neg_q16_16(tq, table)
    p = torch.where(blocked, torch.zeros_like(p), p)
    return p, p.sum(-1)

def check(name, s, a, sk, mask, Q, NH, BR=1, want_fallback=None, sv=None):
    s, a, sk = s.to(dev), a.to(dev), sk.to(dev)
    mask = None if mask is None else mask.to(dev)
    p, l, fb = K.launch(s, a, sk, mask, table, Q, NH, A.LN2_Q30, A.RECIP6_Q32, BR=BR)
    pr, lr = reference(s, a, sk, mask, Q, NH)
    assert torch.equal(p, pr) and torch.equal(l, lr), name
    p64, l64, fb64 = K.launch(s, a, sk, mask, table, Q, NH, A.LN2_Q30, A.RECIP6_Q32, force64=True, BR=BR)
    assert torch.equal(p64, pr) and torch.equal(l64, lr), name + " (float64 path)"
    assert int(fb64.sum()) == s.shape[0]
    if want_fallback is not None:
        assert (int(fb.sum()) > 0) == want_fallback, (name, int(fb.sum()))
    # The folded weights: kv.fold_scale_into_weights of the reference p, with
    # V scales laid out as sk (random ones spanning 2^-14 .. 2^5 unless given).
    if sv is None:
        sv = torch.exp2(torch.rand(sk.shape, generator=gsv) * 19 - 14).float()
    sv = sv.to(dev)
    W, ws = KV.fold_scale_into_weights(pr, sv.to(torch.float64).repeat_interleave(Q, dim=0), 28)
    for f64 in (False, True):
        w, wsk, lw, fbw = K.launch_fold(s, a, sk, sv.to(torch.float64), mask, table, Q, NH, A.LN2_Q30, A.RECIP6_Q32,
                                        force64=f64, BR=BR)
        assert w.dtype == torch.int32, name
        assert torch.equal(w.to(torch.int64), W), name + f" (fold, force64={f64})"
        assert torch.equal(wsk, ws.reshape(-1)) and torch.equal(lw, lr), name + f" (fold scale, force64={f64})"
        assert torch.equal(fbw, fb64 if f64 else fb), name + " (fold fallback flags)"
    # P = p / l as float32: softmax_ratio of the reference p and l, on both
    # paths (the forced one takes the divide too: flag bit 2).
    Pr = A.softmax_ratio(pr, lr[:, None])
    for f64 in (False, True):
        P, lp, fbp = K.launch_ratio(s, a, sk, mask, table, Q, NH, A.LN2_Q30, A.RECIP6_Q32, force64=f64, BR=BR)
        assert P.dtype == torch.float32, name
        assert torch.equal(P.view(torch.int32), Pr.view(torch.int32)), name + f" (ratio, force64={f64})"
        assert torch.equal(lp, lr), name + " (ratio l)"
        assert torch.equal(fbp & 1, fb64 if f64 else fb), name + " (ratio softmax flags)"
        assert not f64 or bool((fbp & 2).ne(0).all()), name + " (ratio forced flags)"
    return W

g = torch.Generator().manual_seed(1)
R, T = 32, 16
s = torch.randint(-2000, 2000, (R, T), generator=g).float()
check("exact half-integer ties", s, torch.full((R,), 0.5, dtype=torch.float64), torch.ones(R, T), None, 1, R,
      want_fallback=True)
for e in (2.0 ** -30, -2.0 ** -24, 2.0 ** -22):
    check(f"near ties {e}", s, torch.full((R,), 0.5 * (1 + e), dtype=torch.float64), torch.ones(R, T), None, 1, R,
          want_fallback=True)
Q, NH, T = 4, 2, 6
s = torch.randint(-10 ** 6, 10 ** 6, (2 * NH * Q, T), generator=g).float()
a = torch.rand(2 * NH * Q, generator=g, dtype=torch.float64) * 1e-3
sk = torch.rand(2 * NH, T, generator=g).float() * 0.02
mask = torch.zeros(2 * Q, T)
mask[Q:] = -1e9                                          # the second batch row fully blocked
mask[:Q] = torch.triu(torch.full((Q, T), -1e9), diagonal=T - Q + 1)
check("a causal mask and a fully blocked row", s, a, sk, mask, Q, NH)
s = torch.randint(-10 ** 6, 10 ** 6, (8, 5), generator=g).float()
check("huge logits take the float64 path", s, torch.full((8,), 64.0, dtype=torch.float64),
      torch.ones(8, 5), None, 1, 8, want_fallback=True)
R, T = 512 if dev == "cpu" else 8192, 64
s = torch.randint(-1032256, 1032257, (R, T), generator=g).float()
a = (torch.rand(R, generator=g, dtype=torch.float64) * 0.02 + 1e-5) / 8 * math.log2(math.e) * 65536
sk = torch.rand(R, T, generator=g).float() * 0.03 + 1e-5
check("random rows at the real scales", s, a, sk, None, 1, R, BR=4)
# W's rounding ties: key 0 at the maximum (p = 2^28, sv 2^28), key 1 one unit
# below (tq = 65536, p = 2^27), so W1 = round(2^27 sv1 / 2^28): 2.5 -> 2 and
# 0.5 -> 0 half to even, 3.5 -> 4; a third key far below, whose W is 0.
s = torch.tensor([[65536.0, 0.0, -1e6]] * 3)
sv = torch.tensor([[2.0 ** 28, 5.0, 1.0], [2.0 ** 28, 1.0, 1.0], [2.0 ** 28, 7.0, 1.0]])
W = check("W rounding ties", s, torch.ones(3, dtype=torch.float64), torch.ones(3, 3), None, 1, 3, sv=sv)
assert W[:, 0].tolist() == [1 << 28] * 3 and W[:, 1].tolist() == [2, 0, 4] and W[:, 2].tolist() == [0] * 3, W
# P's rounding: rows (key weights from tq 0, t1, t2, with a = sk = 1) where
# float32(p * (1 / L)) is not the Python's float32(p / L): p * (1 / L) lands
# on a float32 midpoint (the first row) or one float64 step below or above
# it (the second, the third) and p / L rounds the other way. Found by search;
# the guard sends each row to the divide.
tqs = [[0, 237901, 20731], [0, 4372, 233784], [0, 35778, 21090]]
s = torch.tensor([[-float(t) if t else 0.0 for t in r] for r in tqs])
a1, sk1 = torch.ones(3, dtype=torch.float64), torch.ones(3, 3)
check("P near float32 midpoints", s, a1, sk1, None, 1, 3)
p, l, _ = K.launch(s.to(dev), a1.to(dev), sk1.to(dev), None, table, 1, 3, A.LN2_Q30, A.RECIP6_Q32)
ref = A.softmax_ratio(p, l[:, None])
naive = (p.to(torch.float64) * (1.0 / l.to(torch.float64).clamp(min=1.0))[:, None]).to(torch.float32)
assert bool((naive.view(torch.int32) != ref.view(torch.int32)).any(1).all()), (naive, ref)
P, _, fbp = K.launch_ratio(s.to(dev), a1.to(dev), sk1.to(dev), None, table, 1, 3, A.LN2_Q30, A.RECIP6_Q32)
assert torch.equal(P.view(torch.int32), ref.view(torch.int32)), (P, ref)
assert fbp.tolist() == [2, 2, 2], fbp
print("same bits")
"""


def _gpu_ok():
    return torch.cuda.is_available()


class OnTheCpu(unittest.TestCase):
    def test_the_kernel_is_the_python_under_the_interpreter(self):
        env = dict(os.environ, TRITON_INTERPRET="1", PYTHONPATH=PY)
        out = subprocess.run([sys.executable, "-c", COMPARE.replace("DEVICE", "'cpu'")], env=env,
                             capture_output=True, text=True, timeout=1500)
        self.assertEqual(out.returncode, 0, out.stderr[-3000:])
        self.assertIn("same bits", out.stdout)

    def test_cpu_tensors_keep_the_python_path(self):
        from y_lang.exact import attn_weights_kernel as K
        self.assertFalse(K.usable(torch.zeros(1, 2, 3, 4), None))

    def test_without_triton_attention_still_imports(self):
        code = ("import sys; sys.modules['triton'] = None\n"
                "import torch\n"
                "from y_lang.exact import attention, attn_weights_kernel as K\n"
                "assert K.triton is None and K._OP is None\n"
                "assert not K.usable(torch.zeros(1, 2, 3, 4), None)\n"
                "print('imports')\n")
        out = subprocess.run([sys.executable, "-c", code], env=dict(os.environ, PYTHONPATH=PY),
                             capture_output=True, text=True, timeout=600)
        self.assertEqual(out.returncode, 0, out.stderr[-3000:])
        self.assertIn("imports", out.stdout)


@unittest.skipUnless(_gpu_ok(), "needs a CUDA GPU")
class OnTheGpu(unittest.TestCase):
    def test_the_kernel_is_the_python_on_the_gpu(self):
        env = dict(os.environ, PYTHONPATH=PY)
        out = subprocess.run([sys.executable, "-c", COMPARE.replace("DEVICE", "'cuda'")], env=env,
                             capture_output=True, text=True, timeout=1500)
        self.assertEqual(out.returncode, 0, out.stderr[-3000:])
        self.assertIn("same bits", out.stdout)

    def test_other_dtypes_and_shapes_keep_the_python_path(self):
        from y_lang.exact import attn_weights_kernel as K
        s = torch.zeros(1, 2, 3, 4, device="cuda")
        m = torch.zeros(1, 1, 3, 4, device="cuda")
        sk = torch.zeros(1, 2, 1, 4, device="cuda")
        self.assertTrue(K.usable(s, m, sk))
        self.assertTrue(K.usable(s, m.half(), sk.bfloat16()))
        self.assertFalse(K.usable(s.double(), m, sk))
        self.assertFalse(K.usable(s, m.double(), sk))
        self.assertFalse(K.usable(s, m, sk.double()))
        self.assertFalse(K.usable(s, m[:, :, :2], sk))
        self.assertFalse(K.usable(s, torch.zeros(1, 2, 3, 4, device="cuda"), sk))
        self.assertFalse(K.usable(torch.zeros(1, 2, 3, K.MAX_T + 1, device="cuda"), None, None))

    def test_exact_softmax_weights_gives_the_same_integers_with_and_without_it(self):
        import math
        from y_lang.exact import attention as A
        from y_lang.exact import attn_weights_kernel as K
        from y_lang.exact import kv as KV
        g = torch.Generator().manual_seed(2)
        b, nh, nkv, q, t, d = 2, 6, 2, 9, 9, 64
        qf = torch.randn(b, nh, q, d, generator=g).cuda()
        kf = torch.randn(b, nkv, t, d, generator=g).cuda()
        vf = torch.randn(b, nkv, t, d, generator=g).cuda()
        qi, sq = A.quantize_queries(qf)
        ki, sk, vi, sv, k_lv, _ = KV.quantize_kv(None, kf, vf, A.Q_LEVELS)
        mask = torch.triu(torch.full((q, t), -1e9, device="cuda"), diagonal=1)[None, None].expand(b, 1, q, t)
        table = A._table("cuda")
        self.assertTrue(K.usable(torch.zeros(b, nh, q, t, device="cuda"), mask))
        sc = 1 / math.sqrt(d)
        p1, l1, v1 = A.exact_softmax_weights(qi, sq, ki, sk, sv, k_lv, mask, sc, table)
        try:
            K.ENABLED = False
            p0, l0, v0 = A.exact_softmax_weights(qi, sq, ki, sk, sv, k_lv, mask, sc, table)
        finally:
            K.ENABLED = True
        self.assertTrue(torch.equal(p1, p0))
        self.assertTrue(torch.equal(l1, l0))
        self.assertTrue(torch.equal(v1, v0))
        # fold=True: the kernel's W, the Python fold after the kernel's p, and
        # the Python throughout give the same W, scales and l.
        w1, ws1, lw1 = A.exact_softmax_weights(qi, sq, ki, sk, sv, k_lv, mask, sc, table, fold=True)
        self.assertEqual(w1.dtype, torch.int32)
        W0, ws0 = KV.fold_scale_into_weights(p0, v0, A.P_BITS)
        for flag in ("FOLD", "ENABLED"):
            try:
                setattr(K, flag, False)
                w2, ws2, lw2 = A.exact_softmax_weights(qi, sq, ki, sk, sv, k_lv, mask, sc, table, fold=True)
            finally:
                setattr(K, flag, True)
            self.assertEqual(w2.dtype, torch.int64, flag)
            self.assertTrue(torch.equal(w2, W0), flag)
            self.assertTrue(torch.equal(ws2, ws0) and torch.equal(lw2, l0), flag)
        self.assertTrue(torch.equal(w1.to(torch.int64), W0))
        self.assertTrue(torch.equal(ws1, ws0) and torch.equal(lw1, l0))
        # ratio=True: the kernel's P, the Python divide after the kernel's p,
        # and the Python throughout give softmax_ratio(p, l) and l.
        P0 = A.softmax_ratio(p0, l0)
        P1, lr1 = A.exact_softmax_weights(qi, sq, ki, sk, sv, k_lv, mask, sc, table, ratio=True)
        self.assertEqual(P1.dtype, torch.float32)
        self.assertTrue(torch.equal(P1.view(torch.int32), P0.view(torch.int32)) and torch.equal(lr1, l0))
        for flag in ("RATIO", "ENABLED"):
            try:
                setattr(K, flag, False)
                P2, lr2 = A.exact_softmax_weights(qi, sq, ki, sk, sv, k_lv, mask, sc, table, ratio=True)
            finally:
                setattr(K, flag, True)
            self.assertTrue(torch.equal(P2.view(torch.int32), P0.view(torch.int32)) and torch.equal(lr2, l0), flag)
        # lora's backward reads it: attention_weights with the kernel and
        # without it (the float64 path it ran before).
        from y_lang.exact import lora
        Pa = lora.attention_weights(qf, kf, vf, mask, sc)
        try:
            K.RATIO = False
            Pb = lora.attention_weights(qf, kf, vf, mask, sc)
        finally:
            K.RATIO = True
        self.assertTrue(torch.equal(Pa.view(torch.int32), Pb.view(torch.int32)))
        # And the attention output, through exact_pv's digit path (float V,
        # the int32 W shifted) and Y's int8 kernel.
        for v in (vi, vi.round().clamp(-127, 127).to(torch.int8)):
            out1 = A.exact_attention_core(qi, sq, ki, sk, v, sv, k_lv, 127, mask, sc, table, torch.float32)
            try:
                K.FOLD = False
                out0 = A.exact_attention_core(qi, sq, ki, sk, v, sv, k_lv, 127, mask, sc, table, torch.float32)
            finally:
                K.FOLD = True
            self.assertTrue(torch.equal(out1.view(torch.int32), out0.view(torch.int32)), str(v.dtype))

    def test_training_calls_it_and_is_the_cpus(self):
        # Compiled training (the layer path, where Inductor traces the custom
        # op): its adapters and p(target)s are the CPU's, with the kernel and
        # without it, and a profile shows the kernel ran.
        from test_exact_lora import train_tiny
        from y_lang.exact import attn_weights_kernel as K
        from y_lang.exact import lora
        with mock.patch.object(lora, "LAYER_FUSED", True):
            torch._dynamo.reset()
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
                on = train_tiny("cuda", steps=3, compile=True, lengths=(30, 27))
            count = lambda k: sum(e.count for e in prof.key_averages() if e.key == k)  # noqa: E731
            self.assertGreater(count("y_lang::exact_attn_w"), 0, "training did not call the folding kernel")
            self.assertGreater(count("y_lang::exact_attn_r"), 0, "training's backward did not call the ratio kernel")
            with mock.patch.object(K, "FOLD", False), mock.patch.object(K, "RATIO", False):
                torch._dynamo.reset()
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
                    unfolded = train_tiny("cuda", steps=3, compile=True, lengths=(30, 27))
                self.assertGreater(count("y_lang::exact_attn_p"), 0, "training without the fold did not call the kernel")
                self.assertEqual(count("y_lang::exact_attn_r"), 0)
            with mock.patch.object(K, "ENABLED", False):
                torch._dynamo.reset()
                off = train_tiny("cuda", steps=3, compile=True, lengths=(30, 27))
        cpu = train_tiny("cpu", steps=3, lengths=(30, 27))
        self.assertEqual(on[:2], cpu[:2])
        self.assertEqual(unfolded[:2], cpu[:2])
        self.assertEqual(off[:2], cpu[:2])



if __name__ == "__main__":
    unittest.main()
