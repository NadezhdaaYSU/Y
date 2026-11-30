"""`qmm_cols.qmm_cols`, an exact product over the tokens whose wide operand is
quantized by column inside the kernel, against `exact_product` (and `qmm` on
a GPU) bit for bit: a 12-bit wide operand against an 8-bit narrow one, 8
against 12 and 8 against 8, the training shapes and shapes off the tiles, an
all-zero column, a column whose maximum is subnormal, values that round past
the top (the clamp), positive and negative ties, power-of-two multipliers,
scales that send tiles through the float64 epilogue, and inf and NaN columns
(the maxima the checks read); under Triton's interpreter on the CPU and on a
GPU. Then `lora._exact_mm_tokens` is `_exact_mm(a.t(), b.t(), "a")`, its
result and its check conditions in the same order, with the kernel and
without it; `lora._lora_backward` gives the same dx, dA, dB and checks with
it and without it; and compiled training calls it and gives the CPU's
adapters and p(target)s with it and without it."""

import os
import subprocess
import sys
import unittest
from unittest import mock

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PY = os.path.join(HERE, "..")
sys.path.insert(0, HERE)

COMPARE = r"""
import torch
from y_lang.exact import qmm as Q, qmm_cols as QC, train_lm as T, lora
dev = DEVICE
g = torch.Generator().manual_seed(0)
mm = lora.mm_y_any if dev == "cuda" else lora.default_mm("cpu")

def bits(t):
    return t.contiguous().view(torch.int32)

def operands(M, N, R, xs, ys, special):
    x = torch.randn(M, N, generator=g) * 2.0 ** xs
    x = x * torch.exp2(torch.randint(-6, 7, (1, N), generator=g)).float()     # columns' own scales
    y = torch.randn(M, R, generator=g) * 2.0 ** ys
    if special and M >= 6 and N >= 4:
        x[:, 0] = 0                                                # an all-zero column
        x[:, 1] = torch.randn(M, generator=g) * 2.0 ** -140        # its maximum subnormal
        # At 12 bits (s = 0 for a maximum in [1024, 2048)) 2047.75 rounds
        # to 2048, past the top, and +-2.5, +-3.5, -0.5 are ties; at 8 bits
        # the same for 127.75 (s = 0 for a maximum in [64, 128)).
        ties = torch.tensor([2.5, -2.5, 3.5, -3.5, -0.5])
        x[:, 2] = 0
        x[0, 2], x[1:6, 2] = 2047.75 * 2.0 ** -20, ties * 2.0 ** -20
        x[:, 3] = 0
        x[0, 3], x[1:6, 3] = -127.75, ties
    return x, y

checked = 0
for M, N, R, bx, by, mul, xs, ys, special in CASES:
    x, y = operands(M, N, R, xs, ys, special)
    if special == "nonfinite":
        x[M // 2, 1] = float("inf")
        x[M - 1, N - 1] = float("nan")
    x, y = x.to(dev), y.to(dev)
    xm = x * mul                                  # the operand, as torch forms it
    qy, sy = T.q8(y.t(), bits=by)
    if dev == "cuda":
        out, amax = QC.qmm_cols(x, qy, sy, bx, by, False, mul)
        outt, amaxt = QC.qmm_cols(x, qy, sy, bx, by, True, mul)
    else:
        out, amax = QC._cols(x, qy, sy.reshape(-1), bx, by, False, mul)
        outt, amaxt = QC._cols(x, qy, sy.reshape(-1), bx, by, True, mul)
    case = (M, N, R, bx, by, mul, xs, ys, special)
    want_amax = (xm.view(torch.int32) & 0x7FFFFFFF).amax(0)
    assert torch.equal(amax, want_amax) and torch.equal(amaxt, want_amax), (case, "amax")
    assert torch.equal(bits(outt), bits(out.t())), (case, "transposed")
    # The definition: exact_product of the transposes, the 12-bit side as a
    # (its checks kept in a list: a column that is not finite is refused,
    # and its output is not compared).
    if by > 8:
        ref = T.exact_product(y.t(), xm.t(), by, bx, mm, False, False, torch.float32, bad=[]).t()
    else:
        ref = T.exact_product(xm.t(), y.t(), bx, by, mm, False, False, torch.float32, bad=[])
    fin = (want_amax >> 23) != 255                 # a refused column's output is not compared
    assert torch.equal(bits(out[fin]), bits(ref[fin])), (case, "against exact_product",
                                                         int((bits(out[fin]) != bits(ref[fin])).sum()))
    if dev == "cuda" and special != "nonfinite":
        if by > 8:
            qa, sa = T.q8(y.t(), bits=by)
            qb, sb = T.q8(xm.t(), bits=bx)
            via = Q.qmm(qa, sa, qb, sb, by, bx).t()
        else:
            qa, sa = T.q8(xm.t(), bits=bx)
            via = Q.qmm(qa, sa, qy, sy, bx, by)
        assert torch.equal(bits(out), bits(via)), (case, "against qmm")
    if special == "nonfinite":
        bad = []
        T.exponent_of_amax(amax.reshape(-1, 1), torch.float32, bad)
        flags = bad[0][0].reshape(-1).cpu()
        assert flags.tolist() == [n in (1, N - 1) for n in range(N)], (case, flags)
    checked += 1
print("same bits", checked)
"""

# (M, N, R, bits of x, bits of y, multiplier, x's and y's scale shifts,
# special columns). Shifts of -120 and -20, or 100 and 40, send the
# epilogue's tiles past float32's normal scales (the float64 branch; the
# second overflows to inf on both sides).
SMALL = [(7, 9, 16, 12, 8, 1.0, -10, 0, True), (33, 20, 8, 8, 12, 1.0, 0, -12, True),
         (70, 48, 33, 12, 8, 0.5, -5, 0, True), (1, 16, 16, 8, 8, 2.0, 0, 0, False),
         (65, 17, 16, 8, 12, 1.0, 3, -3, True), (40, 36, 16, 8, 8, 1.0, -4, -2, True),
         (20, 24, 16, 12, 8, 1.0, -120, -20, False), (20, 24, 16, 8, 12, 1.0, 100, 40, False),
         (9, 16, 16, 12, 8, 2.0 ** -30, 0, 0, True), (12, 10, 16, 12, 8, 1.0, 0, 0, "nonfinite"),
         (12, 10, 16, 8, 12, 4.0, 0, 0, "nonfinite")]
TRAINING = SMALL + [(979, 4864, 16, 12, 8, 1.0, -10, -1, True), (979, 896, 16, 8, 12, 1.0, 0, -12, True),
                    (438, 4864, 16, 8, 12, 1.0, 0, -12, False), (300, 1152, 8, 12, 8, 0.5, -8, 0, True),
                    (1014, 896, 16, 12, 8, 1.0, -9, 0, False), (2600, 896, 16, 8, 12, 1.0, 0, -12, True)]


def _run(device, cases, interpret):
    env = dict(os.environ, PYTHONPATH=PY)
    if interpret:
        env["TRITON_INTERPRET"] = "1"
    code = COMPARE.replace("DEVICE", repr(device)).replace("CASES", repr(cases))
    return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=2400)


GPU = torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 0)


def _tokens_case(dev, M, P, Q, nonfinite=False, seed=0):
    g = torch.Generator().manual_seed(seed)
    a = (torch.randn(M, P, generator=g) * 1e-3).to(dev)
    b = torch.randn(M, Q, generator=g).to(dev)
    if nonfinite:
        a[M // 2, P // 2] = float("inf")
    return a, b


def _same_checks(test, got, want):
    test.assertEqual([m for _, m in got], [m for _, m in want])
    for (c1, _), (c0, _) in zip(got, want):
        test.assertTrue(c1.shape == c0.shape and torch.equal(c1, c0))


class OnTheCpu(unittest.TestCase):
    def test_the_kernel_is_exact_product_under_the_interpreter(self):
        out = _run("cpu", SMALL, True)
        self.assertEqual(out.returncode, 0, out.stderr[-3000:])
        self.assertIn(f"same bits {len(SMALL)}", out.stdout)

    def test_arguments_it_cannot_take_are_refused(self):
        from y_lang.exact import qmm_cols as QC
        x = torch.zeros(4, 8)
        qy = torch.zeros(16, 4, dtype=torch.int8)
        sy = torch.zeros(16, dtype=torch.int64)
        for bits_x, bits_y, mul in ((12, 12, 1.0), (13, 8, 1.0), (8, 8, 3.0), (8, 8, 2.0 ** -127),
                                    (8, 8, 2.0 ** 128), (8, 8, -1.0)):
            with self.assertRaises(ValueError, msg=(bits_x, bits_y, mul)):
                QC._cols(x, qy, sy, bits_x, bits_y, False, mul)
        with self.assertRaises(ValueError):
            QC._cols(x.double(), qy, sy, 8, 8, False, 1.0)
        with self.assertRaises(ValueError):
            QC._cols(torch.zeros(4, 8), torch.zeros(QC.MAX_R + 1, 4, dtype=torch.int8),
                     torch.zeros(QC.MAX_R + 1, dtype=torch.int64), 8, 8, False, 1.0)
        M = QC.MAX_M + 1
        with self.assertRaises(ValueError):
            QC._cols(torch.zeros(M, 1), torch.zeros(1, M, dtype=torch.int8), torch.zeros(1, dtype=torch.int64),
                     8, 8, False, 1.0)

    def test_cpu_tensors_keep_the_python_path(self):
        from y_lang.exact import lora
        a, b = _tokens_case("cpu", 20, 12, 4)
        w = (12, 8, lora.default_mm("cpu"), torch.float32)
        with mock.patch.object(lora._qmm_cols, "qmm_cols") as spy:
            bad1, bad0 = [], []
            got = lora._exact_mm_tokens(a, b, *w, bad1)
            want = lora._exact_mm(a.t(), b.t(), "a", *w, bad0)
            self.assertEqual(spy.call_count, 0)
        self.assertTrue(torch.equal(got, want))
        _same_checks(self, bad1, bad0)

    def test_without_triton_lora_still_imports(self):
        code = ("import sys; sys.modules['triton'] = None\n"
                "import torch\n"
                "from y_lang.exact import lora, qmm_cols as QC\n"
                "assert QC.triton is None and QC._OP is None\n"
                "assert not QC.available('cpu')\n"
                "print('imports')\n")
        out = subprocess.run([sys.executable, "-c", code], env=dict(os.environ, PYTHONPATH=PY),
                             capture_output=True, text=True, timeout=600)
        self.assertEqual(out.returncode, 0, out.stderr[-3000:])
        self.assertIn("imports", out.stdout)


@unittest.skipUnless(GPU, "needs a CUDA GPU of sm_80 or later")
class OnTheGpu(unittest.TestCase):
    def test_the_kernel_is_exact_product_on_the_gpu(self):
        out = _run("cuda", TRAINING, False)
        self.assertEqual(out.returncode, 0, out.stderr[-3000:])
        self.assertIn(f"same bits {len(TRAINING)}", out.stdout)

    def test_exact_mm_tokens_is_exact_mm_of_the_transposes(self):
        from y_lang.exact import lora
        torch.backends.cuda.matmul.allow_tf32 = False
        w = (12, 8, lora.mm_y_any, torch.float32)
        # a wide (dB: dy by u, with a = t * 0.5), b wide (dA: du by xf), a
        # value that is not finite in the wide operand, a narrow pair.
        for M, P, Q, nonfinite, scale in ((97, 200, 16, False, 0.5), (130, 16, 300, False, None),
                                          (64, 96, 8, True, 2.0), (50, 16, 16, False, None)):
            a, b = _tokens_case("cuda", M, P, Q, nonfinite, seed=M)
            t = a
            if scale is not None:
                a = t * scale
            with mock.patch.object(lora, "QMM_COLS", True), \
                    mock.patch.object(lora._qmm_cols, "qmm_cols", wraps=lora._qmm_cols.qmm_cols) as spy:
                bad1 = []
                got = lora._exact_mm_tokens(a, b, *w, bad1, (t, scale) if scale is not None else None)
                self.assertEqual(spy.call_count, 1, "the kernel was not taken")
            bad0 = []
            want = lora._exact_mm(a.t(), b.t(), "a", *w, bad0)
            fin = torch.isfinite(want).all(1) if nonfinite else slice(None)
            self.assertTrue(torch.equal(got.view(torch.int32)[fin], want.view(torch.int32)[fin]), (M, P, Q))
            _same_checks(self, bad1, bad0)
            self.assertEqual(any(bool(c.any()) for c, _ in bad1), nonfinite)
            with mock.patch.object(lora, "QMM_COLS", False), \
                    mock.patch.object(lora._qmm_cols, "qmm_cols") as off:
                lora._exact_mm_tokens(a, b, *w, [])
                self.assertEqual(off.call_count, 0)

    def test_lora_backward_is_the_same_with_and_without_it(self):
        from y_lang.exact import lora
        torch.backends.cuda.matmul.allow_tf32 = False
        g = torch.Generator(device="cuda").manual_seed(4)
        M, K, N, r = 77, 96, 136, 16
        dy = torch.randn(M, N, generator=g, device="cuda")
        xf = torch.randn(M, K, generator=g, device="cuda")
        u = torch.randn(M, r, generator=g, device="cuda")
        A = torch.randn(r, K, generator=g, device="cuda", dtype=torch.float64) * 0.1
        B = torch.randn(N, r, generator=g, device="cuda", dtype=torch.float64) * 0.1
        sw = torch.rand(N, generator=g, device="cuda") * 0.01 + 1e-3
        wk = torch.randint(-127, 128, (K, N), generator=g, device="cuda").to(torch.int8)
        s0 = torch.zeros(K, 1, dtype=torch.int64, device="cuda")     # as Frozen._weight holds it
        args = (dy, xf, u, A, B, sw, wk, s0, 0.5, True, 12, 8, lora.mm_y_any, torch.float32)
        with mock.patch.object(lora, "QMM_COLS", True), \
                mock.patch.object(lora._qmm_cols, "qmm_cols", wraps=lora._qmm_cols.qmm_cols) as spy:
            on = lora._lora_backward(*args)
            self.assertEqual(spy.call_count, 2, "the backward did not take qmm_cols for dA and dB")
        with mock.patch.object(lora, "QMM_COLS", False):
            off = lora._lora_backward(*args)
        (dx1, dA1, dB1), c1, m1 = on
        (dx0, dA0, dB0), c0, m0 = off
        for x, y in ((dx1, dx0), (dA1, dA0), (dB1, dB0)):
            self.assertTrue(x.dtype == y.dtype and torch.equal(x, y))
        self.assertEqual(m1, m0)
        self.assertEqual(len(c1), len(c0))
        for x, y in zip(c1, c0):
            self.assertTrue(x.shape == y.shape and torch.equal(x, y))

    def test_training_calls_it_and_is_the_cpus(self):
        from test_exact_lora import train_tiny
        from y_lang.exact import lora
        with mock.patch.object(lora, "LAYER_FUSED", True):
            torch._dynamo.reset()
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
                on = train_tiny("cuda", steps=3, compile=True, lengths=(30, 27))
            calls = sum(e.count for e in prof.key_averages() if e.key == "y_lang::exact_qmm_cols")
            self.assertGreater(calls, 0, "training did not call the kernel")
            with mock.patch.object(lora, "QMM_COLS", False):
                torch._dynamo.reset()
                off = train_tiny("cuda", steps=3, compile=True, lengths=(30, 27))
        with mock.patch.object(lora, "LAYER_FUSED", False):
            torch._dynamo.reset()
            modules = train_tiny("cuda", steps=3, compile=True, lengths=(30, 27))
        cpu = train_tiny("cpu", steps=3, lengths=(30, 27))
        self.assertEqual(on[:2], cpu[:2])
        self.assertEqual(off[:2], cpu[:2])
        self.assertEqual(modules[:2], cpu[:2])


if __name__ == "__main__":
    unittest.main()
