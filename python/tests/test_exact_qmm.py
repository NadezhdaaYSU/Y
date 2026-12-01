"""The fused exact product (`y_lang.exact.qmm`) against `exact_product`, bit
for bit, on a GPU: the shapes exact LoRA training multiplies, 8- and 12-bit
gradients, values at the clamp, zero rows, transposed operands and a frozen
int8 weight; and the adapters' products choosing it."""

import os
import sys
import unittest

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))

from test_exact_lora import bits_equal  # noqa: E402

# The kernel is Triton's int8 dot, which does not build below sm_80 (a T4).
GPU = torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 0)


@unittest.skipUnless(GPU, "needs a CUDA GPU of sm_80 or later")
class FusedProduct(unittest.TestCase):
    def setUp(self):
        from y_lang.exact import lora, qmm, train_lm
        torch.backends.cuda.matmul.allow_tf32 = False
        self.lora, self.qmm, self.T = lora, qmm, train_lm
        self.g = torch.Generator(device="cuda").manual_seed(0)

    def operands(self, M, N, K, a_dtype=torch.float32, b_dtype=torch.float64):
        g = self.g
        a = torch.randn(M, K, device="cuda", generator=g, dtype=torch.float64)
        a = a * torch.exp2(torch.randint(-20, 20, (M, 1), device="cuda", generator=g)).double()
        b = torch.randn(N, K, device="cuda", generator=g, dtype=torch.float64) * 0.03
        a[0] = 0                                   # a zero row
        if M > 2:
            a[1, 0] = a[1].abs().max() * 4         # one value at the top: the clamp
            a[2] = torch.where(torch.arange(K, device="cuda") % 2 == 0, 1.0, -1.0)  # +-max
        return a.to(a_dtype), b.to(b_dtype)

    def check(self, a, b, bits_a, qb=None):
        T, lora = self.T, self.lora
        bits_b = 8
        want = T.exact_product(a, b, bits_a, bits_b, lora.mm_y_any, False, False, torch.float32, None, qb)
        qa, sa = T.q8(a, bits=bits_a)
        qbv, sb = T.q8(b, bits=bits_b) if qb is None else qb
        got = self.qmm.qmm(qa, sa, qbv, sb, bits_a, bits_b)
        self.assertTrue(bits_equal(want, got), f"{tuple(a.shape)} x {tuple(b.shape)}, {bits_a} bits: "
                        f"{int((want != got).sum())} values differ")

    def test_training_shapes(self):
        shapes = [(1, 16, 16), (7, 16, 896), (300, 896, 16), (1024, 16, 896), (513, 4864, 896),
                  (64, 896, 4864), (33, 1152, 1000), (1792, 16, 992), (16, 1792, 992), (5, 3, 40)]
        for M, N, K in shapes:
            for bits_a in (8, 12):
                a, b = self.operands(M, N, K)
                self.check(a, b, bits_a)

    def test_extreme_scales(self):
        """Scales whose product leaves float32's range: results that are
        float32 subnormals (the float64 product rounded once), or infinite,
        with zero rows among them (a product of 0 and a scale float32 cannot
        hold must stay 0)."""
        for shift_a, shift_b in ((-130, -8), (-100, -40), (100, 40), (-150, 10)):
            a, b = self.operands(40, 24, 96)
            a = (a.double() * 2.0 ** shift_a).float() if abs(shift_a) < 120 else a.double() * 2.0 ** shift_a
            b = b * 2.0 ** shift_b
            for bits_a in (8, 12):
                self.check(a, b, bits_a)

    def test_scale_exponents_at_float32s_edges(self):
        """Products whose scale 2^(sa + sb) is on either side of float32's
        normal exponents (-126 to 127), where the kernel moves between its
        float32 and float64 epilogues: the exact integer sum times the scale
        in float64, rounded once to float32 (subnormals, infinities, zeros
        included), bit for bit."""
        g = self.g
        K = 64
        edges = (-160, -150, -149, -128, -127, -126, -125, -60, 0, 60, 125, 126, 127, 128, 129, 200)
        for bits_a in (8, 12):
            top = (1 << (bits_a - 1)) - 1
            qa = torch.randint(-top, top + 1, (48, K), device="cuda", generator=g, dtype=torch.int64)
            qa[0] = 0                                   # c = 0 for the whole row
            qa[1] = top                                 # the largest sums
            qa[2] = 0
            qa[2, 0] = 1                                # c = qb[n][0]: small integers
            qb = torch.randint(-127, 128, (len(edges) * 3, K), device="cuda", generator=g, dtype=torch.int64)
            qb[0::3] = 127
            sa = torch.randint(-3, 4, (48, 1), device="cuda", generator=g, dtype=torch.int64)
            sb = torch.tensor([e for e in edges for _ in range(3)], device="cuda").reshape(-1, 1) - 1
            c = qa.cpu() @ qb.cpu().t()
            e = sa.cpu() + sb.cpu().t()
            want = (c.to(torch.float64) * torch.pow(2.0, e.to(torch.float64))).to(torch.float32)
            got = self.qmm.qmm(qa.to(torch.int32), sa, qb.to(torch.int32), sb, bits_a, 8).cpu()   # q8's types
            self.assertTrue(bits_equal(want, got), f"{bits_a} bits: {int((want.view(torch.int32) != got.view(torch.int32)).sum())} differ")

    def test_two_digit_sums_past_one_digits_k(self):
        """A 12-bit qa over a K past `MAX_K` (the LM head's vocabulary, and
        `MAX_K_TWO` itself): its digits' int32 sums hold
        (ExactQmmSplit.v), with rows at the low digit's worst case (-64
        against 127 at every k: -64 * 127 * MAX_K_TWO is 1,024 above
        -2^31), at the high digit's (2047: hi 16; -2047: hi -16), zero and
        random: the int64 sums' bits. One more K is refused, and so is a
        one-digit qa past `MAX_K`, in both kernels."""
        g, Q = self.g, self.qmm
        for K in (151936, Q.MAX_K_TWO):
            qa = torch.randint(-2047, 2048, (6, K), device="cuda", generator=g, dtype=torch.int64)
            qa[0] = -64
            qa[1] = 2047
            qa[2] = -2047
            qa[3] = 0
            qb = torch.randint(-127, 128, (5, K), device="cuda", generator=g, dtype=torch.int64)
            qb[0] = 127
            qb[1] = -127
            sa = torch.randint(-3, 4, (6, 1), device="cuda", generator=g, dtype=torch.int64)
            sb = torch.zeros(5, 1, dtype=torch.int64, device="cuda")
            c = qa.cpu() @ qb.cpu().t()
            self.assertEqual(int(c[0, 0]), -64 * 127 * K)
            want = (c.to(torch.float64) * torch.pow(2.0, (sa.cpu() + sb.cpu().t()).to(torch.float64))).to(torch.float32)
            got = Q.qmm(qa.to(torch.int32), sa, qb.to(torch.int8), sb, 12, 8).cpu()
            self.assertTrue(bits_equal(want, got), f"K = {K}: {int((want != got).sum())} differ")
        s = torch.zeros(1, dtype=torch.int64, device="cuda")
        for two, k in ((True, Q.MAX_K_TWO), (False, Q.MAX_K)):
            z = torch.zeros(1, k + 1, dtype=torch.int8, device="cuda")
            r = torch.zeros(1, 32, dtype=torch.int8, device="cuda")
            with self.assertRaises(ValueError):
                Q._qmm(z, z, s, z, s, two)
            with self.assertRaises(ValueError):
                Q._qmm_sum(z, z, s, z, s, two, r, r, s, r, s, False)
            with self.assertRaises(ValueError):
                Q._qmm_sum(r, r, s, r, s, False, z, z, s, z, s, two)
        # Past MAX_K, rows on both sides of the fixed tiles' 512 (no tile
        # timed: the autotuner learns no new key), the int64 sums' bits.
        keys = set(Q._qmm_kernel.cache)
        for M in (512, 600):
            qa = torch.randint(-2047, 2048, (M, 151936), device="cuda", generator=g, dtype=torch.int32)
            qb = torch.randint(-127, 128, (5, 151936), device="cuda", generator=g, dtype=torch.int8)
            sa = torch.zeros(M, 1, dtype=torch.int64, device="cuda")
            sb = torch.zeros(5, 1, dtype=torch.int64, device="cuda")
            want = (qa.cpu().to(torch.int64) @ qb.cpu().to(torch.int64).t()).to(torch.float64).to(torch.float32)
            self.assertTrue(bits_equal(want, Q.qmm(qa, sa, qb, sb, 12, 8).cpu()), M)
        self.assertEqual(set(Q._qmm_kernel.cache), keys)
        # A one-digit qa past MAX_K is refused; a two-digit one is taken.
        z = torch.zeros(1, Q.MAX_K + 1, dtype=torch.int8, device="cuda")
        self.assertEqual(Q._qmm(z, z, s, z, s, True).tolist(), [[0.0]])

    def test_transposed_operands(self):
        """Operands that are transposed views (the adapters' gradients over
        tokens: dyc.t(), u.t(), du.t(), xf.t())."""
        g = self.g
        for M, N, K in ((896, 16, 300), (16, 4864, 512), (4864, 16, 1000)):
            a = torch.randn(K, M, device="cuda", generator=g).t()
            b = (torch.randn(K, N, device="cuda", generator=g, dtype=torch.float64) * 0.03).t()
            self.assertFalse(a.is_contiguous())
            self.check(a, b, 12)
            self.check(a, b, 8)

    def test_a_frozen_int8_weight(self):
        g = self.g
        M, N, K = 77, 896, 4864
        a = torch.randn(M, K, device="cuda", generator=g)
        w = torch.randint(-127, 128, (N, K), device="cuda", generator=g, dtype=torch.int8)
        s0 = torch.zeros(N, 1, dtype=torch.int64, device="cuda")
        self.check(a, w, 12, qb=(w, s0))

    def test_the_adapters_products_use_it(self):
        """`lora._exact_mm` on a GPU takes the fused path (and gives
        `exact_product`'s bits); with `QMM` off it does not."""
        from unittest import mock
        a, b = self.operands(64, 16, 896)
        calls = []
        real = self.qmm.qmm

        def spy(*args):
            calls.append(1)
            return real(*args)
        with mock.patch.object(self.qmm, "qmm", spy):
            got = self.lora._exact_mm(a, b, "a", 12, 8, self.lora.mm_y_any, torch.float32, None)
            self.assertEqual(len(calls), 1)
            with mock.patch.object(self.lora, "QMM", False):
                ref = self.lora._exact_mm(a, b, "a", 12, 8, self.lora.mm_y_any, torch.float32, None)
            self.assertEqual(len(calls), 1)
        self.assertTrue(bits_equal(got, ref))

    def test_not_below_sm_80(self):
        """On sm_75 (a T4) Triton's int8 dot does not build: `available` is
        False there, and the adapters' products keep `exact_product`."""
        from unittest import mock
        a, b = self.operands(64, 16, 896)
        calls = []
        real = self.qmm.qmm

        def spy(*args):
            calls.append(1)
            return real(*args)
        self.assertTrue(self.qmm.available("cuda"))
        with mock.patch.object(torch.cuda, "get_device_capability", lambda *_: (7, 5)), \
                mock.patch.object(self.qmm, "qmm", spy):
            self.assertFalse(self.qmm.available("cuda"))
            got = self.lora._exact_mm(a, b, "a", 12, 8, self.lora.mm_y_any, torch.float32, None)
        self.assertEqual(calls, [])
        self.assertTrue(bits_equal(got, self.qmm.qmm(*self.T.q8(a, bits=12), *self.T.q8(b, bits=8), 12, 8)))


class DigitPlanes(unittest.TestCase):
    """A 12-bit operand reaches the kernels as two int8 digit tensors
    (`qmm.digit_planes`, 2026-12-01: split once, not once per tile of
    columns): `train_lm.digits`' split, for every value a 12-bit q8 makes."""

    def test_the_planes_are_the_digits(self):
        from y_lang.exact import qmm, train_lm
        q = torch.arange(-2047, 2048, dtype=torch.int16).reshape(91, 45)
        p = qmm.digit_planes(q)
        self.assertEqual([(t.dtype, tuple(t.shape)) for t in p], [(torch.int8, (91, 45))] * 2)
        lo, hi = train_lm.digits(q, 12, bounded=True)
        self.assertTrue(torch.equal(p[0].to(torch.int64), lo.to(torch.int64)))
        self.assertTrue(torch.equal(p[1].to(torch.int64), hi.to(torch.int64)))
        self.assertTrue(torch.equal(p[0].to(torch.int64) + 128 * p[1].to(torch.int64), q.to(torch.int64)))
        self.assertTrue(bool((p[0] >= -64).all() and (p[0] <= 63).all() and (p[1].abs() <= 16).all()))

    def test_the_kernels_refuse_another_layout(self):
        from y_lang.exact import qmm
        q = torch.zeros(4, 32, dtype=torch.int16)
        lo, hi = qmm.digit_planes(q)
        with self.assertRaises(ValueError):
            qmm._a_layout(q, q, True)                      # values, not digits
        with self.assertRaises(ValueError):
            qmm._a_layout(lo, hi[:3], True)                # digits of two shapes
        with self.assertRaises(ValueError):
            qmm._a_layout(q[None], q[None], False)         # not [M][K]
        self.assertEqual(qmm._a_layout(lo, hi, True)[:2], (4, 32))
        # Digits of two layouts are made contiguous, so one set of strides reads both.
        got = qmm._a_layout(lo, hi.t().contiguous().t(), True)
        self.assertTrue(got[4].is_contiguous() and got[5].is_contiguous())


if __name__ == "__main__":
    unittest.main()
