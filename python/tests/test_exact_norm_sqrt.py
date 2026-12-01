"""`ExactRMSNorm`'s square root is IEEE's on every device (`model.ieee_sqrt`).

The norm divides by sqrt(mean(x^2) + eps) in float64. PyTorch's CPU float64
`torch.sqrt` is not correctly rounded on its AVX-512 build (found
2026-11-21 by exact training, logged in docs/known_issues.md), and the
norm's forward used it until 2026-12-01, when the training-step audit
listed it among the float operations of a step. CUDA's float64 sqrt is
IEEE's, so on a GPU the norm's value is unchanged.
"""
import math
import unittest

import torch
import torch.nn as nn

from y_lang.exact import model as M


def values(n=200_000, seed=0):
    """Log-uniform float64 in [1e-6, 1e4]: a norm's mean squares plus eps."""
    g = torch.Generator().manual_seed(seed)
    return torch.exp(torch.empty(n, dtype=torch.float64).uniform_(math.log(1e-6), math.log(1e4),
                                                                   generator=g))


def math_sqrt(v):
    return torch.tensor([math.sqrt(x) for x in v.reshape(-1).tolist()],
                        dtype=torch.float64).reshape(v.shape)


def bits(t):
    return t.contiguous().view(torch.int64)


class IeeeSqrt(unittest.TestCase):
    def test_on_the_cpu_it_is_math_sqrt(self):
        v = values()
        self.assertTrue(torch.equal(bits(M.ieee_sqrt(v)), bits(math_sqrt(v))))

    def test_the_cpu_torch_sqrt_is_not(self):
        """The control: on this build torch.sqrt differs, so the test above
        separates the two. A build whose CPU sqrt is IEEE's skips it."""
        v = values()
        n = int((bits(torch.sqrt(v)) != bits(math_sqrt(v))).sum())
        if n == 0:
            self.skipTest("this PyTorch's CPU float64 torch.sqrt is correctly rounded")
        self.assertGreater(n, 100)

    @unittest.skipUnless(torch.cuda.is_available(), "needs a CUDA GPU")
    def test_on_a_gpu_it_is_the_same(self):
        v = values()
        got = M.ieee_sqrt(v.cuda()).cpu()
        self.assertTrue(torch.equal(bits(got), bits(math_sqrt(v))))


class _Norm(nn.Module):
    def __init__(self, h, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.weight = nn.Parameter(torch.rand(h, generator=g) + 0.5)
        self.variance_epsilon = 1e-6


class TheNormTakesIt(unittest.TestCase):
    def test_rows_where_torch_sqrt_is_wrong(self):
        """On the CPU, the norm's float64 quotient is x / IEEE sqrt, also on
        rows where torch.sqrt of the same mean square is wrong (the rows
        that made the CPU and a GPU differ)."""
        h = 64
        norm = M.ExactRMSNorm(_Norm(h, 0))
        g = torch.Generator().manual_seed(1)
        x = torch.randn(4000, h, generator=g) * torch.exp(torch.randn(4000, 1, generator=g))
        xd = x.to(torch.float64)
        v = M.sum_of_squares(x) / M.divisor(h, xd) + norm.eps
        wrong = (bits(torch.sqrt(v)) != bits(math_sqrt(v))).reshape(-1)
        if not bool(wrong.any()):
            self.skipTest("this PyTorch's CPU float64 torch.sqrt is correctly rounded")
        got = norm.scaled(x)
        self.assertTrue(torch.equal(bits(got), bits(xd / math_sqrt(v))))
        # The control: the old formula gives other bits on those rows.
        old = xd / torch.sqrt(v)
        self.assertFalse(torch.equal(bits(got[wrong]), bits(old[wrong])))
        # And the module's output is the cast of that quotient.
        self.assertTrue(torch.equal(norm(x), (got.to(torch.float32) * norm.weight).to(x.dtype)))


if __name__ == "__main__":
    unittest.main()
