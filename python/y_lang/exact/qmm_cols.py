"""Exact products over the tokens, the wide operand quantized in the kernel.

LoRA's backward has two products summed over a batch's M tokens
(`lora._lora_backward`):

    dB = qmm(q8(dyc^T, 12), q8(u^T, 8))      [N][r]    dyc [M][N], u [M][r]
    dA = qmm(q8(du^T, 12), q8(xf^T, 8))      [r][K]    du [M][r], xf [M][K]

Each quantizes one wide float32 operand by column: one scale per column, from
the largest |value| over all M tokens. Compiled, that was two of Inductor's
kernels per product, a column maximum and a quantizer that wrote the
transposed integers, then `qmm` read them back: in step 6 of the profiled
training run on an RTX 4070 Ti SUPER, about 54 ms of glue against 12 ms for
the products over 138 of the step's 168 layer backwards (nsys, c106342).

Here `qmm_cols(x, qy, sy, ...)` does it in one kernel. Each program owns BN
columns of the wide operand x [M][N]. A first loop over the tokens takes each
column's maximum of |x|'s float32 bits (the integer maximum
`train_lm.exponent` takes: for finite values the bits are ordered as the
values, `proofs/ExactFloatOrder.v`), a second loop quantizes each tile in
registers with q8's float32 formula (`train_lm.scaled_round`: round((x * 2^a)
* 2^b), `proofs/ExactScaledRound.v`; the rounding is `softmax_kernel`'s add of
2^23, `proofs/ExactSoftmaxKernel.v`, the_magic_add_rounds_half_even, on the
magnitude, negated for a negative value, as `scaled_round_int` defines it;
libdevice's `nearbyint` is not in Triton's interpreter, which the tests
run on) and
multiplies it on int8 tensor cores with the narrow operand, already
quantized by `q8` ([r][M]), a 12-bit side as two int8 digits (`qmm`'s split,
`proofs/ExactQmmSplit.v`). The sums are exact integers and the epilogue is
`qmm`'s (`proofs/ExactQmmEpilogue.v`), so the result is `qmm`'s, bit for bit;
the column maxima are returned for q8's checks (`train_lm.exponent_of_amax`).

Tests: python/tests/test_exact_qmm_cols.py, against `qmm` and
`exact_product` under Triton's interpreter on the CPU and on a GPU.
"""

import math

import torch

from . import qmm as _qmm

MAX_M = _qmm.MAX_K      # 127 * 127 * M below 2^31: the one-digit int32 sums
MAX_R = 128             # the narrow operand's columns (LoRA's rank)
_LIB = globals().get("_LIB")

try:
    import triton
    import triton.language as tl
except ImportError:                                        # pragma: no cover
    triton = None


if triton is not None:
    @triton.jit
    def _pow2f(k):
        """2^k as float32, for int32 k in [-126, 127]."""
        return ((k + 127) << 23).to(tl.float32, bitcast=True)

    @triton.jit
    def _rne_nonneg(x):
        """round-half-even of float32 x >= 0: `softmax_kernel._rne_nonneg`."""
        return tl.where(x < 8388608.0, (x + 8388608.0) - 8388608.0, x)

    @triton.jit
    def _q8_tile(x, s, TOP: tl.constexpr):
        """`scaled_round(x, s, wide=False).clamp(-TOP, TOP)` of float32 x,
        int32: round-half-even of (x * 2^a) * 2^b, a + b = -s."""
        ns = -s
        a = tl.minimum(tl.maximum(ns, -126), 127)
        b = tl.minimum(tl.maximum(ns - a, -126), 127)
        y = (x * _pow2f(a)) * _pow2f(b)
        y = tl.where(y < 0, -_rne_nonneg(-y), _rne_nonneg(y))
        return tl.minimum(tl.maximum(y, -TOP), TOP).to(tl.int32)

    @triton.jit
    def _scaled(c, e):
        """float32(c * 2^e) for int64 c and e: `qmm`'s epilogue."""
        ok = (e >= -126) & (e <= 127)
        two_e32 = ((tl.where(ok, e, 0) + 127) << 23).to(tl.int32).to(tl.float32, bitcast=True)
        out = c.to(tl.float32) * two_e32
        if tl.max((ok == 0).to(tl.int32)) > 0:
            two_e = ((e + 1023) << 52).to(tl.float64, bitcast=True)
            out = tl.where(ok, out, (c.to(tl.float64) * two_e).to(tl.float32))
        return out

    @triton.autotune(
        configs=[
            triton.Config({"BN": 16, "BK": 64}, num_warps=2, num_stages=3),
            triton.Config({"BN": 32, "BK": 64}, num_warps=4, num_stages=3),
            triton.Config({"BN": 32, "BK": 128}, num_warps=4, num_stages=3),
            triton.Config({"BN": 64, "BK": 64}, num_warps=4, num_stages=3),
            triton.Config({"BN": 16, "BK": 128}, num_warps=4, num_stages=3),
            triton.Config({"BN": 32, "BK": 32}, num_warps=2, num_stages=4),
        ],
        key=["M_BUCKET", "N", "R_BUCKET", "BITS_X", "BITS_Y"],
    )
    @triton.jit
    def _cols_kernel(x_ptr, qy_ptr, sy_ptr, o_ptr, amax_ptr, M, N, R,
                     s_xm, s_xn, s_yr, s_ym, s_on, s_or, mul, M_BUCKET, R_BUCKET,
                     BITS_X: tl.constexpr, BITS_Y: tl.constexpr,
                     BN: tl.constexpr, BK: tl.constexpr, BR: tl.constexpr):
        rn = tl.program_id(0) * BN + tl.arange(0, BN)
        rr = tl.arange(0, BR)
        mn = rn < N
        # The operand is x * mul (mul a power of two: the float32 product the
        # caller's tensor holds). Each column's maximum of its |value|s' bits
        # over the tokens (masked elements load +0.0, whose bits 0 change no
        # maximum).
        amax = tl.zeros((BN,), dtype=tl.int32)
        for m0 in range(0, M, BK):
            mk = m0 + tl.arange(0, BK)
            x = tl.load(x_ptr + mk[:, None] * s_xm + rn[None, :] * s_xn,
                        mask=(mk[:, None] < M) & mn[None, :], other=0.0) * mul
            amax = tl.maximum(amax, tl.max(x.to(tl.int32, bitcast=True) & 0x7FFFFFFF, 0))
        tl.store(amax_ptr + rn, amax, mask=mn)
        # q8's scale: the exponent (0 for an all-zero column, else the
        # field - 126) less bits - 1.
        sx = tl.where(amax == 0, 0, (amax >> 23) - 126) - (BITS_X - 1)
        lo_acc = tl.zeros((BN, BR), dtype=tl.int32)
        hi_acc = tl.zeros((BN, BR), dtype=tl.int32)
        for m0 in range(0, M, BK):
            mk = m0 + tl.arange(0, BK)
            km = mk < M
            x = tl.load(x_ptr + mk[:, None] * s_xm + rn[None, :] * s_xn,
                        mask=km[:, None] & mn[None, :], other=0.0) * mul
            q = tl.trans(_q8_tile(x, sx[None, :], (1 << (BITS_X - 1)) - 1))          # [BN][BK]
            y = tl.load(qy_ptr + rr[None, :] * s_yr + mk[:, None] * s_ym,
                        mask=(rr[None, :] < R) & km[:, None], other=0).to(tl.int32)   # [BK][BR]
            if BITS_X > 8:
                lo = ((q + 64) & 127) - 64                  # [-64, 63]
                hi = (q - lo) >> 7                          # exact: q - lo = 128 hi
                yb = y.to(tl.int8)
                lo_acc += tl.dot(lo.to(tl.int8), yb, out_dtype=tl.int32)
                hi_acc += tl.dot(hi.to(tl.int8), yb, out_dtype=tl.int32)
            elif BITS_Y > 8:
                ylo = ((y + 64) & 127) - 64
                yhi = (y - ylo) >> 7
                qb = q.to(tl.int8)
                lo_acc += tl.dot(qb, ylo.to(tl.int8), out_dtype=tl.int32)
                hi_acc += tl.dot(qb, yhi.to(tl.int8), out_dtype=tl.int32)
            else:
                lo_acc += tl.dot(q.to(tl.int8), y.to(tl.int8), out_dtype=tl.int32)
        sy = tl.load(sy_ptr + rr, mask=rr < R, other=0)
        c = hi_acc.to(tl.int64) * 128 + lo_acc.to(tl.int64)
        out = _scaled(c, sx.to(tl.int64)[:, None] + sy.to(tl.int64)[None, :])
        tl.store(o_ptr + rn[:, None] * s_on + rr[None, :] * s_or, out, mask=mn[:, None] & (rr[None, :] < R))


def _bucket(n):
    return 1 << max(4, (int(n) - 1).bit_length())


def _cols(x, qy, sy, bits_x, bits_y, transposed, mul):
    M, N = x.shape
    R = qy.shape[0]
    if x.dtype != torch.float32 or qy.shape[1] != M or sy.numel() != R:
        raise ValueError(f"qmm_cols: x {x.dtype} {list(x.shape)}, qy {list(qy.shape)}, sy {list(sy.shape)}")
    if bits_x > 12 or bits_y > 12 or (bits_x > 8 and bits_y > 8) or M > MAX_M or R > MAX_R:
        raise ValueError(f"qmm_cols: {bits_x} and {bits_y} bits, M = {M}, R = {R}")
    m, e = math.frexp(mul)
    if m != 0.5 or not -126 <= e - 1 <= 127:
        raise ValueError(f"qmm_cols: mul = {mul} is not a normal float32 power of two")
    out = torch.empty((R, N) if transposed else (N, R), dtype=torch.float32, device=x.device)
    amax = torch.empty(N, dtype=torch.int32, device=x.device)
    if N == 0 or R == 0:
        return out, amax
    s_on, s_or = (out.stride(1), out.stride(0)) if transposed else (out.stride(0), out.stride(1))
    kw = {} if x.device.type == "cpu" else {"enable_fp_fusion": False}
    grid = lambda meta: (triton.cdiv(N, meta["BN"]),)  # noqa: E731
    _cols_kernel[grid](x, qy, sy, out, amax, M, N, R, x.stride(0), x.stride(1), qy.stride(0), qy.stride(1),
                       s_on, s_or, float(mul), _bucket(M), _bucket(R), BITS_X=int(bits_x), BITS_Y=int(bits_y),
                       BR=max(16, triton.next_power_of_2(R)), **kw)
    return out, amax


def _register():
    global _LIB
    if triton is None or not torch.cuda.is_available():
        return None
    if not hasattr(torch.ops.y_lang, "exact_qmm_cols"):
        lib = torch.library.Library("y_lang", "FRAGMENT")
        lib.define("exact_qmm_cols(Tensor x, Tensor qy, Tensor sy, int bits_x, int bits_y, bool transposed, "
                   "float mul) -> (Tensor, Tensor)")
        lib.impl("exact_qmm_cols", _cols, "CUDA")

        def fake(x, qy, sy, bits_x, bits_y, transposed, mul):
            N, R = x.shape[1], qy.shape[0]
            return (x.new_empty((R, N) if transposed else (N, R)), x.new_empty(N, dtype=torch.int32))
        torch.library.register_fake("y_lang::exact_qmm_cols", fake, lib=lib)
        _LIB = lib
    return torch.ops.y_lang.exact_qmm_cols


_OP = _register()


def available(device) -> bool:
    """Whether the kernel runs on `device`: `qmm`'s condition (CUDA, sm_80
    or later, for Triton's int8 dot)."""
    return _OP is not None and _qmm.available(device)


def qmm_cols(x, qy, sy, bits_x, bits_y, transposed=False, mul=1.0):
    """(out, amax): out [N][R] (or [R][N] where `transposed`) =
    float32(sum_m qx[m][n] qy[r][m] * 2^(sx[n] + sy[r])), qx, sx = q8 of
    x * mul ([M][N] float32, mul a power of two) by column at `bits_x`, qy
    [R][M] and sy [R] q8's of the narrow operand at `bits_y`; amax [N] int32
    the columns' maxima of |x * mul|'s bits. One side up to 12 bits, the
    other up to 8."""
    return _OP(x, qy, sy.reshape(-1), int(bits_x), int(bits_y), bool(transposed), float(mul))
