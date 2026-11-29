"""Exact attention's softmax integers without float64 on the common path.

    p, l = weights(s, a, sk, mask, table, ln2, recip6)

`attention.exact_softmax_weights` forms, per score, the logit
`L = RN64(RN64(s * a) * sk)` (s the integer score, a = sq * sc * log2(e) * 2^16
per query row, sk the key's scale), the row maximum m of the unblocked L, and
`tq = round(RN64(m - L))` (half to even), clamped to 0 .. 2^30, then the
integer exp2 and the row sums. Every step is float64, which a GeForce GPU
runs at 1/64 of its float32 rate (a T4 at 1/32); it was 9% of a training step
on an RTX 4070 Ti.

This kernel returns the same integers p and l. It forms L and m in double
float32 (a pair hi + lo; the products error-free by Dekker's split, without
FMA, so Triton's CPU interpreter computes the same thing), whose error
against the float64 values is far below 2^-16 for |L| < 2^24. tq is then
determined unless the difference lies within 2^-16 of a half-integer, a
logit is 2^24 or more (or not a number), or the key is far enough out
(tq past 30 * 2^16) that its weight is 0 whatever the rounding. A row block
with any undetermined element recomputes in float64, the Python's arithmetic
in its order (FMA off). proofs/ExactAttnWeights.v proves the double float's
error bound and the guard's decision, ExactAttnDiff.v the float32
difference's error, ExactAttnPairMax.v the row maximum of the pairs and
ExactAttnRows.v the row indices; python/tests/test_exact_attn_weights_kernel.py
compares it with the Python on ties, near ties, blocked rows and random rows,
under the interpreter and on a GPU. `Y_EXACT_ATTN_P_KERNEL=0` turns it off.
It runs in the forward (decode and training), and as `ratios` in training's
backward. There the kernel's p alone cost more than it saved: Inductor's
float64 divide P = p / l after it became a looped kernel reading p on each
pass (`lora.attention_weights`).

`folded` (FOLD, the forward's default) also forms `kv.fold_scale_into_weights`
on each row in registers and writes the int32 weights W, the row scales and l,
never p: Inductor wrote p, read it twice and divided 2^28 / safe once per
element. Its row maximum is an integer maximum of the float64 bits and its
rounding reads the bits of x + 2^52 (proofs/ExactFoldKernel.v). RTX 4070 Ti
SUPER, a training step's weights and fold 36.9 -> 25.8 ms of GPU time, its
wall time 1.8% less by best times and 1.3% by medians
(rtx4070tis/fold_kernel_2026-11-29/ in
docs/benchmarks/exact_rl_train_profile_2026-11-24/); an earlier version with
float64 compares took as long as the three kernels it replaced.
`Y_EXACT_ATTN_FOLD_KERNEL=0` keeps the Python's fold after the kernel's p.

`ratios` (RATIO, training's backward) forms the Python's P = float32(p / L),
L = max(l, 1), in float64, from each row's p in registers and writes P,
never p: one float64 divide per row (1 / L) and a multiply per element,
with `norm_kernel`'s guard and float32 rounding on the product's bits,
which proofs/ExactNormKernel.v proves give the divide's float32 wherever
the guard passes; a row block it does not pass takes the divide. Inductor
divided each element in float64 and wrote P as float64. RTX 4070 Ti SUPER,
a training step's backward 419.0 -> 387.8 ms of GPU time (the kernels that
formed P 38.2 ms, this one 16.1 ms), its wall time 3.5% less by best times
and 3.3% by medians (rtx4070tis/ratio_kernel_2026-11-29/ in
docs/benchmarks/exact_rl_train_profile_2026-11-24/).
`Y_EXACT_ATTN_RATIO_KERNEL=0` keeps the float64 path there.
"""

import os

import torch

try:
    import triton
    import triton.language as tl
except ImportError:                          # pragma: no cover - CPU-only installs
    triton = None

ENABLED = os.environ.get("Y_EXACT_ATTN_P_KERNEL", "1") != "0"
MAX_T = 4096                                 # a row of keys held at once
# The dtypes whose values float32 holds exactly, so the kernel's float32
# loads read the values the Python widens to float64.
_NARROW = (torch.float32, torch.float16, torch.bfloat16)


if triton is not None:
    @triton.jit
    def _split(a):
        c = a * 4097.0
        hi = c - (c - a)
        return hi, a - hi


    @triton.jit
    def _two_prod(a, b):
        p = a * b
        ah, al = _split(a)
        bh, bl = _split(b)
        e = ((ah * bh - p) + ah * bl + al * bh) + al * bl
        return p, e


    @triton.jit
    def _fast_two_sum(a, b):
        s = a + b
        return s, b - (s - a)


    @triton.jit
    def _two_sum(a, b):
        s = a + b
        bb = s - a
        return s, (a - (s - bb)) + (b - bb)


    @triton.jit
    def _rint32(x):
        ax = tl.abs(x)
        r = tl.where(ax < 8388608.0, (ax + 8388608.0) - 8388608.0, ax)
        return tl.where(x < 0, -r, r)


    @triton.jit
    def _rint64_nonneg(x):
        return tl.where(x < 4503599627370496.0, (x + 4503599627370496.0) - 4503599627370496.0, x)


    @triton.jit
    def _exp2_q16(ti, table_ptr, LN2: tl.constexpr, RECIP6: tl.constexpr):
        ti = tl.maximum(ti, 0)
        n = ti >> 16
        f = ti & 0xFFFF
        idx = tl.minimum(tl.maximum(f >> 10, 0), 63)
        base = tl.load(table_ptr + idx)
        d = f & 0x3FF
        y = (d * LN2) >> 16
        y2 = (y * y) >> 30
        y3 = (y2 * y) >> 30
        y3o6 = (y3 * RECIP6) >> 32
        corr = 1073741824 - y + (y2 >> 1) - y3o6
        g = (base * corr) >> 30
        sh = tl.minimum(2 + n, 62)
        out = (g + (tl.full(sh.shape, 1, tl.int64) << (sh - 1))) >> sh
        return tl.where(n >= 30, 0, out)


    @triton.jit
    def _attn_p_kernel(s_ptr, a_ptr, sk_ptr, mask_ptr, table_ptr, p_ptr, l_ptr, fb_ptr, sv_ptr, ws_ptr,
                       R, T, Q, NH,
                       HAS_MASK: tl.constexpr, FORCE64: tl.constexpr, FOLD: tl.constexpr,
                       RATIO: tl.constexpr, BT: tl.constexpr, BR: tl.constexpr,
                       LN2: tl.constexpr, RECIP6: tl.constexpr):
        rows = tl.program_id(0) * BR + tl.arange(0, BR)
        cols = tl.arange(0, BT)
        rmask = rows < R
        cmask = cols < T
        m2 = rmask[:, None] & cmask[None, :]
        offs = rows[:, None].to(tl.int64) * T + cols[None, :]
        s = tl.load(s_ptr + offs, mask=m2, other=0.0)
        a64 = tl.load(a_ptr + rows, mask=rmask, other=1.0)
        skrow = (rows // Q).to(tl.int64)
        sk = tl.load(sk_ptr + skrow[:, None] * T + cols[None, :], mask=m2, other=0.0)
        if HAS_MASK:
            mrow = ((rows // (NH * Q)) * Q + rows % Q).to(tl.int64)
            mv = tl.load(mask_ptr + mrow[:, None] * T + cols[None, :], mask=m2, other=0.0)
            blocked = (mv < -1.0) | (m2 == 0)
        else:
            blocked = m2 == 0

        # L in double float32.
        a_hi = a64.to(tl.float32)
        a_lo = (a64 - a_hi.to(tl.float64)).to(tl.float32)
        p1, e1 = _two_prod(s, a_hi[:, None])
        e1 = e1 + s * a_lo[:, None]
        x_hi, x_lo = _fast_two_sum(p1, e1)
        q1, f1 = _two_prod(x_hi, sk)
        f1 = f1 + x_lo * sk
        l_hi, l_lo = _fast_two_sum(q1, f1)
        lh = tl.where(blocked, float("-inf"), l_hi)
        m_hi = tl.max(lh, axis=1)
        m_lo = tl.max(tl.where(lh == m_hi[:, None], l_lo, float("-inf")), axis=1)
        m_lo = tl.where(m_hi == float("-inf"), 0.0, m_lo)
        m_hi_s = tl.where(m_hi == float("-inf"), 0.0, m_hi)
        d_hi, d_e = _two_sum(m_hi_s[:, None], -l_hi)
        d_lo = d_e + (m_lo[:, None] - l_lo)
        k1 = _rint32(d_hi)
        k2 = _rint32(d_lo)
        r = (d_hi - k1) + (d_lo - k2)
        step = tl.where(r > 0.5, 1, tl.where(r < -0.5, -1, 0))
        k = k1.to(tl.int64) + k2.to(tl.int64) + step.to(tl.int64)
        near = tl.abs(tl.abs(r) - 0.5) <= 0.0000152587890625            # GUARD = 2^-16
        big = (tl.abs(l_hi) >= 16777216.0) | (l_hi != l_hi)          # 2^24
        far = (k1.to(tl.int64) + k2.to(tl.int64)) >= 30 * 65536 + 2
        unsafe = (blocked == 0) & (big | (near & (far == 0)))
        tq = tl.where(blocked, 1073741824, tl.minimum(tl.maximum(k, 0), 1073741824))
        tq = tl.where((blocked == 0) & far & (big == 0), 1073741824, tq)
        n_unsafe = tl.max(tl.max(unsafe.to(tl.int32), axis=1), axis=0)
        if FORCE64 or n_unsafe > 0:
            s64 = s.to(tl.float64)
            sk64 = sk.to(tl.float64)
            logit = (s64 * a64[:, None]) * sk64
            m64 = tl.max(tl.where(blocked, -1.7976931348623157e308, logit), axis=1)
            dd = m64[:, None] - logit
            t64 = _rint64_nonneg(tl.maximum(dd, 0.0))
            t64 = tl.where(blocked, 1073741824.0, tl.minimum(t64, 1073741824.0))
            tq = t64.to(tl.int64)
            tl.store(fb_ptr + rows, 1, mask=rmask)
        p = _exp2_q16(tq, table_ptr, LN2, RECIP6)
        p = tl.where(blocked, 0, p)
        lsum = tl.sum(p, axis=1)
        tl.store(l_ptr + rows, lsum, mask=rmask)
        if FOLD:
            # kv.fold_scale_into_weights on the row in registers, its float64
            # operations in its order: w = p * sv (sv the float64 scales it
            # multiplies by), the row maximum (padding and blocked keys are 0),
            # safe, ONE 2^28 / safe for the row where Inductor formed it for
            # every element, w * that, the half-to-even rounding, the clamp.
            # Float64 runs at 1/64 of float32 here, and Triton compiles a
            # float64 max or min to a float64 compare on that same unit, so
            # only the conversion, the two products and one add are float64:
            # - every w >= 0 (p >= 0, sv are scales), and the bits of a float64
            #   >= 0 read as an int64 order as its values: the row maximum is
            #   an integer maximum;
            # - for 0 <= x < 2^51, x + 2^52 has a spacing of 1 and rounds x half
            #   to even to an integer n, the sum's bits less those of 2^52; for
            #   -2^51 < x < 0 that difference is <= 0, so the integer clamp to
            #   0 .. 2^28 is the Python's clamp of its rounding.
            #   Both: proofs/ExactFoldKernel.v.
            # 268435456.0 and 2^52 are float32 literals Triton holds exactly.
            sv = tl.load(sv_ptr + skrow[:, None] * T + cols[None, :], mask=m2, other=0.0)
            w = p.to(tl.int32).to(tl.float64) * sv
            wmax = tl.max(w.to(tl.int64, bitcast=True), axis=1).to(tl.float64, bitcast=True)
            safe = tl.where(wmax > 0.0, wmax, 1.0)
            scale = 268435456.0 / safe
            x = w * scale[:, None] + 4503599627370496.0
            n = x.to(tl.int64, bitcast=True) - 4841369599423283200          # the bits of 2^52
            wq = tl.minimum(tl.maximum(n, 0), 268435456)
            tl.store(p_ptr + offs, wq.to(tl.int32), mask=m2)
            tl.store(ws_ptr + rows, safe / 268435456.0, mask=rmask)
        elif RATIO:
            # P = float32(float64(p) / max(float64(l), 1)), the Python's
            # (attention.softmax_ratio), with ONE float64 divide per row:
            # norm_kernel._quotient_to_f32's multiply by the row's 1 / L, its
            # guard and its float32 formed from the bits. Proved for every
            # input in proofs/ExactNormKernel.v: where the guard passes, that
            # float32 is the one nearest to the multiply and to the divide
            # (the_multiply_rounds_as_the_divide). Here p / L is 0 or in
            # [2^-40, 1] (p <= L <= 2^40), so of the guard only the midpoint
            # test can fire. A row block with an element it sends takes the
            # Python's divide (flag bit 2).
            pf = p.to(tl.int32).to(tl.float64)
            lf = tl.maximum(lsum, 1).to(tl.float64)
            q = pf * (1.0 / lf)[:, None]
            bits = q.to(tl.int64, bitcast=True)
            dist = tl.abs((bits & 536870911) - 268435456)                 # 2^29 - 1, 2^28
            tiny = (bits - 1).to(tl.uint64, bitcast=True) < 0x380FFFFFFFFFFFFF  # bits(2^-126) - 1
            unsafe = tiny | (dist <= 3) | (bits >= 0x47E0000000000000)    # bits(2^127)
            n_ratio = tl.max(tl.max(unsafe.to(tl.int32), axis=1), axis=0)
            if FORCE64 or n_ratio > 0:
                P = (pf / lf[:, None]).to(tl.float32)
                fbv = tl.load(fb_ptr + rows, mask=rmask, other=0)
                tl.store(fb_ptr + rows, fbv | 2, mask=rmask)
            else:
                # q >= 0, so its bits are |q|'s and the sign is +.
                f = tl.maximum(((bits + 268435456) >> 29) - 7516192768, 0)  # 2^28; 896 << 23
                P = f.to(tl.int32).to(tl.float32, bitcast=True)
            tl.store(p_ptr + offs, P, mask=m2)
        else:
            tl.store(p_ptr + offs, p, mask=m2)


def launch(s, a, sk, mask, table, Q, NH, ln2, recip6, force64=False, BR=1):
    """p int64 [R][T], l int64 [R], fallback flags int8 [R], for s float32
    [R][T] (integer scores, rows in (b, h, q) order), a float64 [R], sk
    float32 [b * h][T], mask float32 [b * Q][T] or None."""
    R, T = s.shape
    p = torch.empty((R, T), dtype=torch.int64, device=s.device)
    l = torch.empty((R,), dtype=torch.int64, device=s.device)
    fb = torch.zeros((R,), dtype=torch.int8, device=s.device)
    if R == 0:
        return p, l, fb
    kw = {} if s.device.type == "cpu" else {"enable_fp_fusion": False}
    _attn_p_kernel[(triton.cdiv(R, BR),)](
        s, a, sk, mask if mask is not None else s, table, p, l, fb, s, s, R, T, Q, NH,
        HAS_MASK=mask is not None, FORCE64=force64, FOLD=False, RATIO=False, BT=triton.next_power_of_2(T), BR=BR,
        LN2=ln2, RECIP6=recip6, **kw)
    return p, l, fb


def launch_fold(s, a, sk, sv, mask, table, Q, NH, ln2, recip6, force64=False, BR=1):
    """`launch` with `kv.fold_scale_into_weights(p, sv, 28)` formed in the
    kernel: W int32 [R][T] (W = round(p sv 2^28 / safe), 0 .. 2^28), wscale
    float64 [R] (safe / 2^28), l int64 [R] and the fallback flags, for sv
    float64 [b * h][T] (scales, >= 0) laid out as sk; p itself is never
    written."""
    R, T = s.shape
    w = torch.empty((R, T), dtype=torch.int32, device=s.device)
    ws = torch.empty((R,), dtype=torch.float64, device=s.device)
    l = torch.empty((R,), dtype=torch.int64, device=s.device)
    fb = torch.zeros((R,), dtype=torch.int8, device=s.device)
    if R == 0:
        return w, ws, l, fb
    kw = {} if s.device.type == "cpu" else {"enable_fp_fusion": False}
    _attn_p_kernel[(triton.cdiv(R, BR),)](
        s, a, sk, mask if mask is not None else s, table, w, l, fb, sv, ws, R, T, Q, NH,
        HAS_MASK=mask is not None, FORCE64=force64, FOLD=True, RATIO=False, BT=triton.next_power_of_2(T), BR=BR,
        LN2=ln2, RECIP6=recip6, **kw)
    return w, ws, l, fb


def launch_ratio(s, a, sk, mask, table, Q, NH, ln2, recip6, force64=False, BR=1):
    """`launch` with P = float32(float64(p) / max(float64(l), 1)) formed in
    the kernel: P float32 [R][T], l int64 [R] and the fallback flags (bit 1
    the softmax's float64 path, bit 2 the divide's); p itself is never
    written."""
    R, T = s.shape
    P = torch.empty((R, T), dtype=torch.float32, device=s.device)
    l = torch.empty((R,), dtype=torch.int64, device=s.device)
    fb = torch.zeros((R,), dtype=torch.int8, device=s.device)
    if R == 0:
        return P, l, fb
    kw = {} if s.device.type == "cpu" else {"enable_fp_fusion": False}
    _attn_p_kernel[(triton.cdiv(R, BR),)](
        s, a, sk, mask if mask is not None else s, table, P, l, fb, s, s, R, T, Q, NH,
        HAS_MASK=mask is not None, FORCE64=force64, FOLD=False, RATIO=True, BT=triton.next_power_of_2(T),
        BR=BR, LN2=ln2, RECIP6=recip6, **kw)
    return P, l, fb


def _impl(s, a, sk, mask, table, Q, NH, ln2, recip6):
    with torch.cuda.device(s.device):
        p, l, _ = launch(s, a, sk, mask, table, Q, NH, ln2, recip6)
    return p, l


def _fake(s, a, sk, mask, table, Q, NH, ln2, recip6):
    return s.new_empty(s.shape, dtype=torch.int64), s.new_empty(s.shape[:1], dtype=torch.int64)


def _impl_fold(s, a, sk, sv, mask, table, Q, NH, ln2, recip6):
    with torch.cuda.device(s.device):
        w, ws, l, _ = launch_fold(s, a, sk, sv, mask, table, Q, NH, ln2, recip6)
    return w, ws, l


def _impl_ratio(s, a, sk, mask, table, Q, NH, ln2, recip6):
    with torch.cuda.device(s.device):
        P, l, _ = launch_ratio(s, a, sk, mask, table, Q, NH, ln2, recip6)
    return P, l


def _fake_ratio(s, a, sk, mask, table, Q, NH, ln2, recip6):
    return s.new_empty(s.shape, dtype=torch.float32), s.new_empty(s.shape[:1], dtype=torch.int64)


def _fake_fold(s, a, sk, sv, mask, table, Q, NH, ln2, recip6):
    return (s.new_empty(s.shape, dtype=torch.int32), s.new_empty(s.shape[:1], dtype=torch.float64),
            s.new_empty(s.shape[:1], dtype=torch.int64))


_LIB = globals().get("_LIB")


def _register_op():
    global _LIB
    if triton is None:
        return None, None, None
    if not hasattr(torch.ops.y_lang, "exact_attn_p"):
        lib = torch.library.Library("y_lang", "FRAGMENT")
        lib.define("exact_attn_p(Tensor s, Tensor a, Tensor sk, Tensor? mask, Tensor table, "
                   "SymInt Q, SymInt NH, int ln2, int recip6) -> (Tensor, Tensor)")
        lib.impl("exact_attn_p", _impl, "CUDA")
        torch.library.register_fake("y_lang::exact_attn_p", _fake, lib=lib)
        lib.define("exact_attn_w(Tensor s, Tensor a, Tensor sk, Tensor sv, Tensor? mask, Tensor table, "
                   "SymInt Q, SymInt NH, int ln2, int recip6) -> (Tensor, Tensor, Tensor)")
        lib.impl("exact_attn_w", _impl_fold, "CUDA")
        torch.library.register_fake("y_lang::exact_attn_w", _fake_fold, lib=lib)
        lib.define("exact_attn_r(Tensor s, Tensor a, Tensor sk, Tensor? mask, Tensor table, "
                   "SymInt Q, SymInt NH, int ln2, int recip6) -> (Tensor, Tensor)")
        lib.impl("exact_attn_r", _impl_ratio, "CUDA")
        torch.library.register_fake("y_lang::exact_attn_r", _fake_ratio, lib=lib)
        _LIB = lib
    return torch.ops.y_lang.exact_attn_p, torch.ops.y_lang.exact_attn_w, torch.ops.y_lang.exact_attn_r


_OP, _OP_FOLD, _OP_RATIO = _register_op()
# `Y_EXACT_ATTN_FOLD_KERNEL=0` keeps kv.fold_scale_into_weights (Inductor's
# kernels) after this kernel's p, for an A/B.
FOLD = os.environ.get("Y_EXACT_ATTN_FOLD_KERNEL", "1") != "0"
# `Y_EXACT_ATTN_RATIO_KERNEL=0` keeps training's backward on the float64
# path (Inductor's kernels) for P = p / l, for an A/B.
RATIO = os.environ.get("Y_EXACT_ATTN_RATIO_KERNEL", "1") != "0"


def usable(s, mask, sk=None):
    """The kernel takes this call: CUDA scores [b, h, q, T] with T <= MAX_T,
    a mask of shape [b, 1, q, T] or none, and scores, mask and key scales in
    a dtype float32 holds exactly (a float64 mask or scale keeps the Python
    path, whose float64 compare and product would see bits float32 drops)."""
    if not ENABLED or _OP is None or not s.is_cuda or s.dim() != 4 or s.shape[-1] > MAX_T:
        return False
    if s.dtype not in _NARROW or (sk is not None and sk.dtype not in _NARROW):
        return False
    if mask is None:
        return True
    b, _, q, t = s.shape
    return tuple(mask.shape) == (b, 1, q, t) and mask.dtype in _NARROW


def weights(s, a, sk, mask, table, ln2, recip6):
    """p [b, h, q, T] and l [b, h, q, 1] (int64) for s float32 [b, h, q, T],
    a float64 [b, h, q, 1], sk float32 [b, h, 1, T], mask [b, 1, q, T] or
    None: `attention.exact_softmax_weights`' integers."""
    b, h, q, t = s.shape
    m = None if mask is None else mask.reshape(b * q, t).to(torch.float32).contiguous()
    p, l = _OP(s.reshape(b * h * q, t).to(torch.float32).contiguous(),
               a.reshape(-1).to(torch.float64).contiguous(),
               sk.reshape(b * h, t).to(torch.float32).contiguous(), m, table, q, h, ln2, recip6)
    return p.reshape(b, h, q, t), l.reshape(b, h, q, 1)


def fold_usable():
    """`folded` is on (after `usable` took the scores)."""
    return FOLD and _OP_FOLD is not None


def folded(s, a, sk, sv, mask, table, ln2, recip6):
    """`weights` followed by `kv.fold_scale_into_weights(p, sv, 28)`, in one
    kernel: W [b, h, q, T] int32, wscale [b, h, q, 1] float64 and l [b, h, q, 1]
    int64, for sv [b, h, 1, T] float64 laid out as sk (the scales the Python
    multiplies by); the same integers and scales."""
    b, h, q, t = s.shape
    m = None if mask is None else mask.reshape(b * q, t).to(torch.float32).contiguous()
    w, ws, l = _OP_FOLD(s.reshape(b * h * q, t).to(torch.float32).contiguous(),
                        a.reshape(-1).to(torch.float64).contiguous(),
                        sk.reshape(b * h, t).to(torch.float32).contiguous(),
                        sv.reshape(b * h, t).to(torch.float64).contiguous(), m, table, q, h, ln2, recip6)
    return w.reshape(b, h, q, t), ws.reshape(b, h, q, 1), l.reshape(b, h, q, 1)


def ratio_usable():
    """`ratios` is on (after `usable` took the scores)."""
    return RATIO and _OP_RATIO is not None


def ratios(s, a, sk, mask, table, ln2, recip6):
    """`weights` followed by P = float32(float64(p) / max(float64(l), 1)), in
    one kernel: P [b, h, q, T] float32 and l [b, h, q, 1] int64; the same
    bits as the Python's divide."""
    b, h, q, t = s.shape
    m = None if mask is None else mask.reshape(b * q, t).to(torch.float32).contiguous()
    P, l = _OP_RATIO(s.reshape(b * h * q, t).to(torch.float32).contiguous(),
                     a.reshape(-1).to(torch.float64).contiguous(),
                     sk.reshape(b * h, t).to(torch.float32).contiguous(), m, table, q, h, ln2, recip6)
    return P.reshape(b, h, q, t), l.reshape(b, h, q, 1)
