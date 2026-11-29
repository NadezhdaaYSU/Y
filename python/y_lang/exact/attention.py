"""M5: the demo. Same prompt, different batch size, same tokens.

This is `y_lang.exact.attention`, the exact attention `y_lang.exact.load`
installs; it was `tools/batch_invariance_demo.py`, which still runs it.

Run:
    python3 tools/batch_invariance_demo.py

## What is being shown

A real model (Qwen2.5-0.5B-Instruct) decodes the same prompt twice: once alone
(batch 1) and once as row 0 of a batch of N identical copies. Mathematically
those are the same computation, so any difference is *purely* the kernel's
reduction order changing with the batch size. That is the bug this project
exists to remove, and it is why an eval score moves when the batch size does.

Two attention implementations are compared:

  * **stock** - the model's own f32 attention (the control).
  * **exact** - scores as exact integer dot products over int8 Q/K, a global
    max, softmax weights in Q0.28 via the integer `exp2` of `src/fixed_exp.rs`,
    and the p*V accumulation carried exactly.

## Why floating point here is still "exact"

torch has no batched CUDA integer matmul, so the reductions are carried in
float32 and float64. That is not a weakening, because **every value involved is
an integer**: a float type represents every integer below 2^24 (f32) or 2^53
(f64) exactly, so if the bound holds then no partial sum ever rounds, and a
computation with no rounding in it gives the identical answer in every
summation order. That is the same associativity argument as the integer
kernels, carried by a different type - and the bounds are *derived* from shapes
and dtypes rather than sampled, so they hold for every input rather than for
the tensor that happened to be measured (`assert_bound`; `Y_EXACT_CHECK=1`
audits the derivation against reality).

Where the bound does not hold it is not ignored: the `p @ V` product needs 35
bits before it is summed, so `exact_pv` splits `p` into digits narrow enough
that each partial matmul fits f32 exactly, and recombines them in f64.

The PTX kernels in `src/exact_attention.rs` are the real implementation and use
int64 directly; `tools/ptx_bridge.py` checks this path against them bit for bit
on real activations. This script exists to show the property end to end on a
real model. It is not the fast path, but it is no longer gratuitously slow -
see `tools/exact_throughput.py`.
"""
import argparse
import math
import os
import sys

import torch
import transformers.models.qwen2.modeling_qwen2 as qwen2
from transformers import AutoModelForCausalLM, AutoTokenizer

from . import attn_weights_kernel as _awk
from . import model as exact_model
from . import kv as _kv
from .kv import (K_PAD, V_LEVELS, V_PAD, fold_scale_into_weights, k_levels_for, pack_k,
                 pack_v, quantize_kv, unpack_k, unpack_v)

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
P_BITS = 28  # Q0.28 softmax weights, derived in tests/attention_quantization_error.rs
# Query width. Named rather than written as 127 at each site because it appears
# in the quantiser AND in two exactness bounds, and a bound that disagrees with
# the computation it bounds is the failure this file has already had once
# (`quantize_rows` silently giving V the K width). Q is not cached, so its width
# is free in memory - but the score budget is shared: exactness needs
# `d * Q_LEVELS * k_lv < 2^24`, and `exact_kv.k_levels_for` spends whatever
# Q leaves - so widening Q directly narrows K. Q is not cached, so its width
# is free in memory, but it is not free in that budget.
Q_LEVELS = 127

# ---- the integer exp, same recipe as src/fixed_exp.rs ----------------------
LN2_Q30 = 744261118
RECIP6_Q32 = 715827883

# FNV-1a over the whole domain `0 .. 31 << 16`, pinned as
# `fixed_exp::EXP2_DOMAIN_DIGEST` in src/fixed_exp.rs and asserted by
# `fixed_exp::tests::the_whole_domain_digest_is_the_cross_language_anchor`.
#
# There are four transcriptions of this recipe: the Rust one, the PTX one, a
# pure-Python one in `attention_real_activations.py`, and this one -- and this
# is the one the demo, `exact_accuracy.py` and `ptx_bridge.py`'s reference arm
# all call. The PTX one was checked against Rust; the two Python ones were
# checked only against float64 transcriptions of THEMSELVES, i.e. Python
# against Python.
#
# What those checks assert is "within 1 ulp of 2^28 * 2^-t, and monotonic".
# Those are properties, not identity: two implementations can both be within
# 1 ulp of the truth and differ from each other by 1, and 1 ulp is a BIT. For
# a project whose entire claim is bit-identity that is the only failure that
# matters, and it was the one failure the check could not see.
EXP2_DOMAIN_DIGEST = 0x7170CD39B442D506


def _table(device):
    t = torch.tensor(
        [round((1 << 30) * 2 ** (-i / 64)) for i in range(64)],
        dtype=torch.int64, device=device,
    )
    # Its size is a constant. Passed to a function compiled with dynamic
    # shapes it was a symbol, and "duck sizing" tied it to any other size
    # of 64 (64 sampled rows, 2026-11-25): the next row count compiled again.
    torch._dynamo.mark_static(t)
    return t


def exp2_neg_q16_16(t, table):
    """Vectorised `2^-t` for Q16.16 `t`, returning Q0.28. Integer throughout.

    Carried in int64. Every intermediate is a non-negative integer below 2^62
    (`base * corr` reaches 2^60 and the rounding constant 2^61), so int64 holds
    each one exactly (proofs/ExactExp2Int64.v). float64 would not: every
    `base * corr` is past 2^53, and most of them are not float64s. It is also
    slower: float64 runs at 1/64 rate on a GeForce part, and this chain is a
    dozen elementwise ops over the whole score tensor.
    """
    t = t.to(torch.int64).clamp(min=0)
    n = t >> 16
    f = t & 0xFFFF
    idx = (f >> 10).clamp(0, 63)
    base = table[idx]
    d = f & 0x3FF
    y = (d * LN2_Q30) >> 16
    y2 = (y * y) >> 30
    y3 = (y2 * y) >> 30
    y3o6 = (y3 * RECIP6_Q32) >> 32
    corr = (1 << 30) - y + (y2 >> 1) - y3o6
    g = (base * corr) >> 30
    sh = (2 + n).clamp(max=62)
    one = torch.ones_like(sh)
    out = (g + (one << (sh - 1))) >> sh
    return torch.where(n >= 30, torch.zeros_like(out), out)


def exp2_domain_digest(device="cpu"):
    """FNV-1a of this replica over every argument the exp accepts.

    Whole-domain, so it cannot be satisfied by a spot check, and ~0.25 s. The
    fold is sequential and the values come back to the host for it; that is
    fine, this runs once.
    """
    table = _table(device)
    h, mask = 0xCBF29CE484222325, (1 << 64) - 1
    for lo in range(0, 31 << 16, 1 << 19):
        hi = min(lo + (1 << 19), 31 << 16)
        t = torch.arange(lo, hi, dtype=torch.int64, device=device)
        for v in exp2_neg_q16_16(t, table).tolist():
            h = ((h ^ v) * 0x00000100000001B3) & mask
    return h


def digit_width(T, v_levels=None):
    """Widest base-2^dbits digit whose matmul is still exact in fp32, or 0.

    Split out of `exact_pv` so `tools/exact_bounds_check.py` can exhaust the
    REAL selector rather than a transcription of it. A checker that
    re-implements the rule it is checking only ever proves I can copy a line
    twice - the same reason the ZK oracle is written against an independent IR
    rather than against Y's own AST.
    """
    lv = V_LEVELS if v_levels is None else v_levels
    dbits = 8
    while dbits > 0 and T * ((1 << dbits) - 1) * lv >= (1 << 24):
        dbits -= 1
    return dbits


_Y_PV = {}


# Registered as a CUSTOM OP, not called directly, and the reason is measured.
#
# The first version called `_y_exact_pv` straight from `exact_pv`. It was
# correct and it destroyed `torch.compile`: a ctypes launch inside `forward` is
# opaque to dynamo, so the model went from **1 graph / 0 breaks to 18 graphs /
# 17 breaks**, and compiled throughput went from 240.3 tok/s/seq on the digit
# split to 38.5 -- i.e. compilation bought the kernel path nothing at all, and
# a 1.068x win in eager was a 6.2x LOSS in the configuration anyone would ship.
#
# `feedback_stateful_optimisations_lose_to_compilers` recorded this exact shape
# once already, for an O(1) KV cache that was 550x slower under compile. A
# custom op with a registered fake lets dynamo keep ONE graph: it sees an
# opaque node with known shape and dtype and traces straight past it.
#
# Until 2026-11-07 it was a `torch.library.custom_op` taking the int64 weight
# and returning float64, built by running the compiler binary and launched
# through `ptx_bridge.launch`. Four costs went with that, none of them the
# kernel's:
# - `launch` synchronised the context after every call, 24 times a decode
#   step at 0.5B, so the host could never queue ahead of the GPU;
# - `custom_op` wraps each call in Python-side dispatch (9.1 us against 5.8
#   through `torch.library.Library`, docs/benchmarks/exact_y_gemm_2026-11-07/);
# - the int32 and float64 casts ran inside the opaque op as two more eager
#   kernels. Outside it, Inductor fuses them into the neighbouring pointwise;
# - the ctypes launch took 7.8 us and torch's stream object 2.4 us more.
#   `y_lang`'s `TorchKernel`, which Y's int8 GEMM launches through, does both
#   in one C call.
# It also wrote the committed tests/exact_pv.ptx on every first call. The
# record is docs/benchmarks/exact_pv_library_op_2026-11-07/.
def _pv_kernel(dev):
    """The `exact_pv` `TorchKernel` for `dev`, compiled from `exact_pv.ysu`
    beside this module (in the repository, a link to tests/exact_pv.ysu)
    through this package's compiler on first use, and kept for the process. Its PTX is the CLI's, byte for byte, which
    tests/exact_pv.ptx records.

    If it cannot be built this RAISES rather than falling back to the digit
    split: a fallback would silently reinstate the whole-cache cast and quietly
    halve the throughput this path exists for, and a silent fallback to a
    slower-but-correct route is exactly the shape CLAUDE.md's design rule is
    about -- the build stays green and the claim stops being true.
    """
    index = dev.index if dev.index is not None else torch.cuda.current_device()
    kern = _Y_PV.get(index)
    if kern is None:
        from pathlib import Path
        source = Path(__file__).with_name("exact_pv.ysu")
        try:
            from ..torch_interop import TorchKernel
            major, minor = torch.cuda.get_device_capability(index)
            kern = TorchKernel(source.read_text(),
                               kernel_name="exact_pv", target_sm=f"sm_{major}{minor}")
        except Exception as e:
            raise RuntimeError(
                f"Y_EXACT_V_INT8 needs Y's compiler library (liby.so; in a checkout, "
                f"`cargo build --release`) and {source}, "
                f"and it failed: {e}. Not falling back to the digit split: that "
                "would cast the whole cache every step and report a number for "
                "a path nobody asked for."
            ) from e
        _Y_PV[index] = kern
    return index, kern


def _y_exact_pv(p, v):
    """`p @ v` through tests/exact_pv.ysu -- one launch, int64 accumulation.

    `p` is int32 [..., Q, T] and `v` int8 [..., T, D], on one CUDA device;
    the leading dimensions flatten into the grid's `b`. Returns int64
    [..., Q, D]. `exact_pv` does the casts on either side. Launched on torch's
    current stream, without a synchronisation.
    """
    if p.dtype != torch.int32 or v.dtype != torch.int8:
        raise TypeError(f"exact_pv's kernel takes int32 p and int8 v, "
                        f"not {p.dtype} and {v.dtype}")
    dev = p.device
    if dev.type != "cuda" or v.device != dev:
        raise RuntimeError(f"exact_pv's kernel runs on one CUDA device; "
                           f"got p on {dev} and v on {v.device}")
    lead = p.shape[:-2]
    B = 1
    for x in lead:
        B *= x
    Qn, T = p.shape[-2], p.shape[-1]
    Dh = v.shape[-1]
    if v.shape[:-2] != lead or v.shape[-2] != T:
        raise ValueError(f"exact_pv: p is {tuple(p.shape)}, v is {tuple(v.shape)}")
    if max(B * Qn * T, B * T * Dh, B * Qn * Dh) >= 1 << 31:
        # The kernel forms its offsets in 32-bit signed arithmetic.
        raise ValueError(f"exact_pv: p {tuple(p.shape)} and v {tuple(v.shape)} "
                         f"need offsets past 2^31, which the kernel cannot form")
    index, kern = _pv_kernel(dev)
    p32 = p.reshape(B, Qn, T).contiguous()
    v8 = v.reshape(B, T, Dh).contiguous()
    out = torch.empty(B * Qn * Dh, dtype=torch.int64, device=dev)
    args = [p32, v8, out, T, Dh, Qn, B * Qn * T, B * T * Dh, B * Qn * Dh]
    if index == torch.cuda.current_device():
        kern.launch((Qn, B, 1), (Dh, 1, 1), args)
    else:
        with torch.cuda.device(index):
            kern.launch((Qn, B, 1), (Dh, 1, 1), args)
    return out.view(*lead, Qn, Dh)


def _fake_y_exact_pv(p, v):
    return p.new_empty((*p.shape[:-1], v.shape[-1]), dtype=torch.int64)


# The registration lasts as long as the `Library` object, so it is kept here;
# a reload of this module finds it again (as in python/y_lang/int8_gemm.py).
_PV_LIB = globals().get("_PV_LIB")


def _register_pv_op():
    """`torch.ops.y.exact_pv` through the low-level `torch.library.Library`:
    a schema, the body for CUDA tensors and for CPU ones (which it refuses with
    its own message), and a fake for `torch.compile`."""
    global _PV_LIB
    if not hasattr(torch.ops.y, "exact_pv"):
        lib = torch.library.Library("y", "FRAGMENT")
        lib.define("exact_pv(Tensor p, Tensor v) -> Tensor")
        lib.impl("exact_pv", _y_exact_pv, "CUDA")
        lib.impl("exact_pv", _y_exact_pv, "CPU")
        torch.library.register_fake("y::exact_pv", _fake_y_exact_pv, lib=lib)
        _PV_LIB = lib
    return torch.ops.y.exact_pv


_PV_OP = _register_pv_op()


def exact_pv(p, v):
    """`p @ v` with p a non-negative integer < 2^29 and v an int8 value, exact.

    This is the one product in the network that does not fit fp32's 24-bit
    mantissa: a Q0.28 weight times an int8 activation is already 35 bits before
    anything is summed. The prototype therefore ran it in float64, which
    measured **949 us** against fp32's 28.6 us at batch 32 - 33x, and the
    single largest line in the profile.

    Splitting `p` into base-2^`dbits` digits fixes it without giving up a bit.
    Each digit matmul has terms bounded by `(2^dbits - 1) * V_LEVELS` and
    partial sums bounded by `T` times that; choose `dbits` so the bound clears
    2^24 and every one of those matmuls is *exactly* representable in fp32,
    hence has no rounding and no order dependence. The digits recombine in
    float64, where the total (at most `T * 2^28 * V_LEVELS`) is far below 2^53.

    **The bound is computed from `V_LEVELS`, not from the literal 127.** A wider
    V forces narrower digits and therefore MORE matmuls (8 instead of 5 at 10
    bits), which is exactly the cost of buying accuracy on the V side; writing
    the constant here instead would keep the digit count and silently start
    rounding.
    """
    # An int8 `v` means the cache is storing V as int8 (`Y_EXACT_V_INT8`), and
    # the ONLY correct route for that is the compiler's kernel: converting it
    # to float32 here would reinstate the O(T) whole-cache cast that storing
    # int8 exists to delete, and would do it silently. Refusing is the fix if
    # the kernel cannot be loaded -- see `_y_exact_pv`.
    if v.dtype == torch.int8:
        # p is at most 2^P_BITS, so int32 holds it. Under `torch.compile` the
        # op stays one graph node; called directly it skips the dispatcher.
        p32 = p.to(torch.int32)
        if torch.compiler.is_compiling():
            acc = _PV_OP(p32, v)
        else:
            acc = _y_exact_pv(p32, v)
        return acc.to(torch.float64)
    T = v.shape[-2]
    dbits = digit_width(T)
    if dbits == 0:                      # absurdly long context; stay correct
        return torch.matmul(p.to(torch.float64), v.to(torch.float64))
    vf = v.to(torch.float32)
    acc = None
    shift = 0
    # `P_BITS + 1`, not a literal 29: `p` can be exactly 2^P_BITS, so the top
    # bit needs one more position than P_BITS names. It was written `29` -- a
    # transcription of a module constant into the one loop whose job is to
    # cover it, so raising P_BITS would have left this silently dropping the
    # top bit while every bound in exact_bounds_check still held. The guard
    # that catches a short loop is `differential_exact_pv`, which drives p to
    # exactly 2^P_BITS; the formula check that looked like it covered this
    # could not fire (see `digit_violation`).
    while shift < P_BITS + 1:
        digit = ((p >> shift) & ((1 << dbits) - 1)).to(torch.float32)
        r = torch.matmul(digit, vf).to(torch.float64)
        r = r * float(1 << shift)       # a power of two: exact in float64
        acc = r if acc is None else acc + r
        shift += dbits
    return acc


# `Y_EXACT_ATTN`: "torch" (the default) computes exact attention as the torch
# ops below; "y" runs each decode step (one query position, int8 V) through
# Y's `exact_decode_attention` kernel (tests/exact_decode_attention.ysu), one
# launch where the ops below are about fifteen kernels. The same bits either
# way; prefill stays on the torch ops.
ATTN = os.environ.get("Y_EXACT_ATTN", "torch")
if ATTN not in ("torch", "y"):
    raise ValueError(f"Y_EXACT_ATTN={ATTN!r}: expected 'torch' or 'y'")
_Y_ATTN = {}
_ATTN_LIB = globals().get("_ATTN_LIB")


def _attn_kernel(dev):
    """The compiled `exact_decode_attention` for `dev`; raises if it cannot be
    built (see `_pv_kernel` for why there is no silent fallback)."""
    index = dev.index if dev.index is not None else torch.cuda.current_device()
    kern = _Y_ATTN.get(index)
    if kern is None:
        from pathlib import Path
        source = Path(__file__).with_name("exact_decode_attention.ysu")
        try:
            from ..torch_interop import TorchKernel
            major, minor = torch.cuda.get_device_capability(index)
            kern = TorchKernel(source.read_text(), kernel_name="exact_decode_attention",
                               target_sm=f"sm_{major}{minor}")
        except Exception as e:
            raise RuntimeError(
                f"Y_EXACT_ATTN=y needs Y's compiler library (liby.so; in a checkout, "
                f"`cargo build --release`) and {source}, and it failed: {e}") from e
        _Y_ATTN[index] = kern
    return index, kern


def _y_exact_decode_attention(qi, a, kp, vp, blocked, table, rep):
    """One decode step of `exact_attention` on Y's kernel.

    qi f32 [B, NH, D] (integer-valued), a f64 [B, NH], kp int8
    [B, NKV, T, 2 * (D + 8)] (D + 8 int16s a row) and vp int8
    [B, NKV, T, D + 16] (the packed rows of `kv.pack_k` / `kv.pack_v`; the
    first T rows of buffers with more, as `kv.AppendLayer` holds them, are
    read in place), blocked int32 [B, T] (or None: no key is masked), table
    int64 [64].
    Returns f32 [B, NH, D]. Launched on torch's current stream, without a
    synchronisation.
    """
    B, NH, D = qi.shape
    NKV, T = kp.shape[1], kp.shape[2]
    dev = qi.device
    if D % 16 or D > 128 or NH != NKV * rep or not 1 <= rep <= 8:
        raise ValueError(f"exact_decode_attention: head_dim {D} (a multiple of 16, at "
                         f"most 128) and {NH} heads = {NKV} x {rep} (at most 8)")
    if (kp.dtype != torch.int8 or vp.dtype != torch.int8
            or kp.shape != (B, NKV, T, 2 * (D + K_PAD)) or vp.shape != (B, NKV, T, D + V_PAD)):
        raise ValueError(f"exact_decode_attention: K {tuple(kp.shape)} {kp.dtype} and V "
                         f"{tuple(vp.shape)} {vp.dtype} are not the packed rows of a "
                         f"[{B}, {NKV}, {T}, {D}] cache")
    # Rows TS apart a (sequence, KV head), T of them used: a view of a buffer
    # with spare rows, read where it is. Any other layout is copied.
    wk, wv = 2 * (D + K_PAD), D + V_PAD
    TS = kp.stride(1) // wk
    if not (TS >= T and kp.stride() == (NKV * TS * wk, TS * wk, wk, 1)
            and vp.stride() == (NKV * TS * wv, TS * wv, wv, 1)):
        kp, vp, TS = kp.contiguous(), vp.contiguous(), T
    if B * NKV * TS * (D + V_PAD) >= 1 << 31 or B * NH * D >= 1 << 31:
        raise ValueError("exact_decode_attention forms 32-bit offsets; this cache is "
                         "too large for it")
    if T * (1 << P_BITS) * 127 >= 1 << 53:
        raise ValueError(f"exact_decode_attention: {T} keys would take the W*V sum past "
                         f"2^53, where its conversion to float64 would round")
    index, kern = _attn_kernel(dev)
    out = torch.empty((B, NH, D), dtype=torch.float32, device=dev)
    # Reinterpretations, no copies: K's int16 pairs as float32 words (the
    # kernel takes their bits), V's bytes as 32-bit words.
    has_mask = blocked is not None
    if not has_mask:
        blocked = table.view(torch.int32)      # any int32 buffer: not read
    args = [qi.contiguous(), a.contiguous(), kp.view(torch.float32),
            vp.view(torch.int32), blocked.contiguous(), table, out,
            T, TS, NH, NKV, rep, D, int(has_mask)]
    grid, block = (NKV, B, 1), (32 * rep, 1, 1)
    if index == torch.cuda.current_device():
        kern.launch(grid, block, args)
    else:
        with torch.cuda.device(index):
            kern.launch(grid, block, args)
    return out


def _y_decode_eligible(q_len, dev, d, rep):
    """Whether a step can run on Y's kernel (decode, CUDA, its shape limits)."""
    return (ATTN == "y" and q_len == 1 and dev.type == "cuda" and d % 16 == 0
            and d <= 128 and rep <= 8)


def _y_decode(qi, sq, sc, kp, vp, attention_mask, table, out_dtype):
    """`exact_attention_core`'s result for one decode step, on Y's kernel, from
    packed K/V rows."""
    b, nh, _, d = qi.shape
    nkv, tk = kp.shape[1], kp.shape[2]
    # `a` is the logit's per-query factor, formed exactly as the torch path
    # forms it (exact_attention_core).
    a = (sq * sc * math.log2(math.e) * 65536.0).reshape(b, nh)
    blocked1 = None
    if attention_mask is not None:
        blocked1 = (attention_mask[:, :, :, :tk] < -1.0).reshape(b, tk).to(torch.int32)
    args = (qi.reshape(b, nh, d), a, kp, vp, blocked1, table, nh // nkv)
    if torch.compiler.is_compiling():
        out = _ATTN_OP(*args)
    else:
        out = _y_exact_decode_attention(*args)
    return out.reshape(b, nh, 1, d).to(out_dtype).transpose(1, 2).contiguous()


def _register_attn_op():
    global _ATTN_LIB
    if not hasattr(torch.ops.y, "exact_decode_attention"):
        lib = torch.library.Library("y", "FRAGMENT")
        lib.define("exact_decode_attention(Tensor qi, Tensor a, Tensor kp, Tensor vp, "
                   "Tensor? blocked, Tensor table, int rep) -> Tensor")
        lib.impl("exact_decode_attention", _y_exact_decode_attention, "CUDA")
        torch.library.register_fake(
            "y::exact_decode_attention",
            lambda qi, a, kp, vp, blocked, table, rep: torch.empty_like(qi),
            lib=lib)
        _ATTN_LIB = lib
    return torch.ops.y.exact_decode_attention


_ATTN_OP = _register_attn_op()


EXACT_CHECK = os.environ.get("Y_EXACT_CHECK") == "1"


def assert_bound(bound, what):
    """Check the *provable* bound on a value, from shapes and dtypes alone.

    This replaces a measured `float(x.abs().max()) < 2^53`, which was **61% of
    attention time** - three of them per call, each a device-to-host copy that
    stalls the whole pipeline (1049 us/call with them, 404 us without). It is
    also the stronger check of the two: a bound derived from `T`, `d` and the
    int8 range holds for *every* input, where a measurement only ever spoke for
    the tensor in front of it. `Y_EXACT_CHECK=1` re-enables the measured form
    beside it, so the derivation can still be audited against reality.
    """
    assert bound < 2.0 ** 53, (
        f"{what} can reach {bound:.3e}, past 2^53 where float64 stops "
        f"representing every integer exactly. The order-independence argument "
        f"no longer holds."
    )


def assert_exact_range(x, what, bound=None):
    if bound is not None:
        assert_bound(bound, what)
    if EXACT_CHECK:
        m = float(x.abs().max()) if x.numel() else 0.0
        assert m < 2.0 ** 53, f"{what} measured {m:.3e}, past 2^53"
        if bound is not None:
            assert m <= bound, (
                f"{what} measured {m:.3e} but the derivation promised at most "
                f"{bound:.3e} - the analytic bound is WRONG, not merely loose"
            )


def assert_score_budget(d, q_levels, k_lv):
    """The fp32 score budget, as a callable rather than a bare assert.

    Split out of `exact_attention` for the same reason `digit_width` was, and
    stated there: a checker that re-implements the rule it is checking only
    ever proves the line can be copied twice. `tools/exact_bounds_check.py`
    used to mirror this one -- its own comment said so -- so the check "head_dim
    past the score budget is refused" would have passed with the assert deleted.
    It exhausts this function now.

    A dot product of two int8 vectors of length `d` is bounded by
    `d * q_levels * k_lv`, and so is every partial sum of it, so fp32's 24-bit
    mantissa holds the whole computation without a single rounding -- which is
    what makes the reduction order-independent, and is the same argument the
    int64 kernel uses one level down.
    """
    assert d * q_levels * k_lv < (1 << 24), (
        f"head_dim {d} with Q at {q_levels} and K at {k_lv} levels puts the "
        f"score sum past 2^24; fp32 would start rounding and the reduction would "
        f"stop being order-independent. Max K width here is "
        f"{(1 << 24) // (d * q_levels)}; `k_levels_for` should already have "
        f"capped to it, so reaching this means head_dim is too large for exact "
        f"int8 scores in fp32."
    )


# `P_BITS` is not an independent choice: it is the exp's output scale, and
# `exp2_neg_q16_16(0)` is exactly `1 << P_BITS` by construction. The digest
# above pins the FUNCTION; this pins the constant the bound arithmetic
# downstream reads, so the two cannot drift apart.
assert int(exp2_neg_q16_16(torch.zeros(1, dtype=torch.int64),
                           _table("cpu"))[0]) == 1 << P_BITS, \
    "P_BITS disagrees with the exp's own output scale"


# ---- the exact attention path ---------------------------------------------
_orig = qwen2.eager_attention_forward
TABLE = {}


def exact_attention(module, query, key, value, attention_mask, scaling=None,
                    dropout=0.0, **kw):
    dev = query.device
    if dev not in TABLE:
        TABLE[dev] = _table(dev)
    table = TABLE[dev]

    b, nh, q_len, d = query.shape
    nkv = key.shape[1]
    rep = nh // nkv
    sc = scaling if scaling is not None else 1.0 / math.sqrt(d)

    # K and V stay at `nkv` heads. The prototype called `repeat_interleave` to
    # widen them to `nh` and then quantised the copies, which is `rep`x the
    # work (7x on this model) for tensors that are identical across the group -
    # measured at **2.0 ms per call**, the largest single line in the profile.
    # Sharing K/V across a query group is what the split PTX kernel does too;
    # see the `paged_decode_attention_split` note in CLAUDE.md.
    # NOT widened to float64. Quantisation is an elementwise divide followed by
    # a round; doing it in double cost 5.60x on this GPU (fp64 is 1/64 rate) and
    # bought one differing int8 value in 270,336. See exact_kv.quantize_rows.
    k, v, q = key, value, query

    qi, sq = quantize_queries(q)
    if k.dtype == torch.int8:
        # The cache's packed rows (kv.PACK: the attention forward quantised
        # each row once, as it arrived). Y's kernel reads them as they are;
        # the torch path unpacks them into the operands quantize_kv returns.
        if _y_decode_eligible(q_len, query.device, d, rep):
            return _y_decode(qi, sq, sc, k, v, attention_mask, table, query.dtype), None
        ki, sk = unpack_k(k, d)
        vi, sv = unpack_v(v, d)
        if not _kv.V_INT8:                    # the int8 consumer is exact_pv
            vi = vi.to(torch.float32)
        return exact_attention_core(qi, sq, ki, sk, vi, sv, k_levels_for(d, Q_LEVELS),
                                    V_LEVELS, attention_mask, sc, table, query.dtype), None
    # K and V use PER-TOKEN scales, so a row's quantisation depends on that row
    # alone and the cache can be appended to instead of rebuilt. Under the old
    # per-head / per-channel scales every scale could move when a token arrived,
    # which made the work O(T) per decode step - ~29% of decode, at 8.9% of DRAM
    # peak. See tools/exact_kv.py for why the monotone-max trick rescues K and
    # not V, and tools/exact_accuracy.py for what the change costs.
    # The widths come BACK from the quantiser, so the bounds below cannot
    # disagree with the operands they bound. K's is derived from head_dim.
    ki, sk, vi, sv, k_lv, v_lv = quantize_kv(module, k, v, Q_LEVELS)
    tk = ki.shape[-2]

    return exact_attention_core(qi, sq, ki, sk, vi, sv, k_lv, v_lv, attention_mask, sc,
                                table, query.dtype), None


def quantize_queries(q):
    """Each query vector as integers |qi| <= Q_LEVELS (float32) and its scale
    (float64): `exact_attention`'s query quantiser, also read by exact
    training's backward (`lora`)."""
    # A tensor divisor: torch-CUDA's `/ python_float` is a reciprocal
    # multiply, not the CPU's IEEE divide, and so is a compiled divide by
    # `x.new_tensor(...)` (see exact_model.divisor).
    s = q.abs().amax(dim=-1, keepdim=True) / exact_model.divisor(Q_LEVELS, q)
    s = torch.where(s == 0, torch.ones_like(s), s)
    return torch.round(q / s).clamp(-Q_LEVELS, Q_LEVELS), s.to(torch.float64)


# The attention forward hands this function the cache's packed rows when
# kv.PACK is set (model._merged_attention_forward), and no other function.
exact_attention.takes_packed_kv = True


# A factual prompt with a one-word answer no broken arm reaches by accident.
# Deliberately NOT one of the measured prompts: the point is to ask whether the
# arm computes the model's function at all, which a prompt chosen for a narrow
# top-2 margin is the worst possible way to ask.
CANARY = "The capital of France is"
CANARY_MUST_CONTAIN = "Paris"
CANARY_TOKENS = 10
# 160 greedy tokens from this model run 60-110 distinct. A collapsed arm runs
# 1-4. The threshold is nowhere near either, because a false failure here stops
# a 20-minute run.
MIN_DISTINCT = 8


def exact_attention_core(qi, sq, ki, sk, vi, sv, k_lv, v_lv, attention_mask, sc,
                         table, out_dtype):
    """`exact_attention` from its quantised operands on.

    qi [b, nh, q, d] (integer-valued float32) and sq [b, nh, q, 1] (float64)
    are the query and its scales; ki, sk, vi, sv the per-token K/V operands
    `quantize_kv` returns, with their widths k_lv, v_lv. Returns the output
    [b, q, nh, d] in `out_dtype`. Split out so tests can drive the arithmetic
    with chosen operands, which the float inputs of `exact_attention` cannot
    reach (tests/test_exact_decode_attention.py).
    """
    b, nh, q_len, d = qi.shape
    nkv, tk = ki.shape[1], ki.shape[-2]
    rep = nh // nkv
    dev = qi.device
    # Exact integer scores, in fp32 rather than fp64. A dot product of two int8
    # vectors of length d is bounded by d*127^2 = 1.03e6 here, and so is every
    # partial sum of it, so fp32's 24-bit mantissa holds the whole computation
    # without a single rounding - which is what makes it order-independent, and
    # is the same argument the int64 kernel uses one level down.
    assert_score_budget(d, Q_LEVELS, k_lv)
    if _y_decode_eligible(q_len, dev, d, rep) and k_lv <= 32767 and v_lv <= 127:
        # One decode step on Y's kernel: the values below, computed in one
        # launch (tests/exact_decode_attention.ysu), which reads the cache's
        # packed rows; operands that arrive unpacked are packed here.
        return _y_decode(qi, sq, sc, pack_k(ki, sk), pack_v(vi, sv), attention_mask,
                         table, out_dtype)
    # Fold the per-token V scale into the weight and requantise to one common
    # scale, so the accumulation below is still a sum of INTEGERS. Note the
    # denominator stays `l` (built from p): only the numerator carries sv.
    W, wscale, l = exact_softmax_weights(qi, sq, ki, sk, sv, k_lv, attention_mask, sc, table, fold=True)
    Wg = W.reshape(b, nkv, rep * q_len, tk)
    acc = exact_pv(Wg, vi).reshape(b, nh, q_len, d)
    assert_exact_range(acc, "W*V accumulator",
                       float(tk) * (1 << P_BITS) * v_lv)

    out = (acc * wscale) / l.to(torch.float64).clamp(min=1.0)
    return out.to(out_dtype).transpose(1, 2).contiguous()


def exact_softmax_weights(qi, sq, ki, sk, sv, k_lv, attention_mask, sc, table, kernel=True,
                          fold=False, ratio=False):
    """`exact_attention_core`'s softmax numerators and denominators from the
    quantised Q and K: `p` [b, nh, q, T] (Q0.28 integers, int64, 0 where
    blocked), `l` [b, nh, q, 1] (their exact row sums), and the V scales laid
    out against the key axis, [b, nh, 1, T] float64. Split out so exact
    training's backward (`lora`) reads the forward's own weights. `kernel`
    False keeps the float64 path (the same integers) where the caller's
    compiled graph fuses it better (`lora.attention_weights`).

    `fold` True returns `fold_scale_into_weights(p, sv, P_BITS)` and l
    instead: (W [b, nh, q, T] integers, wscale [b, nh, q, 1], l). On a GPU
    the kernel forms W from each row's p in registers (int32, never writing
    p; `attn_weights_kernel.folded`, the same float64 operations in the same
    order), where Inductor wrote p, read it twice and formed 2^P_BITS / safe
    once per element.

    `ratio` True returns (P, l), P = `softmax_ratio(p, l)` [b, nh, q, T]
    float32, the weights exact training's backward reads. On a GPU the
    kernel forms P from each row's p in registers (`attn_weights_kernel.
    ratios`: one float64 divide per row where the Python divides each
    element, the same bits), where Inductor wrote P as float64."""
    b, nh, q_len, d = qi.shape
    nkv, tk = ki.shape[1], ki.shape[-2]
    rep = nh // nkv
    # ... and the query group is folded into the row dimension instead of K
    # being broadcast into it, so this is one matmul over `nkv` heads.
    qg = qi.reshape(b, nkv, rep * q_len, d).contiguous()
    s_int = torch.matmul(qg, ki.transpose(-1, -2))
    s_int = s_int.reshape(b, nh, q_len, tk)
    # Per-token scales arrive as [b, nkv, T, 1]; the scores want them laid out
    # against the KEY axis, i.e. [b, nh, 1, T].
    sk = sk.transpose(-1, -2).repeat_interleave(rep, dim=1)
    sv = sv.transpose(-1, -2).repeat_interleave(rep, dim=1).to(torch.float64)
    # |score| <= d * Q_LEVELS * k_lv, from the two operands' widths.
    # Provable, not sampled - and derived from the widths so it tracks them.
    assert_exact_range(s_int, "integer scores",
                       float(d) * Q_LEVELS * k_lv)
    mask = attention_mask[:, :, :, :tk] if attention_mask is not None else None
    if kernel and _awk.usable(s_int, mask, sk):
        # The same integers p and l without float64 on the common path: the
        # logits in double float32, float64 only for a row block near a
        # rounding tie (attn_weights_kernel; the bits are the lines below's).
        a = sq * sc * math.log2(math.e) * 65536.0
        if ratio and _awk.ratio_usable():
            P, l = _awk.ratios(s_int, a, sk, mask, table, LN2_Q30, RECIP6_Q32)
            assert_exact_range(l, "softmax denominator", float(tk) * (1 << 28))
            return P, l
        if fold and P_BITS == 28 and _awk.fold_usable():
            W, wscale, l = _awk.folded(s_int, a, sk, sv, mask, table, LN2_Q30, RECIP6_Q32)
            assert_exact_range(l, "softmax denominator", float(tk) * (1 << 28))
            return W, wscale, l
        p, l = _awk.weights(s_int, a, sk, mask, table, LN2_Q30, RECIP6_Q32)
        assert_exact_range(l, "softmax denominator", float(tk) * (1 << 28))
        return _folded(p, l, sv, fold, ratio)
    # Back to float64 for the logit and the exp argument: those are elementwise
    # over a tensor `rep`x smaller than the KV cache, and the softmax argument
    # is where precision actually matters.
    s_int = s_int.to(torch.float64)
    sk = sk.to(torch.float64)
    blocked = mask < -1.0 if mask is not None else torch.zeros_like(s_int, dtype=torch.bool)

    # The score's scale is now per KEY, so it cannot be deferred to a single
    # `kfix` multiply after the max - the logit has to be formed first. This is
    # elementwise and the max is exact, so both stay order-independent.
    logit = s_int * (sq * sc * math.log2(math.e) * 65536.0) * sk
    neg = torch.finfo(torch.float64).min
    m = torch.where(blocked, torch.full_like(logit, neg), logit).amax(dim=-1, keepdim=True)

    # Argument to the exp, in Q16.16, as an integer.
    tq = torch.round(m - logit)
    tq = torch.where(blocked, torch.full_like(tq, 1 << 30), tq).clamp(0, 1 << 30)

    p = exp2_neg_q16_16(tq, table)            # Q0.28 integers, int64
    p = torch.where(blocked, torch.zeros_like(p), p)

    l = p.sum(dim=-1, keepdim=True)           # exact: int64, the TRUE denominator
    # p <= 2^28 by construction (exp2_neg_q16_16 returns Q0.28), summed tk times.
    assert_exact_range(l, "softmax denominator", float(tk) * (1 << 28))
    return _folded(p, l, sv, fold, ratio)


def softmax_ratio(p, l):
    """The softmax weights p / l as float32: float64(p) / max(float64(l), 1)
    (both exact, l < 2^53), correctly rounded, then rounded to float32."""
    return (p.to(torch.float64) / l.to(torch.float64).clamp(min=1.0)).to(torch.float32)


def _folded(p, l, sv, fold, ratio=False):
    """`exact_softmax_weights`' result: (p, l, sv), with `fold` (W, wscale,
    l) from `fold_scale_into_weights`, with `ratio` (softmax_ratio(p, l), l)."""
    if ratio:
        return softmax_ratio(p, l), l
    if not fold:
        return p, l, sv
    W, wscale = fold_scale_into_weights(p, sv, P_BITS)
    return W, wscale, l


def sanity_verdict(canary, ref_tokens):
    """Is this arm computing the model's function? -> (ok, reason).

    Pure: no model, no GPU, no torch. `canary` is the decoded continuation of
    `CANARY`; `ref_tokens` is the arm's own reference generation, the one every
    later comparison is made against.

    Two checks, and they are independent on purpose:

      * **the canary** catches an arm that computes the WRONG FUNCTION - the
        layout bug in the docstring above answered this prompt in Arabic.
      * **degeneracy** catches an arm that computes the right function up to
        some length and then collapses. The canary is 10 tokens on a different
        prompt, so it cannot see that; this reads the 160-token generation the
        result is actually derived from.

    Either alone leaves a gap that `--check-gate` demonstrates rather than
    asserts: scenario 3 passes degeneracy and fails the canary, scenario 4 the
    reverse.
    """
    if CANARY_MUST_CONTAIN not in canary:
        return False, (f"canary {CANARY!r} -> {canary!r}, which does not "
                       f"contain {CANARY_MUST_CONTAIN!r}")
    n = len(set(ref_tokens))
    if len(ref_tokens) >= MIN_DISTINCT * 4 and n < MIN_DISTINCT:
        return False, (f"reference generation collapsed: {n} distinct tokens "
                       f"in {len(ref_tokens)}")
    return True, f"canary ok, {n} distinct tokens in reference"


def canary_text(model, tok, device, static_cache=False):
    # No `padding=True`: one sequence needs none, and asking for it makes
    # this fail on a tokenizer with no `pad_token` set - which the
    # throughput tool's is, since it never batches ragged input.
    enc = tok(CANARY, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(
            input_ids=enc.input_ids, attention_mask=enc.attention_mask,
            max_new_tokens=CANARY_TOKENS, do_sample=False, num_beams=1,
            use_cache=True, pad_token_id=tok.eos_token_id,
            **({"cache_implementation": "static"} if static_cache else {}),
        )
    return tok.decode(out[0, enc.input_ids.shape[1]:])


def check_gate_logic():
    """Exercise `sanity_verdict` on synthetic outputs. No GPU, no model.

        python3 tools/exact_ragged_batch.py --check-gate
    """
    healthy = list(range(90)) * 2
    collapsed = [11, 11, 12, 11] * 40
    scenarios = [
        ("healthy arm", " Paris. It was founded in 789 AD by", healthy, True),
        ("wrong tensor layout (the real bug)",
         " \u0627\u0644\u0633\u0627\u062f \u0627\u0644\u0633\u0627\u062f \u0627\u0644\u0633\u0627\u062f", [772, 773] * 80, False),
        ("fluent, wrong function", " Berlin, a city in Germany", healthy, False),
        ("canary ok but generation collapsed", " Paris.", collapsed, False),
        ("short reference, not enough to judge", " Paris.", [5, 5], True),
    ]
    bad = 0
    for name, canary, toks, want in scenarios:
        ok, reason = sanity_verdict(canary, toks)
        bad += ok != want
        print(f"  {'ok  ' if ok == want else 'WRONG'}  {name:<38} "
              f"{'pass' if ok else 'FAIL'} (want {'pass' if want else 'FAIL'})"
              f"\n          {reason}")
    if bad:
        print(f"\n{bad} scenario(s) wrong: the gate's own logic is broken.")
        return 1
    print("\ngate logic behaves on all 5 scenarios; 3 and 4 show the two "
          "checks are\nindependent - neither alone catches both.")
    return 0


def sanity_reference(model, tok, args, static_cache=False):
    """The arm's own batch-1 generation of PROMPTS[0], for the degeneracy half.

    Reuses the run's own token budget so the check reads the same length of
    output the verdict is drawn from, rather than a shorter proxy.

    `static_cache` (and the same in `canary_text`): a forward captured as CUDA
    graphs can only be driven with HF's static cache, whose buffers it updates
    in place; the default dynamic cache keeps the previous step's graph
    outputs, which the next replay overwrites.
    """
    ids = tok(PROMPTS[0], return_tensors="pt").to(args.device)
    with torch.no_grad():
        g = model.generate(
            input_ids=ids.input_ids, attention_mask=ids.attention_mask,
            max_new_tokens=args.tokens, do_sample=False, num_beams=1,
            use_cache=True, pad_token_id=tok.eos_token_id,
            **({"cache_implementation": "static"} if static_cache else {}),
        )
    return g[0, ids.input_ids.shape[1]:].tolist()


def decode(model, tok, prompt, batch, n_new, device, static_cache=False):
    ids = tok(prompt, return_tensors="pt").to(device)
    inp = ids.input_ids.repeat(batch, 1)
    att = ids.attention_mask.repeat(batch, 1)
    with torch.no_grad():
        out = model.generate(
            input_ids=inp, attention_mask=att, max_new_tokens=n_new,
            do_sample=False, num_beams=1, use_cache=True,
            pad_token_id=tok.eos_token_id,
            **({"cache_implementation": "static"} if static_cache else {}),
        )
    return out[0, inp.shape[1]:].tolist()



def build_exact_model(model_id, device):
    """The exact arm: `model_id` in float32 with eager attention, Qwen2's
    attention replaced by `exact_attention` (for the whole process), and its
    linear layers and norms converted (`model.convert`)."""
    qwen2.eager_attention_forward = exact_attention
    m = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.float32, attn_implementation="eager"
    ).to(device).eval()
    nl, nn_ = exact_model.convert(m)
    print(f"    ({nl} linear layers + {nn_} norms converted to exact form)")
    return m

def build(device, exact):
    """Stock = bf16 + SDPA, i.e. what production actually serves.

    The earlier version of this demo ran the control in fp32, where the
    batch-dependent logit delta is ~4e-5 -- real, but too small to flip a
    greedy argmax inside a short generation, so the tokens matched and the
    demo looked like it proved nothing. In bf16 the delta is **0.34** against
    a typical top-2 margin of **0.25**: the noise exceeds the decision margin
    and the text visibly changes.
    """
    if exact:
        return build_exact_model(MODEL, device)
    qwen2.eager_attention_forward = _orig
    return AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device).eval()


PROMPTS = [
    "Write a short story about a lighthouse keeper who discovers something unusual.",
    "List five surprising facts about octopuses and explain each one.",
    "Describe, step by step, how a suspension bridge carries load.",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 8, 32])
    ap.add_argument("--tokens", type=int, default=160)
    # A static cache is the prerequisite for CUDA graphs, which is the whole of
    # vLLM's advantage over this baseline (M5 step 12). Two facts, both measured:
    # it changes the output ONCE relative to a dynamic cache (~5.7e-6 per step,
    # from the float32 RoPE and residuals that this project does NOT make exact,
    # fused differently under the changed shapes) - a version change, acceptable
    # if stated - and **batch invariance still holds under it**, exact 0/3
    # against stock 3/3, which is the property being sold. So adopting a static
    # cache is compatible with the claim; cache-implementation invariance is a
    # different claim and was never made.
    ap.add_argument("--static-cache", action="store_true",
                    help="use a StaticCache (the CUDA-graph prerequisite)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(MODEL)

    print(f"\n{'=' * 74}")
    print("  SAME PROMPT, SAME WEIGHTS, DIFFERENT BATCH SIZE")
    print(f"{'=' * 74}")
    print("  The prompt is replicated to fill each batch, so row 0 is the")
    print("  identical computation every time. Anything that changes is the")
    print("  kernel's reduction order following the batch size.\n")

    verdict = {}
    for name, is_exact in (("stock  (bf16 + SDPA, what production serves)", False),
                           ("exact  (int8, order-independent reductions)", True)):
        print(f"--- {name} ---")
        model = build(args.device, is_exact)
        # Before anything is counted. This loop reports `diverged`, and it
        # prints the generated text ONLY when a prompt diverges - so an arm
        # that is uniformly broken scores 0/8, prints no text at all, and is
        # declared the winner. See `sanity_verdict`.
        ok, reason = sanity_verdict(canary_text(model, tok, args.device),
                                    sanity_reference(model, tok, args))
        print(f"  sanity: {reason}")
        if not ok:
            print(f"\n  *** THIS ARM IS NOT COMPUTING THE MODEL'S FUNCTION. A "
                  f"uniformly broken arm\n      diverges on nothing and scores "
                  f"0/{len(PROMPTS)}, which is the passing number. "
                  f"Refusing to report it. ***")
            return 1
        diverged = 0
        for pi, prompt in enumerate(PROMPTS):
            ids = tok(prompt, return_tensors="pt").to(args.device)
            seqs = {}
            for b in args.batches:
                with torch.no_grad():
                    g = model.generate(
                        input_ids=ids.input_ids.repeat(b, 1),
                        attention_mask=ids.attention_mask.repeat(b, 1),
                        max_new_tokens=args.tokens, do_sample=False, num_beams=1,
                        use_cache=True, pad_token_id=tok.eos_token_id,
                        **({"cache_implementation": "static"}
                           if args.static_cache else {}),
                    )
                seqs[b] = g[0, ids.input_ids.shape[1]:].tolist()
            base = seqs[args.batches[0]]
            marks = []
            worst = None
            for b in args.batches[1:]:
                at = next((i for i, (x, y) in enumerate(zip(seqs[b], base)) if x != y), None)
                marks.append(f"b{b}: " + ("same" if at is None else f"DIVERGES@{at}"))
                if at is not None and (worst is None or at < worst[0]):
                    worst = (at, b)
            if worst:
                diverged += 1
            print(f"  prompt {pi}  {'  '.join(marks)}")
            if worst:
                at, b = worst
                a_txt = tok.decode(base[max(0, at - 6):at + 14])
                b_txt = tok.decode(seqs[b][max(0, at - 6):at + 14])
                print(f"      batch {args.batches[0]:>2}: ...{a_txt!r}")
                print(f"      batch {b:>2}: ...{b_txt!r}")
        verdict[name] = diverged
        print(f"  => {diverged}/{len(PROMPTS)} prompts produced different text\n")
        del model
        torch.cuda.empty_cache()
        qwen2.eager_attention_forward = _orig

    keys = list(verdict)
    print("=" * 74)
    print(f"  stock : {verdict[keys[0]]}/{len(PROMPTS)} prompts changed with batch size")
    print(f"  exact : {verdict[keys[1]]}/{len(PROMPTS)} prompts changed with batch size")
    print("=" * 74)
    if verdict[keys[0]] == 0:
        print("\n  CONTROL DID NOT MOVE -- this run proves nothing.")
        return 1
    return 0 if verdict[keys[1]] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
