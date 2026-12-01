"""y_lang.exact.lora: exact LoRA fine-tuning of a model served by
y_lang.exact. The forward pass of training is the served model's (its logits
are a cached decode's, bit for bit), each backward piece is the float64
gradient of the unquantized piece to within its quantization, and the
adapters after training are the same bits on a CPU and a GPU."""

import math
import os
import unittest

import torch
import torch.nn as nn

PY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
F64 = torch.float64


def rel(a, b):
    a, b = a.detach().double().flatten(), b.detach().double().flatten()
    return float((a - b).norm() / b.norm())


def tiny_model(seed=0, layers=2, arch="qwen2"):
    """A random Qwen2 (vocab 512, width 64, 4 query heads over 2 K/V heads),
    or the same as a Llama with Llama 3's scaled rotary embedding, converted
    to the exact form."""
    import transformers.models.qwen2.modeling_qwen2 as qwen2
    from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM
    from y_lang.exact import attention as A, model as M
    torch.manual_seed(seed)
    shape = dict(vocab_size=512, hidden_size=64, intermediate_size=128,
                 num_hidden_layers=layers, num_attention_heads=4, num_key_value_heads=2,
                 max_position_embeddings=128, tie_word_embeddings=True, attn_implementation="eager")
    if arch == "llama":
        rope = {"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0,
                "original_max_position_embeddings": 32, "rope_theta": 10000.0}
        m = LlamaForCausalLM(LlamaConfig(**shape, rope_parameters=rope)).float().eval()
    else:
        m = Qwen2ForCausalLM(Qwen2Config(**shape)).float().eval()
    qwen2.eager_attention_forward = A.exact_attention
    M.convert(m)
    return m


def randomize_b(ad, seed=1, std=0.02):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for k, t in ad.params.items():
            if k.endswith(".B"):
                t.copy_((torch.randn(t.shape, generator=g, dtype=F64) * std).to(t.device))


def batch(seed=0, B=3, T=30, prompt=10, vocab=512):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, vocab, (B, T), generator=g)
    labels = ids.clone()
    labels[:, :prompt] = -100
    return ids, labels


def bits_equal(a, b):
    """The same structure, and every tensor in it the same dtype, shape and
    bits (floats compared as integers of their width, so a NaN or -0.0
    counts)."""
    if isinstance(a, (tuple, list)):
        return isinstance(b, (tuple, list)) and len(a) == len(b) and all(map(bits_equal, a, b))
    if isinstance(a, torch.Tensor):
        if not isinstance(b, torch.Tensor) or a.dtype != b.dtype or a.shape != b.shape:
            return False
        if a.dtype.is_floating_point:
            it = {2: torch.int16, 4: torch.int32, 8: torch.int64}[a.element_size()]
            a, b = a.contiguous().view(it), b.contiguous().view(it)
        return torch.equal(a, b)
    return a == b


def train_tiny(device, steps=4, mm=None, compile=False, lengths=(30,), arch="qwen2"):
    from y_lang.exact import lora
    m = tiny_model(arch=arch).to(device)
    ad = lora.attach(m, r=8, alpha=8, mm=mm, compile=compile)
    sft = lora.SFT(m, ad, lr=3e-3)
    tps = []
    for s in range(steps):
        ids, labels = batch(seed=s, T=lengths[s % len(lengths)])
        tps.append(lora.tp_digest(sft.step(ids.to(device), labels.to(device))))
    sft.verify()
    return ad.digest(), tps, ad


class Pieces(unittest.TestCase):
    """Each backward against float64 autograd of the unquantized piece."""

    def setUp(self):
        from y_lang.exact import lora
        torch.manual_seed(0)
        self.lora = lora
        self.ops = lora.make_ops("cpu")

    def test_frozen_linear(self):
        from y_lang.exact import model as M
        lin = nn.Linear(96, 80)
        ex = M.ExactLinear(lin)
        x = torch.randn(10, 96, requires_grad=True)
        dy = torch.randn(10, 80)
        self.lora.Frozen(ex, self.ops)(x).backward(dy)
        W = ex.w8t.t().double() * ex.sw.double()[:, None]
        self.assertLess(rel(x.grad, dy.double() @ W), 2e-3)     # 12-bit dY

    def test_lora_linear(self):
        from y_lang.exact import model as M
        lin = nn.Linear(96, 80)
        lo = self.lora.LoRALinear(M.ExactLinear(lin), self.ops, 8, 16)
        A = (torch.rand(8, 96, dtype=F64) * 2 - 1) * 0.1
        B = torch.randn(80, 8, dtype=F64) * 0.05
        lo.A, lo.B = A.clone().requires_grad_(), B.clone().requires_grad_()
        x = torch.randn(10, 96, requires_grad=True)
        dy = torch.randn(10, 80)
        lo(x).backward(dy)
        xr, Ar, Br = (t.detach().double().requires_grad_() for t in (x, A, B))
        W = lo.base.w8t.t().double() * lo.base.sw.double()[:, None]
        (xr @ W.t() + 2.0 * (xr @ Ar.t()) @ Br.t()).backward(dy.double())
        self.assertLess(rel(x.grad, xr.grad), 1e-2)
        self.assertLess(rel(lo.A.grad, Ar.grad), 3e-2)           # int8 operands
        self.assertLess(rel(lo.B.grad, Br.grad), 3e-2)
        with self.assertRaises(ValueError):
            self.lora.LoRALinear(M.ExactLinear(lin), self.ops, 8, 12)   # 1.5: not exact

    def test_norm(self):
        from y_lang.exact import model as M

        class Stock:
            pass
        s = Stock()
        s.weight, s.variance_epsilon = torch.randn(64).abs() + 0.5, 1e-6
        norm = self.lora.Norm(M.ExactRMSNorm(s), self.ops)
        x = (torch.randn(6, 64) * 3).requires_grad_()
        dy = torch.randn(6, 64)
        norm(x).backward(dy)
        xr = x.detach().double().requires_grad_()
        (xr / torch.sqrt((xr * xr).mean(-1, keepdim=True) + 1e-6) * s.weight.double()).backward(dy.double())
        self.assertLess(rel(x.grad, xr.grad), 1e-6)

    def test_silu(self):
        from y_lang.exact import model as M
        x = (torch.randn(2000) * 5).requires_grad_()
        dy = torch.randn(2000)
        self.lora.SiLU(M.ExactSiLU(), self.ops)(x).backward(dy)
        xr = x.detach().double().requires_grad_()
        (xr * torch.sigmoid(xr)).backward(dy.double())
        self.assertLess(rel(x.grad, xr.grad), 1e-5)               # the table's sigmoid

    def test_attention_with_grouped_heads(self):
        b, nh, nkv, T, d = 2, 4, 2, 20, 16
        q = torch.randn(b, nh, T, d, requires_grad=True)
        k = torch.randn(b, nkv, T, d, requires_grad=True)
        v = torch.randn(b, nkv, T, d, requires_grad=True)
        mask = torch.full((T, T), torch.finfo(torch.float32).min).triu(1)[None, None].expand(b, 1, T, T)
        sc = d ** -0.5
        out = self.lora._AttnFn.apply(q, k, v, mask, None, sc, self.ops)
        dout = torch.randn_like(out)
        out.backward(dout)
        qr, kr, vr = (t.detach().double().requires_grad_() for t in (q, k, v))
        kk, vv = (t.repeat_interleave(nh // nkv, 1) for t in (kr, vr))
        o = torch.softmax((qr @ kk.transpose(-1, -2)) * sc + mask.double(), -1) @ vv
        o.transpose(1, 2).backward(dout.double())
        self.assertLess(rel(out, o.transpose(1, 2)), 1e-2)
        for got, ref in ((q.grad, qr.grad), (k.grad, kr.grad), (v.grad, vr.grad)):
            self.assertLess(rel(got, ref), 3e-2)

    def test_attention_backward_reads_the_forwards_weights(self):
        # The weights the backward uses are the forward's p / l: their
        # product with V (in float64) is the forward's output to within V's
        # int8 quantization, and every row sums to 1.
        b, nh, nkv, T, d = 1, 4, 2, 12, 16
        q, k, v = torch.randn(b, nh, T, d), torch.randn(b, nkv, T, d), torch.randn(b, nkv, T, d)
        P = self.lora.attention_weights(q, k, v, None, d ** -0.5)
        self.assertTrue(torch.allclose(P.double().sum(-1), torch.ones(b, nh, T, dtype=F64), atol=1e-6))
        out = self.lora._AttnFn.apply(q, k, v, None, None, d ** -0.5, self.ops)
        ref = P.double() @ v.double().repeat_interleave(2, 1)
        self.assertLess(rel(out, ref.transpose(1, 2)), 1e-2)


class TinyModel(unittest.TestCase):
    def test_zero_b_is_the_base_model_and_gradients_change_nothing_forward(self):
        from y_lang.exact import lora
        m = tiny_model()
        ids, _ = batch()
        with torch.no_grad():
            base = m(input_ids=ids).logits
        ad = lora.attach(m, r=8, alpha=8)
        with torch.no_grad():
            self.assertTrue(torch.equal(m(input_ids=ids).logits, base))
        randomize_b(ad)
        with torch.no_grad():
            served = m(input_ids=ids).logits
        self.assertFalse(torch.equal(served, base))                  # the adapters act
        self.assertTrue(torch.equal(m(input_ids=ids).logits.detach(), served))
        with self.assertRaises(RuntimeError):
            lora.attach(m)

    def test_trainer_logits_are_a_cached_decodes(self):
        """What an RL trainer computes is what its sampler computed: the
        training forward's logits at every position are the logits of a
        left-padded batch decoded token by token over the KV cache."""
        from y_lang.exact import kv, lora
        m = tiny_model()
        ad = lora.attach(m, r=8, alpha=8)
        sft = lora.SFT(m, ad, lr=3e-3)
        for s in range(3):
            sft.step(*batch(seed=s))
        g = torch.Generator().manual_seed(7)
        seqs = [torch.randint(0, 512, (17,), generator=g), torch.randint(0, 512, (25,), generator=g)]
        train = [sft.logits_at(sft.forward(s[None]), torch.arange(s.numel())).detach() for s in seqs]
        prompts = [5, 8]
        Lp = max(prompts)
        with torch.no_grad():
            inp = torch.stack([torch.cat([torch.zeros(Lp - p, dtype=torch.long), s[:p]])
                               for s, p in zip(seqs, prompts)])
            am = torch.stack([torch.cat([torch.zeros(Lp - p, dtype=torch.long),
                                         torch.ones(p, dtype=torch.long)]) for p in prompts])
            cache = kv.new_cache(m.config)
            pos = (am.cumsum(-1) - 1).masked_fill(am == 0, 0)
            out = m(input_ids=inp, attention_mask=am, position_ids=pos, past_key_values=cache,
                    use_cache=True)
            got = [[out.logits[i, -1]] for i in range(2)]
            for t in range(max(s.numel() - p for s, p in zip(seqs, prompts))):
                nxt = torch.stack([s[p + t] if p + t < s.numel() else torch.tensor(0)
                                   for s, p in zip(seqs, prompts)])
                am = torch.cat([am, torch.ones(2, 1, dtype=torch.long)], -1)
                pos = pos[:, -1:] + 1
                out = m(input_ids=nxt[:, None], attention_mask=am, position_ids=pos,
                        past_key_values=cache, use_cache=True)
                for i in range(2):
                    got[i].append(out.logits[i, -1])
        for i, (s, p) in enumerate(zip(seqs, prompts)):
            dec = torch.stack(got[i][: s.numel() - p + 1])
            self.assertTrue(torch.equal(dec, train[i][p - 1:s.numel()]), i)

    def test_training_learns_and_repeats(self):
        from y_lang.exact import lora
        m = tiny_model()
        ad = lora.attach(m, r=8, alpha=8)
        sft = lora.SFT(m, ad, lr=3e-3)
        ids, labels = batch()
        first = lora.nll(sft.step(ids, labels))
        for _ in range(8):
            last = lora.nll(sft.step(ids, labels))
        sft.verify()
        self.assertLess(last, first - 0.05)
        d1, t1, _ = train_tiny("cpu")
        d2, t2, _ = train_tiny("cpu")
        self.assertEqual((d1, t1), (d2, t2))

    def test_whole_model_gradient_is_the_float_ones(self):
        """The adapters' gradients against float64 autograd of the stock
        (unquantized) model with the same adapters: 0.028 apart at worst
        (the quantized forward moves them). A coarse check: of six backward
        mutants it catches three (row scales not folded, the norm's mean
        term, SiLU's derivative); `Pieces` catches all six."""
        import transformers.models.qwen2.modeling_qwen2 as qwen2
        from y_lang.exact import attention as A, lora
        from transformers import Qwen2Config, Qwen2ForCausalLM
        m = tiny_model()
        ad = lora.attach(m, r=8, alpha=8)
        randomize_b(ad)
        ids, labels = batch()
        sft = lora.SFT(m, ad, lr=0.0)
        pos, tgt = lora.target_positions(labels)
        logits = sft.logits_at(sft.forward(ids), pos)
        with torch.no_grad():
            P = lora.softmax_rows(sft.ops, logits.detach())
            d = (P - torch.zeros_like(P).scatter_(1, tgt[:, None], 1.0)) / tgt.numel()
        logits.backward(d)
        # The stock model in float64, from the same seed, with the same adapters.
        torch.manual_seed(0)
        cfg = m.config
        saved = qwen2.eager_attention_forward
        qwen2.eager_attention_forward = A._orig
        try:
            ref = Qwen2ForCausalLM(Qwen2Config(**{k: getattr(cfg, k) for k in (
                "vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers",
                "num_attention_heads", "num_key_value_heads", "max_position_embeddings",
                "tie_word_embeddings")}, attn_implementation="eager")).double().eval()
            leaves = {}
            # q/k/v are merged in the exact model: split its adapter's B by rows.
            hooks = []
            for name, mod in ad.modules.items():
                Ar = mod.A.detach().clone().requires_grad_()
                Br = mod.B.detach().clone().requires_grad_()
                leaves[name] = (Ar, Br)
                parent = ref.get_submodule(name.rsplit(".", 1)[0])
                leaf = name.rsplit(".", 1)[1]
                if leaf == "qkv_proj":
                    sizes = [parent.q_proj.out_features, parent.k_proj.out_features,
                             parent.v_proj.out_features]
                    parts = list(zip(("q_proj", "k_proj", "v_proj"), Br.split(sizes, 0)))
                else:
                    parts = [(leaf, Br)]
                for sub, b in parts:
                    def hook(module, inp, out, A_=Ar, B_=b, c=mod.scale):
                        return out + c * (inp[0] @ A_.t()) @ B_.t()
                    hooks.append(getattr(parent, sub).register_forward_hook(hook))
            rl = ref(input_ids=ids).logits.reshape(-1, cfg.vocab_size)[pos]
            torch.nn.functional.cross_entropy(rl, tgt).backward()
        finally:
            qwen2.eager_attention_forward = saved
        worst = 0.0
        for name, mod in ad.modules.items():
            Ar, Br = leaves[name]
            for got, want in ((mod.B.grad, Br.grad), (mod.A.grad, Ar.grad)):
                if want.norm() > 0:
                    worst = max(worst, rel(got, want))
        self.assertLess(worst, 0.08)          # 0.028 measured

    def test_a_non_finite_value_is_refused_at_verify(self):
        from y_lang.exact import lora
        m = tiny_model()
        ad = lora.attach(m, r=8, alpha=8)
        sft = lora.SFT(m, ad, lr=3e-3)
        with torch.no_grad():
            m.model.embed_tokens.weight[5] = float("nan")
        ids, labels = batch()
        ids[0, 3] = 5
        sft.step(ids, labels)
        with self.assertRaises(OverflowError):
            sft.verify()

    def test_the_kv_cache_flag_is_refused(self):
        from y_lang.exact import kv, lora
        m = tiny_model()
        kv.USE_CACHE, old = True, kv.USE_CACHE
        try:
            with self.assertRaises(RuntimeError):
                lora.attach(m)
        finally:
            kv.USE_CACHE = old


def _checks_of(x):
    """A function as `lora._run` takes one: x + 1, and five conditions on x
    under three messages, the first message's twice and apart."""
    conds = [x[0] > 5, (x > 7).any(), x > 6, x[:2] > 8, x.sum() > 100]
    msgs = ["x[0] > 5 or x > 6", "a value past 7", "x[0] > 5 or x > 6", "x[:2] past 8", "a value past 7"]
    return x + 1, conds, msgs


class Checks(unittest.TestCase):
    """The deferred checks: grouped per message inside a compiled graph
    (`lora._grouped`), joined at the step's end (`reduce_checks`), and Adam's
    update through `lora._run`."""

    def test_grouped_ors_each_message_in_first_seen_order(self):
        from y_lang.exact import lora
        g = lora._grouped(_checks_of)
        self.assertEqual(g.__name__, "_checks_of")
        x = torch.tensor([1.0, 2.0, 3.0])
        out, conds, msgs = g(x)
        self.assertTrue(torch.equal(out, x + 1))
        self.assertEqual(msgs, ["x[0] > 5 or x > 6", "a value past 7", "x[:2] past 8"])
        self.assertEqual([c.dim() for c in conds], [0, 0, 0])
        self.assertEqual([bool(c) for c in conds], [False, False, False])
        # One element past 6 at the end trips the first message's second
        # condition only; x[0] past 5 its first.
        for x, want in (([1.0, 2.0, 6.5], [True, False, False]), ([5.5, 2.0, 3.0], [True, False, False]),
                        ([1.0, 9.0, 3.0], [True, True, True]), ([1.0, 2.0, 7.5], [True, True, False])):
            got = [bool(c) for c in g(torch.tensor(x))[1]]
            self.assertEqual(got, want, str(x))

    def test_reduce_checks_takes_0d_and_whole_conditions(self):
        from y_lang.exact.train_lm import reduce_checks
        t, f = torch.tensor(True), torch.tensor(False)
        bad = [(f, "a"), (torch.tensor([False, False]), "b"), (f, "a"), (torch.tensor([[False], [True]]), "b"),
               (f, "c"), (t, "a")]
        flags, msgs = reduce_checks(bad)
        self.assertEqual(msgs, ("a", "b", "c"))
        self.assertEqual(flags.tolist(), [True, True, False])
        flags, msgs = reduce_checks([(f, "a"), (f, "a"), (torch.tensor([False]), "b")])
        self.assertEqual(flags.tolist(), [False, False])

    def _adam_pair(self, device):
        from y_lang.exact.train_lm import Adam
        gen = torch.Generator().manual_seed(3)
        params = {"a": torch.randn(37, 5, generator=gen, dtype=torch.float64),
                  "b": torch.randn(11, generator=gen, dtype=torch.float64)}
        grads = [{k: torch.randn(t.shape, generator=gen, dtype=torch.float64) for k, t in params.items()}
                 for _ in range(3)]
        for g in grads:
            g["b"][4] = 0.0             # v stays 0 there: det_sqrt's 0 case
        mk = lambda dev: Adam({k: t.clone().to(dev) for k, t in params.items()}, lr=1e-2, b1=0.9,
                              b2=0.999, eps=1e-8, exact=True)
        return mk("cpu"), mk(device), grads

    def _adam_against_eager(self, device, compile):
        from y_lang.exact import lora
        ref, opt, grads = self._adam_pair(device)
        ops = lora.make_ops(device, compile=compile)
        ops.bad = bad = []
        for g in grads:
            ref.update(g, *ref.corrections(), None)
            opt.update({k: t.to(device) for k, t in g.items()}, *opt.corrections(), bad,
                       run=lambda fn, *a: lora._run(ops, fn, *a))
            for name in ("flat", "m", "v"):
                self.assertTrue(bits_equal(getattr(ref, name), getattr(opt, name).cpu()), name)
        self.assertGreater(len(bad), 0)
        self.assertFalse(any(bool(c.any()) for c, _ in bad))

    def test_adam_through_run_is_the_eager_update(self):
        self._adam_against_eager("cpu", False)

    def test_adam_refused_through_run(self):
        """A gradient of inf makes v infinite: det_sqrt's refusal reaches
        `bad` through `_run`, and with `bad` None the eager update raises
        before writing anything."""
        from y_lang.exact import lora
        from y_lang.exact.train_lm import reduce_checks
        ref, opt, grads = self._adam_pair("cpu")
        grads[0]["a"][2, 1] = float("inf")
        before = ref.flat.clone(), ref.m.clone(), ref.v.clone()
        with self.assertRaises(OverflowError):
            ref.update(grads[0], *ref.corrections(), None)
        for t, b in zip((ref.flat, ref.m, ref.v), before):
            self.assertTrue(bits_equal(t, b))
        ops = lora.make_ops("cpu")
        ops.bad = bad = []
        opt.update(grads[0], *opt.corrections(), bad, run=lambda fn, *a: lora._run(ops, fn, *a))
        flags, msgs = reduce_checks(bad)
        self.assertIn("exact train: det_sqrt takes a finite v >= 0", msgs)
        self.assertTrue(bool(flags[msgs.index("exact train: det_sqrt takes a finite v >= 0")]))

    @unittest.skipUnless(torch.cuda.is_available(), "needs a CUDA GPU")
    def test_compiled_adam_is_the_cpus_update(self):
        self._adam_against_eager("cuda", True)

    @unittest.skipUnless(torch.cuda.is_available(), "needs a CUDA GPU")
    def test_compiled_checks_are_grouped_and_refuse(self):
        """Through `_run` compiled: one entry per message in `bad`, and a
        planted value refused under its message."""
        from y_lang.exact import lora
        from y_lang.exact.train_lm import reduce_checks
        ops = lora.make_ops("cuda", compile=True)
        for x, want in (([1.0, 2.0, 3.0], [False, False, False]), ([1.0, 2.0, 6.5], [True, False, False]),
                        ([1.0, 2.0, 7.5, 0.5], [True, True, False])):
            ops.bad = bad = []
            out = lora._run(ops, _checks_of, torch.tensor(x, device="cuda"))
            self.assertTrue(torch.equal(out.cpu(), torch.tensor(x) + 1))
            self.assertEqual(len(bad), 3)
            flags, msgs = reduce_checks(bad)
            self.assertEqual(flags.tolist(), want, str(x))
        ops.bad = None


class Flags(unittest.TestCase):
    def test_compile_flags_hold_in_every_thread(self):
        """model.py's Inductor flags and CompiledOps' `specialize_int`, read
        in a new thread and in autograd's backward (its own thread on a GPU):
        torch's config values are per thread, and an assignment alone reached
        neither (2026-11-22)."""
        import threading
        import torch._inductor.config as ic
        from y_lang.exact import lora
        lora.CompiledOps(exact=True, mm=lora.mm_f64, act=torch.float32)

        def read():
            return (ic.eager_numerics.division_rounding, ic.emulate_precision_casts,
                    torch._dynamo.config.specialize_int, ic.triton.mix_order_reduction_non_strict_mode)
        out = {}
        t = threading.Thread(target=lambda: out.update(thread=read()))
        t.start()
        t.join()
        self.assertEqual(out["thread"], (True, True, True, True))
        if torch.cuda.is_available():
            class F(torch.autograd.Function):
                @staticmethod
                def forward(ctx, x):
                    return x * 2

                @staticmethod
                def backward(ctx, g):
                    out["backward"] = (read(), threading.current_thread() is threading.main_thread())
                    return g * 2
            x = torch.ones(4, device="cuda", requires_grad=True)
            F.apply(x).sum().backward()
            self.assertEqual(out["backward"], ((True, True, True, True), False))


def _graphs(fn, calls):
    """How many graphs `torch.compile(fn, dynamic=True)` makes over `calls`
    (argument tuples), and its results."""
    from torch._dynamo.utils import counters
    f = torch.compile(fn, dynamic=True)
    n0 = counters["stats"]["unique_graphs"]
    outs = [f(*a) for a in calls]
    return counters["stats"]["unique_graphs"] - n0, outs


@unittest.skipUnless(torch.cuda.is_available(), "needs a CUDA GPU")
class Recompiles(unittest.TestCase):
    """What made compiled training compile again (2026-11-25, a T4 job: the
    whole-layer backward 12 times, 3 to 4 minutes each): each fix one graph
    over the lengths that split it, and the old form two (the control that
    the count can see it)."""

    def test_padding_compiles_once_for_every_length(self):
        from y_lang.exact import lora

        def old(t, dim, mult):
            extra = (-t.shape[dim]) % mult
            if not extra:
                return t
            return torch.nn.functional.pad(t, [0, extra])
        calls = [(torch.randint(-127, 128, (5, k), dtype=torch.int8, device="cuda"),) for k in (40, 64, 50, 96)]
        n, outs = _graphs(lambda a: lora._pad_to(a, 1, 32) * 1, calls)
        self.assertEqual(n, 1)
        for (a,), o in zip(calls, outs):
            k = a.shape[1]
            self.assertEqual(o.shape, (5, -(-k // 32) * 32))
            self.assertTrue(torch.equal(o[:, :k], a) and not o[:, k:].any())
        n_old, _ = _graphs(lambda a: old(a, 1, 32) * 1, calls)
        self.assertEqual(n_old, 2)

    def test_exp2_table_is_not_tied_to_another_size(self):
        from y_lang.exact import attention as A
        table = A._table("cuda")
        plain = torch.tensor(table.tolist(), device="cuda")
        calls = [torch.ones(n, 80, dtype=torch.int64, device="cuda") for n in (64, 32, 48)]
        n, _ = _graphs(lambda x, t: (x[:, :64] * t).sum(-1), [(x, table) for x in calls])
        self.assertEqual(n, 1)
        n_plain, _ = _graphs(lambda x, t: (x[:, :64] * t).sum(-1), [(x, plain) for x in calls])
        self.assertEqual(n_plain, 2)

    def test_int_mm_rows_padded_for_every_count(self):
        """`ExactLinear` on `torch._int_mm` pads its rows to a multiple of
        32: compiled, one graph over counts on both sides of that (40, 64,
        50), each the eager forward's bits."""
        from y_lang.exact import model as M
        torch.manual_seed(0)
        lin = M.ExactLinear(nn.Linear(64, 48)).cuda()
        xs = [(torch.randn(n, 64, device="cuda"),) for n in (40, 64, 50)]
        old = M.GEMM
        M.GEMM = "torch"
        try:
            # Eager first: it makes the quantizer's divisor, which
            # `model.divisor` refuses to make while compiling.
            want = [lin.forward(x) for (x,) in xs]
            n, outs = _graphs(lin.forward, xs)
        finally:
            M.GEMM = old
        self.assertEqual(n, 1)
        for o, w in zip(outs, want):
            self.assertTrue(torch.equal(o, w))

    def test_a_piece_of_one_row_compiles_nothing_new(self):
        """Steps of one row after steps of three (`GRPO.step`'s pieces can
        end in one row): no new graph on either path, and the adapters and
        every step's p(target) the CPU's, which runs the row alone. Without
        the copy the first such step compiled 10 graphs on the layer path;
        with a row of zeros as the copy, the bits changed."""
        from unittest import mock

        from torch._dynamo.utils import counters
        from y_lang.exact import lora
        torch.backends.cuda.matmul.allow_tf32 = False
        plan = [(3, 30, 0), (3, 30, 1), (1, 30, 2), (1, 26, 3), (2, 24, 4)]

        def run(device, fused=True):
            torch._dynamo.reset()    # graphs other tests made would hide a new one
            m = tiny_model(arch="llama").to(device)
            ad = lora.attach(m, r=8, alpha=8, compile=device == "cuda")
            sft = lora.SFT(m, ad, lr=3e-3)
            tps, graphs = [], []
            with mock.patch.object(lora, "LAYER_FUSED", fused):
                for B, T, seed in plan:
                    ids, labels = batch(seed=seed, B=B, T=T)
                    n0 = counters["stats"]["unique_graphs"]
                    tps.append(lora.tp_digest(sft.step(ids.to(device), labels.to(device))))
                    graphs.append(counters["stats"]["unique_graphs"] - n0)
            sft.verify()
            return ad.digest(), tps, graphs
        cpu = run("cpu")
        for fused in (True, False):
            digest, tps, graphs = run("cuda", fused)
            self.assertGreater(graphs[0], 0, f"fused={fused}")
            # Step 2 has step 1's shapes: nothing new (a mark on a module's
            # own tensor compiled 4 graphs again there).
            self.assertEqual(graphs[1:4], [0, 0, 0], f"fused={fused}")
            self.assertEqual((digest, tps), cpu[:2], f"fused={fused}")

    def test_a_marked_size_is_a_constant_of_the_graph(self):
        """`lora._static_activation`'s dims are guarded constants: a new
        width or head count compiles again, a new length or row count does
        not; unmarked (the control), a new width compiles nothing."""
        from y_lang.exact import lora

        def calls(shapes, mark):
            return [(lora._static_activation(t) if mark else t,)
                    for t in (torch.ones(*s, device="cuda") for s in shapes)]
        fn = lambda x: (x * 2).sum(-1)                                  # noqa: E731
        for shapes in ([(3, 30, 64), (3, 41, 64), (2, 17, 64), (2, 17, 96)],
                       [(3, 4, 30, 16), (3, 4, 41, 16), (2, 4, 17, 16), (2, 4, 17, 8)],
                       [(3, 4, 30, 16), (3, 4, 41, 16), (2, 4, 17, 16), (2, 6, 17, 16)]):
            torch._dynamo.reset()            # the two runs would share fn's compiled graphs
            n, _ = _graphs(fn, calls(shapes, True))
            self.assertEqual(n, 2, shapes)
            torch._dynamo.reset()
            n_plain, _ = _graphs(fn, calls(shapes, False))
            self.assertEqual(n_plain, 1, shapes)

    def test_the_layer_calls_mark_only_the_models_sizes(self):
        """A compiled step on the layer path marks sizes of the model (its
        widths, heads, head dim, rank, vocabulary) static, and never a token
        count: rows 3, length 30, 90 rows of tokens."""
        from unittest import mock
        from y_lang.exact import lora
        torch.backends.cuda.matmul.allow_tf32 = False
        torch._dynamo.reset()
        m = tiny_model().cuda()
        cfg = m.config
        d = cfg.hidden_size // cfg.num_attention_heads
        r = 8
        sizes = {cfg.hidden_size, cfg.intermediate_size, cfg.num_attention_heads, cfg.num_key_value_heads, d, r,
                 cfg.hidden_size + 2 * cfg.num_key_value_heads * d, cfg.vocab_size, 1}
        ad = lora.attach(m, r=r, alpha=r, compile=True)
        sft = lora.SFT(m, ad, lr=3e-3)
        marked = []
        real = torch._dynamo.mark_static

        def spy(t, index=None):
            marked.append(t.shape[index] if index is not None else tuple(t.shape))
            return real(t, index)
        ids, labels = batch(seed=0, B=3, T=30)
        with mock.patch.object(lora, "LAYER_FUSED", True), mock.patch.object(torch._dynamo, "mark_static", spy):
            sft.step(ids.cuda(), labels.cuda())
        dims = [x for x in marked if isinstance(x, int)]
        self.assertGreater(len(dims), 100)
        self.assertTrue(set(dims) <= sizes, set(dims) - sizes)
        self.assertFalse(set(dims) & {3, 30, 90})

    def test_device_decisions_made_before_any_compile(self):
        from y_lang.exact import lora, train_lm
        dev = torch.device("cuda", torch.cuda.current_device())
        key = (dev.type, dev.index)
        train_lm._F64_OK.pop(key, None)
        train_lm._BMM_OK.pop(key, None)
        q = torch.zeros(1, 4, 2, 16, device=dev)
        k = torch.zeros(1, 2, 2, 16, device=dev)
        lora._warm_attention(q, k, None, lora.CompiledOps(exact=True, mm=lora.mm_f64, act=torch.float32))
        self.assertIn(key, train_lm._F64_OK)
        self.assertIn(key, train_lm._BMM_OK)


@unittest.skipUnless(torch.cuda.is_available(), "needs a CUDA GPU")
class OnTheGpu(unittest.TestCase):
    def test_any_shape_on_ys_gemm(self):
        from y_lang.exact import lora
        g = torch.Generator().manual_seed(0)
        for M_, N_, K_ in ((5, 16, 896), (33, 13, 70), (4, 24, 131040 + 96)):
            a = torch.randint(-127, 128, (M_, K_), generator=g)
            b = torch.randint(-127, 128, (N_, K_), generator=g)
            got = lora.mm_y_any(a.cuda(), b.cuda()).cpu()
            self.assertTrue(torch.equal(got, a @ b.t()), (M_, N_, K_))

    def test_moved_to_a_gpu_without_the_triton_dot(self):
        """A model converted on the CPU and moved to a GPU below sm_80 (a T4)
        leaves Triton's int8 dot, which does not build there, as `convert`
        on that GPU would; its logits are the Triton path's, bit for bit.
        (Only the move sees sm_75, so no other cache learns it.)"""
        from unittest import mock
        from y_lang.exact import model as M
        ids = batch()[0].cuda()
        with mock.patch.object(torch.cuda, "get_device_capability", lambda *_: (7, 5)):
            old = tiny_model().to("cuda")
        new = tiny_model().to("cuda")
        lin = lambda m: [x for x in m.modules() if isinstance(x, M.ExactLinear)]  # noqa: E731
        self.assertTrue(lin(old) and not any(x.triton_ok for x in lin(old)))
        self.assertEqual(all(x.triton_ok for x in lin(new)), M.triton_int8_dot_ok("cuda"))
        with torch.no_grad():
            self.assertTrue(bits_equal(old(ids).logits, new(ids).logits))
        old.to("cpu").to("cuda")
        self.assertEqual(all(x.triton_ok for x in lin(old)), M.triton_int8_dot_ok("cuda"))

    def test_the_cpus_adapters_on_the_gpu(self):
        torch.backends.cuda.matmul.allow_tf32 = False
        ref = train_tiny("cpu")[:2]
        self.assertEqual(train_tiny("cuda")[:2], ref)

    def test_the_lm_heads_dx_is_one_compiled_call(self):
        """A frozen layer's dX on a GPU with compiled ops runs as one
        compiled call (`lora._frozen_dx`), on `qmm` where it runs, also for
        the LM head's sum over a vocabulary of 151,936 (past one-digit
        `qmm`'s K): the eager product's bits on the GPU and the CPU's, and
        its checks, also one that fails (an infinite gradient)."""
        from unittest import mock
        from y_lang.exact import lora, model as M, qmm
        g = torch.Generator().manual_seed(5)
        V = 151936
        lin = nn.Linear(64, V, bias=False)
        with torch.no_grad():
            lin.weight.copy_(torch.randn(V, 64, generator=g) * 0.05)
        base_cpu = M.ExactLinear(lin)
        base = M.ExactLinear(lin).cuda()
        dy = torch.randn(9, V, generator=g) * torch.exp2(torch.randint(-20, 0, (9, 1), generator=g).float())
        dy[0] = 0
        dy[1, 3] = -0.5                                   # a target's -w: the row's maximum
        msgs = lambda bad: list(dict.fromkeys(m for _, m in bad))          # noqa: E731
        fired = lambda bad: sorted({m for c, m in bad if bool(c.any())})  # noqa: E731
        for bad_value in (None, float("inf")):
            x = dy.clone()
            if bad_value is not None:
                x[4, 7] = bad_value
            eager, comp, cpu = lora.make_ops("cuda"), lora.make_ops("cuda", compile=True), lora.make_ops("cpu")
            eager.bad, comp.bad, cpu.bad = [], [], []
            want = lora.Frozen(base, eager).dx_base(x.cuda())
            runs = []
            real_run = lora._run

            def spy_run(ops, fn, *a):
                runs.append(fn.__name__)
                return real_run(ops, fn, *a)
            with mock.patch.object(lora, "_run", spy_run):
                got = lora.Frozen(base, comp).dx_base(x.cuda())
            self.assertEqual(runs, ["_frozen_dx"])
            self.assertEqual(msgs(comp.bad), msgs(eager.bad))
            self.assertEqual(fired(comp.bad), fired(eager.bad))
            self.assertEqual(bool(fired(eager.bad)), bad_value is not None)
            if bad_value is None:
                self.assertTrue(bits_equal(got, want))
                self.assertTrue(bits_equal(lora.Frozen(base_cpu, cpu).dx_base(x).cuda(), want))
        # Inside, the product is `qmm`'s: K = V on two digits.
        calls = []
        real = qmm.qmm

        def spy(*a):
            calls.append(tuple(a[0].shape))
            return real(*a)
        wk, s0 = lora.Frozen(base, comp)._weight()
        with mock.patch.object(qmm, "qmm", spy):
            out = lora._frozen_dx(dy.cuda(), base.sw, wk, s0, *lora._widths(comp))[0]
        self.assertEqual(calls, [(9, V)])
        self.assertTrue(bits_equal(out, lora.Frozen(base, lora.make_ops("cuda")).dx_base(dy.cuda())))

    def test_training_norms_take_the_kernel(self):
        """On a GPU, training's norms run `norm_kernel` (`lora.NORM_KERNEL`),
        with the formula's bits; with the switch off, the formula; on the
        CPU, the formula. The compiled steps above, which give the CPU's
        adapters, run it too."""
        from unittest import mock
        from y_lang.exact import lora, model as M
        if M.NORM_KERNEL is None:
            self.skipTest("norm_kernel is not available here")

        class Stock:
            pass
        s = Stock()
        g = torch.Generator().manual_seed(3)
        s.weight, s.variance_epsilon = torch.rand(896, generator=g) + 0.5, 1e-6
        norm = M.ExactRMSNorm(s).cuda()
        x = torch.randn(300, 896, generator=g) * torch.exp(torch.randn(300, 1, generator=g))
        x[0, :7] = 0.0
        x[1] = 0.0
        x = x.cuda()
        want = (norm.scaled(x).to(torch.float32) * norm.weight).to(x.dtype)
        calls = []
        real = M.NORM_KERNEL

        def spy(*a):
            calls.append(1)
            return real(*a)
        with mock.patch.object(M, "NORM_KERNEL", spy):
            got = lora._module_forward(x, norm)[0]
            self.assertEqual(len(calls), 1)
            self.assertTrue(bits_equal(got, want))
            with mock.patch.object(lora, "NORM_KERNEL", False):
                self.assertTrue(bits_equal(lora._module_forward(x, norm)[0], want))
            norm_cpu = M.ExactRMSNorm(s)
            self.assertTrue(bits_equal(lora._module_forward(x.cpu(), norm_cpu)[0], want.cpu()))
            self.assertEqual(len(calls), 1)
        # The control: a norm with another eps is not these bits.
        self.assertFalse(bits_equal(real(x, norm.weight, 1e-5), want))

    def test_a_llamas_adapters_on_the_cpu_and_compiled_on_the_gpu(self):
        """A Llama (Llama 3's rotary scaling): its attention has the exact
        backward (`attach` registers Llama's attention class), and the
        adapters and every step's p(target) are the CPU's."""
        from y_lang.exact import lora
        torch.backends.cuda.matmul.allow_tf32 = False
        ref = train_tiny("cpu", arch="llama")
        got = train_tiny("cuda", compile=True, arch="llama", lengths=(30, 27))
        import transformers.models.llama.modeling_llama as llama
        attn = [m for m in got[2].model.modules() if isinstance(m, llama.LlamaAttention)]
        self.assertEqual(len(attn), 2)
        self.assertTrue(all(isinstance(lora._OPS.get(id(m)), lora.CompiledOps) for m in attn))
        self.assertEqual(got[:2], train_tiny("cpu", arch="llama", lengths=(30, 27))[:2])
        self.assertNotEqual(ref[0], train_tiny("cpu")[0])          # not the Qwen2 run

    def compiled_against_eager(self, fused):
        """Five steps (three batch lengths, so the shapes change under the
        compiled code), every compiled call also run eagerly and compared
        bit for bit, every output and every check, and every product
        compiled alone (`CompiledOps.product`, the frozen head's): the
        per-module calls, or with `fused` each decoder layer's one call each
        way (`_LayerFn`). Returns (the kinds called, the run's adapters and
        p(target)s)."""
        from unittest import mock
        from y_lang.exact import lora
        torch.backends.cuda.matmul.allow_tf32 = False
        same = []
        compiled_product, compiled = lora.CompiledOps.product, lora._compiled

        def product(ops, a, b, bits_a, bits_b, batched, int8, qa, qb):
            want = lora.Ops.product(ops, a, b, bits_a, bits_b, batched, int8, qa, qb)
            got = compiled_product(ops, a, b, bits_a, bits_b, batched, int8, qa, qb)
            same.append(("product", bits_equal(want, got)))
            return got

        def both(fn):
            c = compiled(fn)

            def run(*args):
                # The compiled call returns its checks grouped (`_grouped`).
                want, got = lora._grouped(fn)(*args), c(*args)
                same.append((fn.__name__, bits_equal(want, got)))
                return got
            return run
        with mock.patch.object(lora.CompiledOps, "product", product), mock.patch.object(lora, "_compiled", both), \
                mock.patch.object(lora, "LAYER_FUSED", fused):
            got = train_tiny("cuda", steps=5, compile=True, lengths=self.LENGTHS)
        self.assertIsInstance(got[2].ops, lora.CompiledOps)
        self.assertGreater(len(same), 30)
        bad = [k for k, ok in same if not ok]
        self.assertEqual(bad, [], f"{len(bad)} of {len(same)} compiled calls differ")
        return {k for k, _ in same}, got[:2]

    LENGTHS = (30, 27, 33)

    def test_compiled_steps_are_the_eager_ones(self):
        """The per-module path (`Y_EXACT_LAYER=0`): the adapters' forward and
        backward, the norms', SiLU's and attention's calls (`lora._run`) and
        the frozen layers' dX (`_frozen_dx`, since 2026-12-02 one compiled
        call, where it was `CompiledOps.product`) each the eager call's bits,
        and the adapters and every step's p(target) the CPU's."""
        kinds, got = self.compiled_against_eager(False)
        for k in ("_lora_forward", "_lora_backward", "_norm_backward", "_module_forward", "_silu_forward",
                  "_silu_backward", "_attn_forward", "_attn_backward", "_frozen_dx", "adam_update"):
            self.assertIn(k, kinds)
        self.assertEqual(got, train_tiny("cpu", steps=5, lengths=self.LENGTHS)[:2])

    def test_whole_layers_are_the_per_module_steps(self):
        """The whole-layer path (the default for compiled GPU training): each
        decoder layer one call each way, each the eager call's bits, and the
        adapters and every step's p(target) the CPU's, which runs the
        per-module path: so the layer's backward (its glue written out:
        residuals, the MLP's product, the rotary embedding) is autograd's."""
        kinds, got = self.compiled_against_eager(True)
        self.assertIn("_layer_forward", kinds)
        self.assertIn("_layer_backward", kinds)
        self.assertIn("adam_update", kinds)
        self.assertNotIn("_lora_backward", kinds)
        self.assertEqual(got, train_tiny("cpu", steps=5, lengths=self.LENGTHS)[:2])

    def test_compiled_products_keep_the_clamp(self):
        """A 12-bit gradient at the clamp, 2047 / 2048 times a weight of 1:
        exactly 2047 / 2048, eager and compiled. With symbolic widths (the
        hazard `CompiledOps` guards against) Inductor clamped it at 2046; the
        guard refuses to run without `specialize_int`, and the hazard itself
        is shown, so this test would see it."""
        from y_lang.exact import lora
        x = torch.full((4, 64), 0.25, device="cuda")
        x[:, 0] = 2047 / 2048                       # q8 at 12 bits: s = -11, q = 2047
        w = torch.zeros(8, 64, device="cuda")
        w[:, 0] = 1.0
        want = torch.full((4, 8), 2047 / 2048, device="cuda")
        eager = lora.make_ops("cuda")
        ops = lora.make_ops("cuda", compile=True)
        self.assertTrue(torch.equal(eager.matmul(x, w, grad="a"), want))
        self.assertTrue(torch.equal(ops.matmul(x, w, grad="a"), want))
        torch._dynamo.config.specialize_int = False
        try:
            with self.assertRaises(RuntimeError):
                ops.matmul(x, w, grad="a")
            f = torch.compile(lambda a, b, bits_a, bits_b: lora._checked_product(
                a, b, bits_a, bits_b, ops.mm, False, False, torch.float32, None, None)[0], dynamic=True)
            moved = f(x, w, 12, 8)
        finally:
            torch._dynamo.config.specialize_int = True
        if torch.equal(moved, want):
            self.skipTest("this torch keeps q8's clamp under symbolic widths (the guard is then "
                          "not needed, and harmless)")
        self.assertTrue(torch.equal(moved, torch.full_like(want, 2046 / 2048)))


if __name__ == "__main__":
    unittest.main()
