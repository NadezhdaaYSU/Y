"""The float twin of the exact LoRA fine-tune (`exact_lora_2026-11-22`).

The same task, held-out set, batches, adapter placement and initial values,
scale, loss, Adam settings, steps and evaluation as `tools/exact_lora_sft.py`
with `--steps 400 --eval-every 20` (the H100 record), on the stock
Hugging Face model in float arithmetic, so the two runs differ only in the
arithmetic: what the exact rule costs the fine-tune in accuracy.

    python3 float_twin.py --dtype float32 --record float32.json
    python3 float_twin.py --dtype bf16 --record bf16.json

`--dtype float32`: weights, activations and adapters in float32, TF32 off.
`--dtype bf16`: the usual mixed precision recipe: frozen weights in
bfloat16, adapters and Adam in float32, the forward under bf16 autocast,
the loss from float32 logits.

It imports no Y code: `y_lang.exact` patches transformers' attention when
it converts a model, and the twin must be the stock model. The adapters'
initial values are drawn as `lora.attach` draws them (one generator, seeded,
float64, uniform in +-1/sqrt(K), the modules in attach's order) and checked
against the exact record's digest of them before training starts.
"""

import argparse
import hashlib
import json
import math
import os
import platform
import re
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "tools"))
import exact_lora_sft as S  # noqa: E402  (the task, batches, prompts; no Y imports at module level)

EXACT_RECORD = os.path.join(REPO, "docs", "benchmarks", "exact_lora_2026-11-22", "h100", "h100_sft400.json")
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"

# The exact model merges q, k and v into one qkv_proj (rows q, k, v), so its
# adapter on them is one A and one B of q + k + v rows. In attach's order
# within a layer: o_proj, qkv_proj, gate_proj, up_proj, down_proj.
ORDER = ("self_attn.o_proj", "self_attn.qkv_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")


def digest(params):
    """lora.digest: sha256 over the sorted names and float64 bytes."""
    h = hashlib.sha256()
    for k in sorted(params):
        h.update(k.encode())
        h.update(params[k].detach().cpu().to(torch.float64).contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


def exact_init(cfg, r, seed):
    """{name: (A float64 [r][K], B zeros float64 [N][r])} as lora.attach makes them."""
    H, I = cfg.hidden_size, cfg.intermediate_size
    hd = H // cfg.num_attention_heads
    kv = cfg.num_key_value_heads * hd
    shapes = {"self_attn.o_proj": (H, H), "self_attn.qkv_proj": (H, H + 2 * kv),
              "mlp.gate_proj": (H, I), "mlp.up_proj": (H, I), "mlp.down_proj": (I, H)}
    gen = torch.Generator().manual_seed(seed)
    out = {}
    for layer in range(cfg.num_hidden_layers):
        for name in ORDER:
            K, N = shapes[name]
            A = (torch.rand(r, K, generator=gen, dtype=torch.float64) * 2 - 1) * (1.0 / math.sqrt(K))
            out[f"model.layers.{layer}.{name}"] = (A, torch.zeros(N, r, dtype=torch.float64))
    return out


class LoRA(torch.nn.Module):
    """base(x) + scale * (x A^T) B[rows]^T; q, k and v share one A and one B."""

    def __init__(self, base, A, B, rows, scale):
        super().__init__()
        self.base, self.A, self.B, self.rows, self.scale = base, A, B, rows, scale

    def forward(self, x):
        u = F.linear(x, self.A)
        return self.base(x) + self.scale * F.linear(u, self.B[self.rows[0]:self.rows[1]])


def attach(model, init, scale, device):
    params = {}
    cfg = model.config
    hd = cfg.hidden_size // cfg.num_attention_heads
    q, kv = cfg.num_attention_heads * hd, cfg.num_key_value_heads * hd
    for path, (A64, B64) in init.items():
        A = torch.nn.Parameter(A64.to(device, torch.float32))
        B = torch.nn.Parameter(B64.to(device, torch.float32))
        params[path + ".A"], params[path + ".B"] = A, B
        parent = model.get_submodule(path.rsplit(".", 1)[0])
        name = path.rsplit(".", 1)[1]
        if name == "qkv_proj":
            for proj, rows in (("q_proj", (0, q)), ("k_proj", (q, q + kv)), ("v_proj", (q + kv, q + 2 * kv))):
                setattr(parent, proj, LoRA(getattr(parent, proj), A, B, rows, scale))
        else:
            base = getattr(parent, name)
            setattr(parent, name, LoRA(base, A, B, (0, base.out_features), scale))
    return params


def greedy(model, input_ids, attention_mask, new):
    """y_lang.exact.greedy's loop (argmax of the float32 last logits, no
    logits processor, exactly `new` tokens), over transformers' DynamicCache."""
    from transformers import DynamicCache
    cache = DynamicCache(config=model.config)
    pos = attention_mask.long().cumsum(-1) - 1
    pos = pos.masked_fill(attention_mask == 0, 0)
    out = model(input_ids=input_ids, attention_mask=attention_mask, position_ids=pos,
                past_key_values=cache, use_cache=True, logits_to_keep=1, return_dict=True)
    tok = out.logits[:, -1].to(torch.float32).argmax(-1)
    toks = [tok]
    pos = pos[:, -1:]
    ones = attention_mask.new_ones((attention_mask.shape[0], 1))
    for _ in range(new - 1):
        pos = pos + 1
        attention_mask = torch.cat([attention_mask, ones], dim=-1)
        out = model(input_ids=tok[:, None], attention_mask=attention_mask, position_ids=pos,
                    past_key_values=cache, use_cache=True, logits_to_keep=1, return_dict=True)
        tok = out.logits[:, -1].to(torch.float32).argmax(-1)
        toks.append(tok)
    return torch.stack(toks, dim=1)


@torch.no_grad()
def evaluate(model, tok, test, device, autocast, batch=100, new=6):
    """S.evaluate's procedure and scoring, without the exact checks."""
    end = S.end_of_turn(tok)
    right = clean = 0
    h = hashlib.sha256()
    for i in range(0, len(test), batch):
        part = test[i:i + batch]
        seqs = [S.prompt_ids(tok, a, b) for a, b in part]
        T = max(len(s) for s in seqs)
        ids = torch.tensor([[0] * (T - len(s)) + s for s in seqs], device=device)
        am = torch.tensor([[0] * (T - len(s)) + [1] * len(s) for s in seqs], device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
            out = greedy(model, ids, am, new).cpu()
        h.update(out.to(torch.int64).numpy().tobytes())
        for (a, b), row in zip(part, out.tolist()):
            text = tok.decode(row, skip_special_tokens=True).strip()
            m = re.match(r"\d+", text)
            ok = bool(m) and m.group() == str(a * b)
            right += ok
            digits = S.ids(tok, str(a * b))
            clean += ok and row[:len(digits) + 1] == digits + [end]
    n = len(test)
    return {"right": right, "clean": clean, "n": n, "acc": right / n, "clean_acc": clean / n,
            "tokens": h.hexdigest()[:16]}


def loss_of(model, ids, labels, autocast):
    """Mean cross-entropy over the labelled tokens (labels[t + 1] predicted
    at t, -100 ignored), the head applied at those positions only, as
    lora.SFT does."""
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
        hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state
        B, T, Hd = hidden.shape
        nxt = labels[:, 1:]
        keep = nxt != -100
        pos = (torch.arange(T - 1, device=ids.device).expand(B, -1)
               + torch.arange(B, device=ids.device)[:, None] * T)[keep]
        logits = model.lm_head(hidden.reshape(-1, Hd).index_select(0, pos))
    return F.cross_entropy(logits.float(), nxt[keep])


def cpu_name():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", choices=("float32", "bf16"), required=True)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--eval-batch", type=int, default=100)
    ap.add_argument("--record", required=True)
    ap.add_argument("--device", default="cuda", help="cpu: a smoke test of the script only")
    ap.add_argument("--eval", type=int, default=S.HELD_OUT, help="held-out problems evaluated")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = args.device
    autocast = args.dtype == "bf16"
    if autocast and device != "cuda":
        raise SystemExit("bf16 autocast here is CUDA's")
    wdtype = torch.bfloat16 if autocast else torch.float32
    tok = AutoTokenizer.from_pretrained(S.MODEL, revision=REVISION)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(S.MODEL, revision=REVISION, dtype=wdtype).to(device)
    model.eval()  # no dropout (Qwen2's attention dropout is 0 anyway)
    for p in model.parameters():
        p.requires_grad_(False)

    exact = json.load(open(EXACT_RECORD))
    init = exact_init(model.config, args.r, args.seed)
    d = digest({k + s: t for k, (A, B) in init.items() for s, t in ((".A", A), (".B", B))})
    if d != exact["init"]:
        raise SystemExit(f"initial adapters {d} are not the exact record's {exact['init']}")
    params = attach(model, init, args.alpha / args.r, device)
    n_params = sum(p.numel() for p in params.values())
    opt = torch.optim.Adam(list(params.values()), lr=args.lr, betas=(0.9, 0.999), eps=1e-8)

    train, test = S.pairs()
    test = test[:args.eval]
    rec = {"config": vars(args), "init": d, "adapter_weights": n_params, "revision": REVISION,
           "machine": {"python": platform.python_version(), "torch": torch.__version__,
                       "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
                       "cuda": torch.version.cuda, "cpu": cpu_name(),
                       "threads": torch.get_num_threads(),
                       "transformers": __import__("transformers").__version__},
           "steps": [], "evals": {}}

    def do_eval(step):
        t0 = time.time()
        e = evaluate(model, tok, test, device, autocast, batch=args.eval_batch)
        e["seconds"] = round(time.time() - t0, 2)
        rec["evals"][str(step)] = e
        x = exact["evals"].get(str(step))
        vs = f" (exact {x['right']})" if x else ""
        print(f"eval @{step}: {e['right']}/{e['n']} right, {e['clean']} clean{vs} ({e['seconds']} s)", flush=True)

    do_eval(0)
    times = []
    for step in range(1, args.steps + 1):
        ids, labels = S.make_batch(tok, train, step, args.batch, args.seed)
        ids, labels = ids.to(device), labels.to(device)
        sync(device)
        t0 = time.time()
        loss = loss_of(model, ids, labels, autocast)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        sync(device)
        times.append(time.time() - t0)
        rec["steps"].append({"step": step, "nll": loss.item(), "n": int((labels[:, 1:] != -100).sum())})
        if step % 10 == 0 or step == args.steps:
            ex = exact["steps"][step - 1]["nll"]
            print(f"step {step}: nll {loss.item():.4f} (exact {ex:.4f}) {times[-1]:.3f} s", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            do_eval(step)
    rec["seconds_per_step"] = sum(times[3:]) / max(len(times) - 3, 1)
    rec["final_digest"] = digest({k: t for k, t in params.items()})
    with open(args.record, "w") as f:
        json.dump(rec, f, indent=1)


if __name__ == "__main__":
    main()
