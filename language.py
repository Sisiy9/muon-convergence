"""Paired character language model experiment. Single-threaded CPU, PyTorch 2.7.1."""

import argparse
import csv
import hashlib
import json
import math
import time
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
DATA_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)
SHA = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
V, D, H, L = 65, 64, 4, 3


import torch
from torch import nn
from torch.nn import functional as F


def polar(x, method, q=5):
    """Partial isometry at numerical rank, or q Taylor NS steps. Works on batches."""
    if method == "svd":
        u, s, vh = torch.linalg.svd(x, full_matrices=False)
        cutoff = max(x.shape[-2:]) * torch.finfo(x.dtype).eps * s[..., :1]
        return (u * (s > cutoff).to(x.dtype).unsqueeze(-2)) @ vh
    trans = x.shape[-2] > x.shape[-1]
    z = x.mT if trans else x
    z = z / torch.linalg.vector_norm(z, dim=(-2, -1), keepdim=True).clamp_min(
        torch.finfo(x.dtype).tiny
    )
    if method == "ns":
        a, b, c = 15 / 8, -5 / 4, 3 / 8
    elif method == "jordan":
        a, b, c = 3.4445, -4.7750, 2.0315
    else:
        raise ValueError(method)
    for _ in range(q):
        g = z @ z.mT
        z = a * z + (b * g + c * (g @ g)) @ z
    return z.mT if trans else z


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.qkv, self.proj = nn.Linear(D, 3 * D, bias=False), nn.Linear(D, D, bias=False)
        self.up, self.down = nn.Linear(D, 4 * D, bias=False), nn.Linear(4 * D, D, bias=False)

    def forward(self, x):
        n, t, _ = x.shape
        q, k, v = (
            self.qkv(self.ln1(x)).reshape(n, t, 3, H, D // H).permute(2, 0, 3, 1, 4).unbind(0)
        )
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(y.transpose(1, 2).reshape(n, t, D))
        return x + self.down(F.gelu(self.up(self.ln2(x))))


class GPT(nn.Module):
    def __init__(self, context=128):
        super().__init__()
        self.token, self.pos = nn.Embedding(V, D), nn.Embedding(context, D)
        self.blocks = nn.Sequential(*[Block() for _ in range(L)])
        self.ln, self.head = nn.LayerNorm(D), nn.Linear(D, V, bias=False)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)

    def forward(self, x):
        h = self.token(x) + self.pos(torch.arange(x.size(1), device=x.device))
        return self.head(self.ln(self.blocks(h)))


def loss(model, x, y):
    return F.cross_entropy(model(x).flatten(0, 1), y.flatten())


def batch(data, starts, ctx):
    idx = starts[:, None] + torch.arange(ctx + 1, device=data.device)
    s = data[idx]
    return s[:, :-1], s[:, 1:]


def corpus():
    path = ROOT / "input.txt"
    raw = path.read_bytes() if path.exists() else urlopen(DATA_URL, timeout=45).read()
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("数据校验失败，请从原始地址下载原文件，不要转换行尾。" + DATA_URL)
    if not path.exists():
        path.write_bytes(raw)
    text = raw.decode("utf-8")
    vocab = {x: i for i, x in enumerate(sorted(set(text)))}
    assert len(vocab) == V
    stream = torch.tensor([vocab[x] for x in text], dtype=torch.long)
    return (
        stream[: 4 * len(stream) // 5],
        stream[4 * len(stream) // 5 : 9 * len(stream) // 10],
        stream[9 * len(stream) // 10 :],
    )


class Step:
    def __init__(self, model, method, lr):
        self.method = method
        self.groups = {}
        self.lr = lr
        aux = []
        for name, p in model.named_parameters():
            if name.startswith("blocks.") and p.ndim == 2:
                self.groups.setdefault(tuple(p.shape), []).append(p)
            else:
                aux.append(p)
        self.buf = {k: torch.zeros_like(torch.stack(ps)) for k, ps in self.groups.items()}
        if method == "adamw":
            aux += [p for ps in self.groups.values() for p in ps]
        # Equal multiplicative shrinkage is applied explicitly below, before the additive step.
        self.adam = torch.optim.AdamW(
            aux, lr=0.001, betas=(0.9, 0.95), weight_decay=0.0, foreach=False
        )

    @torch.no_grad()
    def step(self, record):
        total = 0.0
        for k, ps in self.groups.items():
            for p in ps:
                p.mul_(1.0 - 1e-5)
            if self.method == "adamw":
                continue
            m = self.buf[k]
            m.lerp_(torch.stack([p.grad for p in ps]), 0.05)
            out = polar(m, "svd" if self.method == "svd" else "ns", 5)
            if self.method == "scaled":
                lengths = torch.linalg.vector_norm(out, dim=(-2, -1), keepdim=True)
                out = out * (math.sqrt(min(k)) / lengths.clamp_min(1e-15))
            if record:
                total += float(out.square().sum())
            for p, z in zip(ps, out.unbind(0)):
                p.add_(z, alpha=-self.lr)
        self.adam.step()
        return self.lr * math.sqrt(total) if record and self.method != "adamw" else ""


def train(seed, method, steps, outdir, lr=0.01):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    tr, valid, test = corpus()
    model = GPT()
    B, C = 8, 128
    update = Step(model, method, lr)
    gen = torch.Generator().manual_seed(10000 + seed)
    train_ix = torch.randint(len(tr) - C, (steps, B), generator=gen)
    val_ix = torch.linspace(0, len(valid) - C - 1, steps=64).long()
    test_ix = torch.arange(0, len(test) - C, C)
    tag = f"{method}_{seed}"
    outdir.mkdir(exist_ok=True, parents=True)

    def digest(x):
        return hashlib.sha256(x.detach().numpy().tobytes()).hexdigest()

    init = digest(torch.cat([p.detach().flatten() for p in model.parameters()]))
    meta = dict(
        model_params=sum(p.numel() for p in model.parameters()),
        seed=seed,
        method=method,
        n_train=len(tr),
        n_val=len(valid),
        n_test=len(test),
        test_targets=len(test_ix) * C,
        steps=steps,
        batch=B,
        context=C,
        adam_lr=0.001,
        muon_lr=lr,
        hidden_shrink=1e-5,
        torch_version=str(torch.__version__),
        initial_model=init,
        batch_indices=digest(train_ix),
    )
    print(tag, meta, flush=True)

    @torch.no_grad()
    def eval_loss(data, ix):
        model.eval()
        y = (
            sum(loss(model, *batch(data, x, C)).item() * x.numel() for x in ix.split(B))
            / ix.numel()
        )
        model.train()
        return y

    elapsed = 0.0
    with (outdir / (tag + ".csv")).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["step", "mean_train_ce", "valid_ce", "hidden_step_length", "cpu_train_s"])
        w.writerow([0, "", eval_loss(valid, val_ix), "", 0])
        chunk = []
        tick = time.process_time()
        for i in range(steps):
            model.zero_grad(set_to_none=True)
            err = loss(model, *batch(tr, train_ix[i], C))
            err.backward()
            log = (i + 1) % 50 == 0 or i + 1 == steps
            length = update.step(log)
            chunk.append(err.item())
            if log:
                elapsed += time.process_time() - tick
                vl = eval_loss(valid, val_ix)
                assert math.isfinite(vl + sum(chunk))
                row = [i + 1, sum(chunk) / len(chunk), vl, length, elapsed]
                w.writerow(row)
                f.flush()
                print(tag, row, flush=True)
                chunk = []
                tick = time.process_time()
    meta.update(test_ce=eval_loss(test, test_ix), cpu_train_s=elapsed)
    (outdir / (tag + ".json")).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("DONE", tag, meta["test_ce"], flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--seeds", type=int, nargs="+", default=[11, 23, 37])
    a.add_argument(
        "--methods",
        nargs="+",
        choices=["adamw", "ns", "scaled", "svd"],
        default=["adamw", "ns", "scaled", "svd"],
    )
    a.add_argument("--steps", type=int, default=2000)
    a.add_argument("--lr", type=float, default=0.01)
    a.add_argument("--out", type=Path, default=ROOT / "new" / "language")
    opt = a.parse_args()
    for seed in opt.seeds:
        for method in opt.methods:
            train(seed, method, opt.steps, opt.out, opt.lr)
