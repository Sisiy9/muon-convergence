"""Muon / AdamW on a 4-block character GPT. Run with no args for a CUDA check.
Python >=3.10, tested on PyTorch 2.7.1. No auxiliary datasets needed for the check.
The NS polynomial is the classical Taylor iteration, not the tuned Jordan quintic.
"""

import argparse
import csv
import gc
import hashlib
import json
import math
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
DATA_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)
SHA = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
V, D, H, L = 65, 128, 4, 4


def smi():
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return "nvidia-smi unavailable"
    try:
        return subprocess.check_output(
            [
                exe,
                "--query-gpu=name,driver_version,memory.total,memory.free",
                "--format=csv,noheader",
            ],
            timeout=10,
            text=True,
            errors="replace",
        ).strip()
    except (OSError, subprocess.SubprocessError) as e:
        return str(e)


def write_json(file, values):
    file.write_text(json.dumps(values, indent=2, ensure_ascii=False), encoding="utf-8")


def stamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def outdir(label):
    path = ROOT / "outputs" / (label + "_" + stamp())
    path.mkdir(parents=True)
    return path


if __name__ == "__main__":
    print("Python", sys.version.split()[0], sys.executable)
    print("GPU / driver / total / free:", smi())
try:
    import torch
    from torch import nn
    from torch.nn import functional as F
except (ImportError, OSError) as e:
    if __name__ == "__main__":
        print("无法载入 PyTorch。请确认当前 Python 解释器，参阅 README.md。")
        print("Windows 64 位 Python 3.10 的独立环境安装命令")
        print(
            "python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118"
        )
    raise SystemExit(str(e))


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


class Update:
    """The only change is how the 16 hidden matrices are updated. No weight decay."""

    def __init__(self, model, method, args):
        self.method, self.args = method, args
        self.groups = {}
        aux = []
        for name, p in model.named_parameters():
            if method != "adamw" and name.startswith("blocks.") and p.ndim == 2:
                self.groups.setdefault(tuple(p.shape), []).append(p)
            else:
                aux.append(p)
        self.buf = {k: torch.zeros_like(torch.stack(ps)) for k, ps in self.groups.items()}
        self.adam = torch.optim.AdamW(
            aux, lr=args.adam_lr, betas=(0.9, 0.95), weight_decay=0.0, foreach=False
        )

    @torch.no_grad()
    def step(self):
        for k, params in self.groups.items():
            m = self.buf[k]
            m.lerp_(torch.stack([p.grad for p in params]), 1 - self.args.beta)
            updates = polar(m, self.method, self.args.q)
            for p, du in zip(params, updates.unbind(0)):
                p.add_(du, alpha=-self.args.muon_lr)
        self.adam.step()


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
    n = 9 * len(stream) // 10
    return stream[:n], stream[n:]


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def run_one(a, dev, method, seed, train, val, path):
    probe = not a.train
    torch.manual_seed(seed)
    model = GPT(a.context)
    nparam = sum(p.numel() for p in model.parameters())
    init_id = hashlib.sha256(
        b"".join(
            bytes(p.detach().contiguous().view(torch.uint8).flatten().tolist())
            for p in model.parameters()
        )
    ).hexdigest()[:16]
    b, t = a.batch, a.context
    steps = a.steps if a.steps else (300 if a.train else 6)
    gen = torch.Generator().manual_seed(10000 + seed)
    starts = torch.randint(len(train) - t, (steps, b), generator=gen).to(dev)
    starts_val = torch.linspace(0, len(val) - t - 1, steps=64).long().to(dev)
    if dev.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
    model.to(dev)
    update = Update(model, method, a)

    @torch.no_grad()
    def evaluate():
        model.eval()
        result = torch.stack(
            [loss(model, *batch(val, ix, t)) * ix.numel() for ix in starts_val.split(b)]
        ).sum().item() / len(starts_val)
        model.train()
        return result

    rows = []
    elapsed = 0.0
    initial = None
    if not probe:
        rows.append([0, "", evaluate(), 0.0])
    sync(dev)
    tick = time.perf_counter()
    for j in range(steps):
        model.zero_grad(set_to_none=True)
        err = loss(model, *batch(train, starts[j], t))
        if j == 0:
            initial = err.detach()
        err.backward()
        update.step()
        if (j + 1 == steps) or (not probe and (j + 1) % a.every == 0):
            sync(dev)
            elapsed += time.perf_counter() - tick
            tr, vl = err.item(), evaluate()
            if not (math.isfinite(tr) and math.isfinite(vl)):
                raise ArithmeticError("检测到非有限损失，请检查学习率。")
            rows.append([j + 1, tr, vl, elapsed])
            if not probe:
                print(
                    f"{method:>6s} seed={seed}, step={j + 1}, train={tr:.5f}, val={vl:.5f}, {elapsed:.2f} s",
                    flush=True,
                )
            sync(dev)
            tick = time.perf_counter()
    result = dict(
        method=method,
        seed=seed,
        params=nparam,
        initial_weights=init_id,
        steps=steps,
        initial_train_loss=initial.item(),
        last_batch_loss=tr,
        validation_loss=vl,
        training_seconds=round(elapsed, 4),
        tokens=steps * b * t,
    )
    if dev.type == "cuda":
        result.update(
            peak_allocated_MiB=round(torch.cuda.max_memory_allocated(dev) / 2**20, 2),
            peak_reserved_MiB=round(torch.cuda.max_memory_reserved(dev) / 2**20, 2),
            free_after_MiB=round(torch.cuda.mem_get_info(dev)[0] / 2**20, 2),
        )
    with (path / f"{method}_{seed}.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["step", "last_train_batch_before_update", "val_after_update", "train_seconds"]
        )
        w.writerows(rows)
    print("PASS", json.dumps(result, ensure_ascii=False), flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--cpu", action="store_true", help="Explicit CPU run, never used as a silent fallback."
    )
    p.add_argument(
        "--train",
        action="store_true",
        help="Train on Tiny Shakespeare. Default is a synthetic probe.",
    )
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--context", type=int, default=128)
    p.add_argument("--steps", type=int)
    p.add_argument("--every", type=int, default=25)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--seeds", type=int, nargs="+", default=None)
    p.add_argument(
        "--methods",
        nargs="+",
        choices=["adamw", "ns", "svd", "jordan"],
        default=["adamw", "ns", "svd"],
    )
    p.add_argument("--q", type=int, default=5)
    p.add_argument("--beta", type=float, default=0.95)
    p.add_argument("--muon-lr", type=float, default=0.01)
    p.add_argument("--adam-lr", type=float, default=0.001)
    a = p.parse_args()
    if (
        min(a.context, a.batch, a.threads, a.every, a.q, 1 if a.steps is None else a.steps) <= 0
        or not 0 <= a.beta < 1
    ):
        p.error("Invalid positive size or momentum")
    a.seeds = a.seeds or ([11, 23, 37] if a.train else [11])
    torch.set_num_threads(a.threads)
    path = outdir("train" if a.train else "probe")
    info = dict(
        python=sys.version.split()[0],
        torch=torch.__version__,
        cuda_runtime=torch.version.cuda,
        cuda_available=torch.cuda.is_available(),
        nvidia_smi=smi(),
        settings=vars(a),
        dataset="tinyshakespeare" if a.train else "synthetic",
        results=[],
    )
    report = path / "report.json"

    def save():
        write_json(report, info)

    print(
        "PyTorch",
        torch.__version__,
        "CUDA build",
        torch.version.cuda,
        "CUDA available",
        info["cuda_available"],
    )
    print("Report:", report, flush=True)
    save()
    if not a.cpu and not info["cuda_available"]:
        info["status"] = "CUDA_UNAVAILABLE"
        save()
        print("当前环境未识别到 CUDA。请检查上面的 Python 路径、驱动及 PyTorch 版本。")
        return 2
    dev = torch.device("cpu" if a.cpu else "cuda")
    info["device"] = str(dev)
    try:
        if not a.cpu:
            free, total = torch.cuda.mem_get_info()
            info.update(
                gpu=torch.cuda.get_device_name(),
                free_before_MiB=round(free / 2**20, 1),
                total_MiB=round(total / 2**20, 1),
                capability=torch.cuda.get_device_capability(),
            )
            print(info["gpu"], "free/total (MiB)", info["free_before_MiB"], info["total_MiB"])
            save()
        if a.train:
            train, val = corpus()
        else:
            print("显存试跑使用合成字符，只检查运行状态，不比较准确率。")
            train, val = torch.randint(
                V, (2, 65536), generator=torch.Generator().manual_seed(9)
            )
        if a.context >= min(len(train), len(val)):
            raise ValueError("Context too long")
        train, val = train.to(dev), val.to(dev)
        for seed in a.seeds:
            check = set()
            for method in a.methods:
                gc.collect()
                result = run_one(a, dev, method, seed, train, val, path)
                check.add(result["initial_weights"])
                if len(check) > 1:
                    raise ValueError("Different initial weights.")
                info["results"].append(result)
                save()
        info["status"] = "PASS"
        print("全部完成。报告位置", report)
        save()
        return 0
    except Exception as e:
        info["status"] = "FAIL"
        info["error"] = repr(e)
        save()
        if isinstance(e, torch.cuda.OutOfMemoryError):
            print("显存不足，可以在关闭占用显存的程序后加参数 --batch 4 重试。")
        raise


if __name__ == "__main__":
    sys.exit(main())
