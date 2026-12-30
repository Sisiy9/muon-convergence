"""Replay NS-5 and branch from identical pre-update states. No branch is used for training."""

import argparse
import csv
from pathlib import Path

import torch
from language import GPT, Step, batch, corpus, loss, polar

ROOT = Path(__file__).resolve().parent


@torch.no_grad()
def branch(model, update, xy, fresh):
    # Hold all auxiliary parameters fixed and omit weight decay in the trial steps.
    groups = []
    before = loss(model, *xy).item()
    before_fresh = loss(model, *fresh).item()
    for k, ps in update.groups.items():
        grad = torch.stack([p.grad for p in ps])
        m = update.buf[k].clone().lerp_(grad, 0.05)
        sv = polar(m, "svd")
        ns = polar(m, "ns", 5)

        def size(x):
            return torch.linalg.vector_norm(x, dim=(-2, -1), keepdim=True)

        matched = ns * (size(sv) / size(ns).clamp_min(1e-15))
        groups.append((ps, torch.stack(ps), grad, m, dict(ns=ns, matched=matched, svd=sv)))
    try:
        for name in ("ns", "matched", "svd"):
            norm2 = linear = moment = 0.0
            for ps, values, g, m, dirs in groups:
                d = dirs[name]
                norm2 += float(d.square().sum())
                linear += 0.01 * float((g * d).sum())
                moment += float((m * d).sum())
                for p, w, z in zip(ps, values, d):
                    p.copy_(w).add_(z, alpha=-0.01)
            yield [
                name,
                0.01 * norm2**0.5,
                linear,
                moment,
                before - loss(model, *xy).item(),
                before_fresh - loss(model, *fresh).item(),
            ]
    finally:
        for ps, values, _, _, _ in groups:
            for p, w in zip(ps, values):
                p.copy_(w)


def run(seed, folder):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    tr, valid, _ = corpus()
    model = GPT()
    opt = Step(model, "ns", 0.01)
    gen = torch.Generator().manual_seed(10000 + seed)
    ix = torch.randint(len(tr) - 128, (2000, 8), generator=gen)
    newgen = torch.Generator().manual_seed(30000 + seed)
    extra = torch.randint(len(tr) - 128, (20, 8), generator=newgen)
    ref = folder / f"ns_{seed}.csv"
    if not ref.exists():
        raise FileNotFoundError("Run language.py first in the same output directory.")
    with ref.open(encoding="utf8") as f:
        logs = list(csv.DictReader(f))
    vals = torch.linspace(0, len(valid) - 129, steps=64).long()
    with (folder / f"branch_{seed}.csv").open("w", encoding="utf8", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(
            [
                "step",
                "method",
                "length",
                "linear_decrease",
                "moment_inner",
                "same_batch_decrease",
                "fresh_batch_decrease",
            ]
        )
        for i, starts in enumerate(ix):
            xy = batch(tr, starts, 128)
            model.zero_grad(set_to_none=True)
            loss(model, *xy).backward()
            check = (i + 1) % 100 == 0
            if check:
                fresh = batch(tr, extra[i // 100], 128)
                for row in branch(model, opt, xy, fresh):
                    wr.writerow([i + 1, *row])
                f.flush()
            opt.step((i + 1) % 50 == 0)
            if check:
                with torch.no_grad():
                    model.eval()
                    vl = (
                        sum(loss(model, *batch(valid, s, 128)).item() for s in vals.split(8))
                        / 8
                    )
                    model.train()
                    err = abs(vl - float(logs[(i + 1) // 50]["valid_ce"]))
                    print(seed, i + 1, vl, "validation difference", err, flush=True)
                    if err > 1e-5:
                        raise ValueError(
                            "Replay drifted. Check the original CPU PyTorch version or regenerate reference data."
                        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, nargs="+", default=[11, 23, 37])
    p.add_argument("--out", type=Path, default=ROOT / "new" / "language")
    a = p.parse_args()
    for seed in a.seeds:
        run(seed, a.out)
