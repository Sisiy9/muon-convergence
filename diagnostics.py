"""Double precision checks: spectra, least squares and a stochastic diagonal problem."""

from pathlib import Path
import argparse
import csv
import numpy as np
import torch
from language import polar


def save(path, columns, data):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(columns.split())
        w.writerows(data)


def coefficient(q, r):
    a = (15 / 8) ** q
    return 2 * a / ((a - 1) + np.sqrt((a - 1) ** 2 + 4 * r * a))


def spectra(folder):
    data = []
    for kappa in (1, 10, 100, 1000):
        m = torch.diag(torch.logspace(0, -np.log10(kappa), 32))
        for name in ("ns", "jordan"):
            for q in range(21):
                o = polar(m, name, q)
                gap = float(torch.linalg.matrix_norm(o - torch.eye(32), ord=2))
                align = float((m * o).sum() / m.trace())
                c = coefficient(q, 32)
                if name == "ns":
                    assert align + 1e-12 >= c
                data.append(
                    [kappa, name, q, gap, align, float(o.norm()), float(o.abs().max()), c]
                )
    save(
        folder / "spectra.csv",
        "kappa method q op_error alignment frobenius largest_sv bound_Taylor",
        data,
    )


def quadratic(folder):
    torch.manual_seed(2026)
    n = 32
    diag = torch.logspace(0, -1, n)[:, None]
    target = torch.randn(n, n) / np.sqrt(n)
    f0 = float(0.5 * (diag * target).square().sum())
    data = []
    for q in [0, 1, 2, 3, 5, 10, 20, -1]:
        for drop in (0, 1):
            w, m = torch.zeros_like(target), torch.zeros_like(target)
            for step in range(601):
                delta = w - target
                g = diag.square() * delta
                f = float(0.5 * (diag * delta).square().sum())
                data.append(
                    [
                        "svd" if q < 0 else "ns",
                        q,
                        drop,
                        step,
                        f / f0,
                        float(g.norm()),
                        float(delta.norm() / target.norm()),
                    ]
                )
                if step < 600:
                    m.lerp_(g, 0.1)
                    o = polar(m, "svd" if q < 0 else "ns", q)
                    w.add_(o, alpha=-0.004 if drop and step >= 150 else -0.04)
    save(
        folder / "quadratic.csv",
        "method q drop step relative_loss grad_F relative_param_error",
        data,
    )


def stochastic(folder):
    # All matrices are diagonal. Run 64 independent trajectories for each horizon.
    records = []
    r = 8
    nrep = 64
    for T in [64, 128, 256, 512, 1024, 2048, 4096, 8192]:
        rng = np.random.default_rng(2026 + T)
        alpha = T ** (-0.5)
        eta = 0.5 * T ** (-0.75)
        w = np.full((3, nrep, r), 1 / np.sqrt(r))
        m = np.zeros_like(w)
        sums = np.zeros((3, nrep))
        for _ in range(T):
            sums += np.abs(w).sum(axis=-1)
            g = w + rng.standard_normal((1, nrep, r)) / np.sqrt(r)
            m += alpha * (g - m)
            z = m[:2] / np.maximum(np.linalg.norm(m[:2], axis=-1, keepdims=True), 1e-300)
            for j in range(5):
                v = z if j == 0 else z[1:]
                v *= 15 / 8 + v**2 * (-5 / 4 + 3 / 8 * v**2)
            w[:2] -= eta * z
            w[2] -= eta * np.sign(m[2])
        for k, label in enumerate(["ns1", "ns5", "svd"]):
            c = 1.0 if k == 2 else coefficient([1, 5][k], r)
            e = (
                (1 - alpha) / (alpha * T)
                + (1 - alpha) * eta * np.sqrt(r) / alpha
                + np.sqrt(alpha / (2 - alpha))
            )
            rhs = (0.5 / (eta * T) + r * eta / 2 + (1 + c) * np.sqrt(r) * e) / c
            for rep in range(nrep):
                records.append([T, label, rep, sums[k, rep] / T, rhs, eta, alpha])
    save(
        folder / "stochastic.csv",
        "T method repeat average_nuclear_gradient bound eta alpha",
        records,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "new")
    folder = p.parse_args().out
    folder.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    spectra(folder)
    quadratic(folder)
    stochastic(folder)
    print("Wrote diagnostic CSVs in", folder)
