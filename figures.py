"""Rebuild the six vector plots for the Muon paper from its CSV files."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import fontManager
from matplotlib.ticker import LogLocator, NullFormatter

root = Path(__file__).resolve().parent
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--data", type=Path, default=root / "results")
p.add_argument("--out", type=Path, default=root / "figures")
p.add_argument("--only-matrices", action="store_true")
a = p.parse_args()
a.out.mkdir(exist_ok=True, parents=True)
ink, teal, navy, brick, gold, gray = (
    "#000000",
    "#00796e",
    "#265693",
    "#c24b25",
    "#8b5a1c",
    "#506273",
)
pal = [navy, teal, brick, "#755395"]
font = next(
    (
        x
        for x in (
            "Noto Sans CJK JP",
            "Noto Sans CJK SC",
            "Microsoft YaHei",
            "SimHei",
            "PingFang SC",
            "Source Han Sans CN",
        )
        if x in {f.name for f in fontManager.ttflist}
    ),
    "DejaVu Sans",
)
plt.rcParams.update(
    {
        "font.family": [font, "DejaVu Sans"],
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#777777",
        "axes.linewidth": 0.65,
        "axes.titlecolor": ink,
        "axes.labelcolor": ink,
        "text.color": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "legend.frameon": False,
        "legend.labelcolor": ink,
        "axes.axisbelow": True,
        "axes.unicode_minus": False,
        "pdf.fonttype": 3,
        "legend.fontsize": 8.3,
        "legend.borderaxespad": 0.3,
        "legend.labelspacing": 0.23,
        "lines.linewidth": 1.65,
        "lines.markersize": 3.9,
        "legend.handlelength": 2.1,
        "legend.handletextpad": 0.45,
        "axes.titlepad": 9,
        "axes.labelpad": 3,
    }
)


def rows(name):
    with (a.data / (name + ".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def fig2(title1, title2, h=2.93):
    fig, axes = plt.subplots(1, 2, figsize=(7.65, h))
    fig.subplots_adjust(left=0.087, bottom=0.19, right=0.967, top=0.841, wspace=0.34)
    for ax, t in zip(axes, (title1, title2)):
        ax.grid(axis="y", color="#e2e2e2", lw=0.6)
        ax.tick_params(length=2.5, pad=3, labelsize=8.5)
        ax.set_title(t, loc="left", size=10.7)
    return fig, axes


def finish(fig, name):
    fig.savefig(a.out / (name + ".pdf"), bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)


def spec():
    data = rows("spectra")
    f, (x, y) = fig2("（a）极因子的谱范数误差", "（b）线性下降量的保留比例")
    for k, c, mark in zip([10, 100, 1000], pal, "os^"):
        r = [
            v
            for v in data
            if int(v["kappa"]) == k and v["method"] == "ns" and int(v["q"]) <= 14
        ]
        q = [int(v["q"]) for v in r]
        for ax, field in ((x, "op_error"), (y, "alignment")):
            ax.plot(
                q,
                [float(v[field]) for v in r],
                marker=mark,
                ms=3,
                color=c,
                label=r"$\kappa=$" + str(k),
            )
    y.plot(
        q,
        [float(v["bound_Taylor"]) for v in r],
        color=ink,
        ls="--",
        lw=1.3,
        label=r"下界 $c_{q,32}$",
    )
    for ax in (x, y):
        ax.set(
            xlim=(-0.2, 14.2),
            ylim=(-0.025, 1.04),
            xticks=range(0, 15, 2),
            xlabel="内层迭代次数 $q$",
        )
        ax.axvline(5, ls=":", lw=1, color=gray)
    x.set_ylabel("极因子误差（谱范数）")
    x.legend(loc="lower left")
    y.set_ylabel(r"内积比 $\rho_q$")
    y.legend(loc="lower right")
    finish(f, "spectra")


def quad():
    D = rows("quadratic")
    f, (x, y) = fig2("（a）外层步长固定为 0.04", "（b）第 150 步后步长降至 0.004")
    for drop, ax in enumerate([x, y]):
        for q, col, label in [(1, navy, "NS-1"), (5, teal, "NS-5"), (-1, brick, "SVD")]:
            r = [v for v in D if int(v["drop"]) == drop and int(v["q"]) == q]
            ax.semilogy(
                [int(v["step"]) for v in r],
                [float(v["relative_loss"]) for v in r],
                color=col,
                lw=1.0,
                label=label,
            )
        ax.axvline(150, ls="--", color=gray, lw=0.85)
        ax.set(
            xlim=(0, 600),
            ylim=(2e-7, 1.5),
            xticks=np.arange(0, 601, 150),
            xlabel="外层更新次数",
            ylabel="相对目标值 $f_t/f_0$",
        )
        ax.yaxis.set_major_locator(LogLocator(base=10, numticks=8))
        ax.legend(
            loc="upper right", ncols=3, columnspacing=0.75, handlelength=1.15, fontsize=8
        )
    finish(f, "quadratic")


def stochastic():
    D = rows("stochastic")
    Ts = 2 ** np.arange(6, 14)
    f, (x, y) = fig2("（a）梯度核范数的时间平均值", "（b）按 $T^{1/4}$ 缩放的平均值")
    for name, col, label, marker in [
        ("ns1", navy, "NS-1", "o"),
        ("ns5", teal, "NS-5", "s"),
        ("svd", brick, "SVD", "^"),
    ]:
        z = np.array(
            [float(v["average_nuclear_gradient"]) for v in D if v["method"] == name]
        ).reshape(-1, 64)
        av = z.mean(1)
        print(name, "slope", np.polyfit(np.log(Ts), np.log(av), 1)[0])
        x.plot(
            Ts,
            av,
            marker=marker,
            label=label,
            color=col,
            ms=4.4,
            mfc="white" if name != "svd" else col,
        )
        y.plot(
            Ts,
            av * Ts**0.25,
            marker=marker,
            label=label,
            color=col,
            mfc="white" if name != "svd" else col,
        )
    x.plot(Ts, 3.4 * Ts ** (-0.25), ls="--", lw=1.2, color=gray, label=r"$3.4T^{-1/4}$")
    for ax in (x, y):
        ax.set_xscale("log", base=2)
        ax.set(xticks=Ts[[0, 2, 4, 6, 7]], xlabel="总迭代步数 $T$")
        ax.set_xticklabels(("64", "256", "1024", "4096", "8192"))
    x.set_yscale("log")
    x.set_yticks(
        [0.3, 0.4, 0.5, 0.7, 1, 1.25], labels=["0.3", "0.4", "0.5", "0.7", "1.0", "1.25"]
    )
    x.yaxis.set_minor_formatter(NullFormatter())
    x.set_ylabel("平均梯度核范数")
    y.set_ylabel("缩放后的平均值")
    x.legend(loc="lower left", fontsize=7.8)
    y.set_ylim(2.56, 3.2)
    y.legend(loc="lower right", ncols=3, columnspacing=0.85, handlelength=1.45)
    finish(f, "stochastic")


def gpt():
    keys = ["adamw", "ns", "scaled", "svd"]
    names = ["AdamW", "NS-5", "NS-5 等长", "SVD"]
    seeds = [11, 23, 37]
    metrics = {}
    times = np.arange(0, 2001, 50)
    f, (x, y) = fig2("（a）训练交叉熵，每 50 步取均值", "（b）固定窗口上的验证交叉熵", 3.1)
    g, (z, u) = fig2("（a）12 个权重矩阵的联合更新长度", "（b）各随机种子的测试交叉熵", 3.1)
    for j, (k, name, c) in enumerate(zip(keys, names, pal)):
        ds = [rows(f"language/{k}_{seed}") for seed in seeds]
        info = [
            json.loads((a.data / f"language/{k}_{seed}.json").read_text()) for seed in seeds
        ]
        assert all([int(v["step"]) for v in d] == times.tolist() for d in ds)
        metrics[k] = info
        for ax, key in [(x, "mean_train_ce"), (y, "valid_ce"), (z, "hidden_step_length")]:
            if k == "adamw" and ax is z:
                continue
            val = np.array([[float(v[key]) for v in d[1:]] for d in ds])
            mean = val.mean(0)
            sd = val.std(0, ddof=1)
            ax.plot(
                times[1:],
                mean,
                label=name,
                color=c,
                ls=["-", "-", "--", "-."][j],
                marker="os^D"[j],
                markevery=(j, 7),
                ms=3.3,
                lw=1.4,
            )
            ax.fill_between(times[1:], mean - sd, mean + sd, color=c, alpha=0.09, lw=0)
            print(
                k,
                key,
                "mean",
                mean.mean(),
                "points",
                mean[[0, 5, 9, 19, 29, -1]],
                "last_sd",
                sd[-1],
            )
        ce = np.array([v["test_ce"] for v in info])
        print(
            k,
            "test",
            ce,
            ce.mean(),
            ce.std(ddof=1),
            "PPL",
            np.exp(ce.mean()),
            "CPU",
            np.array([v["cpu_train_s"] for v in info]),
        )
        u.scatter(
            np.arange(3) + (j - 1.5) * 0.13,
            ce,
            color=c,
            marker="os^D"[j],
            s=30,
            label=name,
            zorder=4,
        )
    for j in range(3):
        for field in ["initial_model", "batch_indices"]:
            assert len({metrics[k][j][field] for k in keys}) == 1
    for ax in [x, y, z]:
        ax.set(xlim=(0, 2040), xticks=[0, 500, 1000, 1500, 2000], xlabel="参数更新次数")
        if ax is not z:
            ax.set_ylabel("交叉熵（nat / 字符）")
            ax.legend(loc="upper right", ncols=2, columnspacing=0.85, fontsize=8)
    z.set_ylabel("更新的 Frobenius 范数")
    z.legend(loc="lower right", ncols=3, fontsize=7.4, columnspacing=0.8, handlelength=1.4)
    z.set_ylim(bottom=z.get_ylim()[0] - 0.035, top=0.295)
    u.set(
        xticks=np.arange(3),
        xlim=(-0.47, 2.47),
        xlabel="随机种子",
        ylabel="交叉熵（nat / 字符）",
    )
    u.set_xticklabels(seeds)
    u.margins(y=0.10)
    lo, hi = u.get_ylim()
    u.set_ylim(lo, hi + (hi - lo) * 0.35)
    u.legend(loc="upper center", ncols=2, fontsize=7.9, columnspacing=1.4)
    finish(f, "language")
    finish(g, "steps")


def matched_steps():
    fig, axs = fig2("（a）用于计算梯度的批次", "（b）独立抽取的训练批次", 2.77)
    for ax, metric in zip(axs, ("same_batch_decrease", "fresh_batch_decrease")):
        ax.axhline(0, color=ink, lw=0.9)
        for seed, color, marker in zip((11, 23, 37), pal, "os^"):
            entries = rows(f"language/branch_{seed}")
            pair = [
                [float(r[metric]) for r in entries if r["method"] == m]
                for m in ["svd", "matched"]
            ]
            d = 1000 * (np.array(pair[0]) - np.array(pair[1]))
            steps = np.arange(100, 2001, 100)
            ax.scatter(
                steps,
                d,
                marker=marker,
                s=17,
                color=color,
                alpha=0.9,
                edgecolors="white",
                linewidths=0.35,
                label=str(seed),
                zorder=3,
            )
        ax.set(
            xlim=(0, 2100),
            ylim=(-10, 12),
            xticks=[100, 500, 1000, 1500, 2000],
            yticks=[-10, -5, 0, 5, 10],
            xlabel="NS-5 训练步数",
        )
        ax.set_ylabel(r"下降量之差（$10^{-3}$ nat / 字符）")
    axs[0].legend(loc="upper left", ncols=3, columnspacing=0.85, handlelength=1, fontsize=8.7)
    finish(fig, "frozen")


if __name__ == "__main__":
    spec()
    quad()
    stochastic()
    if not a.only_matrices:
        gpt()
        matched_steps()
