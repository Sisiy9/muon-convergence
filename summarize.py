"""Validate the paper's controls. Print numerical results from CSVs and paired differences."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def read(file):
    with file.open(encoding="utf-8") as h:
        return list(csv.DictReader(h))


def mean_sd(v):
    return "%.6f ± %.6f" % (np.mean(v), np.std(v, ddof=1))


def replay(base, seeds):
    # One paired experiment per checkpoint, nested in three training trajectories.
    data = [read(base / "language" / f"branch_{s}.csv") for s in seeds]
    methods = ["ns", "matched", "svd"]
    for rows in data:
        assert [(int(r["step"]), r["method"]) for r in rows] == [
            (s, k) for s in range(100, 2001, 100) for k in methods
        ]
    for key in [
        "length",
        "linear_decrease",
        "moment_inner",
        "same_batch_decrease",
        "fresh_batch_decrease",
    ]:
        values = np.array([[float(r[key]) for r in rows] for rows in data]).reshape(3, 20, 3)
        diff = values[:, :, 2] - values[:, :, 1]
        if key == "length":
            assert np.max(np.abs(diff)) < 1e-6
        print(key, "means (ns, matched, svd)", values.mean((0, 1)))
        print(
            "svd minus matched per seed",
            diff.mean(1),
            "mean",
            diff.mean(),
            "positive",
            int((diff > 0).sum()),
            "negative",
            int((diff < 0).sum()),
        )
        print("range of differences", np.min(diff), np.max(diff))
        print("counts of positive outcomes", (values > 0).sum((0, 1)))


def main(base):
    data, logs = {}, {}
    seeds = [11, 23, 37]
    methods = ["adamw", "ns", "scaled", "svd"]
    for mode in methods:
        prefix = [base / "language" / f"{mode}_{i}" for i in seeds]
        data[mode] = [json.loads(x.with_suffix(".json").read_text()) for x in prefix]
        logs[mode] = [read(x.with_suffix(".csv")) for x in prefix]
    for i, s in enumerate(seeds):
        for name in ("initial_model", "batch_indices", "steps", "n_train", "model_params"):
            assert len({data[k][i][name] for k in methods}) == 1
        assert all(v[i]["steps"] == 2000 for v in data.values())
        assert len({logs[k][i][0]["valid_ce"] for k in methods}) == 1
        for k in methods:
            assert [int(x["step"]) for x in logs[k][i]] == list(range(0, 2001, 50))
    print(
        "Paired checks passed. Test CE, sample sd, exp(mean CE), average training CPU seconds"
    )
    tests = {}
    for k in methods:
        tests[k] = np.array([x["test_ce"] for x in data[k]])
        secs = np.array([x["cpu_train_s"] for x in data[k]])
        print(
            k,
            tests[k],
            mean_sd(tests[k]),
            np.exp(tests[k].mean()),
            "seconds",
            secs.mean(),
            secs.std(ddof=1),
        )
        if k != "adamw":
            lengths = np.array(
                [[float(z["hidden_step_length"]) for z in x[1:]] for x in logs[k]]
            )
            print("length mean, min, max", lengths.mean(), lengths.min(), lengths.max())
        for step in [50, 300, 500, 1000, 1500, 2000]:
            vals = [
                np.mean([float(z[step // 50][m]) for z in logs[k]])
                for m in ["mean_train_ce", "valid_ce"]
            ]
            print(step, *np.round(vals, 6))
    for x, y in [("ns", "adamw"), ("scaled", "ns"), ("svd", "ns"), ("scaled", "svd")]:
        d = tests[x] - tests[y]
        print(x, "minus", y, d, mean_sd(d))
    if (base / "language" / "branch_11.csv").exists():
        replay(base, seeds)
    if (ROOT / "pilot" / "results").is_dir():
        print("pilot validation CE")
        for k in ["adamw", "ns", "svd"]:
            print(
                k,
                mean_sd(
                    [
                        float(
                            read(ROOT / "pilot" / "results" / f"{k}_{s}.csv")[-1][
                                "val_after_update"
                            ]
                        )
                        for s in seeds
                    ]
                ),
            )
    print("relative loss: step 50,150,600 and mean 501-600")
    qd = read(base / "quadratic.csv")
    for q in [0, 1, 2, 3, 5, 10, 20, -1]:
        both = []
        for drop in (0, 1):
            v = [
                float(x["relative_loss"])
                for x in qd
                if int(x["q"]) == q and int(x["drop"]) == drop
            ]
            both.append(v)
            print(q, drop, v[50], v[150], v[-1], np.mean(v[-100:]))
        assert both[0][:151] == both[1][:151]
    print("q=5: condition number, method, error, alignment, length, largest singular value")
    for x in read(base / "spectra.csv"):
        if int(x["q"]) == 5:
            print(
                *(
                    x[k]
                    for k in (
                        "kappa",
                        "method",
                        "op_error",
                        "alignment",
                        "frobenius",
                        "largest_sv",
                    )
                )
            )
        if x["method"] == "ns":
            assert float(x["alignment"]) + 1e-12 >= float(x["bound_Taylor"])
    sd = read(base / "stochastic.csv")
    print(
        "theorem bound for NS5",
        [
            (int(r["T"]), float(r["bound"]))
            for r in sd
            if r["method"] == "ns5" and int(r["repeat"]) == 0
        ],
    )
    for name in ["ns1", "ns5", "svd"]:
        v = np.array(
            [float(x["average_nuclear_gradient"]) for x in sd if x["method"] == name]
        ).reshape(8, 64)
        Ts = 2 ** np.arange(6, 14)
        print(name, "slope", np.polyfit(np.log(Ts), np.log(v.mean(1)), 1)[0])
        print([(int(t), mean_sd(x)) for t, x in zip(Ts, v)])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT / "results")
    main(p.parse_args().data)
