#!/usr/bin/env python3
"""Regenerates the per-image analysis of THEIA Task B (Tables 4-6 and Figures 2-4).

Input : the four test_finetuned_predictions.json files (list of records with
        id, image, truth, prediction, correct). Seed 42 is not included because its
        prediction files were not saved.
Output: results/tables/*.csv and results/figs/*.png

Usage:
  python scripts/analyse_predictions.py \
      --run original_123=raw/original_123_test_finetuned_predictions.json \
      --run proposed_123=raw/proposed_123_test_finetuned_predictions.json \
      --run original_777=raw/original_777_test_finetuned_predictions.json \
      --run proposed_777=raw/proposed_777_test_finetuned_predictions.json
"""
import argparse, json, os
from collections import Counter
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import f1_score, confusion_matrix

LETTERS = list("ABCDEF")
FAMILIES = ["gate_driver", "ahuja_ota", "ldo", "lpf", "hpf", "miller_ota"]


def load(path):
    df = pd.DataFrame(json.load(open(path)))
    df["family"] = df["image"].str.split("/").str[1]
    return df.set_index("image").sort_index()


def mcnemar_exact(a_correct, b_correct):
    """b = only A correct, c = only B correct; two-sided exact binomial p."""
    b = int((a_correct & ~b_correct).sum())
    c = int((~a_correct & b_correct).sum())
    p = 1.0 if b + c == 0 else binomtest(min(b, c), b + c, 0.5).pvalue
    return b, c, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="name=path")
    ap.add_argument("--out", default="results")
    ap.add_argument("--figs", action="store_true", help="also write PNG figures")
    a = ap.parse_args()
    os.makedirs(f"{a.out}/tables", exist_ok=True)
    runs = {}
    for r in a.run:
        name, path = r.split("=", 1)
        runs[name] = load(path)

    # ---- overall metrics, per-family correct counts, recall of option A ----
    rows, fam_rows = [], []
    for n, d in runs.items():
        rows.append({
            "run": n, "n": len(d),
            "accuracy": round(100 * d["correct"].mean(), 2),
            "macro_f1": round(100 * f1_score(d["truth"], d["prediction"], average="macro", labels=LETTERS), 2),
            "recall_A": round(100 * ((d.truth == "A") & (d.prediction == "A")).sum() / (d.truth == "A").sum(), 1),
            "A_predicted": int((d.prediction == "A").sum()), "A_true": int((d.truth == "A").sum()),
        })
        g = d.groupby("family")["correct"].agg(["sum", "count"])
        for f in FAMILIES:
            fam_rows.append({"run": n, "family": f, "correct": int(g.loc[f, "sum"]), "n": int(g.loc[f, "count"])})
    pd.DataFrame(rows).to_csv(f"{a.out}/tables/overall.csv", index=False)
    fam = pd.DataFrame(fam_rows)
    fam.to_csv(f"{a.out}/tables/per_family_correct.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print(fam.pivot(index="family", columns="run", values="correct").loc[FAMILIES].to_string())

    # ---- paired exact McNemar, Proposed vs Original, per seed and per family ----
    mc = []
    for seed in sorted({n.split("_")[1] for n in runs}):
        o, p = runs.get(f"original_{seed}"), runs.get(f"proposed_{seed}")
        if o is None or p is None:
            continue
        o, p = o.loc[p.index], p
        b, c, pv = mcnemar_exact(o["correct"], p["correct"])
        mc.append({"seed": seed, "family": "ALL", "original_only": b, "proposed_only": c, "p_exact": pv})
        for f in FAMILIES:
            m = p["family"] == f
            b, c, pv = mcnemar_exact(o["correct"][m], p["correct"][m])
            mc.append({"seed": seed, "family": f, "original_only": b, "proposed_only": c, "p_exact": pv})
    pd.DataFrame(mc).to_csv(f"{a.out}/tables/mcnemar.csv", index=False)
    print(pd.DataFrame(mc).round(4).to_string(index=False))

    if a.figs:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        os.makedirs(f"{a.out}/figs", exist_ok=True)
        # per-family accuracy, four runs
        fig, ax = plt.subplots(figsize=(8, 4))
        w = 0.8 / len(runs)
        for i, (n, d) in enumerate(runs.items()):
            acc = [100 * d[d.family == f]["correct"].mean() for f in FAMILIES]
            ax.bar(np.arange(len(FAMILIES)) + i * w, acc, w, label=n.replace("_", " seed "))
        ax.set_xticks(np.arange(len(FAMILIES)) + 0.4 - w / 2)
        ax.set_xticklabels(FAMILIES, rotation=20)
        ax.set_ylabel("Test accuracy (%)")
        ax.set_xlabel("Circuit family")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(f"{a.out}/figs/taskB_family_accuracy.png", dpi=200)
        plt.close(fig)
        # confusion matrices
        for n, d in runs.items():
            cm = confusion_matrix(d.truth, d.prediction, labels=LETTERS)
            fig, ax = plt.subplots(figsize=(4, 3.6))
            ax.imshow(cm, cmap="Blues")
            for (i, j), v in np.ndenumerate(cm):
                ax.text(j, i, v, ha="center", va="center", fontsize=8)
            ax.set_xticks(range(6)); ax.set_xticklabels(LETTERS)
            ax.set_yticks(range(6)); ax.set_yticklabels(LETTERS)
            ax.set_xlabel("Predicted option"); ax.set_ylabel("True option")
            fig.tight_layout()
            fig.savefig(f"{a.out}/figs/conf_{n}.png", dpi=200)
            plt.close(fig)


if __name__ == "__main__":
    main()
