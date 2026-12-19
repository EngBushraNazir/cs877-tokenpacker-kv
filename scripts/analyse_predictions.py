#!/usr/bin/env python3
"""Regenerates the per-image analysis of THEIA Task B (Table 6 and Figures 3-4 of the report).

Input : the test_finetuned_predictions.json files of the six runs (Original and Proposed
        layers, seeds 42, 123 and 777); each is a list of records with
        id, image, truth, prediction, correct.
Output: results/tables/*.csv and results/figs/*.png

Usage (run names must be <config>_<seed>):
  python scripts/analyse_predictions.py --out results --figs \
      --run original_42=raw/original_42/test_finetuned_predictions.json \
      --run proposed_42=raw/proposed_42/test_finetuned_predictions.json \
      --run original_123=raw/original_123/test_finetuned_predictions.json \
      --run proposed_123=raw/proposed_123/test_finetuned_predictions.json \
      --run original_777=raw/original_777/test_finetuned_predictions.json \
      --run proposed_777=raw/proposed_777/test_finetuned_predictions.json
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


def family_figure(runs):
    """Grouped bars of test accuracy per circuit family; Original = grey, Proposed = blue."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    grey = {"42": "#3d3d3d", "123": "#7f7f7f", "777": "#bdbdbd"}
    blue = {"42": "#0b3c75", "123": "#2f7bc4", "777": "#9cc5ea"}
    order = [n for n in sorted(runs, key=lambda n: (int(n.split("_")[1]), n.split("_")[0] != "original"))]
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    w = 0.8 / len(order)
    for i, n in enumerate(order):
        cfg, seed = n.split("_")
        d = runs[n]
        acc = [100 * d[d.family == f]["correct"].mean() for f in FAMILIES]
        col = (grey if cfg == "original" else blue)[seed]
        ax.bar(np.arange(len(FAMILIES)) + i * w, acc, w, color=col, edgecolor="black", linewidth=0.4,
               label=f"{cfg.capitalize()}, seed {seed}")
    ax.axhline(100 / 6, color="black", linestyle="--", linewidth=0.8)
    ax.set_xlim(-0.15, len(FAMILIES) + 0.5)
    ax.text(len(FAMILIES) + 0.45, 100 / 6 + 2, "chance\n16.7%", ha="right", va="bottom", fontsize=7)
    ax.set_xticks(np.arange(len(FAMILIES)) + 0.4 - w / 2)
    ax.set_xticklabels(["Gate driver", "Ahuja OTA", "LDO", "Low-pass", "High-pass", "Miller OTA"], fontsize=8)
    ax.set_ylabel("Test accuracy (%)", fontsize=9)
    ax.set_xlabel("Circuit family", fontsize=9)
    ax.set_ylim(0, 118)
    ax.tick_params(labelsize=8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(ncol=3, fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout()
    return fig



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
        # per-family accuracy: colour = configuration, lightness = seed
        fig = family_figure(runs)
        fig.savefig(f"{a.out}/figs/taskB_family_accuracy.png", dpi=300, bbox_inches="tight")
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
