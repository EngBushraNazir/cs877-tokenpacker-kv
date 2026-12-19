# CS877 Project: Key/Value layer selection in TokenPacker (Deliverable 3)

Student: Bushra, Reg. No. 624364 — NUST, CS877 AI & ML (Dr. Fahd Sikandar Khan)
Release tag for the submission: `d3-final`
GitHub link: **TODO: paste your repository URL here**

Model: `sunshine-lwt/TokenPacker-7b-144token` (CLIP ViT-L, Vicuna-7B in 4-bit NF4). Only the projector (36,722,688 parameters) is trained.
Layers compared: Original `[12,16,22,23]` vs Proposed `[8,12,16,20]` (query layer −2 in both).

## Folder layout (put your files here before tagging)

```
notebooks/   the Colab notebooks (run on a T4 GPU)
raw/         raw result files copied from Colab (see "Raw files")
scripts/     analyse_predictions.py (this repo), other helper scripts
results/     tables and figures written by the scripts
report/      CS877_Results_Discussion.tex and PDF
```

## Raw files to commit (needed for every number)

| Run | Files |
|---|---|
| POPE reproduction | `TokenPacker_POPE.ipynb` output files (per-split predictions and the summary) |
| Task A checks | `TOKENPACKER_THEIA_checking_100_accuracy.ipynb` outputs |
| Task B, seeds 42, 123, 777 | for each seed and each of the two layer settings: `test_results.json`, `test_finetuned_predictions.json`, `summary.csv`, training log |

## How to regenerate each table and figure

| Item in the report | Command / source |
|---|---|
| Table 1 (POPE reproduction) | open `notebooks/TokenPacker_POPE.ipynb` on a T4 and run all cells (seed 42, 500 questions per split) |
| Table 2 (recent methods) | numbers copied from the cited papers (VisionZip Table 1 and SparseVLM Table 1, LLaVA-1.5, 128 tokens); nothing to run |
| Table 3 (Task A checks) | run all cells of `notebooks/TOKENPACKER_THEIA_checking_100_accuracy.ipynb` |
| Table 4 (Task B macro-F1, 3 seeds) | run `notebooks/THEIA_TokenPacker_Original_vs_Proposed_KV_{42,123,777}.ipynb`; the mean, SD, paired t test and F test are computed from the three `summary.csv` files |
| Table 5 (cost) | same notebooks (`training_seconds`, `peak_gpu_memory_gb`, `trainable_parameters`, latency in `test_results.json`) |
| Table 6, per-family counts, McNemar tests, option-A recall | `python scripts/analyse_predictions.py --out results --figs --run original_42=raw/original_42/test_finetuned_predictions.json --run proposed_42=raw/proposed_42/test_finetuned_predictions.json --run original_123=raw/original_123/test_finetuned_predictions.json --run proposed_123=raw/proposed_123/test_finetuned_predictions.json --run original_777=raw/original_777/test_finetuned_predictions.json --run proposed_777=raw/proposed_777/test_finetuned_predictions.json` (writes `results/tables/*.csv`) |
| Figure: per-family accuracy | same command with `--figs` → `results/figs/taskB_family_accuracy.png` |
| Figures: confusion matrices | same command with `--figs` → `results/figs/conf_<run>.png` |
| Figures: training loss | saved by each Task B notebook (`loss_curve.json`) |

The per-family analysis covers all six runs (Original and Proposed, seeds 42, 123 and 777); each run's `test_finetuned_predictions.json` goes in `raw/<config>_<seed>/`.

## Notes

* Decoding is greedy, so the zero-shot rows do not depend on the seed.
* The test set has 300 images, so one accuracy point is about 0.33 %, and the standard error of an accuracy near 65 % is about 2.7 points.
* Install: `pip install numpy pandas scipy scikit-learn matplotlib` for the analysis script (Python 3.10+).
