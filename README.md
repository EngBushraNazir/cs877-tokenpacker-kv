# Key/Value Layer Selection in TokenPacker

**CS877 AI & ML, Project Deliverable 3 (Results and Discussion)**
Bushra (Reg. No. 624364), School of Electrical Engineering and Computer Science, NUST
Instructor: Dr. Fahd Sikandar Khan
Submission tag: `d3-final` · Repository: <https://github.com/EngBushraNazir/cs877-tokenpacker-kv>

This repository holds the code, raw result files and scripts behind every number, table and figure in the report.

## What was done

We reproduce **TokenPacker** (`sunshine-lwt/TokenPacker-7b-144token`; CLIP ViT-L encoder, Vicuna-7B in 4-bit NF4) on POPE, then test a cost-neutral change of the key/value encoder layers on a circuit-diagram question-answering task from the THEIA dataset. Only the projector (36,722,688 parameters) is trained.

| | Layers used for keys and values |
|---|---|
| **Original** | `[12, 16, 22, 23]` |
| **Proposed** | `[8, 12, 16, 20]` |

The query layer is −2 in both settings.

## Main results

| Experiment | Result |
|---|---|
| POPE reproduction (1500 questions, seed 42) | average F1 **83.88**, against 87.0 published |
| THEIA Task A (four device classes) | saturated and leaky (negative result), so dropped |
| THEIA Task B, test macro-F1 (6 families, 3 seeds) | Original **61.70 ± 4.77**, Proposed **66.17 ± 1.85** |
| Paired *t* test, Original vs Proposed | *p* = 0.26 (not significant) |
| Cost (both settings) | same parameters, peak GPU memory 5.52 GB, about 1492 s of training |

Per-seed Task B macro-F1: Original 66.28 / 56.77 / 62.05, Proposed 67.47 / 66.99 / 64.04 (seeds 42 / 123 / 777).

## Per-family analysis (all six runs)

Test accuracy of each run on the six circuit families. Which families are learned changes from seed to seed in both settings, so the aggregate score hides large run-to-run differences.

![Per-family test accuracy on THEIA Task B, six runs](results/figs/taskB_family_accuracy.png)

Confusion matrices (rows: true option, columns: predicted option):

| Seed | Original | Proposed |
|---|---|---|
| 42 | <img src="results/figs/conf_original_42.png" width="300"> | <img src="results/figs/conf_proposed_42.png" width="300"> |
| 123 | <img src="results/figs/conf_original_123.png" width="300"> | <img src="results/figs/conf_proposed_123.png" width="300"> |
| 777 | <img src="results/figs/conf_original_777.png" width="300"> | <img src="results/figs/conf_proposed_777.png" width="300"> |

Tables written by the analysis script: [`overall.csv`](results/tables/overall.csv), [`per_family_correct.csv`](results/tables/per_family_correct.csv), [`mcnemar.csv`](results/tables/mcnemar.csv).

## Repository layout

```
notebooks/   Colab notebooks (run on a T4 GPU)
raw/         test_finetuned_predictions.json of the six Task B runs, in raw/<config>_<seed>/
scripts/     analyse_predictions.py
results/     tables/ (csv) and figs/ (png) written by the script
report/      the report source (Springer Nature template, .tex)
*.log        training logs of the Task B runs
```

## Regenerating each table and figure

| Item in the report | Command / source |
|---|---|
| Table 1 (POPE reproduction) | run all cells of `notebooks/TokenPacker_POPE.ipynb` on a T4 (seed 42, 500 questions per split) |
| Table 2 (recent methods) | numbers copied from the cited papers (VisionZip Table 1 and SparseVLM Table 1, LLaVA-1.5, 128 tokens); nothing to run |
| Table 3 (Task A checks) | run all cells of `notebooks/TOKENPACKER_THEIA_checking_100_accuracy.ipynb` |
| Table 4 (Task B macro-F1, 3 seeds) | run `notebooks/THEIA_TokenPacker_Original_vs_Proposed_KV_{42,123,777}.ipynb`; the mean, SD, paired *t* test and *F* test are computed from the three `summary.csv` files |
| Table 5 (cost) | same notebooks (`training_seconds`, `peak_gpu_memory_gb`, `trainable_parameters`, latency in `test_results.json`) |
| Table 6, per-family counts, McNemar tests, option-A recall | command below (writes `results/tables/*.csv`) |
| Figure: per-family accuracy | same command → `results/figs/taskB_family_accuracy.png` |
| Figures: confusion matrices | same command → `results/figs/conf_<run>.png` |
| Figures: training loss | saved by each Task B notebook (`loss_curve.json`) |

Command for the per-image analysis (Python 3.10+, `pip install numpy pandas scipy scikit-learn matplotlib`):

```bash
python scripts/analyse_predictions.py --out results --figs \
  --run original_42=raw/original_42/test_finetuned_predictions.json \
  --run proposed_42=raw/proposed_42/test_finetuned_predictions.json \
  --run original_123=raw/original_123/test_finetuned_predictions.json \
  --run proposed_123=raw/proposed_123/test_finetuned_predictions.json \
  --run original_777=raw/original_777/test_finetuned_predictions.json \
  --run proposed_777=raw/proposed_777/test_finetuned_predictions.json
```

## Notes

* Decoding is greedy, so the zero-shot rows do not depend on the seed.
* The test set has 300 images, so one accuracy point is about 0.33 %, and the standard error of an accuracy near 65 % is about 2.7 points.
* Only the 1500-question POPE subsample was run, not the full 9000-question benchmark.
