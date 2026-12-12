# Detecting Unseen Attacks on IoT Networks (RT-IoT2022)

**Question:** when an attack family never appears in training, does a supervised
classifier still catch it, or does an anomaly detector trained only on normal
traffic do better?

**Data:** [RT-IoT2022 (UCI)](https://archive.ics.uci.edu/dataset/942/rt-iot2022).
123,117 network flows, 83 features, label column `Attack_type`. Included at
`data/RT_IOT2022.csv`.

**Answer, in short:** neither wins everywhere. Supervised models catch unseen
attacks that resemble known ones (ARP poisoning, Slowloris, SYN flood); the
normal-only Isolation Forest does better on scans; combining gradient boosting
and Isolation Forest gives the best and most stable coverage at the same 1%
false-alarm budget.

## Setup

1. Python 3.9 or newer.
2. Create and activate a virtual environment:
   ```
   python -m venv .venv
   source activate_lab.sh            # Windows: .venv\Scripts\activate
   ```
3. `python -m pip install pandas scikit-learn matplotlib pytest`

## Files

| File | What it does |
|---|---|
| `data.py` | Loads and cleans the raw CSV (`load_clean`) |
| `splits.py` | Freezes the train/test split, folds, and held-out-family views |
| `make_splits.py` | Writes the shared split file. Run once; already done |
| `splits/splits_seed42.json` | **The frozen split. Everyone uses this file. Do not regenerate it.** |
| `features.py` | Shared preprocessing (one-hot, optional `log1p` + scaling, optional port removal) |
| `evaluation.py` | Cutoff at a false-alarm budget, detection rate, ROC-AUC |
| `gradient_boost.py` | Gradient boosting classifier (supervised) |
| `mlp.py` | MLP classifier (supervised) |
| `isolation_forest.py` | Isolation Forest (normal traffic only), cutoff helpers, locked test scoring |
| `baselines.py` | Simple baselines: depth-3 decision tree, logistic regression, z-score distance |
| `run_supervised.py` | Runs gradient boosting and/or the MLP on all held-out groups |
| `run_isolation_forest.py` | Runs Isolation Forest on all held-out groups |
| `run_evaluation.py` | Five-fold evaluation of every model and baseline with one shared rule |
| `summarize_final.py` | Summary table of the final test-split runs |
| `confusion.py` | Confusion matrices from the saved final-run files |
| `plot_results.py` | Figure 1: detection by family, five-fold |
| `error_analysis.py` | Why each model misses what it misses |
| `budget_curve.py` | Detection, recall and precision across false-alarm budgets; Figure 2 |
| `combine.py` | Combined detector: flag a flow if gradient boosting or Isolation Forest flags it |
| `seeds.py` | Repeats the comparison with five split and model seeds |
| `tune_gradient_boost.py`, `tune_mlp.py`, `tune_isolation_forest.py` | Tuning on seen attacks in fold-0 validation only |
| `tests/` | Tests for evaluation, splits, every model, the baselines and the combined detector |
| `results/` | Saved results, figures and tuning tables |

## Quick start

```python
from data import load_clean
from splits import load_splits, holdout_view

df, report = load_clean("data/RT_IOT2022.csv")
splits = load_splits("splits/splits_seed42.json", df)
view = holdout_view(df, splits, "ARP_poisioning", val_fold=0)
```

`load_splits` raises an error if your cleaned data does not match the split file.

## What the cleaning does (`data.py`)

123,117 raw rows become **117,909**: 12,011 normal and 105,898 attack.

| Step | Rule | Effect |
|---|---|---|
| 1 | Drop the unnamed first column (a row counter that encodes class order and would leak the label) | 1 column |
| 2 | Drop every row whose features appear under more than one label | 128 rows |
| 3 | Drop exact duplicate rows (same features and same label) | 5,080 rows |
| 4 | Drop constant columns | `bwd_URG_flag_count` |
| 5 | Recode `service` value `-` as `none` (no service identified; informative, so it is kept) | most rows |
| 6 | Add `is_attack` (normal families: `MQTT_Publish`, `Thing_Speak`, `Wipro_bulb`) | all rows |

Models may use the numeric columns plus `proto` and `service`. **Never use
`Attack_type` or `is_attack` as model inputs.** `feature_columns(df)` returns
the allowed columns.

### Unseen-attack experiments

For each held-out group, every row of that family is removed from training and
validation, and is used only to measure detection.

| Group name | Families held out |
|---|---|
| `ARP_poisioning` | ARP_poisioning |
| `DDOS_Slowloris` | DDOS_Slowloris |
| `NMAP_ALL` | all five Nmap scan types together |
| `NMAP_UDP_SCAN` | one scan type (its siblings stay in training, so not truly unseen) |
| `DOS_SYN_Hping` | DOS_SYN_Hping (the dominant family, for contrast) |

`Metasploit_Brute_Force_SSH` (35 rows) and `NMAP_FIN_SCAN` (28 rows) are too
small to hold out alone. FIN scan is inside `NMAP_ALL`.

## Preprocessing (`features.py`)

`build_preprocessor(df, log_scale=..., drop_ports=...)` returns a scikit-learn
transformer. Always put it inside a `Pipeline` with the model, and fit it on
`fit` rows only.

| Setting | What it does | Use for |
|---|---|---|
| `log_scale=False` | One-hot encodes `proto` and `service`; numbers pass through unchanged | Gradient boosting and the tree baseline (trees do not need scaling) |
| `log_scale=True` | One-hot, then `log1p` and standardization on the numbers | MLP, Isolation Forest, logistic and z-score baselines |
| `drop_ports=True` | Removes `id.orig_p` and `id.resp_p` | Shortcut-feature check: do results change without the port numbers? |

Why: the numeric columns run from 0/1 flags to values around 10^10 and are very
skewed, so scale-sensitive models need `log1p` then standardization. Unseen
category values are ignored instead of crashing.

## Models

Every model gives each flow a score where higher means more suspicious. The
cutoff is the score that flags 1% of normal validation flows (also 2% in the
run scripts), and detection is the share of the held-out family above it.

| Model | Trained on | Settings |
|---|---|---|
| Gradient boosting | Normal + seen attacks | `HistGradientBoostingClassifier`, up to 300 trees, early stopping, balanced class weights |
| MLP | Normal + seen attacks | Hidden layers (64, 32), L2 penalty 1e-4, early stopping (limit 200 epochs) |
| Isolation Forest | Normal flows only | 200 trees; **256 flows per tree** in the main results, **2,048** in the tuned run |

Each final model is fit once per held-out group on folds 1–4 and never refit.
Tuning (`tune_*.py`) kept the gradient boosting and MLP settings and chose
2,048 flows per tree for Isolation Forest.

**Isolation Forest setting:** `run_isolation_forest.py` uses the tuned setting
(`MAX_SAMPLES = 2048`). The original test results (256 flows per tree) are kept
in `results/iforest_final_rows_256.csv` and can be regenerated by setting
`MAX_SAMPLES = "auto"`. `run_evaluation.py` and the follow-up scripts use 256.

## Reproducing the results

Without `--final`, the run scripts score validation rows only. Every random
choice uses seed 42 except `seeds.py` (seeds 1–4) and the Isolation Forest and
MLP tuning (seeds 0–2), so reruns give the same numbers.

| Step | Command | Output |
|---|---|---|
| Tests | `python -m pytest` | Pass/fail |
| Gradient boosting final test run | `python run_supervised.py --models gboost --final` | `results/gboost_*.csv` |
| MLP final test run | `python run_supervised.py --models mlp --final` | `results/mlp_*.csv` |
| Isolation Forest final test run | `python run_isolation_forest.py --final` | `results/iforest_*.csv` |
| Final-run summary | `python summarize_final.py` | Printed table |
| Confusion matrices | `python confusion.py` | `results/confusion_final.csv` |
| Port-number check | `python run_supervised.py --drop-ports` | `results/*_noports_*.csv` |
| Five-fold evaluation | `python run_evaluation.py` | `results/evaluation.csv` |
| Figure 1 | `python plot_results.py` | `results/detection_by_family.png` |
| Error analysis | `python error_analysis.py` | Printed tables |
| Budget analysis, Figure 2 | `python budget_curve.py` | `results/budget_curve.csv`, `results/budget_curve.png` |
| Combined detector | `python combine.py` | `results/combined.csv` |
| Seed check | `python seeds.py` | `results/seeds.csv` |
| Tuning | `python tune_gradient_boost.py`, `python tune_mlp.py`, `python tune_isolation_forest.py` | `results/*_tuning*.csv` |

## Results at a glance

Share of each unseen family caught at a 1% false-alarm budget (final run):

| Held-out group | Gradient boosting | MLP | Isolation Forest (256) | Isolation Forest (2,048) |
|---|---|---|---|---|
| ARP poisoning | 95.0% | 44.5% | 2.5% | 11.4% |
| DDoS Slowloris | 100% | 99.6% | 1.7% | 35.5% |
| DoS SYN flood | 100% | 89.6% | 0.0% | 89.9% |
| All Nmap scans | 78.7% | 73.6% | 91.1% | 87.9% |
| UDP scan alone | 51.4% | 99.3% | 74.3% | 64.5% |

The MLP's UDP result varies widely across folds (five-fold mean 0.60). See the
report for five-fold results, baselines, the budget analysis, the combined
detector and the seed check.

## Tests

`python -m pytest` runs:

* `tests/test_models.py`: evaluation helpers against hand-worked numbers, held-out
  families never leaking into training, gradient boosting, the MLP and the
  baselines fitting on the right rows, and the combined detector's 1% cutoff.
  Uses a small synthetic table, so it runs without the dataset.
* `tests/test_isolation_forest.py`: Isolation Forest fits on normal rows only,
  never sees labels, and scores test rows only when unlocked.
* `tests/test_run_evaluation.py`: the evaluation runner with perfect, random and
  spy models. Skipped if the dataset or split file is missing.

## Team rules

* Everyone loads data with `load_clean` and the split with `load_splits`. Nobody re-splits.
* Fit any scaler or encoder on `fit` rows only.
* The anomaly detector is fit on **normal** rows only.
* The held-out family never appears in `fit`, `val`, or `test_seen_attack`.
* The test split is used only for final results.