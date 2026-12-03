# Detecting Unseen Attacks on IoT Networks (RT-IoT2022)
 
**Question:** when an attack family never appears in training, does a supervised
classifier still catch it, or does an anomaly detector trained only on normal
traffic do better?
 
**Data:** [RT-IoT2022 (UCI)](https://archive.ics.uci.edu/dataset/942/rt-iot2022).
123,117 network flows, 83 features, label column `Attack_type`.
 
## Setup
 
1. Python 3.9 or newer.
2. `python -m pip install pandas scikit-learn`
 
## Files
 
| File | What it does |
|---|---|
| `data.py` | Loads and cleans the raw CSV (`load_clean`) |
| `splits.py` | Freezes the train/test split, folds, and held-out-family views |
| `make_splits.py` | Writes the shared split file. Run once; already done |
| `splits/splits_seed42.json` | **The frozen split. Everyone uses this file. Do not regenerate it.** |
 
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
 
For each held-out group, every row of that family is removed from training.
 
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
| `log_scale=False` | One-hot encodes `proto` and `service`; numbers pass through unchanged | Gradient boosting (trees do not need scaling) |
| `log_scale=True` | One-hot, then `log1p` and standardization on the numbers | MLP, Isolation Forest, autoencoder |
| `drop_ports=True` | Removes `id.orig_p` and `id.resp_p` | Shortcut-feature check: do results change without the port numbers? |
 
Why: the numeric columns run from 0/1 flags to values around 10^10 and are very
skewed, so scale-sensitive models need `log1p` then standardization. Unseen
category values are ignored instead of crashing.
 
## Team rules
 
* Everyone loads data with `load_clean` and the split with `load_splits`. Nobody re-splits.
* Fit any scaler or encoder on `fit` rows only.
* The anomaly detector is fit on **normal** rows only.
* The held-out family never appears in `fit`, `val`, or `test_seen_attack`.
* The test split is used only for final results.
