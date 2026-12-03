"""
* test_idx: a stratified 20% (by Attack_type). Not used for fitting, tuning or
  threshold choice. 
* fold: stratified 5-fold id for every train row.
* holdouts: for each named family group G, the unseen-attack experiment.
    - fit:  train rows outside G
    - val:  train rows outside G
    - unseen_attack: ALL rows of G 
    - test_normal / test_seen_attack
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from data import IS_ATTACK, LABEL, NMAP_FAMILIES

HOLDOUTS: dict[str, tuple[str, ...]] = {
    "ARP_poisioning": ("ARP_poisioning",),
    "DDOS_Slowloris": ("DDOS_Slowloris",),
    # all scans held out together: no sibling scan type is seen in training
    "NMAP_ALL": NMAP_FAMILIES,
    # one scan held out while its siblings stay in training (not truly unseen)
    "NMAP_UDP_SCAN": ("NMAP_UDP_SCAN",),
    # the dominant family, for contrast
    "DOS_SYN_Hping": ("DOS_SYN_Hping",),
}
# SSH brute force (37 rows) and FIN scan (28 rows) are too small to hold out alone.


def fingerprint(df: pd.DataFrame) -> str:
    """Hash of the cleaned table's row order and labels."""
    h = hashlib.sha256()
    h.update(str(len(df)).encode())
    h.update(df[LABEL].str.cat(sep="|").encode())
    return h.hexdigest()


def make_splits(df: pd.DataFrame, seed: int = 42, test_size: float = 0.2, n_folds: int = 5) -> dict:
    idx = np.arange(len(df))
    y = df[LABEL].to_numpy()
    train_idx, test_idx = train_test_split(idx, test_size=test_size, stratify=y, random_state=seed)
    train_idx, test_idx = np.sort(train_idx), np.sort(test_idx)

    fold = np.empty(len(train_idx), dtype=int)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for k, (_, val_pos) in enumerate(skf.split(train_idx, y[train_idx])):
        fold[val_pos] = k

    return {
        "seed": seed,
        "test_size": test_size,
        "n_folds": n_folds,
        "n_rows": int(len(df)),
        "fingerprint": fingerprint(df),
        "holdouts": {k: list(v) for k, v in HOLDOUTS.items()},
        "train_idx": train_idx.tolist(),
        "test_idx": test_idx.tolist(),
        "fold": fold.tolist(),
    }


def save_splits(splits: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(splits))


def load_splits(path: str | Path, df: pd.DataFrame) -> dict:
    splits = json.loads(Path(path).read_text())
    if splits["fingerprint"] != fingerprint(df):
        raise ValueError("splits file does not match this cleaned dataset; rebuild it")
    return splits


def holdout_view(df: pd.DataFrame, splits: dict, name: str, val_fold: int = 0) -> dict[str, np.ndarray]:
    """Row positions for one unseen-attack experiment."""
    families = splits["holdouts"][name]
    train = np.asarray(splits["train_idx"])
    test = np.asarray(splits["test_idx"])
    fold = np.asarray(splits["fold"])
    fam = df[LABEL].to_numpy()
    attack = df[IS_ATTACK].to_numpy()

    keep = ~np.isin(fam[train], families)
    train_h, fold_h = train[keep], fold[keep]
    return {
        "fit": train_h[fold_h != val_fold],
        "val": train_h[fold_h == val_fold],
        "unseen_attack": np.flatnonzero(np.isin(fam, families)),
        "test_normal": test[~attack[test]],
        "test_seen_attack": test[attack[test] & ~np.isin(fam[test], families)],
    }
