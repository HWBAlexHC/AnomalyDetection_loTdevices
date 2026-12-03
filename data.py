"""Loading and cleaning the RT-IoT2022 flow table.
  1. Drop the unnamed first column. It is a row index that restarts per source
     file, so it encodes class order and would leak the label.
  2. Drop every row whose feature vector appears under more than one label
     (label noise: the model cannot be right about both).
  3. Drop exact duplicate rows (same features, same label), keeping the first.
  4. Drop columns that are constant after steps 2-3.
  5. Recode service "-" (no service identified) as the explicit level "none".
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

LABEL = "Attack_type"
IS_ATTACK = "is_attack"

# Spelling follows the file, including "ARP_poisioning".
NORMAL_FAMILIES = ("MQTT_Publish", "Thing_Speak", "Wipro_bulb")
NMAP_FAMILIES = (
    "NMAP_FIN_SCAN",
    "NMAP_OS_DETECTION",
    "NMAP_TCP_scan",
    "NMAP_UDP_SCAN",
    "NMAP_XMAS_TREE_SCAN",
)
CATEGORICAL = ("proto", "service")
PORT_COLUMNS = ("id.orig_p", "id.resp_p")
NO_SERVICE_RAW = "-"
NO_SERVICE = "none"


def load_raw(path: str | Path) -> pd.DataFrame:
    """Read the CSV and drop the unnamed leftover index column."""
    df = pd.read_csv(path)
    leftover = [c for c in df.columns if str(c).strip() == "" or str(c).startswith("Unnamed")]
    return df.drop(columns=leftover)


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Apply the cleaning rules above. Returns (clean frame, report)."""
    if LABEL not in df.columns:
        raise ValueError(f"missing label column {LABEL!r}")
    report: dict = {"rows_raw": int(len(df)), "rows_per_family_raw": df[LABEL].value_counts().to_dict()}
    feats = [c for c in df.columns if c != LABEL]

    # identical features under different labels
    key = pd.util.hash_pandas_object(df[feats], index=False).to_numpy()
    conflict = df.groupby(key)[LABEL].transform("nunique").to_numpy() > 1
    report["rows_dropped_conflicting_labels"] = int(conflict.sum())
    df = df.loc[~conflict]

    # exact duplicates
    dup = df.duplicated(subset=feats + [LABEL]).to_numpy()
    report["rows_dropped_exact_duplicates"] = int(dup.sum())
    df = df.loc[~dup].copy()

    # constant columns
    constant = [c for c in feats if df[c].nunique(dropna=False) == 1]
    report["constant_columns_dropped"] = constant
    df = df.drop(columns=constant)

    # explicit "no service" level
    df["service"] = df["service"].replace(NO_SERVICE_RAW, NO_SERVICE)

    df[IS_ATTACK] = ~df[LABEL].isin(NORMAL_FAMILIES)
    df = df.reset_index(drop=True)

    report["rows_clean"] = int(len(df))
    report["rows_per_family_clean"] = df[LABEL].value_counts().to_dict()
    report["normal_rows_clean"] = int((~df[IS_ATTACK]).sum())
    report["attack_rows_clean"] = int(df[IS_ATTACK].sum())
    return df, report


def load_clean(path: str | Path) -> tuple[pd.DataFrame, dict]:
    return clean(load_raw(path))


def feature_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """(numeric columns, categorical columns) that models may see."""
    meta = {LABEL, IS_ATTACK}
    cats = [c for c in CATEGORICAL if c in df.columns]
    nums = [c for c in df.columns if c not in meta and c not in cats]
    return nums, cats
