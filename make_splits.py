"""Clean the dataset and write the frozen train/test/fold split.

Run once, from the main project folder:   python make_splits.py

"""
from data import load_clean
from splits import make_splits, save_splits

DATA_PATH = "data/RT_IOT2022.csv"
OUT_PATH = "splits/splits_seed42.json"

df, report = load_clean(DATA_PATH)
splits = make_splits(df, seed=42)
save_splits(splits, OUT_PATH)

print(f"rows: {report['rows_raw']} -> {report['rows_clean']}")
print(f"train {len(splits['train_idx'])}, test {len(splits['test_idx'])}")
print(f"wrote {OUT_PATH}")
