"""Confusion matrices from the saved final-run rows (no model is refit).

   
 python confusion.py
Rows: actual class (test normal, test seen attack, unseen held-out family).
Columns: flagged / not flagged, at the 1% and 2% budgets.
"""
import pandas as pd

FILES = {"Gradient boosting": "results/gboost_final_rows.csv",
         "Isolation Forest": "results/iforest_final_rows.csv"}
SPLITS = {"test_normal": "Normal (test)", "test_seen_attack": "Seen attack (test)",
          "unseen_attack": "Unseen family"}

rows = []
for model, path in FILES.items():
    d = pd.read_csv(path)
    for (g, s), x in d.groupby(["group", "split"]):
        for col, b in (("pred_fpr_01", "1%"), ("pred_fpr_02", "2%")):
            rows.append({"model": model, "group": g, "budget": b, "actual": SPLITS[s],
                         "flagged": int(x[col].sum()), "not_flagged": int((x[col] == 0).sum())})
cm = pd.DataFrame(rows)
cm.to_csv("results/confusion_final.csv", index=False)
pd.set_option("display.width", 200)
print(cm.to_string(index=False))
