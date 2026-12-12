import pandas as pd
from sklearn.metrics import roc_auc_score

files = {"gboost": "results/gboost_final_rows.csv",
         "mlp": "results/mlp_final_rows.csv",
         "iforest": "results/iforest_final_rows.csv"}
out = []
for model, path in files.items():
    d = pd.read_csv(path)
    for g, gd in d.groupby("group"):
        tn = gd[gd["split"] == "test_normal"]
        ua = gd[gd["split"] == "unseen_attack"]
        sa = gd[gd["split"] == "test_seen_attack"]
        y = [0] * len(tn) + [1] * len(ua)
        out.append({"model": model, "group": g,
                    "false_alarm_1": tn["pred_fpr_01"].mean(), "false_alarm_2": tn["pred_fpr_02"].mean(),
                    "unseen_1": ua["pred_fpr_01"].mean(), "unseen_2": ua["pred_fpr_02"].mean(),
                    "seen_1": sa["pred_fpr_01"].mean(),
                    "auc": roc_auc_score(y, pd.concat([tn["score"], ua["score"]]))})
        if g == "NMAP_ALL":
            for fam, fd in ua.groupby("attack_type"):
                out.append({"model": model, "group": "  " + fam,
                            "unseen_1": fd["pred_fpr_01"].mean(), "unseen_2": fd["pred_fpr_02"].mean()})
print(pd.DataFrame(out).round(3).to_string(index=False))