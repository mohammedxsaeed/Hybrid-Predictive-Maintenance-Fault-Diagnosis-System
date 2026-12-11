"""Robustness check: the same protocol over several random splits (writes results/seed_check.csv)."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import recall_score, precision_score, f1_score, average_precision_score
from core import load_data, clean, engineer, BASE_COLS, PHYS_COLS, ALL_COLS

df = clean(load_data()); y = df["Machine failure"]; X = engineer(df)
rows = []
for seed in [0, 1, 7, 42, 2024]:
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    for name, cols in [("raw + physics (v2 features)", BASE_COLS + PHYS_COLS), ("v3 (raw + physics + rules)", ALL_COLS)]:
        p = Pipeline([("sc", StandardScaler()), ("m", RandomForestClassifier(300, min_samples_leaf=2, n_jobs=-1, random_state=0))]).fit(Xtr[cols], ytr)
        s = p.predict_proba(Xte[cols])[:, 1]; pr = s >= 0.5
        rows.append({"seed": seed, "feature_set": name, "recall": recall_score(yte, pr), "precision": precision_score(yte, pr, zero_division=0),
                     "f1": f1_score(yte, pr), "pr_auc": average_precision_score(yte, s), "test_failures": int(yte.sum())})
r = pd.DataFrame(rows).round(4)
r.to_csv("results/seed_check.csv", index=False)
print(r.to_string(index=False))
print()
print(r.groupby("feature_set")[["recall", "precision", "f1", "pr_auc"]].agg(["mean", "min", "max"]).round(4).to_string())
