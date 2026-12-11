"""Train everything: python train.py  (same code path as the app's Retrain tab)."""
import os
for d in ["data", "models", "results"]: os.makedirs(d, exist_ok=True)
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from core import load_data, clean, engineer, rule_check, MODES
from pipeline import train_all

df = clean(load_data())
df.to_csv("results/cleaned_dataset.csv", index=False)
y, X = df["Machine failure"], engineer(df)
print(f"rows={len(df)}  failure rate={y.mean():.3%}")

fig, ax = plt.subplots(2, 2, figsize=(15, 9))  # EDA figure
y.value_counts().plot.bar(ax=ax[0, 0], title="Class imbalance (0=ok, 1=failure)")
df[MODES].sum().plot.bar(ax=ax[0, 1], title="Failures per mode")
c = X.assign(failure=y).corr(); ax[1, 0].imshow(c, cmap="coolwarm"); ax[1, 0].set_title("Feature correlation")
ax[1, 0].set_xticks(range(len(c))); ax[1, 0].set_xticklabels(c.columns, rotation=90, fontsize=6)
ax[1, 0].set_yticks(range(len(c))); ax[1, 0].set_yticklabels(c.columns, fontsize=6)
rc = rule_check(df)
rc.set_index("rule")[["caught", "missed", "false_alarms"]].plot.bar(ax=ax[1, 1], title="Documented failure rule vs recorded modes")
plt.tight_layout(); plt.savefig("results/eda.png", dpi=120)
rc.to_csv("results/rule_check.csv", index=False)
print(rc.to_string(index=False))

res, abl, macro, gen, best, Xte, _ = train_all(df)
print(res.to_string(index=False)); print(abl.to_string(index=False))
print("Deployed:", best, "| fault macro-F1:", round(macro, 3)); print(gen)
df.loc[Xte.index[:25], ["Type"] + [c for c in df.columns if "[" in c]].to_csv("data/sample_upload.csv", index=False)  # sample CSV for the app
