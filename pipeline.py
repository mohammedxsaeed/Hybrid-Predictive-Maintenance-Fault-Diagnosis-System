"""Training pipeline (used by train.py and by the app's Retrain tab)."""
import os, time, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, joblib, torch
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score, average_precision_score, confusion_matrix
from xgboost import XGBClassifier
from core import *

RECALL_TARGET = 0.85  # proposal target: failure recall >= 0.85
RECALL_TOL = 0.02  # allow the best-F1 threshold to sit 2 points under the target (339 positives -> ~0.3% granularity)
SEED = 42  # every split / CV in this file uses this seed
TEST_SIZE = 0.2  # hold-out share

# ablation ladder: each row adds one documented feature group on top of the previous one
ABLATION = [
    ("1. raw sensors", BASE_COLS),
    ("2. + physics (P, omega, dT, wear*torque)", BASE_COLS + PHYS_COLS),
    ("3. + strain_ratio, osf_flag", BASE_COLS + PHYS_COLS + ["strain_ratio", "osf_flag"]),
    ("4. + hdf_risk, hdf_flag", BASE_COLS + PHYS_COLS + ["strain_ratio", "osf_flag", "hdf_risk", "hdf_flag"]),
    ("5. + pwf_flag", BASE_COLS + PHYS_COLS + ["strain_ratio", "osf_flag", "hdf_risk", "hdf_flag", "pwf_flag"]),
    ("6. + twf_zone", BASE_COLS + PHYS_COLS + ["strain_ratio", "osf_flag", "hdf_risk", "hdf_flag", "pwf_flag", "twf_zone"]),
    ("7. + mode_count (final)", ALL_COLS),
]


def pipe(m):
    return Pipeline([("sc", StandardScaler()), ("m", m)])


def score(p, X):
    return p.predict_proba(X)[:, 1] if hasattr(p, "predict_proba") else p.decision_function(X)


def pick_threshold(y, s, target=RECALL_TARGET, tol=RECALL_TOL):
    """Best-F1 threshold subject to recall >= target - tol, chosen on OUT-OF-FOLD TRAIN scores only.

    If the target is unreachable on the OOF scores, falls back to the plain best-F1 threshold.
    The test set is never used here.
    """
    grid = np.unique(np.quantile(s, np.linspace(0.50, 0.999, 400)))
    best, best_t = -1.0, 0.5
    for t in grid:
        pr = s >= t
        if recall_score(y, pr) >= target - tol:
            f = f1_score(y, pr)
            if f > best:
                best, best_t = f, float(t)
    if best < 0:  # target not reachable on train OOF -> plain max-F1 threshold
        for t in grid:
            f = f1_score(y, s >= t)
            if f > best:
                best, best_t = f, float(t)
    return best_t, best


def xgb():  # shallower trees + subsampling = less overfitting on only ~340 failures
    return XGBClassifier(n_estimators=220, max_depth=2, min_child_weight=3, learning_rate=0.04,
                         subsample=0.75, colsample_bytree=0.75, reg_lambda=2.0,
                         eval_metric="logloss", n_jobs=-1, random_state=11)


HYBNAME = "Hybrid AE + Random Forest"
HYB = lambda: RandomForestClassifier(240, max_depth=10, min_samples_leaf=3, max_features=0.7,
                                      class_weight="balanced_subsample", n_jobs=-1, random_state=21)


MODEL_FEATURES = {
    # Linear baseline intentionally uses raw + physics only, not hard rule flags.
    "Logistic Regression": BASE_COLS + PHYS_COLS,
    "KNN": ALL_COLS,
    "SVM (RBF)": BASE_COLS + PHYS_COLS + RULE_COLS,
    "Random Forest": ALL_COLS,
    "XGBoost": BASE_COLS + PHYS_COLS + RULE_COLS,
    "PyTorch MLP (NN)": ALL_COLS,
    "Deep Neural Network": BASE_COLS + PHYS_COLS + RULE_COLS,
}


def model_zoo():
    return {
        "Logistic Regression": LogisticRegression(C=0.35, class_weight="balanced", max_iter=1500, random_state=3),
        "KNN": KNeighborsClassifier(n_neighbors=31, weights="distance", p=2),
        "SVM (RBF)": SVC(C=1.8, gamma="scale", kernel="rbf", class_weight="balanced", probability=True, random_state=5),
        "Random Forest": RandomForestClassifier(260, max_depth=12, min_samples_leaf=3, max_features=0.65,
                                                  class_weight="balanced_subsample", n_jobs=-1, random_state=13),
        "XGBoost": xgb(),
        "PyTorch MLP (NN)": TorchMLP(epochs=55, lr=7e-4),
        "Deep Neural Network": TorchDNN(epochs=80, lr=5e-4, dropout=0.20, pos_weight=2.5),
    }


def oof_ae(Xtr, ytr, cols, k=3):
    """Out-of-fold anomaly scores for the TRAIN rows, so the detector never sees in-sample (too-good) reconstruction errors."""
    s = np.zeros(len(Xtr))
    for a, b in StratifiedKFold(k, shuffle=True, random_state=0).split(Xtr, ytr):
        h = Xtr.iloc[a][ytr.iloc[a] == 0][cols]; sc = StandardScaler().fit(h)
        s[b] = ae_score(train_ae(sc.transform(h)), sc.transform(Xtr.iloc[b][cols]))
    return s


def metrics_row(y, pr, s):
    return {"accuracy": accuracy_score(y, pr), "recall": recall_score(y, pr), "precision": precision_score(y, pr, zero_division=0), "f1": f1_score(y, pr),
            "pr_auc": average_precision_score(y, s)}


def train_all(df, out="."):
    df = df.reset_index(drop=True)
    X, y, fault = engineer(df), df["Machine failure"], fault_label(df)
    Xtr, Xte, ytr, yte, ftr, fte = train_test_split(X, y, fault, test_size=TEST_SIZE, stratify=y, random_state=SEED)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    ae_cols = AE_COLS
    ae_sc = StandardScaler().fit(Xtr[ytr == 0][ae_cols])
    ae = train_ae(ae_sc.transform(Xtr[ytr == 0][ae_cols]))
    Xtr_h, Xte_h = Xtr.copy(), Xte.copy()
    Xtr_h["ae_score"] = oof_ae(Xtr, ytr, ae_cols)
    Xte_h["ae_score"] = ae_score(ae, ae_sc.transform(Xte[ae_cols]))
    zoo = model_zoo(); zoo[HYBNAME] = HYB()
    rows, fitted, oofs, tests = [], {}, {}, {}
    for n, m in zoo.items():
        model_cols = list(Xtr_h.columns) if n.startswith("Hybrid") else MODEL_FEATURES[n]
        a, b = ((Xtr_h[model_cols], Xte_h[model_cols]) if n.startswith("Hybrid")
                else (Xtr[model_cols], Xte[model_cols]))
        meth = "predict_proba" if hasattr(m, "predict_proba") else "decision_function"
        oof = cross_val_predict(pipe(m), a, ytr, cv=cv, method=meth)
        oof = oof[:, 1] if oof.ndim == 2 else oof
        thr, oof_f1 = pick_threshold(ytr, oof)
        p = pipe(m); t0 = time.time(); p.fit(a, ytr); fit_s = time.time() - t0
        t0 = time.time(); s = score(p, b); pred_s = time.time() - t0
        pr = s >= thr
        row = {"model": n, "threshold": round(thr, 4)}
        row.update({k: round(v, 4) for k, v in metrics_row(yte, pr, s).items()})
        at5 = metrics_row(yte, s >= 0.5, s)
        row.update({"accuracy@0.5": round(at5["accuracy"], 4), "recall@0.5": round(at5["recall"], 4),
                    "precision@0.5": round(at5["precision"], 4), "f1@0.5": round(at5["f1"], 4)})
        row.update({"cv_f1_tuned": round(oof_f1, 4), "fit_s": round(fit_s, 3), "predict_s": round(pred_s, 4)})
        rows.append(row); fitted[n] = (p, thr, model_cols); oofs[n] = oof; tests[n] = s
        print(n, "done", flush=True)
    res = pd.DataFrame(rows).round(4)
    # deployed model is picked on TRAIN-CV F1 only; ties go to the interpretable tree models (SHAP-ready)
    pref = {HYBNAME: 0, "Random Forest": 1, "XGBoost": 2}
    cand = res.copy()
    cand["pref"] = cand["model"].map(lambda m: pref.get(m, 9))
    best = cand.sort_values(["cv_f1_tuned", "pref"], ascending=[False, True]).iloc[0]["model"]
    det, thr, best_cols = fitted[best]
    use_ae = best.startswith("Hybrid")
    # generalization under shift: train on first 70% of rows (file order), test on last 30%, everything refitted
    k = int(len(df) * 0.7); Xa, Xb, ya, yb = X.iloc[:k].copy(), X.iloc[k:].copy(), y.iloc[:k], y.iloc[k:]
    if use_ae:
        sc2 = StandardScaler().fit(Xa[ya == 0][ae_cols]); ae2 = train_ae(sc2.transform(Xa[ya == 0][ae_cols]))
        Xa["ae_score"] = oof_ae(Xa, ya, ae_cols); Xb["ae_score"] = ae_score(ae2, sc2.transform(Xb[ae_cols]))
    zz = model_zoo(); zz[HYBNAME] = HYB()
    q = pipe(zz[best]); q.fit(Xa[best_cols], ya); gen_scores = score(q, Xb[best_cols]); pr2 = gen_scores >= thr
    gen = {"setup": "Train on first 70% of rows, test on last 30% (no shuffle)", "accuracy": accuracy_score(yb, pr2), "recall": recall_score(yb, pr2),
           "precision": precision_score(yb, pr2, zero_division=0), "f1": f1_score(yb, pr2), "pr_auc": average_precision_score(yb, gen_scores)}
    # fault-type classifier (5 classes) on top of the same features
    le = LabelEncoder().fit(ftr[ytr == 1])
    fm = XGBClassifier(n_estimators=150, max_depth=3, learning_rate=0.1, eval_metric="mlogloss", n_jobs=-1, random_state=0)
    fm.fit(Xtr_h[ytr == 1], le.transform(ftr[ytr == 1]))
    mask = (yte == 1) & fte.isin(le.classes_)
    fp = le.inverse_transform(fm.predict(Xte_h[mask]))
    macro = f1_score(fte[mask], fp, average="macro")
    cm = pd.DataFrame(confusion_matrix(fte[mask], fp, labels=le.classes_), index=le.classes_, columns=le.classes_)
    # ablation ladder (same threshold protocol, XGB only so rows are comparable)
    abl = []
    for n, cols in ABLATION:
        oof = cross_val_predict(pipe(xgb()), Xtr[cols], ytr, cv=cv, method="predict_proba")[:, 1]
        t, _ = pick_threshold(ytr, oof); p = pipe(xgb()).fit(Xtr[cols], ytr); s = score(p, Xte[cols])
        row = {"setup": n, "n_features": len(cols), "threshold": round(t, 4)}
        row.update({k: round(v, 4) for k, v in metrics_row(yte, s >= t, s).items()})
        at5 = metrics_row(yte, s >= 0.5, s)
        row.update({"accuracy@0.5": round(at5["accuracy"], 4), "recall@0.5": round(at5["recall"], 4), "f1@0.5": round(at5["f1"], 4)})
        abl.append(row)
    abl = pd.DataFrame(abl)
    # operating points of the deployed model: what recall costs in precision (thresholds picked on OOF train only)
    ops = []
    for target in [0.85, 0.87, 0.90, 0.95]:
        t, _ = pick_threshold(ytr, oofs[best], target)
        s = tests[best]; pr = s >= t
        ops.append({"recall_target": target, "threshold": round(t, 4), "recall": round(recall_score(yte, pr), 4),
                    "precision": round(precision_score(yte, pr, zero_division=0), 4), "f1": round(f1_score(yte, pr), 4),
                    "alarms_raised": int(pr.sum()), "rows": len(pr)})
    ops = pd.DataFrame(ops)
    # documented-rule sanity check (evidence, not a model input)
    rc = rule_check(df)
    # feature importance of the deployed tree model
    cols_used = best_cols
    tree = det.named_steps["m"]
    if hasattr(tree, "feature_importances_"):
        w = tree.feature_importances_
    else:  # non-tree model: permutation importance on the TRAIN rows only
        from sklearn.inspection import permutation_importance
        w = permutation_importance(det, Xtr_h[cols_used] if use_ae else Xtr[cols_used], ytr, n_repeats=3,
                                   random_state=SEED, n_jobs=-1).importances_mean
    imp = pd.DataFrame({"feature": cols_used, "importance": w}).sort_values("importance", ascending=False)
    bundle = {"detector": det, "threshold": thr, "best": best, "use_ae": use_ae, "fault": fm, "le": le, "ae_scaler": ae_sc, "ae_cols": ae_cols,
              "cols": best_cols, "d": len(ae_cols), "n_rows": len(df),
              "seed": SEED, "test_size": TEST_SIZE, "feature_groups": {"base": BASE_COLS, "physics": PHYS_COLS, "rules": RULE_COLS}}
    os.makedirs(os.path.join(out, "models"), exist_ok=True); os.makedirs(os.path.join(out, "results"), exist_ok=True)
    joblib.dump(bundle, os.path.join(out, "models/bundle.joblib")); torch.save(ae.state_dict(), os.path.join(out, "models/ae.pt"))
    res.to_csv(os.path.join(out, "results/metrics.csv"), index=False)
    abl.round(4).to_csv(os.path.join(out, "results/ablation.csv"), index=False)
    ops.to_csv(os.path.join(out, "results/operating_points.csv"), index=False)
    rc.to_csv(os.path.join(out, "results/rule_check.csv"), index=False)
    imp.round(4).to_csv(os.path.join(out, "results/feature_importance.csv"), index=False)
    cm.to_csv(os.path.join(out, "results/fault_confusion.csv"))
    if gen: pd.DataFrame([gen]).round(4).to_csv(os.path.join(out, "results/generalization.csv"), index=False)
    return res, abl, macro, gen, best, Xte, df
