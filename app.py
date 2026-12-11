import os  # file checks
import joblib  # load saved bundle
import numpy as np  # numeric helpers
import shap  # explainability
import pandas as pd  # tables
import streamlit as st  # web UI
import matplotlib.pyplot as plt  # SHAP bar plot
from core import load_bundle, predict as _predict, engineer, RULE_COLS  # shared helpers

st.set_page_config(page_title="Predictive Maintenance", layout="wide")  # page settings
st.title("Hybrid Predictive Maintenance & Fault Diagnosis")  # title


@st.cache_resource  # load once, reuse across reruns
def load():
    b, ae = load_bundle()
    m = b["detector"].named_steps["m"]
    return b, ae, (shap.TreeExplainer(m) if hasattr(m, "feature_importances_") else None)  # SHAP only for tree models


b, ae, expl = load()

st.sidebar.write(f"Deployed model: **{b['best']}** (trained on {b['n_rows']} rows)")  # which model is live
st.sidebar.caption(f"split: {int((1-b['test_size'])*100)}/{int(b['test_size']*100)} stratified, seed {b['seed']}")
thr = st.sidebar.slider("Alert threshold", 0.02, 0.95, float(min(max(b["threshold"], 0.02), 0.95)))  # default = tuned threshold
t1, t2, t3, t4 = st.tabs(["Live prediction", "CSV upload", "Model comparison", "Retrain on new data"])

with t1:  # live prediction tab
    c = st.columns(6)  # one column per input
    raw = pd.DataFrame({"Type": [c[0].selectbox("Type", ["L", "M", "H"])],
                        "Air temperature [K]": [c[1].slider("Air temp [K]", 295.0, 305.0, 300.0)],
                        "Process temperature [K]": [c[2].slider("Process temp [K]", 305.0, 315.0, 310.0)],
                        "Rotational speed [rpm]": [c[3].slider("Speed [rpm]", 1100, 2900, 1500)],
                        "Torque [Nm]": [c[4].slider("Torque [Nm]", 3.0, 80.0, 40.0)],
                        "Tool wear [min]": [c[5].slider("Tool wear [min]", 0, 255, 100)]})  # sliders build one reading
    res, X = _predict(b, ae, raw, thr)  # predict
    st.metric("Status", res["status"][0], f"P(failure) = {res['failure_prob'][0]}")  # show status
    st.write("Predicted fault type:", res["fault_type"][0])  # show fault
    st.write("Rule features for this reading:", {k: float(X[k].iloc[0]) for k in RULE_COLS})  # which documented rules fire
    if expl is not None:  # SHAP only exists for tree models
        sv = expl.shap_values(b["detector"].named_steps["sc"].transform(X[b["cols"]]))  # SHAP values for this reading
        sv = sv[1][0] if isinstance(sv, list) else (sv[0, :, 1] if sv.ndim == 3 else sv[0])  # pick the failure-class values
        fig, ax = plt.subplots(figsize=(6, 3))  # create plot
        pd.Series(sv, index=b["cols"]).sort_values().plot.barh(ax=ax)  # feature contributions
        ax.set_title("SHAP: what pushed this prediction")  # title
        st.pyplot(fig)  # draw in app

with t2:  # CSV tab
    f = st.file_uploader("Upload CSV (Type + 5 sensor columns)")  # file input
    if f:  # when a file is given
        st.dataframe(_predict(b, ae, pd.read_csv(f), thr)[0])  # show predictions

with t3:  # comparison tab
    st.subheader("Model comparison (hold-out, threshold tuned on train OOF only)")
    st.caption("Accuracy is shown for completeness; because failures are rare, compare Recall, F1, and PR-AUC before choosing a threshold.")
    m = pd.read_csv("results/metrics.csv")  # metrics table
    st.dataframe(m)  # show table
    st.bar_chart(m.set_index("model")[["accuracy", "recall", "precision", "f1", "pr_auc"]])  # compare metrics
    st.subheader("Feature-engineering ablation (XGB, same split and threshold protocol)")
    st.dataframe(pd.read_csv("results/ablation.csv"))  # ablation table
    st.subheader("Recall / precision operating points of the deployed model")
    st.dataframe(pd.read_csv("results/operating_points.csv"))
    st.subheader("Documented AI4I failure rules vs recorded failure modes")
    st.dataframe(pd.read_csv("results/rule_check.csv"))
    st.subheader("Feature importance (deployed model)")
    st.dataframe(pd.read_csv("results/feature_importance.csv"))
    st.image("results/eda.png")  # EDA figure
    if os.path.exists("results/generalization.csv"):  # generalization under shift
        st.subheader("Generalization (train on first 70% of rows, test on last 30%)")
        st.dataframe(pd.read_csv("results/generalization.csv"))
    if os.path.exists("results/fault_confusion.csv"):
        st.subheader("Fault-type confusion matrix (failure rows only)")
        st.dataframe(pd.read_csv("results/fault_confusion.csv", index_col=0))

with t4:  # retraining tab
    st.write("Upload a NEW labelled CSV in the original AI4I format (Type, 5 sensor columns, Machine failure, TWF, HDF, PWF, OSF, RNF). "
             "It is cleaned, merged with the original data and all 7 models are retrained; the best one replaces the live model.")
    nf = st.file_uploader("New labelled data", key="retrain")
    if nf and st.button("Retrain all models"):
        from core import load_data, clean
        from pipeline import train_all
        new = pd.read_csv(nf)
        base = load_data()
        full = clean(pd.concat([base, new[base.columns.intersection(new.columns)]], ignore_index=True))
        with st.spinner("Retraining 8 models, including two neural networks..."):
            res, abl, macro, gen, best, _, _ = train_all(full)
        st.success(f"Retrained on {len(full)} rows. New live model: {best}")
        st.dataframe(res)
        st.cache_resource.clear()  # reload the new bundle on next run
