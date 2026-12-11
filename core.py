"""Shared core: data loading/cleaning, feature engineering, autoencoder, helpers.

v3 feature engineering is physics-informed: every engineered feature is computed
ONLY from the sensor columns that are available at prediction time. No feature
uses the target or the failure-mode columns. The failure rules below are the
documented AI4I 2020 failure definitions (Saxena & Mathew); the thresholds are
constants of the dataset, not values fitted on the labels.
"""
import os  # file-path helpers
import numpy as np  # numeric arrays
import pandas as pd  # tables
import torch  # PyTorch (MLP + autoencoder)
import torch.nn as nn  # neural-network layers
from sklearn.base import BaseEstimator, ClassifierMixin  # lets the torch MLP act like a scikit-learn model

HERE = os.path.dirname(os.path.abspath(__file__))  # folder that contains this file
CSV = os.path.join(HERE, "data", "ai4i2020.csv")  # where the real dataset should be placed
MODES = ["TWF", "HDF", "PWF", "OSF", "RNF"]  # the five failure modes

# --- documented AI4I 2020 physics constants ---------------------------------
STRAIN_LIMIT = {0: 11000, 1: 12000, 2: 13000}  # overstrain limit (min*Nm) for L / M / H
HDF_DT = 8.6  # heat dissipation: dT below 8.6 K ...
HDF_RPM = 1380  # ... together with speed below 1380 rpm
PWF_LOW, PWF_HIGH = 3500.0, 9000.0  # power failure outside 3.5-9 kW
TWF_LOW, TWF_HIGH = 200, 240  # tool wear zone where TWF happens

# --- feature groups (the ablation ladder walks through them in this order) ---
BASE_COLS = ["air_temp", "process_temp", "rpm", "torque", "wear", "type_code"]  # raw sensors
PHYS_COLS = ["omega", "power", "dT", "wear_torque"]  # physics: P = torque * omega, dT, overstrain product
RULE_COLS = ["strain_ratio", "osf_flag", "hdf_risk", "hdf_flag", "pwf_flag", "twf_zone", "mode_count"]  # failure-rule features
ALL_COLS = BASE_COLS + PHYS_COLS + RULE_COLS  # every feature the final model uses
AE_COLS = BASE_COLS + ["omega", "power", "dT", "wear_torque", "strain_ratio"]  # continuous inputs of the autoencoder
RAW = BASE_COLS  # kept for backwards compatibility
ENG = PHYS_COLS + RULE_COLS


def synthetic(n=10000, seed=42):  # builds an AI4I-like dataset using the published failure rules
    r = np.random.default_rng(seed)  # reproducible random generator
    typ = r.choice(["L", "M", "H"], n, p=[0.6, 0.3, 0.1])  # product quality type
    air = 300 + 2 * r.standard_normal(n)  # air temperature in Kelvin
    proc = air + 10 + 0.7 * r.standard_normal(n)  # process temperature = air + ~10 K
    torque = r.normal(40, 10, n).clip(3)  # torque in Nm (never below 3)
    power = r.normal(6500, 1150, n)  # mechanical power in W
    rpm = (power * 60 / (2 * np.pi * torque)).clip(1168, 2886)  # speed implied by P = torque * omega
    wear = r.integers(0, 254, n)  # tool wear in minutes
    df = pd.DataFrame({"Type": typ, "Air temperature [K]": air.round(1), "Process temperature [K]": proc.round(1),
                       "Rotational speed [rpm]": rpm.round(0), "Torque [Nm]": torque.round(1), "Tool wear [min]": wear})  # assemble the table
    p = df["Torque [Nm]"] * df["Rotational speed [rpm]"] * 2 * np.pi / 60  # recompute power from rounded values
    lim = df["Type"].map({"L": 11000, "M": 12000, "H": 13000})  # overstrain limit per product type
    df["TWF"] = ((wear >= TWF_LOW) & (wear <= TWF_HIGH) & (r.random(n) < 0.03)).astype(int)  # tool wear failure
    df["HDF"] = (((proc - air) < HDF_DT) & (df["Rotational speed [rpm]"] < HDF_RPM)).astype(int)  # heat dissipation failure
    df["PWF"] = ((p < PWF_LOW) | (p > PWF_HIGH)).astype(int)  # power failure
    df["OSF"] = ((wear * df["Torque [Nm]"]) > lim).astype(int)  # overstrain failure
    df["RNF"] = (r.random(n) < 0.001).astype(int)  # random failure
    df["Machine failure"] = df[MODES].max(axis=1)  # any mode means machine failure
    return df  # return the finished table


def load_data():  # loads the real CSV if present, else the synthetic replica
    if os.path.exists(CSV):  # real dataset found
        df = pd.read_csv(CSV)  # read it
        if "Target" in df.columns and "Machine failure" not in df.columns:  # Kaggle version uses different column names
            ft = df["Failure Type"]  # text failure type per row
            df["Machine failure"] = df["Target"]  # binary failure flag
            for k, v in {"TWF": "Tool Wear Failure", "HDF": "Heat Dissipation Failure", "PWF": "Power Failure", "OSF": "Overstrain Failure", "RNF": "Random Failures"}.items():  # map names to mode columns
                df[k] = (ft == v).astype(int)  # one 0/1 column per failure mode
        return df.drop(columns=[c for c in ["UDI", "Product ID", "Target", "Failure Type"] if c in df.columns])  # drop id/label-text columns
    return synthetic()  # fallback: synthetic data


def engineer(df):  # turns raw sensor columns into the full model feature table
    X = pd.DataFrame(index=df.index)  # empty feature table
    air, proc = df["Air temperature [K]"], df["Process temperature [K]"]  # temperature columns
    rpm, tq, wear = df["Rotational speed [rpm]"], df["Torque [Nm]"], df["Tool wear [min]"]  # mechanical columns
    tc = df["Type"].map({"L": 0, "M": 1, "H": 2})  # product quality encoded as a number
    # --- group 1: raw sensors ---
    X["air_temp"], X["process_temp"], X["rpm"] = air, proc, rpm
    X["torque"], X["wear"], X["type_code"] = tq, wear, tc
    # --- group 2: physics ---
    X["omega"] = 2 * np.pi * rpm / 60  # angular speed in rad/s
    X["power"] = tq * X["omega"]  # mechanical power P = torque * omega
    X["dT"] = proc - air  # temperature difference (drives HDF)
    X["wear_torque"] = wear * tq  # overstrain product (drives OSF)
    # --- group 3: documented failure-rule features ---
    lim = tc.map(STRAIN_LIMIT)  # overstrain limit for this product type
    X["strain_ratio"] = X["wear_torque"] / lim  # > 1 means past the overstrain limit
    X["osf_flag"] = (X["strain_ratio"] > 1).astype(int)  # overstrain rule fires
    X["hdf_risk"] = (HDF_DT - X["dT"]).clip(lower=0) * (rpm < HDF_RPM)  # how deep inside the HDF corner we are
    X["hdf_flag"] = ((X["dT"] < HDF_DT) & (rpm < HDF_RPM)).astype(int)  # heat dissipation rule fires
    X["pwf_flag"] = ((X["power"] < PWF_LOW) | (X["power"] > PWF_HIGH)).astype(int)  # power rule fires
    X["twf_zone"] = wear.between(TWF_LOW, TWF_HIGH).astype(int)  # tool wear inside the TWF window
    X["mode_count"] = X["osf_flag"] + X["hdf_flag"] + X["pwf_flag"] + X["twf_zone"]  # how many rules fire at once
    return X


def rule_check(df):  # how well each documented rule matches the recorded failure-mode columns
    X = engineer(df)  # feature table
    rows = []  # one row per rule
    for mode, col in [("OSF", "osf_flag"), ("HDF", "hdf_flag"), ("PWF", "pwf_flag"), ("TWF", "twf_zone")]:  # rules with a flag column
        flag = X[col].astype(bool); act = df[mode].astype(bool)  # predicted vs recorded
        tp, fp, fn = int((flag & act).sum()), int((flag & ~act).sum()), int((~flag & act).sum())  # counts
        rows.append({"rule": col, "rows_flagged": int(flag.sum()), "rows_recorded": int(act.sum()), "caught": tp, "missed": fn,
                     "false_alarms": fp, "recall": round(tp / max(tp + fn, 1), 3), "precision": round(tp / max(tp + fp, 1), 3)})
    return pd.DataFrame(rows)


def fault_label(df):  # one fault-type label per row
    lab = df[MODES].idxmax(axis=1)  # first active mode
    lab[df[MODES].sum(axis=1) == 0] = "None"  # no mode active
    lab[(df["Machine failure"] == 1) & (lab == "None")] = "RNF"  # failure without a mode counts as random
    return lab  # label series


class AE(nn.Module):  # small autoencoder for anomaly detection
    def __init__(self, d):  # d = number of input features
        super().__init__()  # init the parent class
        self.net = nn.Sequential(nn.Linear(d, 8), nn.ReLU(), nn.Linear(8, 3), nn.ReLU(),
                                 nn.Linear(3, 8), nn.ReLU(), nn.Linear(8, d))  # encoder to 3-D bottleneck, decoder back

    def forward(self, x):  # forward pass
        return self.net(x)  # reconstruct the input


def train_ae(X, epochs=40):  # trains the autoencoder on healthy rows only
    torch.manual_seed(0)  # reproducibility
    X = torch.tensor(np.asarray(X), dtype=torch.float32)  # numpy to tensor
    ae = AE(X.shape[1])  # build the model
    opt = torch.optim.Adam(ae.parameters(), lr=1e-2)  # optimizer
    for _ in range(epochs):  # training epochs
        for i in torch.randperm(len(X)).split(256):  # shuffled mini-batches
            opt.zero_grad()  # clear old gradients
            loss = ((ae(X[i]) - X[i]) ** 2).mean()  # reconstruction error
            loss.backward()  # back-propagate
            opt.step()  # update weights
    return ae.eval()  # return in evaluation mode


def ae_score(ae, X):  # anomaly score = reconstruction error per row
    x = torch.tensor(np.asarray(X), dtype=torch.float32)  # to tensor
    with torch.no_grad():  # no gradients needed
        return ((ae(x) - x) ** 2).mean(1).numpy()  # mean squared error per row


class TorchMLP(BaseEstimator, ClassifierMixin):  # deep-learning classifier with sklearn API
    def __init__(self, epochs=40, lr=1e-3):  # hyper-parameters
        self.epochs = epochs  # number of epochs
        self.lr = lr  # learning rate

    def fit(self, X, y):  # training
        torch.manual_seed(0)  # reproducibility
        X = torch.tensor(np.asarray(X), dtype=torch.float32)  # features to tensor
        y = torch.tensor(np.asarray(y), dtype=torch.float32)  # labels to tensor
        self.classes_ = np.array([0, 1])  # binary classes
        self.net_ = nn.Sequential(nn.Linear(X.shape[1], 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))  # MLP
        opt = torch.optim.Adam(self.net_.parameters(), lr=self.lr)  # optimizer
        lossf = nn.BCEWithLogitsLoss()  # binary cross-entropy
        for _ in range(self.epochs):  # epochs
            for i in torch.randperm(len(X)).split(128):  # mini-batches
                opt.zero_grad()  # clear gradients
                lossf(self.net_(X[i]).squeeze(1), y[i]).backward()  # loss + back-prop
                opt.step()  # update weights
        return self  # sklearn convention

    def predict_proba(self, X):  # probability output
        with torch.no_grad():  # inference only
            p = torch.sigmoid(self.net_(torch.tensor(np.asarray(X), dtype=torch.float32))).squeeze(1).numpy()  # failure probability
        return np.c_[1 - p, p]  # [P(healthy), P(failure)]

    def predict(self, X):  # hard labels
        return (self.predict_proba(X)[:, 1] > 0.5).astype(int)  # hard labels


class TorchDNN(BaseEstimator, ClassifierMixin):  # deeper, regularized neural network
    def __init__(self, epochs=80, lr=5e-4, dropout=0.20, pos_weight=2.5):
        self.epochs = epochs
        self.lr = lr
        self.dropout = dropout
        self.pos_weight = pos_weight

    def fit(self, X, y):
        torch.manual_seed(7)
        X = torch.tensor(np.asarray(X), dtype=torch.float32)
        y = torch.tensor(np.asarray(y), dtype=torch.float32)
        self.classes_ = np.array([0, 1])
        self.net_ = nn.Sequential(
            nn.Linear(X.shape[1], 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(self.dropout),
            nn.Linear(64, 32), nn.ReLU(), nn.Dropout(self.dropout),
            nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1)
        )
        opt = torch.optim.AdamW(self.net_.parameters(), lr=self.lr, weight_decay=1e-4)
        lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(self.pos_weight))
        self.net_.train()
        for _ in range(self.epochs):
            for i in torch.randperm(len(X)).split(128):
                opt.zero_grad()
                lossf(self.net_(X[i]).squeeze(1), y[i]).backward()
                opt.step()
        self.net_.eval()
        return self

    def predict_proba(self, X):
        self.net_.eval()
        with torch.no_grad():
            p = torch.sigmoid(self.net_(torch.tensor(np.asarray(X), dtype=torch.float32))).squeeze(1).numpy()
        return np.c_[1 - p, p]

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] > 0.5).astype(int)


NUM = ["Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]  # numeric sensor columns


def clean(df):  # data-cleaning step applied to the whole dataset before splitting
    n0 = len(df)  # remember starting row count
    df = df.drop_duplicates().copy()  # remove exact duplicate rows
    for c in NUM:  # loop over sensor columns
        df[c] = pd.to_numeric(df[c], errors="coerce")  # force numbers; bad text becomes NaN
    missing = int(df[NUM + ["Type"]].isna().any(axis=1).sum())  # count rows with missing values
    df = df.dropna(subset=NUM + ["Type"])  # drop rows with missing values
    df = df[df["Type"].isin(["L", "M", "H"])]  # keep only valid product types
    df = df[(df["Rotational speed [rpm]"] > 0) & (df["Torque [Nm]"] > 0) & (df["Tool wear [min]"] >= 0)]  # remove physically impossible values
    df = df[df["Air temperature [K]"].between(250, 400) & df["Process temperature [K]"].between(250, 400)]  # temperatures must be sensible Kelvin values
    df = df.reset_index(drop=True)  # tidy the row index
    print(f"cleaning: {n0} -> {len(df)} rows (missing-value rows found: {missing})")  # short report
    return df  # cleaned table


def load_bundle(folder="."):  # loads trained bundle + autoencoder (used by app and notebook)
    import joblib
    b = joblib.load(os.path.join(folder, "models", "bundle.joblib"))  # trained bundle
    ae = AE(b["d"]); ae.load_state_dict(torch.load(os.path.join(folder, "models", "ae.pt"), weights_only=True)); ae.eval()  # autoencoder
    return b, ae


def predict(b, ae, raw, thr=None):  # full hybrid pipeline on raw rows -> (result table, feature table)
    thr = b["threshold"] if thr is None else thr  # default = tuned threshold
    X = engineer(raw)  # all features
    X["ae_score"] = ae_score(ae, b["ae_scaler"].transform(X[b["ae_cols"]]))  # anomaly score (model may ignore it)
    prob = b["detector"].predict_proba(X[b["cols"]])[:, 1] if hasattr(b["detector"], "predict_proba") else 1 / (1 + np.exp(-b["detector"].decision_function(X[b["cols"]])))  # failure probability
    out = raw.copy()
    out["failure_prob"] = prob.round(3)
    out["status"] = np.where(prob >= thr, "FAILURE RISK", "OK")
    out["fault_type"] = b["le"].inverse_transform(b["fault"].predict(X[b["fault"].feature_names_in_]))
    out.loc[prob < thr, "fault_type"] = "-"  # no fault when healthy
    return out, X
