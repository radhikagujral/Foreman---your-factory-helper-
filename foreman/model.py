import joblib #saves and loads trained models.
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from .config import MODELS
from .db import get_conn

FEATURES = ["air_temp_k", "process_temp_k", "rpm", "torque_nm", "tool_wear_min",
            "temp_diff", "power_w", "wear_x_torque", "q_L", "q_M", "q_H"]
FLAGS = ["twf", "hdf", "pwf", "osf", "rnf"]
FAILURE_NAMES = {"twf": "tool wear failure", "hdf": "heat dissipation failure",
                 "pwf": "power failure", "osf": "overstrain failure", "rnf": "random failure"}

def add_features(df):  #feature engineerinng
    df = df.copy()
    df["temp_diff"] = df["process_temp_k"] - df["air_temp_k"]
    df["power_w"] = df["torque_nm"] * df["rpm"] * 2 * np.pi / 60
    df["wear_x_torque"] = df["tool_wear_min"] * df["torque_nm"]
    for q in ["L", "M", "H"]:  #one-hot encoding
        df[f"q_{q}"] = (df["quality"] == q).astype(int)
    return df

def train():
    with get_conn() as conn:
        df = add_features(pd.read_sql("SELECT * FROM sensor_readings", conn))
    X, y = df[FEATURES], df["failure"]

    # train 60% / validation 20% / test 20%, all stratified -keeps the same small failure rate in every split, which matters because failures are rare.
    X_tmp, X_te, y_tmp, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    X_tr, X_val, y_tr, y_val = train_test_split(X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=42)

    baseline = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))
    # Balanced gives each class a weight: total rows divided by two times the rows in that class.
    # Say a thousand rows, 970 normal and 30 failures. Normal gets a thousand over 1,940, so about 0.5. Failure gets a thousand over 60, so about 16.7.
    baseline.fit(X_tr, y_tr)
    print("Baseline PR-AUC (test):", round(average_precision_score(y_te, baseline.predict_proba(X_te)[:, 1]), 3))

    clf = XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.05,
                        scale_pos_weight=(y_tr == 0).sum() / (y_tr == 1).sum(),
                        eval_metric="aucpr", random_state=42)
    # scale_pos-weight=(number of non-failures ÷ number of failures), so failures weigh as much in total as non-failures.
    clf.fit(X_tr, y_tr)

    # choose the threshold on VALIDATION: best precision while catching >= 85% of failures
    prec, rec, thr = precision_recall_curve(y_val, clf.predict_proba(X_val)[:, 1])
    ok = np.where(rec[:-1] >= 0.85)[0]
    threshold = float(thr[ok[np.argmax(prec[ok])]])

    p_te = clf.predict_proba(X_te)[:, 1]
    pred = p_te >= threshold
    print("XGBoost PR-AUC (test):", round(average_precision_score(y_te, p_te), 3))
    print(f"Threshold {threshold:.3f} -> test precision {(pred & (y_te == 1)).sum() / max(pred.sum(), 1):.2f}, "
          f"recall {(pred & (y_te == 1)).sum() / (y_te == 1).sum():.2f}")

    # failure-type model, trained only on failures that have a type flag
    fail = df[(df["failure"] == 1) & (df[FLAGS].sum(axis=1) > 0)].copy()
    fail["ftype"] = fail[FLAGS].idxmax(axis=1)
    type_clf = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42)
    print("Failure-type CV accuracy:", cross_val_score(type_clf, fail[FEATURES], fail["ftype"], cv=5).mean().round(3))
    type_clf.fit(fail[FEATURES], fail["ftype"])

    MODELS.mkdir(exist_ok=True)
    joblib.dump({"clf": clf, "type_clf": type_clf, "threshold": threshold, "features": FEATURES,
                 "pct": df[FEATURES].quantile([0.05, 0.95]).to_dict()},
                MODELS / "failure_model.joblib")

_bundle = None

def predict_failure_risk(machine_id: str) -> dict:
    """Failure risk for a machine's latest reading, with the likely failure type and unusual readings."""
    global _bundle
    if _bundle is None:
        path = MODELS / "failure_model.joblib"
        if not path.exists():
            raise FileNotFoundError(f"No trained model at {path}. Train it first: python -m foreman.model")
        _bundle = joblib.load(path)
    b = _bundle
    with get_conn() as conn:
        row = pd.read_sql("SELECT * FROM sensor_readings WHERE machine_id = ? ORDER BY ts DESC LIMIT 1",
                          conn, params=(machine_id,))
    if row.empty:
        return {"error": f"Unknown machine {machine_id}"}
    x = add_features(row)[b["features"]]
    risk = float(b["clf"].predict_proba(x)[0, 1])
    unusual = []
    for f in ["torque_nm", "rpm", "tool_wear_min", "temp_diff", "power_w"]:
        v, lo, hi = float(x[f].iloc[0]), b["pct"][f][0.05], b["pct"][f][0.95]
        if f == "tool_wear_min" and v < lo:
            continue
        if v > hi:
            unusual.append(f"{f} = {v:.1f}, above the normal range (95th percentile {hi:.1f})")
        elif v < lo:
            unusual.append(f"{f} = {v:.1f}, below the normal range (5th percentile {lo:.1f})")
    return {"machine_id": machine_id, "reading_time": str(row["ts"].iloc[0]), "risk": round(risk, 3),
            "alert": bool(risk >= b["threshold"]),
            "likely_failure_type": FAILURE_NAMES[str(b["type_clf"].predict(x)[0])] if risk >= b["threshold"] / 2 else None,
            "unusual_readings": unusual}
    

if __name__ == "__main__":
    train()
