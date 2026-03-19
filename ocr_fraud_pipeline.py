"""
OCR Pipeline & Fraud Detection ETL — Automated Cheque Processing System
Simulates OCR field extraction, applies anomaly detection for fraud,
engineers risk features, and outputs structured analytics data.
"""

import pandas as pd
import numpy as np
import logging
import os
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, roc_auc_score

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

BASE = os.path.dirname(__file__)
DATA = os.path.join(BASE, "data")
OUT  = os.path.join(BASE, "outputs")
os.makedirs(OUT, exist_ok=True)


def extract():
    log.info("EXTRACT ▸ Loading cheque data...")
    cheques  = pd.read_csv(os.path.join(DATA, "cheque_transactions.csv"), parse_dates=["date"])
    branches = pd.read_csv(os.path.join(DATA, "branch_summary.csv"))
    log.info(f"  Cheques: {len(cheques):,} | Branches: {len(branches):,}")
    return cheques, branches


def validate(cheques):
    log.info("VALIDATE ▸ Running data quality checks...")
    issues = 0
    for col in ["cheque_id", "date", "amount", "bank", "status"]:
        n = cheques[col].isnull().sum()
        if n:
            log.warning(f"  '{col}' has {n} nulls")
            issues += 1
    neg = (cheques["amount"] <= 0).sum()
    if neg:
        log.warning(f"  {neg} non-positive amount values")
        issues += 1
    dups = cheques["cheque_id"].duplicated().sum()
    if dups:
        log.warning(f"  {dups} duplicate cheque IDs")
        issues += 1
    if issues == 0:
        log.info("  ✓ All quality checks passed")


def transform(cheques):
    log.info("TRANSFORM ▸ Engineering fraud detection features...")

    cheques = cheques.copy()

    # ── OCR quality flag
    cheques["ocr_quality"]     = pd.cut(
        cheques["avg_confidence"],
        bins=[0, 0.60, 0.75, 0.90, 1.01],
        labels=["Poor", "Fair", "Good", "Excellent"]
    )

    # ── Risk score composite
    cheques["ocr_risk"]        = (1 - cheques["avg_confidence"])
    cheques["amount_risk"]     = np.log1p(cheques["amount"]) / np.log1p(cheques["amount"].max())
    cheques["velocity_risk"]   = (cheques["prior_cheques"] / cheques["prior_cheques"].max())
    cheques["risk_score"]      = (
        0.40 * cheques["ocr_risk"] +
        0.30 * cheques["anomaly_score"] +
        0.20 * cheques["amount_risk"] +
        0.10 * cheques["velocity_risk"]
    ).round(4)

    cheques["risk_tier"] = pd.cut(
        cheques["risk_score"],
        bins=[0, 0.20, 0.40, 0.60, 1.01],
        labels=["Low", "Medium", "High", "Critical"]
    )

    log.info("  ✓ OCR quality flags assigned")
    log.info("  ✓ Risk scores computed")

    # ── Isolation Forest anomaly detection
    log.info("ML ▸ Training Isolation Forest anomaly detector...")
    features = ["amount", "ocr_confidence", "signature_confidence",
                "micr_confidence", "anomaly_score", "prior_cheques", "account_age_days"]
    X = cheques[features].fillna(0)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    iso = IsolationForest(contamination=0.04, random_state=42, n_estimators=100)
    cheques["isolation_score"]    = iso.fit_predict(X_scaled)
    cheques["anomaly_detected"]   = cheques["isolation_score"] == -1
    log.info(f"  Anomalies detected: {cheques['anomaly_detected'].sum():,}")

    # ── Fraud prediction model
    log.info("ML ▸ Training fraud classifier (Logistic Regression)...")
    X_fraud = cheques[features].fillna(0)
    y_fraud = cheques["is_fraud"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X_fraud, y_fraud, test_size=0.2, random_state=42, stratify=y_fraud
    )
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)
    lr = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    lr.fit(X_train_s, y_train)
    y_pred  = lr.predict(X_test_s)
    y_proba = lr.predict_proba(X_test_s)[:, 1]
    acc     = accuracy_score(y_test, y_pred)
    auc     = roc_auc_score(y_test, y_proba)
    log.info(f"  Fraud Model Accuracy: {acc:.3f} | AUC-ROC: {auc:.3f}")

    X_all_s = scaler.transform(X_fraud)
    cheques["fraud_probability"] = lr.predict_proba(X_all_s)[:, 1].round(4)
    cheques["model_fraud_flag"]  = (cheques["fraud_probability"] > 0.5).astype(int)

    log.info("  ✓ Fraud classification complete")
    return cheques, acc, auc


def load(cheques, branches):
    log.info("LOAD ▸ Writing outputs...")
    cheques.to_csv( os.path.join(OUT, "processed_cheques.csv"),  index=False)
    branches.to_csv(os.path.join(OUT, "branch_performance.csv"), index=False)

    fraud_cases = cheques[cheques["is_fraud"] | cheques["anomaly_detected"]]
    fraud_cases.to_csv(os.path.join(OUT, "fraud_cases.csv"), index=False)

    log.info(f"  Wrote processed_cheques.csv: {len(cheques):,} rows")
    log.info(f"  Wrote fraud_cases.csv:       {len(fraud_cases):,} rows")


def summary(cheques, acc, auc):
    total     = len(cheques)
    fraud     = cheques["is_fraud"].sum()
    processed = (cheques["status"] == "Processed").sum()
    manual    = cheques["requires_manual_review"].sum()
    avg_conf  = cheques["avg_confidence"].mean()

    print("\n" + "═" * 55)
    print("  CHEQUE PROCESSING — PIPELINE SUMMARY")
    print("═" * 55)
    print(f"  Total Cheques        : {total:>12,}")
    print(f"  Successfully Processed: {processed:>11,}")
    print(f"  Fraud Cases Detected : {fraud:>12,}")
    print(f"  Manual Reviews Needed: {manual:>12,}")
    print(f"  Avg OCR Confidence   : {avg_conf:>12.3f}")
    print(f"  Fraud Model Accuracy : {acc*100:>11.1f}%")
    print(f"  Fraud Model AUC-ROC  : {auc:>12.3f}")
    print("═" * 55 + "\n")


if __name__ == "__main__":
    cheques, branches = extract()
    validate(cheques)
    cheques, acc, auc = transform(cheques)
    load(cheques, branches)
    summary(cheques, acc, auc)
    log.info("✅ OCR & Fraud Detection pipeline complete.")
