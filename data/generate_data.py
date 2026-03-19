"""
Dataset Generator — Automated Cheque Processing System
Generates realistic cheque transaction records with OCR confidence scores,
fraud indicators, bank data, and processing metadata.
"""

import pandas as pd
import numpy as np
import random
import os
from datetime import datetime, timedelta
from faker import Faker

fake = Faker()
random.seed(55)
np.random.seed(55)

OUTPUT_DIR = os.path.dirname(__file__)

BANKS        = ["Chase", "Bank of America", "Wells Fargo", "Citibank", "US Bank",
                "PNC Bank", "TD Bank", "Capital One", "Regions Bank", "SunTrust"]
ACCOUNT_TYPES= ["Checking", "Savings", "Business Checking", "Business Savings"]
REJECT_REASONS=["Signature Mismatch", "Insufficient Funds", "Account Closed",
                "Amount Mismatch", "Stale Cheque", "Stop Payment", "Invalid MICR",
                "Duplicate Cheque", "Altered Cheque", None]
FRAUD_TYPES  = ["Forged Signature", "Altered Amount", "Counterfeit", "Account Takeover",
                "Check Kiting", None, None, None, None, None]  # weighted toward None
BRANCHES     = [f"Branch_{i:03d}" for i in range(1, 31)]

START  = datetime(2022, 1, 1)
END    = datetime(2025, 12, 31)
N      = 80_000


def random_date(start, end):
    return start + timedelta(seconds=random.randint(0, int((end - start).total_seconds())))


def generate_cheques():
    print("Generating cheque transactions...")
    records = []
    for i in range(N):
        date          = random_date(START, END)
        amount        = round(np.random.lognormal(7.5, 1.2), 2)
        bank          = random.choice(BANKS)
        acct_type     = random.choice(ACCOUNT_TYPES)
        branch        = random.choice(BRANCHES)

        # OCR simulation
        ocr_conf      = round(np.random.beta(9, 1.5), 4)   # mostly high confidence
        amount_conf   = round(np.random.beta(8, 1.5), 4)
        sig_conf      = round(np.random.beta(7, 2.0), 4)
        micr_conf     = round(np.random.beta(9, 1.2), 4)

        # Processing outcome
        fraud_flag    = random.random() < 0.04             # 4% fraud rate
        fraud_type    = random.choice(FRAUD_TYPES) if fraud_flag else None
        low_conf      = ocr_conf < 0.70 or sig_conf < 0.65
        reject_flag   = fraud_flag or low_conf or random.random() < 0.05
        reject_reason = random.choice(REJECT_REASONS[:-1]) if reject_flag and not fraud_flag else None

        status        = ("Rejected" if reject_flag and not fraud_flag
                         else "Fraud Detected" if fraud_flag
                         else "Processed")

        processing_ms = int(np.random.lognormal(6, 0.5))   # processing time in ms
        manual_review = low_conf or fraud_flag

        records.append({
            "cheque_id":         f"CHQ-{i+1:08d}",
            "date":              date.strftime("%Y-%m-%d"),
            "year":              date.year,
            "month":             date.month,
            "quarter":           f"Q{(date.month-1)//3+1}",
            "bank":              bank,
            "account_type":      acct_type,
            "branch":            branch,
            "amount":            amount,
            "amount_band":       ("<1K" if amount < 1000 else "<5K" if amount < 5000
                                  else "<25K" if amount < 25000 else "25K+"),
            "ocr_confidence":    ocr_conf,
            "amount_confidence": amount_conf,
            "signature_confidence": sig_conf,
            "micr_confidence":   micr_conf,
            "avg_confidence":    round((ocr_conf + amount_conf + sig_conf + micr_conf) / 4, 4),
            "is_fraud":          fraud_flag,
            "fraud_type":        fraud_type,
            "is_rejected":       reject_flag,
            "reject_reason":     reject_reason,
            "status":            status,
            "requires_manual_review": manual_review,
            "processing_time_ms": processing_ms,
            "account_age_days":  random.randint(30, 5000),
            "prior_cheques":     random.randint(0, 500),
            "anomaly_score":     round(np.random.beta(1.5, 8) if not fraud_flag else np.random.beta(5, 2), 4),
        })
    return pd.DataFrame(records)


def generate_branch_summary(df):
    print("Generating branch performance summary...")
    summary = df.groupby("branch").agg(
        total_cheques    = ("cheque_id",       "count"),
        total_amount     = ("amount",          "sum"),
        fraud_count      = ("is_fraud",        "sum"),
        rejected_count   = ("is_rejected",     "sum"),
        manual_reviews   = ("requires_manual_review", "sum"),
        avg_ocr_conf     = ("ocr_confidence",  "mean"),
        avg_proc_time_ms = ("processing_time_ms", "mean"),
    ).reset_index()
    summary["fraud_rate"]     = (summary["fraud_count"] / summary["total_cheques"] * 100).round(2)
    summary["rejection_rate"] = (summary["rejected_count"] / summary["total_cheques"] * 100).round(2)
    summary["avg_amount"]     = (summary["total_amount"] / summary["total_cheques"]).round(2)
    return summary


if __name__ == "__main__":
    cheques  = generate_cheques()
    branches = generate_branch_summary(cheques)

    cheques.to_csv( f"{OUTPUT_DIR}/cheque_transactions.csv", index=False)
    branches.to_csv(f"{OUTPUT_DIR}/branch_summary.csv",      index=False)

    print(f"\n✅ Cheques:   {len(cheques):,} records")
    print(f"✅ Branches:  {len(branches):,} branches")
    print(f"Files saved to: {OUTPUT_DIR}")
