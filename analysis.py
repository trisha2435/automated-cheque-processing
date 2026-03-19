"""
Cheque Processing System — Dashboard Visualization
5 dashboard charts: OCR quality, fraud detection, branch performance,
risk distribution, and processing efficiency.
Run after ocr_fraud_pipeline.py.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import warnings, os

warnings.filterwarnings("ignore")

BASE = os.path.dirname(__file__)
OUT  = os.path.join(BASE, "outputs")
VIZ  = os.path.join(BASE, "dashboards")
os.makedirs(VIZ, exist_ok=True)

PALETTE = ["#2ECC71","#E74C3C","#3498DB","#F39C12","#9B59B6",
           "#1ABC9C","#E67E22","#34495E","#E91E63","#00BCD4"]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.3,
})


def load():
    cheques  = pd.read_csv(os.path.join(OUT, "processed_cheques.csv"),  parse_dates=["date"])
    branches = pd.read_csv(os.path.join(OUT, "branch_performance.csv"))
    fraud    = pd.read_csv(os.path.join(OUT, "fraud_cases.csv"),         parse_dates=["date"])
    return cheques, branches, fraud


def plot_executive(cheques):
    fig, axes = plt.subplots(2, 3, figsize=(20, 10))
    fig.suptitle("Cheque Processing — Executive Overview", fontsize=16, fontweight="bold")

    status = cheques["status"].value_counts()
    colors_s = {"Processed": "#2ECC71", "Rejected": "#F39C12", "Fraud Detected": "#E74C3C"}
    axes[0,0].bar(status.index, status.values,
                  color=[colors_s.get(s,"gray") for s in status.index], edgecolor="white", width=0.5)
    axes[0,0].set_title("Processing Outcomes")
    axes[0,0].yaxis.set_major_formatter(mtick.FuncFormatter(lambda x,_: f"{int(x):,}"))

    mo_vol = cheques.groupby(cheques["date"].dt.to_period("M"))["cheque_id"].count()
    mo_vol.index = mo_vol.index.to_timestamp()
    axes[0,1].fill_between(mo_vol.index, mo_vol.values, alpha=0.3, color="#3498DB")
    axes[0,1].plot(mo_vol.index, mo_vol.values, color="#3498DB", linewidth=2)
    axes[0,1].set_title("Monthly Cheque Volume")
    axes[0,1].tick_params(axis="x", rotation=30)

    axes[0,2].hist(cheques["avg_confidence"], bins=30, color="#9B59B6", edgecolor="white", alpha=0.85)
    axes[0,2].axvline(cheques["avg_confidence"].mean(), color="#E74C3C", linestyle="--", linewidth=2,
                      label=f"Mean: {cheques['avg_confidence'].mean():.3f}")
    axes[0,2].set_title("OCR Confidence Distribution")
    axes[0,2].legend()

    ocr_q = cheques["ocr_quality"].value_counts().reindex(["Excellent","Good","Fair","Poor"]).fillna(0)
    axes[1,0].pie(ocr_q.values, labels=ocr_q.index, autopct="%1.1f%%",
                  colors=["#2ECC71","#3498DB","#F39C12","#E74C3C"],
                  wedgeprops=dict(edgecolor="white", linewidth=2))
    axes[1,0].set_title("OCR Quality Distribution")

    mo_fraud = cheques[cheques["is_fraud"]].groupby(cheques["date"].dt.to_period("M"))["cheque_id"].count()
    mo_fraud.index = mo_fraud.index.to_timestamp()
    axes[1,1].fill_between(mo_fraud.index, mo_fraud.values, alpha=0.3, color="#E74C3C")
    axes[1,1].plot(mo_fraud.index, mo_fraud.values, color="#E74C3C", linewidth=2)
    axes[1,1].set_title("Monthly Fraud Cases Detected")
    axes[1,1].tick_params(axis="x", rotation=30)

    rt = cheques["risk_tier"].value_counts().reindex(["Low","Medium","High","Critical"]).fillna(0)
    axes[1,2].bar(rt.index, rt.values,
                  color=["#2ECC71","#F39C12","#E67E22","#E74C3C"], edgecolor="white", width=0.5)
    axes[1,2].set_title("Risk Tier Distribution")
    axes[1,2].yaxis.set_major_formatter(mtick.FuncFormatter(lambda x,_: f"{int(x):,}"))

    plt.tight_layout()
    path = os.path.join(VIZ, "01_executive_overview.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def plot_fraud_analysis(cheques, fraud):
    fig, axes = plt.subplots(2, 2, figsize=(18, 10))
    fig.suptitle("Fraud Detection Analysis", fontsize=16, fontweight="bold")

    axes[0,0].hist(cheques[cheques["is_fraud"]]["fraud_probability"], bins=20,
                   alpha=0.7, color="#E74C3C", label="Actual Fraud", edgecolor="none")
    axes[0,0].hist(cheques[~cheques["is_fraud"]]["fraud_probability"], bins=20,
                   alpha=0.5, color="#2ECC71", label="Legitimate", edgecolor="none")
    axes[0,0].axvline(0.5, color="black", linestyle="--", linewidth=1.5, label="Threshold")
    axes[0,0].set_title("Fraud Probability Distribution")
    axes[0,0].set_xlabel("Fraud Probability")
    axes[0,0].legend()

    ft = fraud[fraud["fraud_type"].notna()]["fraud_type"].value_counts()
    axes[0,1].barh(ft.index[::-1], ft.values[::-1], color=PALETTE[:len(ft)], edgecolor="white")
    axes[0,1].set_title("Fraud Cases by Type")

    fraud_bank = cheques.groupby("bank")["is_fraud"].mean() * 100
    fraud_bank = fraud_bank.sort_values(ascending=False)
    axes[1,0].bar(fraud_bank.index, fraud_bank.values,
                  color=["#E74C3C" if v > fraud_bank.mean() else "#3498DB" for v in fraud_bank.values],
                  edgecolor="white")
    axes[1,0].axhline(fraud_bank.mean(), color="black", linestyle="--", linewidth=1.5,
                      label=f"Avg: {fraud_bank.mean():.2f}%")
    axes[1,0].set_title("Fraud Rate by Bank (%)")
    axes[1,0].tick_params(axis="x", rotation=35)
    axes[1,0].legend()

    axes[1,1].scatter(cheques["anomaly_score"], cheques["fraud_probability"],
                      c=cheques["is_fraud"].astype(int),
                      cmap="RdYlGn_r", alpha=0.2, s=4)
    axes[1,1].set_title("Anomaly Score vs Fraud Probability")
    axes[1,1].set_xlabel("Anomaly Score")
    axes[1,1].set_ylabel("Fraud Probability")

    plt.tight_layout()
    path = os.path.join(VIZ, "02_fraud_analysis.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def plot_branch_performance(branches):
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    fig.suptitle("Branch Performance Analysis", fontsize=16, fontweight="bold")

    top10 = branches.nlargest(10, "total_cheques")
    axes[0].barh(top10["branch"][::-1], top10["total_cheques"][::-1], color="#3498DB", edgecolor="white")
    axes[0].set_title("Top 10 Branches by Volume")

    axes[1].scatter(branches["total_cheques"], branches["fraud_rate"],
                    c=branches["avg_ocr_conf"], cmap="RdYlGn", s=60, alpha=0.8)
    axes[1].set_title("Volume vs Fraud Rate\n(color = OCR confidence)")
    axes[1].set_xlabel("Total Cheques")
    axes[1].set_ylabel("Fraud Rate (%)")

    high_fraud = branches.nlargest(10, "fraud_rate")
    axes[2].barh(high_fraud["branch"][::-1], high_fraud["fraud_rate"][::-1],
                 color="#E74C3C", edgecolor="white")
    axes[2].set_title("Top 10 Branches by Fraud Rate (%)")
    axes[2].set_xlabel("%")

    plt.tight_layout()
    path = os.path.join(VIZ, "03_branch_performance.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def plot_ocr_quality(cheques):
    fig, axes = plt.subplots(2, 2, figsize=(18, 10))
    fig.suptitle("OCR Quality & Processing Efficiency", fontsize=16, fontweight="bold")

    for conf_col, color, title in [
        ("ocr_confidence",       "#3498DB", "Overall OCR"),
        ("signature_confidence", "#9B59B6", "Signature OCR"),
        ("amount_confidence",    "#2ECC71", "Amount OCR"),
        ("micr_confidence",      "#F39C12", "MICR Line OCR"),
    ]:
        pass

    conf_cols = ["ocr_confidence","signature_confidence","amount_confidence","micr_confidence"]
    colors    = ["#3498DB","#9B59B6","#2ECC71","#F39C12"]
    for ax, col, color in zip(axes.flat, conf_cols, colors):
        ax.hist(cheques[col], bins=25, color=color, edgecolor="white", alpha=0.85)
        ax.axvline(cheques[col].mean(), color="black", linestyle="--", linewidth=2,
                   label=f"Mean: {cheques[col].mean():.3f}")
        ax.set_title(f"{col.replace('_confidence','').replace('_',' ').title()} Confidence")
        ax.legend()

    plt.tight_layout()
    path = os.path.join(VIZ, "04_ocr_quality.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def plot_risk_dashboard(cheques):
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    fig.suptitle("Risk Scoring & Anomaly Detection", fontsize=16, fontweight="bold")

    axes[0].hist(cheques["risk_score"], bins=30, color="#E74C3C", edgecolor="white", alpha=0.85)
    axes[0].axvline(cheques["risk_score"].mean(), color="black", linestyle="--", linewidth=2,
                    label=f"Mean: {cheques['risk_score'].mean():.3f}")
    axes[0].set_title("Risk Score Distribution")
    axes[0].legend()

    ab = cheques["amount_band"].value_counts().reindex(["<1K","<5K","<25K","25K+"]).fillna(0)
    axes[1].bar(ab.index, ab.values, color=PALETTE[:4], edgecolor="white", width=0.6)
    axes[1].set_title("Cheque Volume by Amount Band")
    axes[1].yaxis.set_major_formatter(mtick.FuncFormatter(lambda x,_: f"{int(x):,}"))

    fraud_by_amount = cheques.groupby("amount_band")["is_fraud"].mean() * 100
    fraud_by_amount = fraud_by_amount.reindex(["<1K","<5K","<25K","25K+"])
    axes[2].bar(fraud_by_amount.index, fraud_by_amount.values,
                color=["#2ECC71","#F39C12","#E67E22","#E74C3C"], edgecolor="white", width=0.5)
    axes[2].set_title("Fraud Rate by Amount Band (%)")
    axes[2].set_ylabel("%")

    plt.tight_layout()
    path = os.path.join(VIZ, "05_risk_dashboard.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


if __name__ == "__main__":
    print("Loading data...")
    cheques, branches, fraud = load()
    print("Generating dashboards...")
    plot_executive(cheques)
    plot_fraud_analysis(cheques, fraud)
    plot_branch_performance(branches)
    plot_ocr_quality(cheques)
    plot_risk_dashboard(cheques)
    print(f"\n✅ All 5 charts saved to /dashboards/")
