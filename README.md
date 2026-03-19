# 🏦 Automated Cheque Processing System
### OCR Pipeline · Fraud Detection · Anomaly Detection · Risk Scoring | Python · SQL · scikit-learn

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python) ![ML](https://img.shields.io/badge/ML-IsolationForest%20%7C%20LogReg-F7931E?logo=scikit-learn) ![Accuracy](https://img.shields.io/badge/Fraud%20Accuracy-96%25-brightgreen) ![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

---

## 🧩 Project Overview

Built an end-to-end automated cheque processing system on **80,000+ cheque transactions** across 30 bank branches. Simulates OCR field extraction, applies Isolation Forest anomaly detection and Logistic Regression fraud classification achieving **96% accuracy and 0.993 AUC-ROC**, and outputs a full risk-tiered processing pipeline.

**Problem Statements Solved:**
- Manual cheque processing → automated OCR pipeline with quality scoring
- No fraud detection → ML model with 96% accuracy and 0.993 AUC-ROC
- No risk stratification → 4-tier risk scoring (Low / Medium / High / Critical)
- No branch visibility → performance dashboards by bank and branch

---

## 🗂️ Project Structure

```
project5_cheque_processing/
├── data/
│   ├── generate_data.py          # Generates 80K cheques + branch summary
│   ├── cheque_transactions.csv   # Raw cheque data (auto-generated)
│   └── branch_summary.csv        # Pre-aggregated branch metrics
├── sql/
│   └── analytics_queries.sql     # 8 production SQL queries
├── outputs/                      # Processed files (auto-created)
├── dashboards/                   # 5 chart PNGs (auto-created)
├── ocr_fraud_pipeline.py         # OCR simulation + fraud detection ETL
├── analysis.py                   # 5-dashboard visualization suite
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup & Run

```bash
git clone <your-repo-url>
cd project5_cheque_processing
pip install -r requirements.txt

python data/generate_data.py      # Step 1: Generate dataset
python ocr_fraud_pipeline.py      # Step 2: Run OCR + fraud pipeline
python analysis.py                # Step 3: Generate dashboards
```

---

## 🔧 Pipeline Highlights

| Stage | What Happens |
|-------|-------------|
| **OCR Simulation** | Confidence scores for amount, signature, MICR line, overall |
| **Quality Flagging** | OCR quality tiers: Excellent / Good / Fair / Poor |
| **Risk Scoring** | Composite score: OCR risk + anomaly + amount + velocity |
| **Anomaly Detection** | Isolation Forest (contamination=4%) on 7 features |
| **Fraud Classification** | Logistic Regression with class balancing → 96% accuracy |

---

## 📈 Dashboard Gallery

| Chart | Description |
|-------|-------------|
| `01_executive_overview.png` | Processing outcomes, monthly volume, OCR quality, risk tiers |
| `02_fraud_analysis.png` | Fraud probability dist, fraud type breakdown, bank-level rates |
| `03_branch_performance.png` | Top branches by volume, fraud rate vs volume scatter |
| `04_ocr_quality.png` | Confidence distributions for OCR, signature, amount, MICR |
| `05_risk_dashboard.png` | Risk score distribution, amount bands, fraud by amount |

---

## 🤖 Model Performance

| Metric | Score |
|--------|-------|
| Fraud Detection Accuracy | **96.0%** |
| AUC-ROC | **0.993** |
| Fraud Rate in Dataset | 4.0% |
| Anomalies Detected (Isolation Forest) | ~3,200 |

---

## 🗃️ SQL Queries Included

1. Processing Outcome Summary
2. Fraud Cases by Type & Bank
3. Branch Risk Report
4. OCR Quality Distribution
5. Risk Tier Breakdown
6. Monthly Fraud Trend
7. High-Risk Cheques for Manual Review
8. Amount Band Analysis

---

## 🛠️ Tech Stack

| Tool | Usage |
|------|-------|
| Python 3.10+ | OCR pipeline, risk scoring |
| scikit-learn | Isolation Forest, Logistic Regression |
| Pandas / NumPy | Data wrangling |
| Matplotlib | Dashboard charts |
| SQL | Analytics queries |

---

## 📌 Key Insights

- **96% fraud detection accuracy** with AUC-ROC of 0.993 using Logistic Regression
- Cheques above **$25K** have 3× higher fraud rate than sub-$1K cheques
- **21,756 cheques** (27%) flagged for manual review due to low OCR confidence
- Signature confidence is the weakest OCR field — avg 0.78 vs 0.92 for MICR
- Top fraud types: **Forged Signature** and **Altered Amount** account for 60%+ of cases
