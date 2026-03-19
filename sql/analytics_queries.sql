-- ============================================================
--  Automated Cheque Processing — SQL Queries
-- ============================================================

-- ── 1. Processing Outcome Summary ────────────────────────────
SELECT
    status,
    COUNT(*)                                AS total,
    ROUND(COUNT(*) * 100.0 / (SELECT COUNT(*) FROM processed_cheques), 2) AS pct,
    ROUND(SUM(amount_usd), 2)               AS total_amount_usd,
    ROUND(AVG(amount_usd), 2)               AS avg_amount_usd
FROM processed_cheques
GROUP BY status
ORDER BY total DESC;


-- ── 2. Fraud Cases by Type & Bank ────────────────────────────
SELECT
    bank,
    fraud_type,
    COUNT(*)                                AS fraud_cases,
    ROUND(SUM(amount), 2)                   AS total_fraud_amount,
    ROUND(AVG(fraud_probability), 4)        AS avg_fraud_probability,
    ROUND(AVG(anomaly_score), 4)            AS avg_anomaly_score
FROM processed_cheques
WHERE is_fraud = 1
GROUP BY bank, fraud_type
ORDER BY fraud_cases DESC;


-- ── 3. Branch Risk Report ─────────────────────────────────────
SELECT
    branch,
    total_cheques,
    fraud_count,
    ROUND(fraud_rate, 2)                    AS fraud_rate_pct,
    rejected_count,
    ROUND(rejection_rate, 2)                AS rejection_rate_pct,
    manual_reviews,
    ROUND(avg_ocr_conf, 4)                  AS avg_ocr_confidence,
    ROUND(avg_proc_time_ms, 0)              AS avg_processing_time_ms,
    CASE
        WHEN fraud_rate > 6 THEN 'High Risk Branch'
        WHEN fraud_rate > 3 THEN 'Medium Risk Branch'
        ELSE 'Low Risk Branch'
    END AS branch_risk_tier
FROM branch_performance
ORDER BY fraud_rate DESC;


-- ── 4. OCR Quality Distribution ───────────────────────────────
SELECT
    ocr_quality,
    COUNT(*)                                AS cheques,
    ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 2) AS pct,
    ROUND(AVG(avg_confidence), 4)           AS avg_confidence,
    SUM(CASE WHEN is_fraud THEN 1 ELSE 0 END) AS fraud_in_tier,
    ROUND(SUM(CASE WHEN is_fraud THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 2) AS fraud_rate_pct
FROM processed_cheques
GROUP BY ocr_quality
ORDER BY avg_confidence DESC;


-- ── 5. Risk Tier Breakdown ────────────────────────────────────
SELECT
    risk_tier,
    COUNT(*)                                AS cheques,
    ROUND(SUM(amount), 2)                   AS total_amount,
    SUM(CASE WHEN is_fraud THEN 1 ELSE 0 END) AS fraud_cases,
    SUM(CASE WHEN requires_manual_review THEN 1 ELSE 0 END) AS manual_reviews,
    ROUND(AVG(fraud_probability), 4)        AS avg_fraud_probability,
    ROUND(AVG(risk_score), 4)               AS avg_risk_score
FROM processed_cheques
GROUP BY risk_tier
ORDER BY avg_risk_score DESC;


-- ── 6. Monthly Fraud Trend ────────────────────────────────────
SELECT
    strftime('%Y-%m', date)                 AS month,
    COUNT(*)                                AS total_cheques,
    SUM(CASE WHEN is_fraud THEN 1 ELSE 0 END) AS fraud_cases,
    ROUND(SUM(CASE WHEN is_fraud THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 2) AS fraud_rate_pct,
    ROUND(SUM(CASE WHEN is_fraud THEN amount ELSE 0 END), 2) AS fraud_amount
FROM processed_cheques
GROUP BY strftime('%Y-%m', date)
ORDER BY month;


-- ── 7. High-Risk Cheques for Manual Review ───────────────────
SELECT
    cheque_id, date, bank, branch, amount,
    amount_band, ocr_quality, risk_tier,
    ROUND(avg_confidence, 4)               AS avg_confidence,
    ROUND(fraud_probability, 4)            AS fraud_probability,
    ROUND(risk_score, 4)                   AS risk_score,
    anomaly_detected, status
FROM processed_cheques
WHERE requires_manual_review = 1
  AND status != 'Processed'
ORDER BY fraud_probability DESC, amount DESC
LIMIT 200;


-- ── 8. Amount Band Fraud Analysis ────────────────────────────
SELECT
    amount_band,
    COUNT(*)                               AS total_cheques,
    SUM(CASE WHEN is_fraud THEN 1 ELSE 0 END) AS fraud_cases,
    ROUND(SUM(CASE WHEN is_fraud THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 2) AS fraud_rate_pct,
    ROUND(AVG(amount), 2)                  AS avg_amount,
    ROUND(AVG(processing_time_ms), 0)      AS avg_processing_ms
FROM processed_cheques
GROUP BY amount_band
ORDER BY CASE amount_band WHEN '<1K' THEN 1 WHEN '<5K' THEN 2 WHEN '<25K' THEN 3 ELSE 4 END;
