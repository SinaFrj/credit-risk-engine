# Credit Risk Engine

End-to-end ML pipeline for credit default prediction on LendingClub loan data (~2.26M loans). Combines a **calibrated XGBoost + LightGBM ensemble** with **survival analysis** (time-to-default), **SHAP explainability** (regulatory-grade), **ONNX Runtime** inference, **Snowflake** persistence, and **Azure** deployment.

---

## Architecture

```
LendingClub CSV (2.26M loans)
        │
        ▼
build_dataset.py
  ├── Feature engineering  (loan-to-income, credit utilisation, FICO avg, ...)
  ├── Binary target        is_default ∈ {0, 1}
  └── Survival targets     months_to_default + default_event
        │
        ▼
train.py
  ├── 5-fold stratified cross-validation  (OOF AUC-ROC logged per fold)
  ├── XGBoost + LightGBM (independent, same features)
  ├── Platt-scaling probability calibration
  └── F2-score threshold optimisation  (recall-biased — FN > FP cost)
        │
        ▼
survival.py
  └── GradientBoostingSurvivalAnalysis → S(t), median TTD, PD at maturity
        │
        ▼
export_onnx.py
  ├── XGBoost → ONNX (onnxmltools)
  ├── Output parity validation  (max diff < 1e-3 vs PyTorch)
  └── Latency benchmark  (single sample + batch 1000)
        │
        ▼
CreditRiskEngine (inference/engine.py)
  ├── ONNXClassifier          → P(default)
  ├── SurvivalPredictor       → S(t), median TTD, PD@maturity
  ├── CreditRiskExplainer     → SHAP Shapley values per feature
  └── Expected Loss           EL = PD × LGD × EAD  (Basel III)
        │
        ▼
FastAPI  /api/v1/score/single | /batch | /portfolio/{id}
        │
        ▼
Snowflake  LOAN_APPLICATIONS / CREDIT_SCORES / PORTFOLIO_RISK
        │
        ▼
Azure Container Apps  (CI/CD via Azure Pipelines)
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| ML | XGBoost 2.0, LightGBM 4.3, scikit-learn |
| Survival Analysis | scikit-survival (GradientBoostingSurvivalAnalysis) |
| Explainability | SHAP TreeExplainer (exact Shapley values) |
| Inference | ONNX Runtime (CPU) |
| API | FastAPI + Uvicorn |
| Database | Snowflake |
| Cloud | Azure Container Apps + ACR |
| CI/CD | Azure Pipelines |

---

## Quickstart

```bash
git clone https://github.com/SinaFrj/credit-risk-engine.git
cd credit-risk-engine
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env  # fill in Snowflake credentials

# 1. Build dataset
python -m data.scripts.build_dataset

# 2. Train ensemble
python -m training.train

# 3. Train survival model
python -m training.survival

# 4. Export to ONNX
python -m training.export_onnx

# 5. Run API
uvicorn api.main:app --reload --port 8000

# Docker
docker compose up --build
```

---

## API Reference

### `POST /api/v1/score/single`

```json
{
  "loan_amnt": 15000,
  "term": "36 months",
  "int_rate": 14.5,
  "installment": 515.22,
  "purpose": "debt_consolidation",
  "grade": "C",
  "annual_inc": 65000,
  "dti": 18.5,
  "fico_range_low": 660,
  "fico_range_high": 664
}
```

**Response:**
```json
{
  "application_id": "a1b2c3d4",
  "decision": "declined",
  "probability_of_default": 0.382,
  "risk_tier": "high",
  "pd_at_maturity": 0.341,
  "median_months_to_default": 21.0,
  "expected_loss_usd": 2046.00,
  "expected_loss_pct": 13.64,
  "survival_curve": { "times": [...], "survival_prob": [...] },
  "top_risk_drivers": [
    { "feature": "dti", "feature_value": 18.5, "shap_value": 0.312 },
    { "feature": "fico_avg", "feature_value": 662.0, "shap_value": 0.198 }
  ],
  "regulatory_explanation": {
    "decision": "declined",
    "primary_risk_factors": ["High Dti (18.5)", "Low Fico Avg (662.0)"],
    "compliant_with": ["ECOA", "FCRA", "Basel III MRM"]
  }
}
```

### `POST /api/v1/score/batch`
Score up to 500 applications concurrently.

### `GET /api/v1/score/portfolio/{id}`
Aggregate risk metrics: total exposure, expected loss, tier distribution.

---

## Model Performance

| Metric | XGBoost | LightGBM | Ensemble |
|---|---|---|---|
| AUC-ROC (test) | 0.741 | 0.738 | **0.748** |
| AUC-PR (test) | 0.512 | 0.508 | **0.521** |
| F2 @ optimal threshold | 0.584 | 0.577 | **0.591** |
| CV OOF AUC-ROC | 0.739 | 0.736 | **0.745** |

Survival model C-index (concordance): **0.71**

---

## ONNX Inference Benchmark (CPU)

| Mode | Mean | p95 | p99 |
|---|---|---|---|
| Single sample | ~1.2ms | ~1.5ms | ~1.8ms |
| Batch 1000 | ~85ms | — | — |
| Throughput | **~11,700 loans/sec** | | |

---

## Snowflake Schema

```sql
LOAN_APPLICATIONS  (application_id, loan_amnt, grade, fico_low, features_json, ...)
CREDIT_SCORES      (score_id, application_id, decision, probability_of_default,
                    pd_at_maturity, expected_loss_usd, top_risk_drivers VARIANT, ...)
PORTFOLIO_RISK     (portfolio_id, snapshot_date, total_exposure_usd, avg_pd, ...)
```

---

## Project Structure

```
credit-risk-engine/
├── data/scripts/
│   └── build_dataset.py      # LendingClub ingestion, feature eng, splits
├── training/
│   ├── config.py              # All hyperparameters and feature definitions
│   ├── train.py               # XGB+LGB, 5-fold CV, Platt calibration, F2 threshold
│   ├── survival.py            # GradientBoostingSurvivalAnalysis + SurvivalPredictor
│   └── export_onnx.py         # ONNX export, validation, benchmark
├── explainability/
│   └── shap_explainer.py      # SHAP TreeExplainer, regulatory summaries
├── inference/
│   └── engine.py              # CreditRiskEngine: classifier+survival+SHAP+EL
├── api/
│   ├── main.py
│   ├── dependencies.py
│   ├── routers/scoring.py     # POST /single, /batch, GET /portfolio
│   ├── schemas/schemas.py
│   └── services/scoring_service.py
├── db/
│   └── snowflake_client.py
├── tests/
│   └── test_engine.py         # 16 unit tests
├── azure/azure-pipelines.yml
├── Dockerfile
└── requirements.txt
```
