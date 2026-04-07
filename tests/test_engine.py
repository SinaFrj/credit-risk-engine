"""
Test suite for Credit Risk Engine.
Unit tests only (no Snowflake, no model files required).
"""
from __future__ import annotations
import numpy as np
import pytest
from unittest.mock import MagicMock, patch


# ── Feature Engineering ───────────────────────────────────────────────────────

class TestFeatureEngineering:
    def test_loan_to_income(self):
        import pandas as pd
        from data.scripts.build_dataset import engineer_features
        df = pd.DataFrame({"loan_amnt": [10000], "annual_inc": [50000],
                           "installment": [300], "revol_bal": [5000],
                           "out_prncp": [10000], "emp_length": ["5 years"],
                           "term": ["36 months"], "earliest_cr_line": ["Jan-2010"],
                           "fico_range_low": [680], "fico_range_high": [684],
                           "dti": [15.0], "revol_util": [40.0]})
        df = engineer_features(df)
        assert abs(df["loan_to_income"].iloc[0] - 0.2) < 1e-6

    def test_emp_length_parsing(self):
        from data.scripts.build_dataset import _parse_emp_length
        assert _parse_emp_length("10+ years") == 10.0
        assert _parse_emp_length("< 1 year") == 0.5
        assert _parse_emp_length("n/a") is np.nan or np.isnan(_parse_emp_length("n/a"))

    def test_term_parsing(self):
        from data.scripts.build_dataset import _parse_term
        assert _parse_term("36 months") == 36
        assert _parse_term("60 months") == 60

    def test_binary_target_encoding(self):
        import pandas as pd
        from data.scripts.build_dataset import build_targets
        df = pd.DataFrame({
            "loan_status": ["Charged Off", "Fully Paid", "Charged Off"],
            "issue_d": ["Jan-2018", "Jan-2018", "Jan-2018"],
            "last_pymnt_d": ["Jun-2019", "Jan-2021", "Mar-2019"],
            "term_months": [36, 36, 36],
        })
        df = build_targets(df)
        assert list(df["is_default"]) == [1, 0, 1]


# ── Threshold Optimisation ────────────────────────────────────────────────────

class TestThresholdOptimisation:
    def test_optimise_threshold_returns_float_in_range(self):
        from training.train import optimise_threshold
        y_true = np.array([0, 0, 1, 1, 0, 1, 0, 1])
        y_prob = np.array([0.1, 0.2, 0.8, 0.7, 0.3, 0.9, 0.4, 0.6])
        t = optimise_threshold(y_true, y_prob, beta=2.0)
        assert 0.0 < t < 1.0

    def test_optimise_threshold_improves_recall(self):
        from training.train import optimise_threshold
        from sklearn.metrics import recall_score
        rng = np.random.default_rng(42)
        y_true = rng.integers(0, 2, 1000)
        y_prob = rng.random(1000)
        t = optimise_threshold(y_true, y_prob, beta=2.0)
        default_recall = recall_score(y_true, (y_prob >= 0.5).astype(int))
        tuned_recall = recall_score(y_true, (y_prob >= t).astype(int))
        # F2-optimal threshold should generally increase recall vs 0.5
        assert tuned_recall >= default_recall - 0.05  # allow small tolerance


# ── SHAP Explainer ────────────────────────────────────────────────────────────

class TestSHAPExplainer:
    def _mock_explainer(self, n_features=10):
        from explainability.shap_explainer import CreditRiskExplainer
        mock_model = MagicMock()
        mock_shap_explainer = MagicMock()
        mock_shap_explainer.shap_values.return_value = np.random.randn(n_features)
        mock_shap_explainer.expected_value = -1.5
        explainer = CreditRiskExplainer.__new__(CreditRiskExplainer)
        explainer.explainer = mock_shap_explainer
        explainer.feature_names = [f"feature_{i}" for i in range(n_features)]
        return explainer

    def test_explain_single_structure(self):
        explainer = self._mock_explainer(10)
        x = np.random.randn(10)
        result = explainer.explain_single(x)
        assert "base_value" in result
        assert "top_risk_drivers" in result
        assert "top_protectors" in result
        assert len(result["all_contributions"]) == 10

    def test_contributions_sorted_by_abs_shap(self):
        explainer = self._mock_explainer(10)
        x = np.random.randn(10)
        result = explainer.explain_single(x)
        abs_vals = [abs(c["shap_value"]) for c in result["all_contributions"]]
        assert abs_vals == sorted(abs_vals, reverse=True)

    def test_pd_to_tier_boundaries(self):
        from explainability.shap_explainer import _pd_to_tier
        assert _pd_to_tier(0.03) == "low"
        assert _pd_to_tier(0.10) == "medium"
        assert _pd_to_tier(0.20) == "high"
        assert _pd_to_tier(0.45) == "very_high"

    def test_regulatory_summary_contains_required_keys(self):
        explainer = self._mock_explainer(10)
        x = np.random.randn(10)
        result = explainer.regulatory_summary(x, "declined", 0.42)
        for key in ["decision", "probability_of_default", "risk_tier",
                    "primary_risk_factors", "mitigating_factors", "compliant_with"]:
            assert key in result


# ── API Schemas ───────────────────────────────────────────────────────────────

class TestAPISchemas:
    def _base_request(self, **overrides):
        from api.schemas.schemas import LoanApplicationRequest
        data = dict(
            loan_amnt=10000, term="36 months", int_rate=12.5, installment=330.0,
            purpose="debt_consolidation", grade="B", annual_inc=60000, dti=15.0,
            fico_range_low=680, fico_range_high=684,
        )
        data.update(overrides)
        return LoanApplicationRequest(**data)

    def test_valid_request_accepted(self):
        req = self._base_request()
        assert req.grade == "B"

    def test_invalid_grade_rejected(self):
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            self._base_request(grade="Z")

    def test_fico_out_of_range_rejected(self):
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            self._base_request(fico_range_low=200)

    def test_negative_loan_rejected(self):
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            self._base_request(loan_amnt=-1000)


# ── Expected Loss Calculation ─────────────────────────────────────────────────

class TestExpectedLoss:
    def test_el_formula(self):
        """EL = PD × LGD × EAD — verify the engine applies it correctly."""
        from inference.engine import CreditRiskEngine, ONNXClassifier, DEFAULT_LGD
        from training.survival import SurvivalPredictor
        from explainability.shap_explainer import CreditRiskExplainer

        mock_clf = MagicMock(spec=ONNXClassifier)
        mock_clf.predict_proba.return_value = np.array([0.20])
        mock_clf.threshold = 0.35
        mock_clf.feature_names = ["loan_amnt"]

        mock_surv = MagicMock(spec=SurvivalPredictor)
        mock_surv.predict_median_survival.return_value = [18.0]
        mock_surv.predict_pd_at_maturity.return_value = np.array([0.20])
        mock_surv.predict_survival_function.return_value = [{"times": [1], "survival_prob": [0.8]}]

        mock_exp = MagicMock(spec=CreditRiskExplainer)
        mock_exp.explain_single.return_value = {
            "top_risk_drivers": [], "top_protectors": [],
            "base_value": 0.0, "prediction_log_odds": -1.0, "all_contributions": [],
        }
        mock_exp.regulatory_summary.return_value = {"decision": "approved"}

        engine = CreditRiskEngine(mock_clf, mock_surv, mock_exp, lgd=DEFAULT_LGD)
        result = engine.score({"loan_amnt": 10000.0}, loan_amount=10000.0)

        expected_el = 0.20 * DEFAULT_LGD * 10000.0
        assert abs(result.expected_loss - expected_el) < 0.01

    def test_approved_below_threshold(self):
        from inference.engine import CreditRiskEngine, ONNXClassifier, DEFAULT_LGD
        mock_clf = MagicMock(spec=ONNXClassifier)
        mock_clf.predict_proba.return_value = np.array([0.10])  # below 0.35
        mock_clf.threshold = 0.35
        mock_clf.feature_names = []
        mock_surv = MagicMock()
        mock_surv.predict_median_survival.return_value = [30.0]
        mock_surv.predict_pd_at_maturity.return_value = np.array([0.10])
        mock_surv.predict_survival_function.return_value = [{"times": [], "survival_prob": []}]
        mock_exp = MagicMock()
        mock_exp.explain_single.return_value = {
            "top_risk_drivers": [], "top_protectors": [],
            "base_value": 0.0, "prediction_log_odds": -2.0, "all_contributions": [],
        }
        mock_exp.regulatory_summary.return_value = {}
        engine = CreditRiskEngine(mock_clf, mock_surv, mock_exp)
        result = engine.score({}, loan_amount=5000.0)
        assert result.decision == "approved"
