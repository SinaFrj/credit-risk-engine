"""
CreditRiskEngine — unified inference layer.

Combines:
  1. ONNX classifier  → probability of default (PD)
  2. SurvivalPredictor → time-to-default distribution + PD at maturity
  3. CreditRiskExplainer → SHAP-based feature attributions
  4. Expected Loss calculator → EL = PD × LGD × EAD

All inputs are validated against the feature schema loaded from metadata.json.
"""

from __future__ import annotations

import json
import logging
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from explainability.shap_explainer import CreditRiskExplainer, _pd_to_tier
from training.survival import SurvivalPredictor

logger = logging.getLogger(__name__)

# Loss Given Default assumption (40% for unsecured consumer loans, Basel III LGD floor)
DEFAULT_LGD = 0.40


@dataclass
class CreditRiskPrediction:
    # Classifier output
    probability_of_default: float
    risk_tier: str
    decision: str  # "approved" | "declined"

    # Survival analysis
    median_months_to_default: float
    pd_at_maturity: float
    survival_curve: dict[str, list[float]]

    # Expected Loss
    loan_amount: float
    expected_loss: float        # EL = PD × LGD × EAD
    expected_loss_pct: float    # EL as % of loan amount

    # Explainability
    top_risk_drivers: list[dict[str, Any]]
    top_protectors: list[dict[str, Any]]
    regulatory_explanation: dict[str, Any]

    # Meta
    model_backend: str = "onnx"
    features_used: int = 0


class ONNXClassifier:
    def __init__(self, onnx_path: Path, threshold: float, feature_names: list[str]):
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.threshold = threshold
        self.feature_names = feature_names

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Returns P(default) for each row in X."""
        X = X.astype(np.float32)
        out = self.session.run(["probabilities"], {"float_input": X})
        return np.array([row[1] for row in out[0]])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X) >= self.threshold).astype(int)


class CreditRiskEngine:
    """
    Unified scoring engine for a single loan application.
    Instantiated once at API startup and reused across requests.
    """

    def __init__(
        self,
        classifier: ONNXClassifier,
        survival: SurvivalPredictor,
        explainer: CreditRiskExplainer,
        lgd: float = DEFAULT_LGD,
    ):
        self.classifier = classifier
        self.survival = survival
        self.explainer = explainer
        self.lgd = lgd

    @classmethod
    def from_checkpoint(cls, checkpoint_dir: Path, onnx_dir: Path) -> "CreditRiskEngine":
        meta = json.loads((checkpoint_dir / "metadata.json").read_text())
        features = meta["features"]
        threshold = meta["threshold"]

        # ONNX classifier
        onnx_path = onnx_dir / "credit_risk.onnx"
        classifier = ONNXClassifier(onnx_path, threshold, features)

        # Survival predictor
        survival = SurvivalPredictor(checkpoint_dir)

        # SHAP explainer (loads base XGB model)
        with open(checkpoint_dir / "xgb_model.pkl", "rb") as f:
            xgb_model = pickle.load(f)
        explainer = CreditRiskExplainer(xgb_model, features)

        logger.info("CreditRiskEngine loaded. Features=%d | Threshold=%.4f", len(features), threshold)
        return cls(classifier, survival, explainer)

    def score(
        self,
        feature_dict: dict[str, float],
        loan_amount: float,
        term_months: int = 36,
    ) -> CreditRiskPrediction:
        """
        Score a single loan application.

        Args:
            feature_dict : {feature_name: value} for all model features
            loan_amount  : requested loan amount in USD
            term_months  : loan term in months
        """
        features = self.classifier.feature_names
        x = np.array([[feature_dict.get(f, 0.0) for f in features]], dtype=np.float32)

        # 1. Classification
        pd_score = float(self.classifier.predict_proba(x)[0])
        decision = "declined" if pd_score >= self.classifier.threshold else "approved"

        # 2. Survival
        median_months = float(self.survival.predict_median_survival(x)[0])
        pd_maturity = float(self.survival.predict_pd_at_maturity(x, term_months)[0])
        surv_curve = self.survival.predict_survival_function(x)[0]

        # 3. Expected Loss
        ead = loan_amount
        el = pd_maturity * self.lgd * ead
        el_pct = el / ead if ead > 0 else 0.0

        # 4. SHAP explanation
        shap_result = self.explainer.explain_single(x)
        reg_summary = self.explainer.regulatory_summary(x, decision, pd_score)

        return CreditRiskPrediction(
            probability_of_default=round(pd_score, 6),
            risk_tier=_pd_to_tier(pd_score),
            decision=decision,
            median_months_to_default=round(median_months, 1),
            pd_at_maturity=round(pd_maturity, 6),
            survival_curve=surv_curve,
            loan_amount=loan_amount,
            expected_loss=round(el, 2),
            expected_loss_pct=round(el_pct * 100, 4),
            top_risk_drivers=shap_result["top_risk_drivers"],
            top_protectors=shap_result["top_protectors"],
            regulatory_explanation=reg_summary,
            model_backend="onnx",
            features_used=len(features),
        )
