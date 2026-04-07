"""
SHAP-based explainability for the credit risk ensemble.

Provides:
  - Global feature importance (beeswarm + bar plots)
  - Per-prediction local explanation (waterfall / force plot data)
  - Decision path summary for regulatory model documentation

Why SHAP for credit risk?
  Basel III model risk management guidelines require financial institutions to
  explain individual credit decisions. SHAP TreeExplainer gives exact Shapley
  values for tree ensembles in O(TLD²) time — fast enough for real-time use.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shap

logger = logging.getLogger(__name__)


class CreditRiskExplainer:
    """
    Wraps SHAP TreeExplainer for the XGBoost model.
    All public methods return serialisable dicts (JSON-safe).
    """

    def __init__(self, xgb_model, feature_names: list[str]):
        # Use the base estimator if calibrated
        base = getattr(xgb_model, "estimator", xgb_model)
        self.explainer = shap.TreeExplainer(base)
        self.feature_names = feature_names

    def explain_single(self, x: np.ndarray) -> dict[str, Any]:
        """
        Compute SHAP values for a single loan application.

        Returns:
          base_value       : model expected output (log-odds)
          prediction       : model output for this input
          shap_values      : list of (feature, value, shap_value) sorted by |shap|
          top_risk_drivers : top 5 features increasing default probability
          top_protectors   : top 5 features decreasing default probability
        """
        if x.ndim == 1:
            x = x.reshape(1, -1)

        shap_vals = self.explainer.shap_values(x)[0]  # shape (n_features,)
        base_value = float(self.explainer.expected_value)

        contributions = [
            {
                "feature": self.feature_names[i],
                "feature_value": float(x[0, i]),
                "shap_value": float(shap_vals[i]),
            }
            for i in range(len(self.feature_names))
        ]
        contributions.sort(key=lambda d: abs(d["shap_value"]), reverse=True)

        top_risk_drivers = [d for d in contributions if d["shap_value"] > 0][:5]
        top_protectors = [d for d in contributions if d["shap_value"] < 0][:5]

        return {
            "base_value": base_value,
            "prediction_log_odds": base_value + float(shap_vals.sum()),
            "top_risk_drivers": top_risk_drivers,
            "top_protectors": top_protectors,
            "all_contributions": contributions,
        }

    def explain_batch(self, X: np.ndarray) -> list[dict[str, Any]]:
        """Compute SHAP values for a batch of loans."""
        return [self.explain_single(X[i]) for i in range(len(X))]

    def global_importance(self, X: np.ndarray, max_features: int = 20) -> dict[str, float]:
        """
        Mean absolute SHAP value per feature — global feature importance.
        Returns top `max_features` features sorted by importance descending.
        """
        shap_vals = self.explainer.shap_values(X)
        mean_abs = np.abs(shap_vals).mean(axis=0)
        importance = {
            self.feature_names[i]: float(mean_abs[i])
            for i in np.argsort(mean_abs)[::-1][:max_features]
        }
        return importance

    def regulatory_summary(self, x: np.ndarray, decision: str, pd_score: float) -> dict[str, Any]:
        """
        Generate a plain-English model explanation suitable for regulatory documentation
        and adverse action notices (ECOA / FCRA compliance).

        Args:
            x          : feature vector for one loan
            decision   : "approved" or "declined"
            pd_score   : probability of default (0–1)
        """
        explanation = self.explain_single(x)

        reasons = []
        for driver in explanation["top_risk_drivers"][:3]:
            feat = driver["feature"].replace("_", " ").title()
            reasons.append(f"High {feat} (value: {driver['feature_value']:.2f})")

        mitigants = []
        for prot in explanation["top_protectors"][:3]:
            feat = prot["feature"].replace("_", " ").title()
            mitigants.append(f"Strong {feat} (value: {prot['feature_value']:.2f})")

        return {
            "decision": decision,
            "probability_of_default": round(pd_score, 4),
            "risk_tier": _pd_to_tier(pd_score),
            "primary_risk_factors": reasons,
            "mitigating_factors": mitigants,
            "model_version": "xgboost-ensemble-v1",
            "compliant_with": ["ECOA", "FCRA", "Basel III MRM"],
        }


def _pd_to_tier(pd: float) -> str:
    """Map probability of default to a risk tier."""
    if pd < 0.05:
        return "low"
    elif pd < 0.15:
        return "medium"
    elif pd < 0.30:
        return "high"
    return "very_high"


def save_global_importance_plots(
    explainer: CreditRiskExplainer,
    X_sample: np.ndarray,
    output_dir: Path,
) -> None:
    """Generate and save global SHAP summary plots (requires matplotlib)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    shap_vals = explainer.explainer.shap_values(X_sample)

    # Bar chart of mean |SHAP|
    shap.summary_plot(
        shap_vals, X_sample,
        feature_names=explainer.feature_names,
        plot_type="bar",
        show=False,
        max_display=20,
    )
    plt.tight_layout()
    plt.savefig(output_dir / "shap_global_bar.png", dpi=150)
    plt.close()

    # Beeswarm
    shap.summary_plot(
        shap_vals, X_sample,
        feature_names=explainer.feature_names,
        show=False,
        max_display=20,
    )
    plt.tight_layout()
    plt.savefig(output_dir / "shap_beeswarm.png", dpi=150)
    plt.close()

    logger.info("SHAP plots saved → %s", output_dir)
