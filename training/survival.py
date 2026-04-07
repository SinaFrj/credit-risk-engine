"""
Survival Analysis — time-to-default modelling.

Survival analysis answers a richer question than binary classification:
not just "will this borrower default?" but "when will they default?"

This module fits a GradientBoostingSurvivalAnalysis model (scikit-survival)
on LendingClub loan data and exposes:
  - predict_risk_score(X)  → higher = greater default risk
  - predict_survival_fn(X) → S(t) probability of surviving past time t
  - predict_median_survival(X) → median months to default

This is Basel II/III compatible: expected loss = PD × LGD × EAD,
where PD is derived from the survival function at maturity.
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sksurv.ensemble import GradientBoostingSurvivalAnalysis
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.metrics import concordance_index_censored
from sksurv.util import Surv

from training.config import (
    ALL_FEATURES,
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES,
    TARGET_SURVIVAL_EVENT,
    TARGET_SURVIVAL_TIME,
    Config,
)

logger = logging.getLogger(__name__)

ALL_FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES


def load_survival_data(parquet_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load features and structured survival array."""
    df = pd.read_parquet(parquet_path)
    features = [f for f in ALL_FEATURES if f in df.columns]
    X = df[features].values.astype(np.float32)
    y = Surv.from_dataframe(TARGET_SURVIVAL_EVENT, TARGET_SURVIVAL_TIME, df)
    return X, y, features


def train_survival_model(cfg: Config) -> GradientBoostingSurvivalAnalysis:
    """Train and persist the survival model."""
    X_train, y_train, features = load_survival_data(cfg.data.processed_dir / "train.parquet")
    X_val, y_val, _ = load_survival_data(cfg.data.processed_dir / "val.parquet")
    X_test, y_test, _ = load_survival_data(cfg.data.processed_dir / "test.parquet")

    logger.info("Fitting GradientBoostingSurvivalAnalysis...")
    model = GradientBoostingSurvivalAnalysis(
        n_estimators=cfg.survival.n_estimators,
        learning_rate=cfg.survival.learning_rate,
        max_depth=cfg.survival.max_depth,
        subsample=cfg.survival.subsample,
        random_state=cfg.data.random_seed,
    )
    model.fit(X_train, y_train)

    # Harrell's C-index on test set
    risk_scores = model.predict(X_test)
    events = y_test["default_event"]
    times = y_test["months_to_default"]
    c_index, _, _, _, _ = concordance_index_censored(events, times, risk_scores)
    logger.info("Test C-index (concordance): %.4f", c_index)

    # Save
    cfg.training.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = cfg.training.output_dir / "survival_model.pkl"
    with open(out_path, "wb") as f:
        pickle.dump({"model": model, "features": features, "c_index": c_index}, f)
    logger.info("Survival model saved → %s", out_path)
    return model


class SurvivalPredictor:
    """
    Thin wrapper around the fitted GradientBoostingSurvivalAnalysis.
    Provides human-readable predictions for the API layer.
    """

    def __init__(self, checkpoint_dir: Path):
        path = checkpoint_dir / "survival_model.pkl"
        with open(path, "rb") as f:
            artefact = pickle.load(f)
        self.model: GradientBoostingSurvivalAnalysis = artefact["model"]
        self.features: list[str] = artefact["features"]
        self.c_index: float = artefact["c_index"]

    def predict_risk_score(self, X: np.ndarray) -> np.ndarray:
        """Higher score → higher default risk (not in [0,1])."""
        return self.model.predict(X)

    def predict_survival_function(self, X: np.ndarray) -> list[dict[str, list[float]]]:
        """
        Returns survival curve S(t) for each sample.
        Output: [{"times": [...], "survival_prob": [...]}, ...]
        """
        surv_fns = self.model.predict_survival_function(X)
        result = []
        for fn in surv_fns:
            result.append({
                "times": fn.x.tolist(),
                "survival_prob": fn.y.tolist(),
            })
        return result

    def predict_median_survival(self, X: np.ndarray) -> list[float]:
        """
        Returns the median survival time (months) for each sample.
        If the survival function never drops below 0.5, returns the last observed time.
        """
        surv_fns = self.model.predict_survival_function(X)
        medians = []
        for fn in surv_fns:
            below_half = fn.x[fn.y <= 0.5]
            medians.append(float(below_half[0]) if len(below_half) > 0 else float(fn.x[-1]))
        return medians

    def predict_pd_at_maturity(self, X: np.ndarray, term_months: int = 36) -> np.ndarray:
        """
        Probability of Default (PD) at loan maturity = 1 - S(term_months).
        This is the Basel II PD estimate used in expected loss calculations.
        """
        surv_fns = self.model.predict_survival_function(X)
        pds = []
        for fn in surv_fns:
            # Find S(t) at closest available time point to term_months
            idx = np.searchsorted(fn.x, term_months, side="right") - 1
            idx = max(0, min(idx, len(fn.y) - 1))
            pds.append(1.0 - float(fn.y[idx]))
        return np.array(pds)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    model = train_survival_model(Config())
