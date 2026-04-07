"""
Train a calibrated XGBoost + LightGBM ensemble for credit default prediction.

Pipeline:
  1. Stratified 5-fold cross-validation with OOF (out-of-fold) predictions.
  2. Fit final models on full train+val set.
  3. Platt-scale probability calibration (CalibratedClassifierCV).
  4. Threshold optimisation for F2 score (recall-biased — false negatives are costly).
  5. Persist models + feature importance → models/checkpoints/.
"""

from __future__ import annotations

import json
import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    roc_auc_score,
    precision_recall_curve,
    fbeta_score,
)
from sklearn.model_selection import StratifiedKFold
import xgboost as xgb
import lightgbm as lgb

from training.config import (
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES,
    TARGET_BINARY,
    Config,
)

logger = logging.getLogger(__name__)

ALL_FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES


def load_splits(cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = pd.read_parquet(cfg.data.processed_dir / "train.parquet")
    val = pd.read_parquet(cfg.data.processed_dir / "val.parquet")
    test = pd.read_parquet(cfg.data.processed_dir / "test.parquet")
    return train, val, test


def optimise_threshold(y_true: np.ndarray, y_prob: np.ndarray, beta: float = 2.0) -> float:
    """
    Find the decision threshold that maximises F-beta score.
    beta=2 weights recall twice as heavily as precision (missed defaults are expensive).
    """
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    f_scores = (1 + beta**2) * (precisions * recalls) / (beta**2 * precisions + recalls + 1e-9)
    best_idx = np.argmax(f_scores[:-1])
    best_thresh = float(thresholds[best_idx])
    logger.info("Optimal threshold (F%.0f): %.4f  →  F%.0f=%.4f", beta, best_thresh, beta, f_scores[best_idx])
    return best_thresh


def evaluate(y_true: np.ndarray, y_prob: np.ndarray, threshold: float, label: str = "") -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    metrics = {
        "auc_roc": roc_auc_score(y_true, y_prob),
        "auc_pr": average_precision_score(y_true, y_prob),
        "f1": f1_score(y_true, y_pred),
        "f2": fbeta_score(y_true, y_pred, beta=2),
    }
    prefix = f"{label} | " if label else ""
    logger.info(
        "%sAUC-ROC=%.4f  AUC-PR=%.4f  F1=%.4f  F2=%.4f",
        prefix, metrics["auc_roc"], metrics["auc_pr"], metrics["f1"], metrics["f2"],
    )
    return metrics


def cross_validate(
    X: np.ndarray, y: np.ndarray, cfg: Config, n_folds: int = 5
) -> tuple[np.ndarray, np.ndarray]:
    """
    Stratified k-fold CV.
    Returns OOF probability arrays for XGBoost and LightGBM separately.
    """
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=cfg.data.random_seed)
    oof_xgb = np.zeros(len(y))
    oof_lgb = np.zeros(len(y))

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]

        # XGBoost
        xgb_model = xgb.XGBClassifier(
            **{k: v for k, v in vars(cfg.xgb).items()},
            random_state=cfg.data.random_seed,
            use_label_encoder=False,
        )
        xgb_model.fit(
            X_tr, y_tr,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
        oof_xgb[val_idx] = xgb_model.predict_proba(X_val)[:, 1]

        # LightGBM
        lgb_model = lgb.LGBMClassifier(
            **{k: v for k, v in vars(cfg.lgb).items()},
            random_state=cfg.data.random_seed,
        )
        lgb_model.fit(
            X_tr, y_tr,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(cfg.lgb.early_stopping_rounds, verbose=False)],
        )
        oof_lgb[val_idx] = lgb_model.predict_proba(X_val)[:, 1]

        auc = roc_auc_score(y_val, cfg.ensemble.xgb_weight * oof_xgb[val_idx] + cfg.ensemble.lgb_weight * oof_lgb[val_idx])
        logger.info("Fold %d/%d | ensemble OOF AUC-ROC: %.4f", fold, n_folds, auc)

    return oof_xgb, oof_lgb


def train_final_models(
    X: np.ndarray, y: np.ndarray,
    X_val: np.ndarray, y_val: np.ndarray,
    cfg: Config,
) -> tuple[xgb.XGBClassifier, lgb.LGBMClassifier]:
    """Fit final XGB and LGB on full train set with early stopping on val."""
    logger.info("Training final XGBoost model...")
    xgb_model = xgb.XGBClassifier(
        **{k: v for k, v in vars(cfg.xgb).items()},
        random_state=cfg.data.random_seed,
        use_label_encoder=False,
    )
    xgb_model.fit(X, y, eval_set=[(X_val, y_val)], verbose=100)

    logger.info("Training final LightGBM model...")
    lgb_model = lgb.LGBMClassifier(
        **{k: v for k, v in vars(cfg.lgb).items()},
        random_state=cfg.data.random_seed,
    )
    lgb_model.fit(
        X, y,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(cfg.lgb.early_stopping_rounds, verbose=False), lgb.log_evaluation(100)],
    )
    return xgb_model, lgb_model


def save_feature_importance(xgb_model, lgb_model, feature_names: list[str], output_dir: Path) -> None:
    """Save blended feature importance as JSON."""
    xgb_imp = dict(zip(feature_names, xgb_model.feature_importances_))
    lgb_imp = dict(zip(feature_names, lgb_model.feature_importances_))

    blended = {
        f: cfg_w * xgb_imp.get(f, 0) + (1 - cfg_w) * lgb_imp.get(f, 0)
        for f in feature_names
    }
    cfg_w = 0.55
    blended = {
        f: cfg_w * xgb_imp.get(f, 0) + (1 - cfg_w) * lgb_imp.get(f, 0)
        for f in feature_names
    }
    sorted_imp = dict(sorted(blended.items(), key=lambda x: x[1], reverse=True))
    out = output_dir / "feature_importance.json"
    out.write_text(json.dumps(sorted_imp, indent=2))
    logger.info("Saved feature importance → %s", out)


def train(cfg: Config) -> dict:
    """Full training pipeline. Returns test-set metrics."""
    cfg.training.output_dir.mkdir(parents=True, exist_ok=True)

    train_df, val_df, test_df = load_splits(cfg)

    features = [f for f in ALL_FEATURES if f in train_df.columns]

    X_train = train_df[features].values
    y_train = train_df[TARGET_BINARY].values
    X_val = val_df[features].values
    y_val = val_df[TARGET_BINARY].values
    X_test = test_df[features].values
    y_test = test_df[TARGET_BINARY].values

    # ── Cross-validation ──────────────────────────────────────────────────
    logger.info("Running %d-fold cross-validation...", cfg.training.cv_folds)
    X_cv = np.vstack([X_train, X_val])
    y_cv = np.concatenate([y_train, y_val])
    oof_xgb, oof_lgb = cross_validate(X_cv, y_cv, cfg, n_folds=cfg.training.cv_folds)
    oof_ensemble = cfg.ensemble.xgb_weight * oof_xgb + cfg.ensemble.lgb_weight * oof_lgb
    cv_auc = roc_auc_score(y_cv, oof_ensemble)
    logger.info("CV OOF ensemble AUC-ROC: %.4f", cv_auc)

    # ── Final models ──────────────────────────────────────────────────────
    xgb_model, lgb_model = train_final_models(X_train, y_train, X_val, y_val, cfg)

    # ── Probability calibration ───────────────────────────────────────────
    if cfg.training.calibrate_probabilities:
        logger.info("Calibrating XGBoost probabilities (Platt scaling)...")
        xgb_calibrated = CalibratedClassifierCV(xgb_model, method="sigmoid", cv="prefit")
        xgb_calibrated.fit(X_val, y_val)
        logger.info("Calibrating LightGBM probabilities (Platt scaling)...")
        lgb_calibrated = CalibratedClassifierCV(lgb_model, method="sigmoid", cv="prefit")
        lgb_calibrated.fit(X_val, y_val)
    else:
        xgb_calibrated, lgb_calibrated = xgb_model, lgb_model

    # ── Test evaluation ───────────────────────────────────────────────────
    xgb_prob = xgb_calibrated.predict_proba(X_test)[:, 1]
    lgb_prob = lgb_calibrated.predict_proba(X_test)[:, 1]
    ensemble_prob = cfg.ensemble.xgb_weight * xgb_prob + cfg.ensemble.lgb_weight * lgb_prob

    threshold = optimise_threshold(y_val,
        cfg.ensemble.xgb_weight * xgb_calibrated.predict_proba(X_val)[:, 1] +
        cfg.ensemble.lgb_weight * lgb_calibrated.predict_proba(X_val)[:, 1]
    )

    metrics = evaluate(y_test, ensemble_prob, threshold, label="TEST")
    metrics["cv_auc_roc"] = cv_auc
    metrics["optimal_threshold"] = threshold
    metrics["features_used"] = len(features)

    # ── Persist ───────────────────────────────────────────────────────────
    out = cfg.training.output_dir
    with open(out / "xgb_model.pkl", "wb") as f:
        pickle.dump(xgb_calibrated, f)
    with open(out / "lgb_model.pkl", "wb") as f:
        pickle.dump(lgb_calibrated, f)
    with open(out / "metadata.json", "w") as f:
        json.dump({
            "features": features,
            "threshold": threshold,
            "metrics": metrics,
            "version": cfg.version,
        }, f, indent=2)

    save_feature_importance(xgb_model, lgb_model, features, out)
    logger.info("All artefacts saved → %s", out)
    return metrics


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    cfg = Config()
    metrics = train(cfg)
    print(json.dumps(metrics, indent=2))
