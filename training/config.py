"""
Dataclass-based configuration for the Credit Risk Engine.
All hyperparameters, paths, and feature definitions live here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


# ── Feature Groups ────────────────────────────────────────────────────────────

NUMERICAL_FEATURES = [
    "loan_amnt", "funded_amnt", "int_rate", "installment",
    "annual_inc", "dti", "delinq_2yrs", "inq_last_6mths",
    "open_acc", "pub_rec", "revol_bal", "revol_util",
    "total_acc", "out_prncp", "total_pymnt", "total_rec_prncp",
    "total_rec_int", "last_pymnt_amnt", "fico_range_low",
    "fico_range_high", "emp_length_years", "credit_history_months",
    "loan_to_income", "payment_to_income", "credit_utilisation",
]

CATEGORICAL_FEATURES = [
    "term", "grade", "sub_grade", "home_ownership",
    "verification_status", "purpose", "addr_state",
    "initial_list_status", "application_type",
]

TARGET_BINARY = "is_default"           # 1 = defaulted, 0 = fully paid
TARGET_SURVIVAL_EVENT = "default_event"
TARGET_SURVIVAL_TIME = "months_to_default"

RISK_LABELS = ["low", "medium", "high", "very_high"]


@dataclass
class DataConfig:
    raw_dir: Path = Path("data/raw")
    processed_dir: Path = Path("data/processed")
    test_size: float = 0.15
    val_size: float = 0.15
    random_seed: int = 42
    # LendingClub public dataset (2007–2018, ~2.26M loans)
    lending_club_url: str = (
        "https://resources.lendingclub.com/LoanStats_securev1_2017Q4.csv.zip"
    )
    min_loan_status: list[str] = field(default_factory=lambda: ["Fully Paid", "Charged Off"])


@dataclass
class XGBoostConfig:
    n_estimators: int = 1000
    learning_rate: float = 0.05
    max_depth: int = 6
    min_child_weight: int = 5
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    gamma: float = 0.1
    reg_alpha: float = 0.1
    reg_lambda: float = 1.0
    scale_pos_weight: float = 3.5     # class imbalance adjustment (~78% negative)
    tree_method: str = "hist"
    eval_metric: str = "auc"
    early_stopping_rounds: int = 50
    n_jobs: int = -1


@dataclass
class LightGBMConfig:
    n_estimators: int = 1000
    learning_rate: float = 0.05
    max_depth: int = 7
    num_leaves: int = 63
    min_child_samples: int = 20
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    reg_alpha: float = 0.1
    reg_lambda: float = 1.0
    is_unbalance: bool = True
    metric: str = "auc"
    early_stopping_rounds: int = 50
    n_jobs: int = -1
    verbose: int = -1


@dataclass
class EnsembleConfig:
    xgb_weight: float = 0.55
    lgb_weight: float = 0.45
    decision_threshold: float = 0.35   # tuned for F2 score (recall-biased)


@dataclass
class SurvivalConfig:
    """Config for CoxPH and GradientBoostingSurvivalAnalysis."""
    model: str = "gradient_boosting"  # "cox" | "gradient_boosting"
    n_estimators: int = 200
    learning_rate: float = 0.1
    max_depth: int = 4
    subsample: float = 0.75


@dataclass
class TrainingConfig:
    output_dir: Path = Path("models/checkpoints")
    onnx_dir: Path = Path("models/onnx")
    cv_folds: int = 5
    calibrate_probabilities: bool = True   # Platt scaling post-calibration


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    xgb: XGBoostConfig = field(default_factory=XGBoostConfig)
    lgb: LightGBMConfig = field(default_factory=LightGBMConfig)
    ensemble: EnsembleConfig = field(default_factory=EnsembleConfig)
    survival: SurvivalConfig = field(default_factory=SurvivalConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    project_name: str = "credit-risk-engine"
    version: str = "1.0.0"
