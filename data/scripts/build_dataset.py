"""
Data pipeline for LendingClub loan data.

Steps:
  1. Download and cache the raw LendingClub CSV (2.26M loans, 150 columns).
  2. Filter to terminal loan statuses (Fully Paid / Charged Off).
  3. Engineer domain-specific features (loan-to-income, credit utilisation, etc.).
  4. Encode categoricals, impute nulls.
  5. Build survival analysis targets (time-to-default in months).
  6. Serialise train/val/test splits as Parquet.
"""

from __future__ import annotations

import io
import logging
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from training.config import (
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES,
    TARGET_BINARY,
    TARGET_SURVIVAL_EVENT,
    TARGET_SURVIVAL_TIME,
    Config,
)

logger = logging.getLogger(__name__)


def download_lending_club(url: str, raw_dir: Path) -> Path:
    """Download and extract the LendingClub CSV if not already cached."""
    csv_path = raw_dir / "lending_club.csv"
    if csv_path.exists():
        logger.info("Using cached dataset: %s", csv_path)
        return csv_path

    raw_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading LendingClub dataset from %s", url)
    resp = requests.get(url, stream=True, timeout=120)
    resp.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(resp.content)) as z:
        csv_name = [n for n in z.namelist() if n.endswith(".csv")][0]
        with z.open(csv_name) as f:
            df = pd.read_csv(f, low_memory=False, skiprows=1)
    df.to_csv(csv_path, index=False)
    logger.info("Saved %d rows → %s", len(df), csv_path)
    return csv_path


def _parse_term(term: str) -> int:
    """'36 months' → 36"""
    try:
        return int(str(term).strip().split()[0])
    except (ValueError, IndexError):
        return 36


def _parse_emp_length(emp: str) -> float:
    """'10+ years' → 10.0,  '< 1 year' → 0.5"""
    emp = str(emp).strip().lower()
    if emp in ("n/a", "nan", ""):
        return np.nan
    if "< 1" in emp:
        return 0.5
    digits = "".join(c for c in emp if c.isdigit())
    return float(digits) if digits else np.nan


def _months_since(date_series: pd.Series, ref: pd.Timestamp) -> pd.Series:
    """Convert a string date column to months-since-reference."""
    parsed = pd.to_datetime(date_series, format="%b-%Y", errors="coerce")
    return ((ref - parsed) / np.timedelta64(1, "M")).round(0).astype("Int64")


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all domain-specific feature transformations in-place."""
    ref_date = pd.Timestamp("2019-01-01")

    # Derived numeric features
    df["loan_to_income"] = df["loan_amnt"] / df["annual_inc"].replace(0, np.nan)
    df["payment_to_income"] = df["installment"] / (df["annual_inc"].replace(0, np.nan) / 12)
    df["credit_utilisation"] = df["revol_bal"] / (df["revol_bal"] + df["out_prncp"]).replace(0, np.nan)
    df["emp_length_years"] = df["emp_length"].apply(_parse_emp_length)
    df["term_months"] = df["term"].apply(_parse_term)
    df["credit_history_months"] = _months_since(df["earliest_cr_line"], ref_date)
    df["fico_avg"] = (df["fico_range_low"] + df["fico_range_high"]) / 2

    # Grade encoded numerically (A=1 … G=7)
    grade_map = {g: i + 1 for i, g in enumerate("ABCDEFG")}
    df["grade_num"] = df["grade"].map(grade_map).fillna(4)

    # Clip extreme outliers
    df["dti"] = df["dti"].clip(0, 100)
    df["revol_util"] = df["revol_util"].clip(0, 150)
    df["annual_inc"] = df["annual_inc"].clip(upper=5_000_000)

    return df


def build_targets(df: pd.DataFrame) -> pd.DataFrame:
    """
    Binary default target + survival analysis targets.

    Survival:
      - event  = 1 if defaulted, 0 if censored (fully paid)
      - time   = months from issue_date to last_pymnt_d (or maturity)
    """
    df[TARGET_BINARY] = (df["loan_status"] == "Charged Off").astype(int)

    issue = pd.to_datetime(df["issue_d"], format="%b-%Y", errors="coerce")
    last_pay = pd.to_datetime(df["last_pymnt_d"], format="%b-%Y", errors="coerce")
    df[TARGET_SURVIVAL_TIME] = (
        ((last_pay - issue) / np.timedelta64(1, "M"))
        .round(0)
        .clip(lower=1)
        .fillna(df["term_months"])
        .astype(int)
    )
    df[TARGET_SURVIVAL_EVENT] = df[TARGET_BINARY]
    return df


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """Label-encode all categorical features."""
    for col in CATEGORICAL_FEATURES:
        if col not in df.columns:
            df[col] = "unknown"
        df[col] = df[col].fillna("unknown").astype(str)
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
    return df


def impute_numericals(df: pd.DataFrame) -> pd.DataFrame:
    """Median imputation for all numeric features."""
    for col in NUMERICAL_FEATURES:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df[col] = df[col].fillna(df[col].median())
    return df


def build_dataset(cfg: Config) -> None:
    """
    Full preprocessing pipeline → train/val/test Parquet splits.
    """
    cfg.data.processed_dir.mkdir(parents=True, exist_ok=True)

    csv_path = download_lending_club(cfg.data.lending_club_url, cfg.data.raw_dir)

    logger.info("Loading raw data...")
    df = pd.read_csv(csv_path, low_memory=False)

    # Keep only terminal loan statuses
    df = df[df["loan_status"].isin(cfg.data.min_loan_status)].copy()
    logger.info("After status filter: %d rows", len(df))

    df = engineer_features(df)
    df = build_targets(df)
    df = encode_categoricals(df)
    df = impute_numericals(df)

    all_features = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
    keep_cols = [c for c in all_features if c in df.columns] + [
        TARGET_BINARY, TARGET_SURVIVAL_EVENT, TARGET_SURVIVAL_TIME
    ]
    df = df[keep_cols].reset_index(drop=True)

    # Stratified split
    train_df, test_df = train_test_split(
        df, test_size=cfg.data.test_size,
        stratify=df[TARGET_BINARY],
        random_state=cfg.data.random_seed,
    )
    train_df, val_df = train_test_split(
        train_df, test_size=cfg.data.val_size / (1 - cfg.data.test_size),
        stratify=train_df[TARGET_BINARY],
        random_state=cfg.data.random_seed,
    )

    for split, data in [("train", train_df), ("val", val_df), ("test", test_df)]:
        path = cfg.data.processed_dir / f"{split}.parquet"
        data.to_parquet(path, index=False)
        n_pos = data[TARGET_BINARY].sum()
        logger.info("Saved %s: %d rows, %d defaults (%.1f%%)", split, len(data), n_pos, 100 * n_pos / len(data))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    build_dataset(Config())
