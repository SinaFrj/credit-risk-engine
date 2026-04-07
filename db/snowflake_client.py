"""
Snowflake client for the Credit Risk Engine.

Schema:
  LOAN_APPLICATIONS   — raw application features
  CREDIT_SCORES       — model outputs per application
  PORTFOLIO_RISK      — daily aggregate risk metrics per portfolio
"""

from __future__ import annotations

import json
import logging
import os
from contextlib import contextmanager
from typing import Any, Generator

import snowflake.connector
from snowflake.connector import DictCursor

logger = logging.getLogger(__name__)


def _conn_params() -> dict[str, str]:
    return {
        "account":   os.environ["SNOWFLAKE_ACCOUNT"],
        "user":      os.environ["SNOWFLAKE_USER"],
        "password":  os.environ["SNOWFLAKE_PASSWORD"],
        "warehouse": os.environ.get("SNOWFLAKE_WAREHOUSE", "COMPUTE_WH"),
        "database":  os.environ.get("SNOWFLAKE_DATABASE", "CREDIT_RISK"),
        "schema":    os.environ.get("SNOWFLAKE_SCHEMA", "PUBLIC"),
    }


@contextmanager
def get_connection() -> Generator[snowflake.connector.SnowflakeConnection, None, None]:
    conn = snowflake.connector.connect(**_conn_params())
    try:
        yield conn
    finally:
        conn.close()


DDL = """
CREATE TABLE IF NOT EXISTS LOAN_APPLICATIONS (
    application_id   VARCHAR(64)  NOT NULL PRIMARY KEY,
    loan_amnt        FLOAT,
    term             VARCHAR(16),
    int_rate         FLOAT,
    grade            VARCHAR(4),
    annual_inc       FLOAT,
    dti              FLOAT,
    fico_low         INTEGER,
    fico_high        INTEGER,
    purpose          VARCHAR(64),
    features_json    VARIANT,
    created_at       TIMESTAMP_NTZ DEFAULT CURRENT_TIMESTAMP()
);

CREATE TABLE IF NOT EXISTS CREDIT_SCORES (
    score_id              VARCHAR(64)  NOT NULL PRIMARY KEY,
    application_id        VARCHAR(64)  NOT NULL REFERENCES LOAN_APPLICATIONS(application_id),
    decision              VARCHAR(16),
    probability_of_default FLOAT,
    risk_tier             VARCHAR(16),
    pd_at_maturity        FLOAT,
    median_months_to_default FLOAT,
    expected_loss_usd     FLOAT,
    expected_loss_pct     FLOAT,
    top_risk_drivers      VARIANT,
    regulatory_explanation VARIANT,
    model_backend         VARCHAR(16),
    created_at            TIMESTAMP_NTZ DEFAULT CURRENT_TIMESTAMP()
);

CREATE TABLE IF NOT EXISTS PORTFOLIO_RISK (
    portfolio_id          VARCHAR(64),
    snapshot_date         DATE,
    total_loans           INTEGER,
    total_exposure_usd    FLOAT,
    expected_loss_usd     FLOAT,
    avg_pd                FLOAT,
    tier_low              INTEGER,
    tier_medium           INTEGER,
    tier_high             INTEGER,
    tier_very_high        INTEGER,
    created_at            TIMESTAMP_NTZ DEFAULT CURRENT_TIMESTAMP(),
    PRIMARY KEY (portfolio_id, snapshot_date)
);
"""


def initialise_schema() -> None:
    with get_connection() as conn:
        for stmt in DDL.strip().split(";"):
            stmt = stmt.strip()
            if stmt:
                conn.cursor().execute(stmt)
    logger.info("Snowflake schema initialised.")


def insert_score(application_id: str, req, prediction) -> None:
    """Persist a loan application and its score in a single transaction."""
    import uuid
    score_id = str(uuid.uuid4()).replace("-", "")

    with get_connection() as conn:
        cur = conn.cursor()

        # Application
        cur.execute("""
            INSERT INTO LOAN_APPLICATIONS
            (application_id, loan_amnt, term, int_rate, grade, annual_inc, dti, fico_low, fico_high, purpose, features_json)
            SELECT %s,%s,%s,%s,%s,%s,%s,%s,%s,%s, PARSE_JSON(%s)
            WHERE NOT EXISTS (SELECT 1 FROM LOAN_APPLICATIONS WHERE application_id=%s)
        """, (
            application_id, req.loan_amnt, req.term, req.int_rate,
            req.grade, req.annual_inc, req.dti,
            req.fico_range_low, req.fico_range_high, req.purpose,
            json.dumps(req.model_dump()),
            application_id,
        ))

        # Score
        cur.execute("""
            INSERT INTO CREDIT_SCORES
            (score_id, application_id, decision, probability_of_default, risk_tier,
             pd_at_maturity, median_months_to_default, expected_loss_usd, expected_loss_pct,
             top_risk_drivers, regulatory_explanation, model_backend)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s, PARSE_JSON(%s), PARSE_JSON(%s),%s)
        """, (
            score_id, application_id, prediction.decision,
            prediction.probability_of_default, prediction.risk_tier,
            prediction.pd_at_maturity, prediction.median_months_to_default,
            prediction.expected_loss, prediction.expected_loss_pct,
            json.dumps(prediction.top_risk_drivers),
            json.dumps(prediction.regulatory_explanation),
            prediction.model_backend,
        ))


def get_portfolio_metrics(portfolio_id: str) -> dict[str, Any]:
    """Aggregate risk metrics from CREDIT_SCORES for a portfolio group."""
    sql = """
    SELECT
        COUNT(*)                    AS total_loans,
        SUM(cs.expected_loss_usd)   AS expected_loss_usd,
        SUM(la.loan_amnt)           AS total_exposure_usd,
        AVG(cs.probability_of_default) AS avg_pd,
        SUM(CASE WHEN cs.risk_tier='low' THEN 1 ELSE 0 END)       AS tier_low,
        SUM(CASE WHEN cs.risk_tier='medium' THEN 1 ELSE 0 END)     AS tier_medium,
        SUM(CASE WHEN cs.risk_tier='high' THEN 1 ELSE 0 END)       AS tier_high,
        SUM(CASE WHEN cs.risk_tier='very_high' THEN 1 ELSE 0 END)  AS tier_very_high
    FROM CREDIT_SCORES cs
    JOIN LOAN_APPLICATIONS la ON cs.application_id = la.application_id
    """
    with get_connection() as conn:
        cur = conn.cursor(DictCursor)
        cur.execute(sql)
        row = cur.fetchone() or {}

    total_exposure = row.get("TOTAL_EXPOSURE_USD", 0) or 0
    el = row.get("EXPECTED_LOSS_USD", 0) or 0

    from api.schemas.schemas import PortfolioMetricsResponse
    return PortfolioMetricsResponse(
        ticker_or_portfolio=portfolio_id,
        total_loans=row.get("TOTAL_LOANS", 0),
        total_exposure_usd=total_exposure,
        expected_loss_usd=el,
        expected_loss_pct=round(100 * el / total_exposure, 4) if total_exposure else 0.0,
        risk_tier_distribution={
            "low": row.get("TIER_LOW", 0),
            "medium": row.get("TIER_MEDIUM", 0),
            "high": row.get("TIER_HIGH", 0),
            "very_high": row.get("TIER_VERY_HIGH", 0),
        },
        avg_pd=round(row.get("AVG_PD", 0.0) or 0.0, 6),
        avg_fico=None,
    )
