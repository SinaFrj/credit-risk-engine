"""
ScoringService — orchestrates the CreditRiskEngine and Snowflake persistence.
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime

from api.schemas.schemas import (
    CreditScoreResponse, LoanApplicationRequest,
    SHAPContribution, SurvivalCurve,
)
from inference.engine import CreditRiskEngine

logger = logging.getLogger(__name__)


def _build_feature_dict(req: LoanApplicationRequest) -> dict:
    """Convert request to flat feature dict expected by the engine."""
    return {
        "loan_amnt": req.loan_amnt,
        "funded_amnt": req.loan_amnt,
        "int_rate": req.int_rate,
        "installment": req.installment,
        "annual_inc": req.annual_inc,
        "dti": req.dti,
        "delinq_2yrs": req.delinq_2yrs,
        "inq_last_6mths": req.inq_last_6mths,
        "open_acc": req.open_acc,
        "pub_rec": req.pub_rec,
        "revol_bal": req.revol_bal,
        "revol_util": req.revol_util,
        "total_acc": req.total_acc,
        "fico_range_low": req.fico_range_low,
        "fico_range_high": req.fico_range_high,
        "fico_avg": (req.fico_range_low + req.fico_range_high) / 2,
        "loan_to_income": req.loan_amnt / max(req.annual_inc, 1),
        "payment_to_income": req.installment / max(req.annual_inc / 12, 1),
        # Defaults for fields not in request
        "out_prncp": req.loan_amnt,
        "total_pymnt": 0.0,
        "total_rec_prncp": 0.0,
        "total_rec_int": 0.0,
        "last_pymnt_amnt": 0.0,
        "credit_utilisation": req.revol_util / 100.0,
        "emp_length_years": 5.0,
        "credit_history_months": 60.0,
    }


class ScoringService:
    def __init__(self, engine: CreditRiskEngine, snowflake_enabled: bool = True):
        self.engine = engine
        self.snowflake_enabled = snowflake_enabled

    async def score_single(self, req: LoanApplicationRequest) -> CreditScoreResponse:
        import asyncio
        feature_dict = _build_feature_dict(req)
        term_months = 36 if "36" in (req.term or "") else 60

        # Inference is CPU-bound — run in thread pool
        prediction = await asyncio.to_thread(
            self.engine.score, feature_dict, req.loan_amnt, term_months
        )

        application_id = req.application_id or str(uuid.uuid4())[:16]
        persisted = False

        if req.persist and self.snowflake_enabled:
            try:
                from db.snowflake_client import insert_score
                await asyncio.to_thread(insert_score, application_id, req, prediction)
                persisted = True
            except Exception as exc:
                logger.error("Snowflake insert failed for %s: %s", application_id, exc)

        return CreditScoreResponse(
            application_id=application_id,
            decision=prediction.decision,
            probability_of_default=prediction.probability_of_default,
            risk_tier=prediction.risk_tier,
            pd_at_maturity=prediction.pd_at_maturity,
            median_months_to_default=prediction.median_months_to_default,
            expected_loss_usd=prediction.expected_loss,
            expected_loss_pct=prediction.expected_loss_pct,
            survival_curve=SurvivalCurve(**prediction.survival_curve),
            top_risk_drivers=[SHAPContribution(**d) for d in prediction.top_risk_drivers],
            top_protectors=[SHAPContribution(**d) for d in prediction.top_protectors],
            regulatory_explanation=prediction.regulatory_explanation,
            model_backend=prediction.model_backend,
            persisted=persisted,
        )
