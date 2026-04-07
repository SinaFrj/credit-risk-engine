"""
/api/v1/score router

POST /single          → score one loan application
POST /batch           → score up to 500 applications concurrently
GET  /portfolio/{id}  → aggregate risk metrics from Snowflake
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, status

from api.schemas.schemas import (
    BatchScoringRequest, BatchScoringResponse,
    CreditScoreResponse, LoanApplicationRequest,
    PortfolioMetricsResponse, SHAPContribution, SurvivalCurve,
)
from api.dependencies import get_scoring_service
from api.services.scoring_service import ScoringService

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/score", tags=["scoring"])


@router.post("/single", response_model=CreditScoreResponse, status_code=status.HTTP_200_OK)
async def score_single(
    req: LoanApplicationRequest,
    service: ScoringService = Depends(get_scoring_service),
) -> CreditScoreResponse:
    """
    Score a single loan application and return:
    - Decision (approved / declined)
    - Probability of Default (PD)
    - Survival curve S(t)
    - Expected Loss (EL = PD × LGD × EAD)
    - SHAP-based risk drivers for regulatory explainability
    """
    return await service.score_single(req)


@router.post("/batch", response_model=BatchScoringResponse, status_code=status.HTTP_200_OK)
async def score_batch(
    req: BatchScoringRequest,
    service: ScoringService = Depends(get_scoring_service),
) -> BatchScoringResponse:
    """Score up to 500 loan applications concurrently."""
    tasks = [service.score_single(app) for app in req.applications]
    raw = await asyncio.gather(*tasks, return_exceptions=True)

    results, failed = [], 0
    for r in raw:
        if isinstance(r, Exception):
            logger.error("Batch scoring item failed: %s", r)
            failed += 1
        else:
            results.append(r)

    approved = sum(1 for r in results if r.decision == "approved")
    declined = len(results) - approved

    return BatchScoringResponse(
        results=results,
        total=len(req.applications),
        approved=approved,
        declined=declined,
        failed=failed,
    )


@router.get("/portfolio/{portfolio_id}", response_model=PortfolioMetricsResponse)
async def get_portfolio_metrics(portfolio_id: str) -> PortfolioMetricsResponse:
    """Return aggregate risk metrics for a stored portfolio from Snowflake."""
    try:
        from db.snowflake_client import get_portfolio_metrics
        return await asyncio.to_thread(get_portfolio_metrics, portfolio_id)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
