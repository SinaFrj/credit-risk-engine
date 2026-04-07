from __future__ import annotations
from pydantic import BaseModel, Field, field_validator


class LoanApplicationRequest(BaseModel):
    # Loan characteristics
    loan_amnt: float = Field(..., gt=0, le=500_000, description="Requested loan amount (USD)")
    term: str = Field(..., description="Loan term: '36 months' or '60 months'")
    int_rate: float = Field(..., gt=0, le=40, description="Interest rate (%)")
    installment: float = Field(..., gt=0, description="Monthly payment (USD)")
    purpose: str = Field(..., description="Loan purpose (e.g. 'debt_consolidation')")
    grade: str = Field(..., description="LC loan grade (A–G)")

    # Borrower profile
    annual_inc: float = Field(..., gt=0, description="Annual income (USD)")
    emp_length: str = Field(default="5 years", description="Employment length")
    home_ownership: str = Field(default="RENT")
    verification_status: str = Field(default="Not Verified")

    # Credit bureau data
    dti: float = Field(..., ge=0, le=100, description="Debt-to-income ratio (%)")
    fico_range_low: int = Field(..., ge=300, le=850)
    fico_range_high: int = Field(..., ge=300, le=850)
    delinq_2yrs: int = Field(default=0, ge=0)
    inq_last_6mths: int = Field(default=0, ge=0)
    open_acc: int = Field(default=10, ge=0)
    pub_rec: int = Field(default=0, ge=0)
    revol_bal: float = Field(default=5000.0, ge=0)
    revol_util: float = Field(default=40.0, ge=0, le=150)
    total_acc: int = Field(default=20, ge=0)

    # Optional portfolio context
    persist: bool = Field(default=True)
    application_id: str | None = Field(default=None)

    @field_validator("grade")
    @classmethod
    def validate_grade(cls, v: str) -> str:
        if v.upper() not in list("ABCDEFG"):
            raise ValueError("Grade must be A–G")
        return v.upper()


class BatchScoringRequest(BaseModel):
    applications: list[LoanApplicationRequest] = Field(..., min_length=1, max_length=500)


# ── Response models ───────────────────────────────────────────────────────────

class SHAPContribution(BaseModel):
    feature: str
    feature_value: float
    shap_value: float


class SurvivalCurve(BaseModel):
    times: list[float]
    survival_prob: list[float]


class CreditScoreResponse(BaseModel):
    application_id: str | None
    decision: str
    probability_of_default: float
    risk_tier: str
    pd_at_maturity: float
    median_months_to_default: float
    expected_loss_usd: float
    expected_loss_pct: float
    survival_curve: SurvivalCurve
    top_risk_drivers: list[SHAPContribution]
    top_protectors: list[SHAPContribution]
    regulatory_explanation: dict
    model_backend: str
    persisted: bool


class BatchScoringResponse(BaseModel):
    results: list[CreditScoreResponse]
    total: int
    approved: int
    declined: int
    failed: int


class PortfolioMetricsResponse(BaseModel):
    ticker_or_portfolio: str
    total_loans: int
    total_exposure_usd: float
    expected_loss_usd: float
    expected_loss_pct: float
    risk_tier_distribution: dict[str, int]
    avg_pd: float
    avg_fico: float | None


class HealthResponse(BaseModel):
    status: str
    model_backend: str
    snowflake_connected: bool
    version: str
