"""FastAPI app factory."""
from __future__ import annotations
import logging, os
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from api.routers import scoring
from api.schemas.schemas import HealthResponse

logger = logging.getLogger(__name__)
APP_VERSION = "1.0.0"


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Credit Risk Engine API starting up...")
    from api.dependencies import get_scoring_service
    get_scoring_service()
    logger.info("Engine ready.")
    yield
    logger.info("Shutting down.")


def create_app() -> FastAPI:
    app = FastAPI(
        title="Credit Risk Engine API",
        description=(
            "XGBoost + LightGBM ensemble for credit default prediction. "
            "Features: survival analysis (time-to-default), SHAP explainability, "
            "Expected Loss (Basel III), ONNX Runtime inference, Snowflake persistence."
        ),
        version=APP_VERSION,
        lifespan=lifespan,
    )
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
    app.include_router(scoring.router, prefix="/api/v1")

    @app.get("/health", response_model=HealthResponse, tags=["meta"])
    async def health():
        from api.dependencies import get_scoring_service
        svc = get_scoring_service()
        sf_ok = False
        if all(os.environ.get(k) for k in ["SNOWFLAKE_ACCOUNT", "SNOWFLAKE_USER", "SNOWFLAKE_PASSWORD"]):
            try:
                from db.snowflake_client import get_connection
                with get_connection() as c: c.cursor().execute("SELECT 1")
                sf_ok = True
            except Exception:
                pass
        return HealthResponse(status="ok", model_backend="onnx", snowflake_connected=sf_ok, version=APP_VERSION)

    return app


app = create_app()
