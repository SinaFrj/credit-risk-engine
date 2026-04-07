from __future__ import annotations
import os
from functools import lru_cache
from training.config import Config
from inference.engine import CreditRiskEngine
from api.services.scoring_service import ScoringService


@lru_cache(maxsize=1)
def get_engine() -> CreditRiskEngine:
    cfg = Config()
    return CreditRiskEngine.from_checkpoint(cfg.training.output_dir, cfg.training.onnx_dir)


@lru_cache(maxsize=1)
def get_scoring_service() -> ScoringService:
    sf_enabled = all(os.environ.get(k) for k in ["SNOWFLAKE_ACCOUNT", "SNOWFLAKE_USER", "SNOWFLAKE_PASSWORD"])
    return ScoringService(engine=get_engine(), snowflake_enabled=sf_enabled)
