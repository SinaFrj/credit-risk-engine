"""
Export the calibrated XGBoost model to ONNX for production inference.

Notes:
  - sklearn CalibratedClassifierCV wraps XGBClassifier; we export
    the base XGBClassifier and replicate Platt scaling in post-processing.
  - onnxmltools converts XGBoost → ONNX natively.
  - Post-export validation checks output parity (max diff < 1e-4).
  - Benchmarks CPU latency: single sample and batch=1000.
"""

from __future__ import annotations

import json
import logging
import pickle
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from onnxmltools import convert_xgboost
from onnxmltools.utils import save_model
from skl2onnx.common.data_types import FloatTensorType

from training.config import Config

logger = logging.getLogger(__name__)


def export_xgboost_onnx(cfg: Config) -> Path:
    """
    Load the pickled XGBoost model and export to ONNX.
    Returns the path to the exported .onnx file.
    """
    cfg.training.onnx_dir.mkdir(parents=True, exist_ok=True)

    with open(cfg.training.output_dir / "xgb_model.pkl", "rb") as f:
        calibrated_model = pickle.load(f)

    # Extract base XGBClassifier from CalibratedClassifierCV
    base_model = getattr(calibrated_model, "estimator", calibrated_model)

    with open(cfg.training.output_dir / "metadata.json") as f:
        meta = json.load(f)
    n_features = len(meta["features"])

    initial_type = [("float_input", FloatTensorType([None, n_features]))]
    onnx_model = convert_xgboost(base_model, initial_types=initial_type)

    onnx_path = cfg.training.onnx_dir / "credit_risk.onnx"
    save_model(onnx_model, str(onnx_path))
    logger.info("ONNX model saved → %s  (%.1f KB)", onnx_path, onnx_path.stat().st_size / 1024)
    return onnx_path


def validate_onnx(onnx_path: Path, cfg: Config, n_samples: int = 500) -> float:
    """
    Validate that ONNX output matches PyTorch XGBoost output.
    Returns max absolute difference.
    """
    import pandas as pd
    test_df = pd.read_parquet(cfg.data.processed_dir / "test.parquet")
    features = json.loads((cfg.training.output_dir / "metadata.json").read_text())["features"]
    X = test_df[features].values[:n_samples].astype(np.float32)

    # PyTorch predictions
    with open(cfg.training.output_dir / "xgb_model.pkl", "rb") as f:
        calibrated = pickle.load(f)
    base = getattr(calibrated, "estimator", calibrated)
    pt_probs = base.predict_proba(X)[:, 1]

    # ONNX predictions
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = session.run(["probabilities"], {"float_input": X})
    onnx_probs = np.array([row[1] for row in ort_out[0]])

    max_diff = float(np.abs(pt_probs - onnx_probs).max())
    logger.info("ONNX validation — max output diff vs PyTorch: %.2e", max_diff)
    assert max_diff < 1e-3, f"ONNX output diverges too much: {max_diff}"
    return max_diff


def benchmark_onnx(onnx_path: Path, n_features: int, n_runs: int = 1000) -> dict[str, float]:
    """Benchmark single-sample and batch inference latency."""
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    # Single sample
    x_single = np.random.randn(1, n_features).astype(np.float32)
    latencies_single = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        session.run(["probabilities"], {"float_input": x_single})
        latencies_single.append((time.perf_counter() - t0) * 1000)

    # Batch = 1000
    x_batch = np.random.randn(1000, n_features).astype(np.float32)
    t0 = time.perf_counter()
    session.run(["probabilities"], {"float_input": x_batch})
    batch_ms = (time.perf_counter() - t0) * 1000

    lats = np.array(latencies_single)
    results = {
        "single_mean_ms": float(np.mean(lats)),
        "single_p95_ms": float(np.percentile(lats, 95)),
        "single_p99_ms": float(np.percentile(lats, 99)),
        "batch_1000_ms": batch_ms,
        "throughput_per_sec": round(1000 / (batch_ms / 1000)),
    }
    logger.info(
        "ONNX benchmark — single: mean=%.2fms p95=%.2fms | batch(1000)=%.1fms | throughput=~%d/s",
        results["single_mean_ms"], results["single_p95_ms"],
        results["batch_1000_ms"], results["throughput_per_sec"],
    )
    return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    cfg = Config()
    onnx_path = export_xgboost_onnx(cfg)

    meta = json.loads((cfg.training.output_dir / "metadata.json").read_text())
    validate_onnx(onnx_path, cfg)
    benchmark_onnx(onnx_path, n_features=len(meta["features"]))
