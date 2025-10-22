# tests/test_utils.py
from __future__ import annotations

import json
import sys
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]


# --------------------------
# Utilidades de DRIFT (PSI)
# --------------------------
def calculate_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    expected = np.asarray(expected, dtype=float)
    actual   = np.asarray(actual,   dtype=float)
    expected = expected[~np.isnan(expected)]
    actual   = actual[~np.isnan(actual)]
    if expected.size == 0 or actual.size == 0:
        return 0.0  # o raise, según política

    # cuantiles con caída de duplicados
    q = np.linspace(0, 100, bins + 1)
    breakpoints = np.percentile(expected, q)
    breakpoints = np.unique(breakpoints)
    if breakpoints.size <= 2:  # todo igual o casi
        return 0.0

    breakpoints[0], breakpoints[-1] = -np.inf, np.inf
    e_counts, _ = np.histogram(expected, bins=breakpoints)
    a_counts, _ = np.histogram(actual,   bins=breakpoints)

    eps = 1e-10
    e_pct = np.clip(e_counts / expected.size, eps, 1.0)
    a_pct = np.clip(a_counts / actual.size,   eps, 1.0)
    return float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))


def calculate_psi_per_feature(
    reference_df: pd.DataFrame, actual_df: pd.DataFrame, features: list[str], bins: int = 10
) -> dict[str, float]:
    """Calculate PSI for each feature between two DataFrames."""
    psi_dict: dict[str, float] = {}
    for feat in features:
        if feat in reference_df.columns and feat in actual_df.columns:
            expected = reference_df[feat].values
            actual = actual_df[feat].values
            psi_dict[feat] = calculate_psi(expected, actual, bins)
    return psi_dict


def generate_synthetic_data_with_drift(
    reference_df: pd.DataFrame,
    features: list[str],
    n_samples: int = 100,
    drift_strength: float = 0.3,
    drift_features: list[str] | None = None,
) -> pd.DataFrame:
    """Generate synthetic data with intentional drift to run tests."""
    np.random.seed(42)  # For reproducibility in tests
    
    drift_features = drift_features or features
    synthetic_data: dict[str, np.ndarray] = {}
    
    for feat in features:
        ref_values = reference_df[feat].values
        mean = ref_values.mean()
        std = ref_values.std()
        
        if feat in drift_features:
            # Apply drift: change mean and increase variance
            shifted_mean = mean + (drift_strength * std * 2.0)
            shifted_std = std * (1.0 + drift_strength)
            synthetic_data[feat] = np.random.normal(shifted_mean, shifted_std, n_samples)
        else:
            # No drift: maintain similar distribution
            synthetic_data[feat] = np.random.normal(mean, std, n_samples)
    
    return pd.DataFrame(synthetic_data)


# ----------------------------------
# Helpers de manifest/CLI del scorer
# ----------------------------------
def write_manifest(path: Path, features: list[str]) -> None:
    manifest_mock_data = {
        "manifest_version": "1.0",
        "model_version": "test",
        "model_type": "XGB",
        "features": features,
        "metrics": {"oof_rmse": 0.0, "cv_scheme": "n/a"},
        "training": {"created_utc": "2025-10-14T00:00:00Z", "seed": 777},
    }
    path.write_text(json.dumps(manifest_mock_data, indent=2), encoding="utf-8")


def run_scorer(model_pkl: Path, manifest_json: Path, input_csv: Path, output_csv: Path):
    """Run the scorer as CLI from repo's root."""
    cmd = [
        sys.executable,
        "src/score_csv.py",
        "--model", str(model_pkl),
        "--manifest", str(manifest_json),
        "--input_csv", str(input_csv),
        "--output_csv", str(output_csv),
    ]
    return subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True)


# --------------------------
# Cargadores convenientes
# --------------------------
def load_training_df() -> pd.DataFrame:
    path = REPO_ROOT / "data" / "training_data.csv"
    return pd.read_csv(path)

def load_manifest_features() -> list[str]:
    manifest_path = REPO_ROOT / "model" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return manifest["features"]
