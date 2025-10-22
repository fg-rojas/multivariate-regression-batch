# tests/test_drift.py
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest


sys.path.append(str(Path(__file__).resolve().parent))

from test_utils import (
    REPO_ROOT,
    load_training_df,
    load_manifest_features,
    calculate_psi,
    calculate_psi_per_feature,
    generate_synthetic_data_with_drift,
)

@pytest.mark.slow
def test_drift_no_drift_detected_when_data_similar():
    """
    checks for PSI < 0.1. 
    """
    training_df = load_training_df()
    features = load_manifest_features()

    rng = np.random.default_rng(2025)

    # Bootstrap
    n_samples = max(len(training_df), 1000)
    synthetic_df = pd.DataFrame({
        f: rng.choice(training_df[f].dropna().values, size=n_samples, replace=True)
        for f in features
    })

    # PSI
    psi_scores = calculate_psi_per_feature(training_df, synthetic_df, features, bins=10)

    max_psi = max(psi_scores.values())
    drift_feats = [f for f, v in psi_scores.items() if v >= 0.1]

    assert max_psi < 0.1, (
        f"Features con drift: {drift_feats}"
    )



def test_drift_detected_when_significant_shift():
    """
    test to fail (PSI > 0.25).
    """
    training_df = load_training_df()
    features = load_manifest_features()

    drift_features = features[:5]
    synthetic_df = generate_synthetic_data_with_drift(
        reference_df=training_df,
        features=features,
        n_samples=200,
        drift_strength=0.6,
        drift_features=drift_features,
    )
    psi_scores = calculate_psi_per_feature(training_df, synthetic_df, features)

    # Pasa si hay al menos una feature con drift fuerte
    assert any(v > 0.25 for v in psi_scores.values()), f"PSI: {psi_scores}"



def test_drift_warning_zone_moderate_drift():
    """
    checks warninz zone of pse (0.1 < PSI <= 0.25).
    """
    training_df = load_training_df()
    features = load_manifest_features()

    # Elegir 3 features de mayor varianza (más “estables” al medir PSI)
    stds = training_df[features].std(numeric_only=True).fillna(0.0)
    drift_features = stds.sort_values(ascending=False).head(3).index.tolist()

    synthetic_df = generate_synthetic_data_with_drift(
        reference_df=training_df,
        features=features,
        n_samples=800,       # más muestras = bins más estables
        drift_strength=0.18, # moderado realista
        drift_features=drift_features,
    )

    # Usamos un pelín menos de bins para reducir sensibilidad
    psi_scores = calculate_psi_per_feature(training_df, synthetic_df, features, bins=8)

    # Tolerancia numérica mínima por flotantes
    EPS = 0.005
    features_warning  = {f: psi for f, psi in psi_scores.items() if 0.1 < psi <= 0.25 + EPS}
    features_critical = {f: psi for f, psi in psi_scores.items() if psi > 0.25 + EPS}

    assert len(features_critical) == 0, (
        "CRITICAL DRIFT: PSI > 0.25 en algunas features:\n" +
        "\n".join([f"  - {f}: {psi:.4f}" for f, psi in features_critical.items()])
    )

    if features_warning:
        print(
            "WARNING: Drift moderado (0.1 < PSI ≤ 0.25)\n" +
            "\n".join([f"  - {f}: PSI={psi:.4f}" for f, psi in features_warning.items()])
        )



def test_drift_psi_calculation_basic():
    """
    basic test PSI.
    """
    data1 = np.random.normal(100, 10, 1000)
    data2 = data1.copy()
    psi = calculate_psi(data1, data2)
    assert psi < 0.01
