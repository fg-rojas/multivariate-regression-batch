# tests/test_scorer.py
from __future__ import annotations

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor

from test_utils import REPO_ROOT, write_manifest, run_scorer


def test_missing_feature_returns_error(tmp_path: Path):
    """Valida que el scorer falle cuando el CSV de entrada no tiene todas las columnas."""
    feats = ["feature_0", "feature_1", "feature_2"]
    df = pd.DataFrame({"feature_0": [1, 2], "feature_1": [3, 4]})
    data_csv = tmp_path / "in.csv"
    df.to_csv(data_csv, index=False)

    
    est = DummyRegressor(strategy="constant", constant=0.0)
    est.fit(
        pd.DataFrame({"feature_0": [0, 1], "feature_1": [0, 1], "feature_2": [0, 1]}),
        np.array([0, 0]),
    )
    model_pkl = tmp_path / "model.pkl"
    joblib.dump({"features": feats, "estimator": est}, model_pkl)

    
    manifest_json = tmp_path / "manifest.json"
    write_manifest(manifest_json, feats)

    
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    out_base = out_dir / "preds.csv"

    
    res = run_scorer(model_pkl, manifest_json, data_csv, out_base)

    combined = (res.stdout or "") + (res.stderr or "")
    assert res.returncode != 0, f"Se esperaba error. STDOUT/STDERR:\n{combined}"
    assert "Faltan columnas" in combined, f"No se encontró el mensaje esperado. STDOUT/STDERR:\n{combined}"

    
    outs = list(out_dir.glob("preds_*.csv"))
    assert len(outs) == 0, f"No debería existir salida; encontrado: {outs}"
