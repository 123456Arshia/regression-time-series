"""Validate the exact observations used for the study, preserving integer time."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = ["x1", "x2", "x3", "x4", "x5"]
DATA_FILE = "project_regression_diagnostics_data.csv"
DATA_HASH = "c644c30f8fbc1b733fe018ee83f8c6a8eb760a075281cd84222252e3e910135e"
TRAIN_SIZE = 208


def validate(df: pd.DataFrame) -> None:
    if list(df.columns) != ["time", "y", *FEATURES]:
        raise ValueError("Expected time, y and the five predictors x1 through x5 in order.")
    if not np.array_equal(df["time"], np.arange(260)):
        raise ValueError("Expected exactly 260 consecutive ordered indices, from 0 to 259.")
    if not np.isfinite(df.to_numpy(dtype=float)).all():
        raise ValueError("Every observation must contain finite numeric values.")


def load_data(directory: Path) -> pd.DataFrame:
    path = directory / DATA_FILE
    if sha256(path.read_bytes()).hexdigest() != DATA_HASH:
        raise ValueError(f"Input checksum changed. Restore the original {path}.")
    df = pd.read_csv(path)
    validate(df)
    return df


def score_archive(df: pd.DataFrame, directory: Path) -> pd.DataFrame:
    """Recompute the original reported scores independently of any refitting."""
    predictions = pd.read_csv(directory / "original_predictions.csv")
    actual = df.iloc[TRAIN_SIZE:]
    if not np.array_equal(predictions.time, actual.time) or not np.allclose(
        predictions.y, actual.y, atol=1e-12, rtol=0
    ):
        raise ValueError("Archived targets do not match the 52 held-out rows.")
    rows = []
    for model in ("mean", "arima", "ols", "sarimax"):
        errors = predictions[model].to_numpy() - actual.y.to_numpy()
        if not np.isfinite(errors).all():
            raise ValueError(f"Invalid archived predictions for {model}")
        rows.append(
            {
                "model": model,
                "rmse": np.sqrt(np.mean(errors**2)),
                "mae": np.mean(abs(errors)),
                "bias": np.mean(errors),
            }
        )
    return pd.DataFrame(rows)
