"""Modèle Holt-Winters (lissage exponentiel triple) pour séries temporelles."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def train_holt_winters(
    train_series: pd.Series | np.ndarray,
    seasonal_period: int = 7,
    trend: str | None = "add",
    seasonal: str | None = "add",
) -> Any:
    """Entraîne un modèle Holt-Winters en vérifiant la longueur de l'historique."""
    y = np.asarray(train_series, dtype=float)
    if len(y) < 2 * seasonal_period:
        seasonal = None
    fit_model = ExponentialSmoothing(
        y,
        trend=trend,
        seasonal=seasonal,
        seasonal_periods=seasonal_period if seasonal else None,
        initialization_method="estimated",
    ).fit(optimized=True)
    return fit_model


def predict_model(model: Any, horizon: int) -> np.ndarray:
    """Prédit sur l'horizon demandé."""
    return np.asarray(model.forecast(steps=horizon), dtype=float)


def save_model(model: Any, output_path: str | Path) -> Path:
    """Sauvegarde le modèle entraîné au format pickle."""
    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "wb") as f:
        pickle.dump(model, f)
    return p
