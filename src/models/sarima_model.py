"""Modèle SARIMA pour séries temporelles."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX


def train_sarima(
    train_series: pd.Series | np.ndarray,
    order: tuple[int, int, int] = (1, 1, 1),
    seasonal_order: tuple[int, int, int, int] = (1, 0, 1, 7),
) -> Any:
    """Entraîne un modèle SARIMAX sur la série d'entraînement."""
    y = np.asarray(train_series, dtype=float)
    if len(y) < 2 * seasonal_order[3]:
        seasonal_order = (0, 0, 0, 0)
    model = SARIMAX(
        y,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    return model.fit(disp=False)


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
