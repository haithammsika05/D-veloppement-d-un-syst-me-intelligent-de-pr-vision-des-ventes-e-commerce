"""Modèle Prophet pour séries temporelles."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from prophet import Prophet


def train_prophet(
    train_df: pd.DataFrame,
    date_column: str = "period",
    target_column: str = "revenue",
) -> Any:
    """Entraîne un modèle Prophet sur les colonnes ds et y."""
    df_p = pd.DataFrame(
        {
            "ds": pd.to_datetime(train_df[date_column]),
            "y": pd.to_numeric(train_df[target_column], errors="coerce"),
        }
    ).dropna()
    model = Prophet(yearly_seasonality="auto", weekly_seasonality="auto", daily_seasonality=False)
    model.fit(df_p)
    return model


def predict_model(model: Any, future_dates: pd.Series | pd.DatetimeIndex) -> np.ndarray:
    """Prédit sur les dates futures fournies."""
    future = pd.DataFrame({"ds": pd.to_datetime(future_dates)})
    forecast = model.predict(future)
    return np.asarray(forecast["yhat"].to_numpy(), dtype=float)


def save_model(model: Any, output_path: str | Path) -> Path:
    """Sauvegarde le modèle Prophet au format pickle."""
    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "wb") as f:
        pickle.dump(model, f)
    return p
