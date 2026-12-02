"""Modèle XGBoost Regressor pour la prévision des ventes."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from src.config import RANDOM_SEED


def train_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series | np.ndarray,
    n_estimators: int = 200,
    learning_rate: float = 0.05,
    random_state: int = RANDOM_SEED,
) -> XGBRegressor:
    """Entraîne un XGBRegressor avec graine aléatoire fixée."""
    model = XGBRegressor(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=5,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model


def predict_model(model: XGBRegressor, X: pd.DataFrame) -> np.ndarray:
    """Prédit sur les features fournies."""
    return np.asarray(model.predict(X), dtype=float)


def save_model(model: XGBRegressor, output_path: str | Path) -> Path:
    """Sauvegarde le modèle XGBoost au format pickle."""
    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "wb") as f:
        pickle.dump(model, f)
    return p
