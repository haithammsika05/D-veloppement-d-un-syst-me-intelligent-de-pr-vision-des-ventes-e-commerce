"""Module d'évaluation des modèles de prévision (MAE, RMSE, MAPE)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def calculate_mae(y_true: Any, y_pred: Any) -> float:
    """Calcule l'erreur absolue moyenne (MAE)."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(yt - yp)))


def calculate_rmse(y_true: Any, y_pred: Any) -> float:
    """Calcule la racine de l'erreur quadratique moyenne (RMSE)."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((yt - yp) ** 2)))


def calculate_mape(y_true: Any, y_pred: Any) -> tuple[float | None, int]:
    """Calcule le MAPE (%) en excluant les valeurs réelles égales à zéro."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    non_zero_mask = yt != 0
    excluded_zeros = int((~non_zero_mask).sum())
    if not np.any(non_zero_mask):
        return None, excluded_zeros
    mape = float(np.mean(np.abs((yt[non_zero_mask] - yp[non_zero_mask]) / yt[non_zero_mask])) * 100.0)
    return mape, excluded_zeros


def evaluate_model(y_true: Any, y_pred: Any) -> dict[str, Any]:
    """Retourne les métriques MAE, RMSE, MAPE et le nombre de zéros exclus."""
    mae = calculate_mae(y_true, y_pred)
    rmse = calculate_rmse(y_true, y_pred)
    mape, excluded_zeros = calculate_mape(y_true, y_pred)
    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "mape_pct": round(mape, 4) if mape is not None else None,
        "mape_excluded_zeros": excluded_zeros,
    }


def compare_predictions(y_true: Any, predictions: Any) -> pd.DataFrame:
    """Construit un tableau comparatif entre valeurs réelles et prédictions."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(predictions, dtype=float)
    err = yt - yp
    return pd.DataFrame(
        {
            "y_true": yt,
            "y_pred": yp,
            "error": err,
            "abs_error": np.abs(err),
        }
    )
