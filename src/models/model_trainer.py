"""Orchestrateur d'entraînement et de prédiction multi-modèles sans fuite de données."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.baseline import generate_baseline_predictions, get_seasonal_period
from src.feature_engineering import create_calendar_features
from src.models import (
    holt_winters_model,
    prophet_model,
    random_forest_model,
    sarima_model,
    xgboost_model,
)


def _build_ml_training_frame(
    train_df: pd.DataFrame,
    date_column: str,
    target_column: str,
    lags: list[int],
    windows: list[int],
) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Construit X_train et y_train sans fuite de données."""
    work = create_calendar_features(train_df[[date_column, target_column]].copy(), date_column)
    for lag in lags:
        work[f"lag_{lag}"] = work[target_column].shift(lag)
    shifted = work[target_column].shift(1)
    for w in windows:
        work[f"rolling_mean_{w}"] = shifted.rolling(window=w, min_periods=1).mean()
        work[f"rolling_std_{w}"] = shifted.rolling(window=w, min_periods=1).std().fillna(0.0)

    work = work.dropna().reset_index(drop=True)
    feature_cols = [c for c in work.columns if c not in {date_column, target_column}]
    return work[feature_cols], work[target_column], feature_cols


def _recursive_ml_forecast(
    model: Any,
    predict_fn: Any,
    history_values: list[float],
    test_dates: pd.Series,
    feature_cols: list[str],
    lags: list[int],
    windows: list[int],
) -> np.ndarray:
    """Prédit de manière récursive sur le test en utilisant uniquement les prédictions passées."""
    buf = list(history_values)
    preds: list[float] = []

    for dt in pd.to_datetime(test_dates):
        row_df = create_calendar_features(pd.DataFrame({"_dt": [dt]}), "_dt")
        for lag in lags:
            row_df[f"lag_{lag}"] = buf[-lag] if len(buf) >= lag else buf[0]
        for w in windows:
            recent = buf[-w:] if len(buf) >= w else buf
            row_df[f"rolling_mean_{w}"] = float(np.mean(recent))
            row_df[f"rolling_std_{w}"] = float(np.std(recent, ddof=1)) if len(recent) > 1 else 0.0

        yhat = float(predict_fn(model, row_df[feature_cols])[0])
        preds.append(yhat)
        buf.append(yhat)

    return np.asarray(preds, dtype=float)


def train_and_predict_all(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    date_column: str = "period",
    target_column: str = "revenue",
    frequency: str = "daily",
    models_dir: str | Path = "models/saved",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Entraîne les 6 modèles et retourne (predictions_df, summary_df)."""
    models_path = Path(models_dir)
    models_path.mkdir(parents=True, exist_ok=True)
    seasonal_period = get_seasonal_period(frequency)
    horizon = len(test_df)

    lags = [7, 30] if frequency == "daily" else ([4] if frequency == "weekly" else [12])
    windows = [7] if frequency == "daily" else ([4] if frequency == "weekly" else [3, 6])

    all_preds: list[pd.DataFrame] = []
    summary_rows: list[dict[str, Any]] = []

    def _record(name: str, preds: np.ndarray | None, status: str, error: str = "") -> None:
        summary_rows.append(
            {
                "model": name,
                "frequency": frequency,
                "status": status,
                "n_predictions": int(len(preds)) if preds is not None else 0,
                "error": error,
            }
        )
        if preds is not None:
            all_preds.append(
                pd.DataFrame(
                    {
                        "date": test_df[date_column].values,
                        "actual": test_df[target_column].values,
                        "prediction": preds,
                        "model": name,
                        "frequency": frequency,
                    }
                )
            )

    # 1. Seasonal Naive
    try:
        p_sn = generate_baseline_predictions(train_df[target_column], test_df[target_column], seasonal_period)
        _record("Seasonal_Naive", p_sn, "success")
    except Exception as exc:
        _record("Seasonal_Naive", None, "failed", str(exc))

    # 2. Holt-Winters
    try:
        hw_period = 7 if frequency == "daily" else seasonal_period
        m_hw = holt_winters_model.train_holt_winters(train_df[target_column], seasonal_period=hw_period)
        holt_winters_model.save_model(m_hw, models_path / "holt_winters.pkl")
        p_hw = holt_winters_model.predict_model(m_hw, horizon)
        _record("Holt_Winters", p_hw, "success")
    except Exception as exc:
        _record("Holt_Winters", None, "failed", str(exc))

    # 3. SARIMA
    try:
        s_period = 7 if frequency == "daily" else seasonal_period
        m_sarima = sarima_model.train_sarima(train_df[target_column], seasonal_order=(1, 0, 1, s_period))
        sarima_model.save_model(m_sarima, models_path / "sarima.pkl")
        p_sarima = sarima_model.predict_model(m_sarima, horizon)
        _record("SARIMA", p_sarima, "success")
    except Exception as exc:
        _record("SARIMA", None, "failed", str(exc))

    # 4. Prophet
    try:
        m_prophet = prophet_model.train_prophet(train_df, date_column=date_column, target_column=target_column)
        prophet_model.save_model(m_prophet, models_path / "prophet.pkl")
        p_prophet = prophet_model.predict_model(m_prophet, test_df[date_column])
        _record("Prophet", p_prophet, "success")
    except Exception as exc:
        _record("Prophet", None, "failed", str(exc))

    # 5. Random Forest & 6. XGBoost (récursif sans fuite)
    try:
        X_tr, y_tr, feat_cols = _build_ml_training_frame(train_df, date_column, target_column, lags, windows)
        hist_vals = train_df[target_column].astype(float).tolist()

        try:
            m_rf = random_forest_model.train_random_forest(X_tr, y_tr)
            random_forest_model.save_model(m_rf, models_path / "random_forest.pkl")
            p_rf = _recursive_ml_forecast(
                m_rf, random_forest_model.predict_model, hist_vals, test_df[date_column], feat_cols, lags, windows
            )
            _record("Random_Forest", p_rf, "success")
        except Exception as exc:
            _record("Random_Forest", None, "failed", str(exc))

        try:
            m_xgb = xgboost_model.train_xgboost(X_tr, y_tr)
            xgboost_model.save_model(m_xgb, models_path / "xgboost.pkl")
            p_xgb = _recursive_ml_forecast(
                m_xgb, xgboost_model.predict_model, hist_vals, test_df[date_column], feat_cols, lags, windows
            )
            _record("XGBoost", p_xgb, "success")
        except Exception as exc:
            _record("XGBoost", None, "failed", str(exc))
    except Exception as exc:
        _record("Random_Forest", None, "failed", str(exc))
        _record("XGBoost", None, "failed", str(exc))

    preds_df = pd.concat(all_preds, ignore_index=True) if all_preds else pd.DataFrame()
    summary_df = pd.DataFrame(summary_rows)
    return preds_df, summary_df
