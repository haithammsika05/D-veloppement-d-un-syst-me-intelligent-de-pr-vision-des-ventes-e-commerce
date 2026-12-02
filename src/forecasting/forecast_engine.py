"""Moteur de prévision future sur 12 mois à partir du meilleur modèle validé."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.baseline import get_seasonal_period, seasonal_naive_forecast
from src.models import (
    holt_winters_model,
    prophet_model,
    random_forest_model,
    sarima_model,
    xgboost_model,
)
from src.models.model_trainer import _build_ml_training_frame, _recursive_ml_forecast


def load_best_model(best_model_path: str | Path) -> dict[str, Any]:
    """Charge et valide le fichier best_model.json issu de l'étape 8."""
    p = Path(best_model_path)
    if not p.exists():
        raise FileNotFoundError(f"Fichier best_model.json introuvable : {p}")
    with open(p, "r", encoding="utf-8") as f:
        info = json.load(f)
    if not info.get("selected_model") or info.get("validation_status") != "validated":
        raise ValueError("Le fichier best_model.json est invalide ou non validé.")
    return info


def generate_future_dates(last_date: str | pd.Timestamp, frequency: str = "daily") -> pd.DatetimeIndex:
    """Génère les dates futures couvrant 12 mois après la dernière date historique."""
    last_dt = pd.to_datetime(last_date)
    if frequency == "daily":
        return pd.date_range(start=last_dt + pd.Timedelta(days=1), periods=365, freq="D")
    if frequency == "weekly":
        return pd.date_range(start=last_dt + pd.Timedelta(weeks=1), periods=52, freq="W-MON")
    if frequency == "monthly":
        return pd.date_range(start=last_dt + pd.offsets.MonthBegin(1), periods=12, freq="MS")
    raise ValueError(f"Fréquence invalide '{frequency}'.")


def refit_best_model(
    df_history: pd.DataFrame,
    model_name: str,
    date_column: str = "period",
    target_column: str = "revenue",
    frequency: str = "daily",
) -> dict[str, Any]:
    """Réentraîne le modèle sélectionné sur l'ensemble de l'historique disponible."""
    work = df_history.copy()
    work[date_column] = pd.to_datetime(work[date_column])
    work = work.sort_values(date_column).reset_index(drop=True)

    lags = [7, 30] if frequency == "daily" else ([4] if frequency == "weekly" else [12])
    windows = [7] if frequency == "daily" else ([4] if frequency == "weekly" else [3, 6])

    if model_name in {"Random_Forest", "XGBoost"}:
        X_tr, y_tr, feat_cols = _build_ml_training_frame(work, date_column, target_column, lags, windows)
        if model_name == "Random_Forest":
            model = random_forest_model.train_random_forest(X_tr, y_tr)
            pred_in = random_forest_model.predict_model(model, X_tr)
        else:
            model = xgboost_model.train_xgboost(X_tr, y_tr)
            pred_in = xgboost_model.predict_model(model, X_tr)
        resid_std = float(np.std(y_tr.to_numpy() - pred_in, ddof=1)) if len(y_tr) > 1 else 0.0
        return {
            "model_name": model_name,
            "model": model,
            "feature_cols": feat_cols,
            "lags": lags,
            "windows": windows,
            "history_values": work[target_column].astype(float).tolist(),
            "resid_std": resid_std,
        }

    if model_name == "Prophet":
        model = prophet_model.train_prophet(work, date_column=date_column, target_column=target_column)
        return {"model_name": model_name, "model": model, "resid_std": None}

    if model_name == "Holt_Winters":
        sp = 7 if frequency == "daily" else get_seasonal_period(frequency)
        model = holt_winters_model.train_holt_winters(work[target_column], seasonal_period=sp)
        resid_std = float(np.std(model.resid, ddof=1)) if hasattr(model, "resid") else None
        return {"model_name": model_name, "model": model, "resid_std": resid_std}

    if model_name == "SARIMA":
        sp = 7 if frequency == "daily" else get_seasonal_period(frequency)
        model = sarima_model.train_sarima(work[target_column], seasonal_order=(1, 0, 1, sp))
        return {"model_name": model_name, "model": model, "resid_std": None}

    if model_name == "Seasonal_Naive":
        return {
            "model_name": model_name,
            "history_values": work[target_column].astype(float).to_numpy(),
            "seasonal_period": get_seasonal_period(frequency),
            "resid_std": None,
        }

    raise ValueError(f"Modèle non supporté : {model_name}")


def calculate_prediction_intervals(
    preds: np.ndarray, resid_std: float | None, z_score: float = 1.96
) -> tuple[np.ndarray | None, np.ndarray | None, str]:
    """Calcule des bornes d'incertitude empiriques cohérentes lorsque resid_std est disponible."""
    if resid_std is None or resid_std <= 0:
        return None, None, "Intervalle non disponible pour ce modèle."
    margin = z_score * resid_std
    lower = preds - margin
    upper = preds + margin
    return lower, upper, "Estimation empirique basée sur l'écart-type des résidus d'entraînement (non garantie statistiquement)."


def generate_forecast(
    fitted_bundle: dict[str, Any],
    future_dates: pd.DatetimeIndex,
    frequency: str = "daily",
    forecast_level: str = "global",
) -> tuple[pd.DataFrame, str]:
    """Génère les prévisions futures et leurs intervalles d'incertitude."""
    name = fitted_bundle["model_name"]
    horizon = len(future_dates)

    if name in {"Random_Forest", "XGBoost"}:
        pred_fn = random_forest_model.predict_model if name == "Random_Forest" else xgboost_model.predict_model
        preds = _recursive_ml_forecast(
            fitted_bundle["model"],
            pred_fn,
            fitted_bundle["history_values"],
            pd.Series(future_dates),
            fitted_bundle["feature_cols"],
            fitted_bundle["lags"],
            fitted_bundle["windows"],
        )
        lower, upper, interval_note = calculate_prediction_intervals(preds, fitted_bundle["resid_std"])
    elif name == "Prophet":
        future_df = pd.DataFrame({"ds": future_dates})
        fc = fitted_bundle["model"].predict(future_df)
        preds = fc["yhat"].to_numpy(dtype=float)
        lower = fc["yhat_lower"].to_numpy(dtype=float)
        upper = fc["yhat_upper"].to_numpy(dtype=float)
        interval_note = "Intervalles natifs Prophet."
    elif name == "Holt_Winters":
        preds = holt_winters_model.predict_model(fitted_bundle["model"], horizon)
        lower, upper, interval_note = calculate_prediction_intervals(preds, fitted_bundle["resid_std"])
    elif name == "SARIMA":
        fc = fitted_bundle["model"].get_forecast(steps=horizon)
        preds = np.asarray(fc.predicted_mean, dtype=float)
        ci = fc.conf_int()
        lower = np.asarray(ci[:, 0], dtype=float)
        upper = np.asarray(ci[:, 1], dtype=float)
        interval_note = "Intervalles de prévision natifs SARIMA."
    else:
        preds = seasonal_naive_forecast(
            fitted_bundle["history_values"], horizon=horizon, seasonal_period=fitted_bundle["seasonal_period"]
        )
        lower, upper, interval_note = None, None, "Aucun intervalle pour Seasonal Naive."

    out = pd.DataFrame(
        {
            "date": future_dates,
            "predicted_sales": preds,
            "lower_bound": lower if lower is not None else np.nan,
            "upper_bound": upper if upper is not None else np.nan,
            "model_name": name,
            "frequency": frequency,
            "forecast_level": forecast_level,
        }
    )
    return out, interval_note


def export_forecast(
    forecast_df: pd.DataFrame,
    metadata: dict[str, Any],
    output_dir: str | Path,
) -> dict[str, Path]:
    """Exporte les prévisions en CSV, Excel, JSON et Markdown."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    csv_path = out / "sales_forecast_12_months.csv"
    xlsx_path = out / "sales_forecast_12_months.xlsx"
    json_path = out / "forecast_metadata.json"
    md_path = out / "forecast_report.md"

    forecast_df.to_csv(csv_path, index=False)
    forecast_df.to_excel(xlsx_path, index=False)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    md_lines = [
        "# Rapport de prévision des ventes sur 12 mois",
        "",
        f"- **Modèle utilisé** : `{metadata['model_name']}`",
        f"- **Fréquence** : `{metadata['frequency']}`",
        f"- **Dernière date historique** : `{metadata['last_historical_date']}`",
        f"- **Période prévue** : `{metadata['forecast_start_date']}` -> `{metadata['forecast_end_date']}`",
        f"- **Nombre de périodes prévues** : `{metadata['n_forecast_periods']}`",
        f"- **Note sur l'incertitude** : {metadata['interval_note']}",
    ]
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    return {"csv": csv_path, "xlsx": xlsx_path, "json": json_path, "md": md_path}
