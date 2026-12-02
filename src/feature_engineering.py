"""Module de feature engineering sans fuite de données pour séries temporelles."""

from __future__ import annotations

import warnings
from typing import Any

import holidays as holidays_lib
import pandas as pd


DEFAULT_LAGS = {
    "daily": [7, 30],
    "weekly": [4],
    "monthly": [12],
}

DEFAULT_WINDOWS = {
    "daily": [7],
    "weekly": [4],
    "monthly": [3, 6],
}


def create_calendar_features(df: pd.DataFrame, date_column: str) -> pd.DataFrame:
    """Crée les variables calendaires à partir de la colonne de date."""
    out = df.copy()
    dt = pd.to_datetime(out[date_column], errors="coerce")
    out["year"] = dt.dt.year
    out["month"] = dt.dt.month
    out["quarter"] = dt.dt.quarter
    out["day"] = dt.dt.day
    out["day_of_week"] = dt.dt.dayofweek
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)
    out["week_of_year"] = dt.dt.isocalendar().week.astype(int)
    return out


def create_lag_features(
    df: pd.DataFrame, target_column: str, lags: list[int]
) -> pd.DataFrame:
    """Crée les variables retardées (lag_k) via shift(k) sans fuite de données."""
    out = df.copy()
    for lag in lags:
        out[f"lag_{lag}"] = out[target_column].shift(lag)
    return out


def create_rolling_features(
    df: pd.DataFrame, target_column: str, windows: list[int]
) -> pd.DataFrame:
    """Crée les moyennes mobiles avec shift(1) obligatoire avant rolling()."""
    out = df.copy()
    shifted = out[target_column].shift(1)
    for w in windows:
        out[f"rolling_mean_{w}"] = shifted.rolling(window=w, min_periods=1).mean()
        out[f"rolling_std_{w}"] = shifted.rolling(window=w, min_periods=1).std().fillna(0.0)
    return out


def create_holiday_features(
    df: pd.DataFrame, date_column: str, country: str | None = None
) -> pd.DataFrame:
    """Ajoute un indicateur de jour férié si un code pays valide est fourni."""
    out = df.copy()
    if not country:
        warnings.warn(
            "Pays non fourni : les jours fériés ne sont pas disponibles.",
            UserWarning,
            stacklevel=2,
        )
        out["is_holiday"] = 0
        return out

    dt = pd.to_datetime(out[date_column], errors="coerce")
    years = sorted(dt.dt.year.dropna().unique().astype(int).tolist())
    try:
        country_holidays = holidays_lib.country_holidays(country, years=years)
        out["is_holiday"] = dt.dt.date.isin(country_holidays).astype(int)
    except Exception as exc:
        warnings.warn(f"Jours fériés indisponibles pour '{country}' : {exc}", UserWarning, stacklevel=2)
        out["is_holiday"] = 0
    return out


def create_event_features(
    df: pd.DataFrame,
    date_column: str,
    country: str | None = None,
    event_dates: dict[str, list[str]] | None = None,
) -> pd.DataFrame:
    """Ajoute des indicateurs d'événements commerciaux à partir d'un calendrier paramétrable."""
    out = df.copy()
    dt_str = pd.to_datetime(out[date_column], errors="coerce").dt.strftime("%Y-%m-%d")

    if not event_dates:
        warnings.warn(
            "Aucun calendrier d'événements fourni : aucune date n'est fabriquée.",
            UserWarning,
            stacklevel=2,
        )
        out["is_commercial_event"] = 0
        return out

    all_dates: set[str] = set()
    for event_name, dates_list in event_dates.items():
        col_name = f"event_{event_name.lower().replace(' ', '_')}"
        dates_set = set(dates_list)
        out[col_name] = dt_str.isin(dates_set).astype(int)
        all_dates.update(dates_set)

    out["is_commercial_event"] = dt_str.isin(all_dates).astype(int)
    return out


def create_optional_business_features(
    df: pd.DataFrame, column_mapping: dict[str, Any]
) -> pd.DataFrame:
    """Conserve ou signale les variables commerciales facultatives sans inventer de valeurs."""
    out = df.copy()
    price_col = column_mapping.get("price")
    if price_col and price_col in out.columns:
        out["has_price_info"] = out[price_col].notna().astype(int)
    return out


def build_features(
    df: pd.DataFrame,
    column_mapping: dict[str, Any],
    frequency: str = "daily",
    config: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Construit l'ensemble des features temporelles sans fuite d'information future."""
    cfg = config or {}
    date_col = cfg.get("date_column", "period")
    target_col = cfg.get("target_column", "revenue")
    country = cfg.get("country")
    event_dates = cfg.get("event_dates")

    if date_col not in df.columns or target_col not in df.columns:
        raise ValueError(f"Colonnes '{date_col}' et '{target_col}' requises.")

    out = df.sort_values(date_col).reset_index(drop=True)
    out = create_calendar_features(out, date_col)

    lags = cfg.get("lags", DEFAULT_LAGS.get(frequency, [1]))
    windows = cfg.get("windows", DEFAULT_WINDOWS.get(frequency, [3]))

    out = create_lag_features(out, target_col, lags)
    out = create_rolling_features(out, target_col, windows)
    out = create_holiday_features(out, date_col, country=country)
    out = create_event_features(out, date_col, country=country, event_dates=event_dates)
    out = create_optional_business_features(out, column_mapping)
    return out
