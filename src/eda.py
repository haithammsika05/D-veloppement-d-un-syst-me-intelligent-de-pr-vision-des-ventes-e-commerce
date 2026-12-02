"""Module d'analyse exploratoire (EDA) générique pour séries temporelles e-commerce."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import seasonal_decompose


def generate_descriptive_statistics(df: pd.DataFrame, target_column: str) -> dict[str, Any]:
    """Calcule les statistiques descriptives complètes d'une colonne cible."""
    if target_column not in df.columns:
        raise ValueError(f"Colonne cible '{target_column}' absente.")
    s = pd.to_numeric(df[target_column], errors="coerce").dropna()
    if s.empty:
        raise ValueError(f"Aucune valeur numérique valide dans '{target_column}'.")

    return {
        "mean": round(float(s.mean()), 4),
        "median": round(float(s.median()), 4),
        "min": round(float(s.min()), 4),
        "max": round(float(s.max()), 4),
        "std": round(float(s.std(ddof=1)), 4) if len(s) > 1 else 0.0,
        "q25": round(float(s.quantile(0.25)), 4),
        "q75": round(float(s.quantile(0.75)), 4),
        "total_sales": round(float(s.sum()), 4),
        "n_periods": int(len(s)),
        "n_zero_periods": int((s == 0).sum()),
    }


def plot_sales_evolution(
    df: pd.DataFrame,
    date_column: str,
    target_column: str,
    title: str = "Évolution temporelle des ventes",
    unit: str = "Unités / Devise",
    output_path: str | Path | None = None,
) -> None:
    """Trace et sauvegarde optionnellement la courbe d'évolution des ventes."""
    work = df.copy()
    work[date_column] = pd.to_datetime(work[date_column], errors="coerce")
    work = work.dropna(subset=[date_column, target_column]).sort_values(date_column)

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(work[date_column], work[target_column], color="steelblue", label=target_column)
    ax.set_title(title)
    ax.set_xlabel("Période")
    ax.set_ylabel(f"Ventes ({unit})")
    ax.legend()
    plt.tight_layout()
    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150)
    plt.close(fig)


def analyze_trend(df: pd.DataFrame, date_column: str, target_column: str) -> dict[str, Any]:
    """Identifie la tendance globale (pente linéaire) sur la série ordonnée."""
    work = df.dropna(subset=[date_column, target_column]).sort_values(date_column)
    if len(work) < 2:
        return {"direction": "indéterminée", "slope": 0.0}
    y = pd.to_numeric(work[target_column], errors="coerce").dropna().to_numpy()
    x = np.arange(len(y), dtype=float)
    slope = float(np.polyfit(x, y, 1)[0])
    direction = "hausse" if slope > 0 else ("baisse" if slope < 0 else "stable")
    return {"direction": direction, "slope": round(slope, 4)}


def analyze_seasonality(df: pd.DataFrame, date_column: str, target_column: str) -> dict[str, Any]:
    """Analyse la distribution des ventes par mois et par jour de semaine."""
    work = df.copy()
    work[date_column] = pd.to_datetime(work[date_column], errors="coerce")
    work = work.dropna(subset=[date_column, target_column])
    work["_month"] = work[date_column].dt.month
    work["_dow"] = work[date_column].dt.dayofweek

    by_month = work.groupby("_month")[target_column].mean().round(2).to_dict()
    by_dow = work.groupby("_dow")[target_column].mean().round(2).to_dict()
    return {"by_month": {int(k): float(v) for k, v in by_month.items()}, "by_day_of_week": {int(k): float(v) for k, v in by_dow.items()}}


def decompose_time_series(
    df: pd.DataFrame, date_column: str, target_column: str, period: int = 7
) -> dict[str, Any] | None:
    """Décompose la série temporelle (tendance, saisonnalité, résidus) si assez d'observations."""
    work = df.copy()
    work[date_column] = pd.to_datetime(work[date_column], errors="coerce")
    work = work.dropna(subset=[date_column, target_column]).sort_values(date_column)
    if len(work) < 2 * period:
        warnings.warn(
            f"Décomposition impossible : {len(work)} observations (< 2 * {period} requises).",
            UserWarning,
            stacklevel=2,
        )
        return None

    series = work.set_index(date_column)[target_column].astype(float)
    decomp = seasonal_decompose(series, model="additive", period=period, extrapolate_trend="freq")
    return {
        "period": period,
        "trend": decomp.trend,
        "seasonal": decomp.seasonal,
        "resid": decomp.resid,
    }


def analyze_top_products(
    df: pd.DataFrame, product_column: str | None, target_column: str, top_n: int = 10
) -> pd.DataFrame | None:
    """Retourne le Top N des produits par indicateur cible, ou None si colonne absente."""
    if not product_column or product_column not in df.columns:
        warnings.warn("Colonne produit absente : analyse Top produits ignorée.", UserWarning, stacklevel=2)
        return None
    return (
        df.groupby(product_column, as_index=False)[target_column]
        .sum()
        .sort_values(target_column, ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )


def analyze_top_categories(
    df: pd.DataFrame, category_column: str | None, target_column: str, top_n: int = 10
) -> pd.DataFrame | None:
    """Retourne le Top N des catégories avec leur contribution en %, ou None si absent."""
    if not category_column or category_column not in df.columns:
        warnings.warn("Colonne catégorie absente : analyse Top catégories ignorée.", UserWarning, stacklevel=2)
        return None
    grouped = (
        df.groupby(category_column, as_index=False)[target_column]
        .sum()
        .sort_values(target_column, ascending=False)
        .reset_index(drop=True)
    )
    total = grouped[target_column].sum()
    grouped["contribution_pct"] = (grouped[target_column] / total * 100).round(2) if total != 0 else 0.0
    return grouped.head(top_n)


def detect_peak_periods(
    df: pd.DataFrame, date_column: str, target_column: str, top_n: int = 5
) -> pd.DataFrame:
    """Identifie les périodes de plus forte activité."""
    work = df.dropna(subset=[date_column, target_column]).sort_values(target_column, ascending=False)
    return work[[date_column, target_column]].head(top_n).reset_index(drop=True)


def generate_eda_report(
    df: pd.DataFrame,
    date_column: str = "period",
    target_column: str = "revenue",
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Génère un rapport EDA complet et le sauvegarde optionnellement en JSON."""
    report = {
        "statistics": generate_descriptive_statistics(df, target_column),
        "trend": analyze_trend(df, date_column, target_column),
        "seasonality": analyze_seasonality(df, date_column, target_column),
        "peaks": detect_peak_periods(df, date_column, target_column).astype(str).to_dict(orient="records"),
    }
    if output_path is not None:
        p = Path(output_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
    return report
