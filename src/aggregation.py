"""Module d'agrégation temporelle générique des ventes e-commerce."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import pandas as pd


FREQ_MAP = {
    "daily": "D",
    "weekly": "W-SUN",  # Semaine lundi à dimanche
    "monthly": "M",     # Mois calendaire
}


def _resolve_metric_series(
    df: pd.DataFrame, column_mapping: dict[str, Any], metric: str
) -> tuple[pd.Series, str]:
    """Résout la série numérique correspondant à l'indicateur ('quantity' ou 'revenue')."""
    if metric not in {"quantity", "revenue"}:
        raise ValueError("Indicateur invalide. Choisir 'quantity' ou 'revenue'.")

    if metric == "quantity":
        qty_col = column_mapping.get("quantity")
        if not qty_col or qty_col not in df.columns:
            raise ValueError("Aucune colonne 'quantity' disponible pour cet indicateur.")
        return pd.to_numeric(df[qty_col], errors="coerce"), qty_col

    rev_col = column_mapping.get("revenue")
    if rev_col and rev_col in df.columns:
        return pd.to_numeric(df[rev_col], errors="coerce"), rev_col

    qty_col = column_mapping.get("quantity")
    price_col = column_mapping.get("price")
    if qty_col in df.columns and price_col in df.columns:
        qty = pd.to_numeric(df[qty_col], errors="coerce")
        price = pd.to_numeric(df[price_col], errors="coerce")
        return qty * price, f"{qty_col}*{price_col}"

    raise ValueError("Impossible de calculer 'revenue' : colonne montant ou (quantité + prix) absente.")


def _resolve_group_columns(
    df: pd.DataFrame, column_mapping: dict[str, Any], level: str
) -> list[str]:
    """Résout les colonnes de regroupement selon le niveau ('global', 'category', 'product')."""
    if level == "global":
        return []
    if level == "category":
        cat_col = column_mapping.get("category")
        if not cat_col or cat_col not in df.columns:
            avail = ["global"] + (["product"] if column_mapping.get("product") in df.columns else [])
            warnings.warn(
                f"Niveau 'category' indisponible. Niveaux disponibles : {avail}",
                UserWarning,
                stacklevel=2,
            )
            raise ValueError(f"Niveau 'category' indisponible. Niveaux disponibles : {avail}")
        return [cat_col]
    if level == "product":
        prod_col = column_mapping.get("product")
        if not prod_col or prod_col not in df.columns:
            avail = ["global"] + (["category"] if column_mapping.get("category") in df.columns else [])
            warnings.warn(
                f"Niveau 'product' indisponible. Niveaux disponibles : {avail}",
                UserWarning,
                stacklevel=2,
            )
            raise ValueError(f"Niveau 'product' indisponible. Niveaux disponibles : {avail}")
        return [prod_col]
    raise ValueError("Niveau invalide. Choisir 'global', 'category' ou 'product'.")


def aggregate_sales(
    df: pd.DataFrame,
    column_mapping: dict[str, Any],
    frequency: str = "daily",
    metric: str = "revenue",
    level: str = "global",
) -> pd.DataFrame:
    """Agrège les ventes selon la fréquence, l'indicateur et le niveau demandés."""
    if frequency not in FREQ_MAP:
        raise ValueError(f"Fréquence invalide '{frequency}'. Choisir parmi {list(FREQ_MAP.keys())}.")

    date_col = column_mapping.get("date")
    if not date_col or date_col not in df.columns:
        raise ValueError(f"Colonne date '{date_col}' introuvable.")

    work = df.copy()
    work["_dt"] = pd.to_datetime(work[date_col], errors="coerce", format="mixed")
    work = work.dropna(subset=["_dt"])

    metric_series, _ = _resolve_metric_series(work, column_mapping, metric)
    work["_metric"] = metric_series
    work = work.dropna(subset=["_metric"])

    if frequency == "daily":
        work["period"] = work["_dt"].dt.floor("D")
    elif frequency == "weekly":
        work["period"] = work["_dt"].dt.to_period("W-SUN").dt.start_time
    else:
        work["period"] = work["_dt"].dt.to_period("M").dt.start_time

    group_cols = _resolve_group_columns(work, column_mapping, level)
    agg_df = (
        work.groupby(["period"] + group_cols, as_index=False)["_metric"]
        .sum()
        .rename(columns={"_metric": metric})
        .sort_values(["period"] + group_cols)
        .reset_index(drop=True)
    )
    return agg_df


def aggregate_daily(
    df: pd.DataFrame, column_mapping: dict[str, Any], metric: str = "revenue", level: str = "global"
) -> pd.DataFrame:
    """Agrégation journalière (date civile)."""
    return aggregate_sales(df, column_mapping, frequency="daily", metric=metric, level=level)


def aggregate_weekly(
    df: pd.DataFrame, column_mapping: dict[str, Any], metric: str = "revenue", level: str = "global"
) -> pd.DataFrame:
    """Agrégation hebdomadaire (lundi à dimanche)."""
    return aggregate_sales(df, column_mapping, frequency="weekly", metric=metric, level=level)


def aggregate_monthly(
    df: pd.DataFrame, column_mapping: dict[str, Any], metric: str = "revenue", level: str = "global"
) -> pd.DataFrame:
    """Agrégation mensuelle (mois calendaire)."""
    return aggregate_sales(df, column_mapping, frequency="monthly", metric=metric, level=level)


def complete_time_index(
    df: pd.DataFrame,
    frequency: str = "daily",
    group_columns: list[str] | None = None,
    fill_zero: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Complète l'index temporel continu et signale les périodes ajoutées."""
    if df.empty:
        return df.copy(), {"missing_periods_added": 0}

    freq_alias = {"daily": "D", "weekly": "W-MON", "monthly": "MS"}[frequency]
    min_p = df["period"].min()
    max_p = df["period"].max()
    full_idx = pd.date_range(start=min_p, end=max_p, freq=freq_alias)

    value_cols = [c for c in df.columns if c not in (["period"] + (group_columns or []))]

    if not group_columns:
        out = pd.DataFrame({"period": full_idx}).merge(df, on="period", how="left")
    else:
        groups = df[group_columns].drop_duplicates()
        grid = groups.assign(_k=1).merge(pd.DataFrame({"period": full_idx, "_k": 1}), on="_k").drop(columns="_k")
        out = grid.merge(df, on=["period"] + group_columns, how="left")

    out["is_filled_period"] = out[value_cols[0]].isna()
    added_count = int(out["is_filled_period"].sum())
    if fill_zero:
        for vc in value_cols:
            out[vc] = out[vc].fillna(0.0)

    return out, {"missing_periods_added": added_count, "total_periods": len(out)}


def validate_aggregated_data(df: pd.DataFrame) -> bool:
    """Vérifie la validité de la série agrégée (colonne period datetime, non vide)."""
    if df is None or df.empty:
        raise ValueError("Le DataFrame agrégé est vide.")
    if "period" not in df.columns or not pd.api.types.is_datetime64_any_dtype(df["period"]):
        raise ValueError("La colonne 'period' doit être présente et de type datetime.")
    return True


def compare_aggregation_levels(df: pd.DataFrame, column_mapping: dict[str, Any]) -> dict[str, Any]:
    """Compare les niveaux d'agrégation disponibles sur le dataset."""
    levels = {"global": True}
    levels["category"] = bool(column_mapping.get("category") and column_mapping["category"] in df.columns)
    levels["product"] = bool(column_mapping.get("product") and column_mapping["product"] in df.columns)
    return levels


def generate_aggregation_report(
    df_original: pd.DataFrame,
    df_aggregated: pd.DataFrame,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Génère un rapport d'agrégation (lignes avant/après, plage temporelle)."""
    report = {
        "original_rows": int(len(df_original)),
        "aggregated_rows": int(len(df_aggregated)),
        "min_period": str(df_aggregated["period"].min()) if not df_aggregated.empty else None,
        "max_period": str(df_aggregated["period"].max()) if not df_aggregated.empty else None,
    }
    if output_path is not None:
        p = Path(output_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
    return report
