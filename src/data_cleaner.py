"""Moteur de nettoyage automatique et générique des données e-commerce."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def validate_data(df: pd.DataFrame, column_mapping: dict[str, Any]) -> None:
    """Valide que le DataFrame et le mapping contiennent les colonnes minimales requises."""
    if df is None or df.empty:
        raise ValueError("Le DataFrame fourni est vide.")
    date_col = column_mapping.get("date")
    if not date_col or date_col not in df.columns:
        raise ValueError(f"Colonne date invalide ou absente : {date_col}")
    if not column_mapping.get("product") and not column_mapping.get("category"):
        raise ValueError("Au moins une colonne 'product' ou 'category' est requise.")
    if not column_mapping.get("quantity") and not column_mapping.get("revenue"):
        raise ValueError("Au moins une colonne 'quantity' ou 'revenue' est requise.")


def _parse_numeric_series(series: pd.Series) -> tuple[pd.Series, int]:
    """Convertit une série en numérique en gérant les virgules décimales."""
    if pd.api.types.is_numeric_dtype(series):
        return series, 0
    cleaned = series.astype(str).str.strip().str.replace(",", ".", regex=False)
    cleaned = cleaned.replace({"nan": np.nan, "None": np.nan, "": np.nan})
    converted = pd.to_numeric(cleaned, errors="coerce")
    failed = int((series.notna() & converted.isna()).sum())
    return converted, failed


def correct_data_types(
    df: pd.DataFrame, column_mapping: dict[str, Any]
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Convertit les colonnes date et numériques selon le mapping et compte les échecs."""
    out = df.copy()
    failed_conversions: dict[str, int] = {}

    date_col = column_mapping.get("date")
    if date_col and date_col in out.columns:
        before_na = int(out[date_col].isna().sum())
        out[date_col] = pd.to_datetime(out[date_col], errors="coerce", format="mixed")
        after_na = int(out[date_col].isna().sum())
        failed_conversions[date_col] = max(0, after_na - before_na)

    for role in ("quantity", "revenue", "price"):
        col = column_mapping.get(role)
        if col and col in out.columns:
            out[col], failed = _parse_numeric_series(out[col])
            failed_conversions[col] = failed

    return out, failed_conversions


def remove_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Supprime uniquement les doublons exacts et retourne le nombre supprimé."""
    before = len(df)
    out = df.drop_duplicates().copy()
    removed = before - len(out)
    return out, int(removed)


def handle_missing_values(
    df: pd.DataFrame,
    column_mapping: dict[str, Any],
    drop_missing_product: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Traite les valeurs manquantes selon le rôle métier de chaque colonne."""
    out = df.copy()
    missing_before = out.isna().sum().to_dict()
    excluded_rows = 0

    date_col = column_mapping.get("date")
    if date_col and date_col in out.columns:
        mask = out[date_col].isna()
        excluded_rows += int(mask.sum())
        out = out.loc[~mask].copy()

    for role in ("quantity", "revenue"):
        col = column_mapping.get(role)
        if col and col in out.columns:
            mask = out[col].isna()
            excluded_rows += int(mask.sum())
            out = out.loc[~mask].copy()

    for role in ("product", "category"):
        col = column_mapping.get(role)
        if col and col in out.columns:
            if drop_missing_product:
                mask = out[col].isna()
                excluded_rows += int(mask.sum())
                out = out.loc[~mask].copy()
            else:
                out[col] = out[col].fillna("Inconnu")

    missing_after = out.isna().sum().to_dict()
    details = {
        "missing_before": {str(k): int(v) for k, v in missing_before.items()},
        "missing_after": {str(k): int(v) for k, v in missing_after.items()},
        "excluded_rows_missing": excluded_rows,
    }
    return out, details


def _target_numeric_columns(df: pd.DataFrame, column_mapping: dict[str, Any]) -> list[str]:
    """Retourne les colonnes numériques pertinentes présentes dans le mapping."""
    cols = []
    for role in ("quantity", "revenue", "price"):
        col = column_mapping.get(role)
        if col and col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
            if col not in cols:
                cols.append(col)
    return cols


def detect_outliers_iqr(
    df: pd.DataFrame, column_mapping: dict[str, Any], factor: float = 1.5
) -> dict[str, Any]:
    """Détecte les valeurs aberrantes par la méthode IQR."""
    results: dict[str, Any] = {}
    for col in _target_numeric_columns(df, column_mapping):
        s = df[col].dropna()
        if s.empty:
            continue
        q1 = float(s.quantile(0.25))
        q3 = float(s.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - factor * iqr
        upper = q3 + factor * iqr
        mask = (df[col] < lower) | (df[col] > upper)
        neg_count = int((df[col] < 0).sum())
        results[col] = {
            "q1": round(q1, 4),
            "q3": round(q3, 4),
            "iqr": round(iqr, 4),
            "lower_bound": round(lower, 4),
            "upper_bound": round(upper, 4),
            "outliers_count": int(mask.sum()),
            "negative_values_count": neg_count,
        }
    return results


def detect_outliers_zscore(
    df: pd.DataFrame, column_mapping: dict[str, Any], threshold: float = 3.0
) -> dict[str, Any]:
    """Détecte les valeurs aberrantes par la méthode du Z-score."""
    results: dict[str, Any] = {}
    for col in _target_numeric_columns(df, column_mapping):
        s = df[col].dropna()
        if s.empty:
            continue
        mean = float(s.mean())
        std = float(s.std(ddof=0))
        if std == 0:
            outliers_count = 0
        else:
            z = ((df[col] - mean) / std).abs()
            outliers_count = int((z > threshold).sum())
        results[col] = {
            "mean": round(mean, 4),
            "std": round(std, 4),
            "threshold": threshold,
            "outliers_count": outliers_count,
        }
    return results


def handle_outliers(
    df: pd.DataFrame,
    column_mapping: dict[str, Any],
    method: str = "iqr",
    strategy: str = "keep",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Applique la stratégie de gestion des valeurs aberrantes ('keep', 'cap', 'remove')."""
    if strategy not in {"keep", "cap", "remove"}:
        raise ValueError("Stratégie invalide. Valeurs acceptées : 'keep', 'cap', 'remove'.")
    if method not in {"iqr", "zscore"}:
        raise ValueError("Méthode invalide. Valeurs acceptées : 'iqr', 'zscore'.")

    out = df.copy()
    iqr_info = detect_outliers_iqr(out, column_mapping)
    z_info = detect_outliers_zscore(out, column_mapping)
    info = iqr_info if method == "iqr" else z_info

    affected_count = 0
    if strategy == "cap" and method == "iqr":
        for col, stats in iqr_info.items():
            lower, upper = stats["lower_bound"], stats["upper_bound"]
            mask = (out[col] < lower) | (out[col] > upper)
            affected_count += int(mask.sum())
            out[col] = out[col].clip(lower=lower, upper=upper)
    elif strategy == "remove":
        mask_total = pd.Series(False, index=out.index)
        if method == "iqr":
            for col, stats in iqr_info.items():
                mask_total |= (out[col] < stats["lower_bound"]) | (out[col] > stats["upper_bound"])
        else:
            for col, stats in z_info.items():
                if stats["std"] > 0:
                    z = ((out[col] - stats["mean"]) / stats["std"]).abs()
                    mask_total |= z > stats["threshold"]
        affected_count = int(mask_total.sum())
        out = out.loc[~mask_total].copy()

    return out, {
        "method": method,
        "strategy": strategy,
        "affected_rows": affected_count,
        "iqr_details": iqr_info,
        "zscore_details": z_info,
    }


def generate_cleaning_report(
    original_df: pd.DataFrame,
    cleaned_df: pd.DataFrame,
    report_details: dict[str, Any],
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Génère et sauvegarde optionnellement le rapport complet de nettoyage."""
    n_init = int(len(original_df))
    n_final = int(len(cleaned_df))
    pct_kept = round((n_final / n_init) * 100, 2) if n_init > 0 else 0.0

    report = {
        "initial_rows": n_init,
        "final_rows": n_final,
        "excluded_rows": n_init - n_final,
        "pct_data_kept": pct_kept,
        "duplicates_removed": report_details.get("duplicates_removed", 0),
        "failed_conversions": report_details.get("failed_conversions", {}),
        "missing_values": report_details.get("missing_values", {}),
        "outliers": report_details.get("outliers", {}),
    }

    if output_path is not None:
        p = Path(output_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

    return report


def clean_sales_data(
    df: pd.DataFrame,
    column_mapping: dict[str, Any],
    config: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Pipeline complet de nettoyage des données de ventes e-commerce."""
    cfg = config or {}
    outlier_method = cfg.get("outlier_method", "iqr")
    outlier_strategy = cfg.get("outlier_strategy", "keep")
    drop_missing_product = cfg.get("drop_missing_product", False)
    report_path = cfg.get("report_path")

    validate_data(df, column_mapping)
    df_typed, failed_conv = correct_data_types(df, column_mapping)
    df_dedup, dup_removed = remove_duplicates(df_typed)
    df_no_na, missing_details = handle_missing_values(
        df_dedup, column_mapping, drop_missing_product=drop_missing_product
    )
    df_clean, outlier_details = handle_outliers(
        df_no_na, column_mapping, method=outlier_method, strategy=outlier_strategy
    )

    report = generate_cleaning_report(
        df,
        df_clean,
        {
            "duplicates_removed": dup_removed,
            "failed_conversions": failed_conv,
            "missing_values": missing_details,
            "outliers": outlier_details,
        },
        output_path=report_path,
    )
    return df_clean, report
