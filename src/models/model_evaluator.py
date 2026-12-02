"""Module d'évaluation comparative et de sélection automatique du meilleur modèle."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.evaluation import evaluate_model


def calculate_wape(y_true: Any, y_pred: Any) -> float | None:
    """Calcule le WAPE (%) lorsque la somme des valeurs réelles est non nulle."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    denom = float(np.sum(np.abs(yt)))
    if denom == 0.0:
        return None
    return float(np.sum(np.abs(yt - yp)) / denom * 100.0)


def calculate_metrics(y_true: Any, y_pred: Any) -> dict[str, Any]:
    """Calcule MAE, RMSE, MAPE et WAPE pour un modèle."""
    base = evaluate_model(y_true, y_pred)
    wape = calculate_wape(y_true, y_pred)
    base["wape_pct"] = round(wape, 4) if wape is not None else None
    return base


def compare_models(predictions_df: pd.DataFrame) -> pd.DataFrame:
    """Calcule les métriques de tous les modèles présents dans predictions_df."""
    if predictions_df.empty:
        raise ValueError("Le DataFrame de prédictions est vide.")

    rows: list[dict[str, Any]] = []
    for model_name, grp in predictions_df.groupby("model"):
        valid = grp.dropna(subset=["actual", "prediction"])
        if valid.empty:
            continue
        m = calculate_metrics(valid["actual"], valid["prediction"])
        rows.append(
            {
                "model": model_name,
                "frequency": str(valid["frequency"].iloc[0]),
                "n_obs": int(len(valid)),
                "mae": m["mae"],
                "rmse": m["rmse"],
                "mape_pct": m["mape_pct"],
                "wape_pct": m["wape_pct"],
                "mape_excluded_zeros": m["mape_excluded_zeros"],
            }
        )

    metrics_df = pd.DataFrame(rows)
    if "Seasonal_Naive" in metrics_df["model"].values:
        sn_mae = float(metrics_df.loc[metrics_df["model"] == "Seasonal_Naive", "mae"].iloc[0])
        metrics_df["mae_improvement_vs_baseline_pct"] = (
            ((sn_mae - metrics_df["mae"]) / sn_mae * 100.0).round(2) if sn_mae != 0 else None
        )
    else:
        metrics_df["mae_improvement_vs_baseline_pct"] = None

    return metrics_df


def rank_models(metrics_df: pd.DataFrame) -> pd.DataFrame:
    """Classe les modèles par MAE croissant, puis RMSE et WAPE."""
    return (
        metrics_df.sort_values(["mae", "rmse", "wape_pct"], ascending=[True, True, True])
        .reset_index(drop=True)
        .assign(rank=lambda d: np.arange(1, len(d) + 1))
    )


def select_best_model(
    ranked_df: pd.DataFrame, predictions_df: pd.DataFrame
) -> dict[str, Any]:
    """Sélectionne automatiquement le meilleur modèle selon les règles métier."""
    if ranked_df.empty:
        raise ValueError("Aucun modèle valide à sélectionner.")

    best = ranked_df.iloc[0]
    sn_row = ranked_df[ranked_df["model"] == "Seasonal_Naive"]
    sn_mae = float(sn_row["mae"].iloc[0]) if not sn_row.empty else None

    selected_name = str(best["model"])
    beats_baseline = bool(sn_mae is not None and float(best["mae"]) < sn_mae)
    if sn_mae is not None and float(best["mae"]) >= sn_mae and selected_name != "Seasonal_Naive":
        selected_name = "Seasonal_Naive"
        best = sn_row.iloc[0]

    test_dates = pd.to_datetime(predictions_df["date"])
    return {
        "selected_model": selected_name,
        "primary_metric": "mae",
        "mae": float(best["mae"]),
        "rmse": float(best["rmse"]),
        "mape_pct": None if pd.isna(best["mape_pct"]) else float(best["mape_pct"]),
        "wape_pct": None if pd.isna(best["wape_pct"]) else float(best["wape_pct"]),
        "seasonal_naive_mae": sn_mae,
        "improvement_vs_baseline_pct": (
            None
            if pd.isna(best["mae_improvement_vs_baseline_pct"])
            else float(best["mae_improvement_vs_baseline_pct"])
        ),
        "beats_baseline": beats_baseline,
        "test_period": f"{test_dates.min().date()} -> {test_dates.max().date()}",
        "frequency": str(best["frequency"]),
        "validation_status": "validated",
    }


def generate_evaluation_report(
    ranked_df: pd.DataFrame,
    best_model_info: dict[str, Any],
    output_dir: str | Path,
) -> Path:
    """Sauvegarde model_metrics.csv, model_ranking.csv, best_model.json et evaluation_report.md."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    ranked_df.to_csv(out / "model_metrics.csv", index=False)
    ranked_df.to_csv(out / "model_ranking.csv", index=False)

    with open(out / "best_model.json", "w", encoding="utf-8") as f:
        json.dump(best_model_info, f, ensure_ascii=False, indent=2)

    md_lines = [
        "# Rapport d'évaluation des modèles de prévision",
        "",
        f"- **Modèle sélectionné** : `{best_model_info['selected_model']}`",
        f"- **Métrique principale** : `MAE` = `{best_model_info['mae']}`",
        f"- **RMSE** : `{best_model_info['rmse']}`",
        f"- **MAPE (%)** : `{best_model_info['mape_pct']}`",
        f"- **WAPE (%)** : `{best_model_info['wape_pct']}`",
        f"- **MAE Baseline (Seasonal Naive)** : `{best_model_info['seasonal_naive_mae']}`",
        f"- **Amélioration vs Baseline (%)** : `{best_model_info['improvement_vs_baseline_pct']}`",
        f"- **Période de test** : `{best_model_info['test_period']}`",
        "",
        "## Classement complet",
        "",
        ranked_df.to_string(index=False),
    ]
    report_path = out / "evaluation_report.md"
    report_path.write_text("\n".join(md_lines), encoding="utf-8")
    return report_path
