"""Module de baseline saisonnière naïve et de split temporel strict."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.evaluation import evaluate_model


def get_seasonal_period(frequency: str) -> int:
    """Retourne la période saisonnière annuelle recommandée selon la fréquence."""
    mapping = {
        "daily": 365,
        "weekly": 52,
        "monthly": 12,
    }
    if frequency not in mapping:
        raise ValueError(f"Fréquence invalide '{frequency}'. Choisir parmi {list(mapping.keys())}.")
    return mapping[frequency]


def validate_baseline_input(series: pd.Series | np.ndarray) -> np.ndarray:
    """Valide la série d'entraînement (non vide, sans NaN)."""
    arr = np.asarray(series, dtype=float)
    if arr.size == 0:
        raise ValueError("La série d'entraînement est vide.")
    if np.isnan(arr).any():
        raise ValueError("La série d'entraînement contient des valeurs manquantes (NaN).")
    return arr


def temporal_train_test_split(
    df: pd.DataFrame,
    date_column: str,
    target_column: str,
    test_size: int | float | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sépare chronologiquement le DataFrame en train et test sans aucun mélange aléatoire."""
    if date_column not in df.columns or target_column not in df.columns:
        raise ValueError(f"Colonnes '{date_column}' et '{target_column}' requises.")

    work = df.copy()
    work[date_column] = pd.to_datetime(work[date_column], errors="coerce")
    work = work.dropna(subset=[date_column, target_column]).sort_values(date_column).reset_index(drop=True)

    n = len(work)
    if n < 2:
        raise ValueError("Série trop courte pour effectuer un split train/test.")

    if test_size is None:
        n_test = 6 if n == 24 else max(1, int(round(n * 0.25)))
    elif isinstance(test_size, float) and 0 < test_size < 1:
        n_test = max(1, int(round(n * test_size)))
    else:
        n_test = int(test_size)

    if n_test >= n:
        raise ValueError("La taille du jeu de test doit être strictement inférieure à la série.")

    train = work.iloc[: n - n_test].copy()
    test = work.iloc[n - n_test :].copy()

    assert train[date_column].max() < test[date_column].min(), "Chevauchement temporel détecté !"
    return train, test


def seasonal_naive_forecast(
    train: pd.Series | np.ndarray, horizon: int, seasonal_period: int
) -> np.ndarray:
    """Produit des prévisions naïves saisonnières sur l'horizon demandé."""
    arr = validate_baseline_input(train)
    if horizon <= 0:
        raise ValueError("L'horizon doit être strictement positif.")

    if len(arr) < seasonal_period:
        warnings.warn(
            f"Historique ({len(arr)}) inférieur à la période saisonnière ({seasonal_period}). "
            "Utilisation du cycle disponible par repli.",
            UserWarning,
            stacklevel=2,
        )
        effective_period = len(arr)
    else:
        effective_period = seasonal_period

    last_cycle = arr[-effective_period:]
    preds = np.array([last_cycle[i % effective_period] for i in range(horizon)], dtype=float)
    return preds


def generate_baseline_predictions(
    train: pd.Series | np.ndarray, test: pd.Series | np.ndarray, seasonal_period: int
) -> np.ndarray:
    """Génère les prédictions baseline pour la longueur exacte du jeu de test."""
    return seasonal_naive_forecast(train, horizon=len(test), seasonal_period=seasonal_period)


def plot_baseline_results(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    predictions: np.ndarray,
    date_column: str,
    target_column: str,
    title: str = "Baseline saisonnière naïve — Train / Test / Prévisions",
    output_path: str | Path | None = None,
) -> None:
    """Trace les séries train, test réel et prévisions baseline."""
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(train_df[date_column], train_df[target_column], label="Entraînement (Train)", color="steelblue")
    ax.plot(test_df[date_column], test_df[target_column], label="Réel (Test)", color="green", marker="o")
    ax.plot(test_df[date_column], predictions, label="Prévisions Baseline", color="darkorange", linestyle="--", marker="x")
    ax.set_title(title)
    ax.set_xlabel("Période")
    ax.set_ylabel(target_column)
    ax.legend()
    plt.tight_layout()
    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150)
    plt.close(fig)


def generate_baseline_report(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    predictions: np.ndarray,
    date_column: str,
    target_column: str,
    frequency: str,
    seasonal_period: int,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Génère et sauvegarde le rapport complet de la baseline."""
    metrics = evaluate_model(test_df[target_column].to_numpy(), predictions)
    report = {
        "frequency": frequency,
        "seasonal_period": seasonal_period,
        "train_start": str(train_df[date_column].min()),
        "train_end": str(train_df[date_column].max()),
        "train_observations": int(len(train_df)),
        "test_start": str(test_df[date_column].min()),
        "test_end": str(test_df[date_column].max()),
        "test_observations": int(len(test_df)),
        "metrics": metrics,
        "limits": (
            "La baseline saisonnière naïve ne capture ni la tendance ni les chocs exogènes, "
            "et se replie sur le cycle disponible si l'historique est inférieur à une période saisonnière complète."
        ),
    }
    if output_path is not None:
        p = Path(output_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
    return report
