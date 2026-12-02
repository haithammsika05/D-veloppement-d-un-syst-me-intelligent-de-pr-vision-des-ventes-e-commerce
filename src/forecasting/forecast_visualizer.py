"""Module de visualisation des prévisions sur 12 mois."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_history_and_forecast(
    history_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    date_column: str = "period",
    target_column: str = "revenue",
    output_path: str | Path | None = None,
) -> None:
    """Trace l'historique réel et les prévisions sur 12 mois avec intervalle d'incertitude."""
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(pd.to_datetime(history_df[date_column]), history_df[target_column], label="Historique réel", color="steelblue")
    f_dates = pd.to_datetime(forecast_df["date"])
    ax.plot(f_dates, forecast_df["predicted_sales"], label="Prévision 12 mois", color="darkorange", linestyle="--")

    if forecast_df["lower_bound"].notna().all() and forecast_df["upper_bound"].notna().all():
        ax.fill_between(
            f_dates,
            forecast_df["lower_bound"],
            forecast_df["upper_bound"],
            color="orange",
            alpha=0.2,
            label="Intervalle d'incertitude",
        )

    ax.set_title("Historique des ventes et prévisions sur 12 mois")
    ax.set_xlabel("Date")
    ax.set_ylabel("Chiffre d'affaires")
    ax.legend()
    plt.tight_layout()
    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_monthly_aggregated_forecast(
    forecast_df: pd.DataFrame, output_path: str | Path | None = None
) -> None:
    """Agrège et trace les prévisions par mois calendaire."""
    work = forecast_df.copy()
    work["month"] = pd.to_datetime(work["date"]).dt.to_period("M").astype(str)
    monthly = work.groupby("month", as_index=False)["predicted_sales"].sum()

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.bar(monthly["month"], monthly["predicted_sales"], color="teal", label="Ventes mensuelles prévues")
    ax.set_title("Prévisions mensuelles agrégées sur les 12 prochains mois")
    ax.set_xlabel("Mois")
    ax.set_ylabel("Chiffre d'affaires prévu")
    plt.xticks(rotation=45, ha="right")
    ax.legend()
    plt.tight_layout()
    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150)
    plt.close(fig)
