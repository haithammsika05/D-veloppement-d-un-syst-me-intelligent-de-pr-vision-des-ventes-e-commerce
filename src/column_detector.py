"""Module de détection automatique et générique des colonnes e-commerce."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd


def _normalize_name(name: Any) -> str:
    """Normalise un nom de colonne pour faciliter la comparaison FR/EN."""
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def _build_result(
    scored_candidates: list[tuple[str, float, str]],
    ambiguity_margin: float = 0.15,
    min_threshold: float = 0.30,
) -> dict[str, Any]:
    """Construit la réponse standardisée avec score de confiance et avertissement."""
    valid = [(col, round(min(max(score, 0.0), 1.0), 3), reason) for col, score, reason in scored_candidates if score >= min_threshold]
    valid.sort(key=lambda x: x[1], reverse=True)

    if not valid:
        return {
            "column": None,
            "confidence": 0.0,
            "explanation": "Aucune colonne candidate fiable détectée.",
            "warning": None,
            "candidates": [],
        }

    best_col, best_score, best_reason = valid[0]
    warning: str | None = None

    if len(valid) > 1:
        second_col, second_score, _ = valid[1]
        if (best_score - second_score) <= ambiguity_margin:
            warning = (
                f"Ambiguïté détectée : '{best_col}' ({best_score:.2f}) et "
                f"'{second_col}' ({second_score:.2f}) ont des scores proches."
            )
            best_score = min(best_score, 0.74)

    return {
        "column": best_col,
        "confidence": round(best_score, 3),
        "explanation": best_reason,
        "warning": warning,
        "candidates": [(c, s) for c, s, _ in valid[:5]],
    }


def detect_date_column(df: pd.DataFrame) -> dict[str, Any]:
    """Détecte la colonne de date de vente (type, parsing d'échantillon et nom)."""
    keywords = ("date", "time", "timestamp", "jour", "day", "mois", "month", "created", "purchase", "invoice", "order")
    scored: list[tuple[str, float, str]] = []

    for col in df.columns:
        norm = _normalize_name(col)
        score = 0.0
        reasons: list[str] = []

        if pd.api.types.is_datetime64_any_dtype(df[col]):
            score += 0.65
            reasons.append("type datetime natif")
        elif pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col]):
            sample = df[col].dropna().astype(str).head(150)
            if not sample.empty:
                parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
                ratio = float(parsed.notna().mean())
                if ratio >= 0.80:
                    score += 0.55 * ratio
                    reasons.append(f"{ratio:.0%} des valeurs parsables en date")

        if any(k in norm for k in keywords):
            score += 0.25
            reasons.append("nom évocateur de date")
        if any(k in norm for k in ("purchase", "invoice", "sale", "vente", "order", "commande")):
            score += 0.10
            reasons.append("priorité transactionnelle")

        if score > 0:
            scored.append((col, score, ", ".join(reasons)))

    return _build_result(scored)


def detect_product_column(df: pd.DataFrame) -> dict[str, Any]:
    """Détecte la colonne identifiant ou décrivant un produit."""
    keywords = ("product", "produit", "sku", "stock", "item", "article", "description", "title", "titre")
    scored: list[tuple[str, float, str]] = []
    n_rows = max(len(df), 1)

    for col in df.columns:
        norm = _normalize_name(col)
        score = 0.0
        reasons: list[str] = []

        if any(k in norm for k in keywords):
            score += 0.50
            reasons.append("nom évocateur de produit")

        if pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col]):
            nunique = df[col].nunique(dropna=True)
            if 2 <= nunique <= n_rows * 0.95:
                score += 0.25
                reasons.append(f"cardinalité textuelle cohérente ({nunique} valeurs uniques)")

        if "id" in norm or "code" in norm:
            if any(k in norm for k in ("product", "produit", "stock", "sku", "item")):
                score += 0.15
                reasons.append("identifiant produit")

        if score > 0:
            scored.append((col, score, ", ".join(reasons)))

    return _build_result(scored)


def detect_category_column(df: pd.DataFrame) -> dict[str, Any]:
    """Détecte la colonne de catégorie de produit."""
    keywords = ("category", "categorie", "cat", "segment", "famille", "family", "department", "rayon", "group")
    scored: list[tuple[str, float, str]] = []
    n_rows = max(len(df), 1)

    for col in df.columns:
        norm = _normalize_name(col)
        score = 0.0
        reasons: list[str] = []

        if any(k in norm for k in keywords):
            score += 0.55
            reasons.append("nom évocateur de catégorie")

        if pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col]):
            nunique = df[col].nunique(dropna=True)
            if 2 <= nunique <= min(500, max(2, int(n_rows * 0.3))):
                score += 0.25
                reasons.append(f"cardinalité catégorielle ({nunique} classes)")

        if score > 0:
            scored.append((col, score, ", ".join(reasons)))

    return _build_result(scored)


def detect_quantity_column(df: pd.DataFrame) -> dict[str, Any]:
    """Détecte la colonne de quantité vendue."""
    keywords = ("quantity", "quantite", "qty", "qte", "units", "unites", "volume", "nb", "count")
    scored: list[tuple[str, float, str]] = []

    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            continue
        norm = _normalize_name(col)
        score = 0.0
        reasons: list[str] = []

        if any(k in norm for k in keywords):
            score += 0.55
            reasons.append("nom évocateur de quantité")

        series = df[col].dropna()
        if not series.empty:
            if pd.api.types.is_integer_dtype(series) or np.all(np.isclose(series % 1, 0)):
                score += 0.25
                reasons.append("valeurs entières")
            if (series >= 0).mean() >= 0.90:
                score += 0.10
                reasons.append("majoritairement positif")

        if score > 0:
            scored.append((col, score, ", ".join(reasons)))

    return _build_result(scored)


def detect_revenue_column(df: pd.DataFrame) -> dict[str, Any]:
    """Détecte la colonne de montant / chiffre d'affaires."""
    keywords = ("revenue", "chiffre", "ca", "sales", "ventes", "amount", "montant", "total", "payment_value", "valeur")
    scored: list[tuple[str, float, str]] = []

    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            continue
        norm = _normalize_name(col)
        score = 0.0
        reasons: list[str] = []

        if any(k in norm for k in keywords):
            score += 0.55
            reasons.append("nom évocateur de montant/CA")

        series = df[col].dropna()
        if not series.empty:
            if pd.api.types.is_float_dtype(series):
                score += 0.20
                reasons.append("valeurs décimales")
            if (series >= 0).mean() >= 0.90:
                score += 0.10
                reasons.append("majoritairement positif")

        if score > 0:
            scored.append((col, score, ", ".join(reasons)))

    return _build_result(scored)


def detect_price_column(df: pd.DataFrame) -> dict[str, Any]:
    """Détecte la colonne de prix unitaire."""
    keywords = ("price", "prix", "unitprice", "unit_price", "tarif", "cost", "cout")
    scored: list[tuple[str, float, str]] = []

    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            continue
        norm = _normalize_name(col)
        score = 0.0
        reasons: list[str] = []

        if any(k in norm for k in keywords):
            score += 0.60
            reasons.append("nom évocateur de prix")

        series = df[col].dropna()
        if not series.empty and pd.api.types.is_float_dtype(series) and (series >= 0).mean() >= 0.95:
            score += 0.20
            reasons.append("décimaux positifs")

        if score > 0:
            scored.append((col, score, ", ".join(reasons)))

    return _build_result(scored)


def detect_optional_columns(df: pd.DataFrame) -> dict[str, list[str]]:
    """Détecte les colonnes facultatives (promotion, région, canal de vente)."""
    patterns = {
        "promotion": ("promo", "discount", "remise", "coupon", "reduction", "offre"),
        "region": ("country", "pays", "region", "state", "etat", "city", "ville", "zip", "postal"),
        "channel": ("channel", "canal", "source", "platform", "plateforme", "store", "magasin", "device"),
    }
    found: dict[str, list[str]] = {k: [] for k in patterns}
    for col in df.columns:
        norm = _normalize_name(col)
        for key, toks in patterns.items():
            if any(tok in norm for tok in toks):
                found[key].append(col)
    return found


def detect_all_columns(df: pd.DataFrame) -> dict[str, Any]:
    """Exécute la détection complète des colonnes obligatoires et facultatives."""
    return {
        "date": detect_date_column(df),
        "product": detect_product_column(df),
        "category": detect_category_column(df),
        "quantity": detect_quantity_column(df),
        "revenue": detect_revenue_column(df),
        "price": detect_price_column(df),
        "optional": detect_optional_columns(df),
    }
