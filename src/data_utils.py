"""Utilitaires génériques de chargement et d'inspection de datasets e-commerce."""

from __future__ import annotations

import csv
import logging
import warnings
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import MIN_HISTORY_MONTHS

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xls"}
COMMON_ENCODINGS = ("utf-8", "utf-8-sig", "cp1252", "latin-1")


def validate_file(file_path: str | Path) -> Path:
    """Vérifie l'existence, le type et l'extension d'un fichier de ventes."""
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Fichier introuvable : {path}")
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Format non supporté ({path.suffix}). Formats acceptés : {sorted(SUPPORTED_EXTENSIONS)}"
        )
    if path.stat().st_size == 0:
        raise ValueError(f"Le fichier '{path.name}' est vide (0 octet).")
    return path


def _detect_csv_encoding_and_sep(path: Path) -> tuple[str, str]:
    """Détecte l'encodage et le séparateur d'un fichier CSV."""
    last_err: Exception | None = None
    for enc in COMMON_ENCODINGS:
        try:
            with open(path, "r", encoding=enc) as f:
                sample = f.read(8192)
            try:
                dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
                sep = dialect.delimiter
            except csv.Error:
                sep = ","
            return enc, sep
        except UnicodeDecodeError as exc:
            last_err = exc
    raise ValueError(f"Impossible de décoder '{path.name}' avec les encodages courants : {last_err}")


def load_sales_file(
    file_path: str | Path,
    sheet_name: str | int | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """Charge un fichier CSV ou Excel de manière robuste sans modifier la source."""
    path = validate_file(file_path)
    suffix = path.suffix.lower()

    try:
        if suffix == ".csv":
            enc, sep = _detect_csv_encoding_and_sep(path)
            df = pd.read_csv(path, encoding=enc, sep=sep, **kwargs)
        else:
            excel_file = pd.ExcelFile(path)
            sheets = excel_file.sheet_names
            print(f"Feuilles Excel disponibles dans '{path.name}' : {sheets}")
            target_sheet = 0 if sheet_name is None else sheet_name
            if isinstance(target_sheet, str) and target_sheet not in sheets:
                raise ValueError(f"Feuille '{target_sheet}' absente. Feuilles disponibles : {sheets}")
            df = pd.read_excel(excel_file, sheet_name=target_sheet, **kwargs)
    except Exception as exc:
        if isinstance(exc, (FileNotFoundError, ValueError)):
            raise
        raise ValueError(f"Fichier illisible '{path.name}' : {exc}") from exc

    if df.empty:
        raise ValueError(f"Le fichier '{path.name}' ne contient aucune donnée.")
    return df


def get_file_metadata(df: pd.DataFrame, file_path: str | Path | None = None) -> dict[str, Any]:
    """Retourne les métadonnées générales d'un DataFrame chargé."""
    size_mb = None
    file_name = None
    if file_path is not None:
        p = Path(file_path)
        file_name = p.name
        if p.exists():
            size_mb = round(p.stat().st_size / (1024 * 1024), 2)

    return {
        "file_name": file_name,
        "file_size_mb": size_mb,
        "n_rows": int(df.shape[0]),
        "n_cols": int(df.shape[1]),
        "columns": list(df.columns),
        "dtypes": {str(k): str(v) for k, v in df.dtypes.items()},
        "missing_pct": (df.isna().mean() * 100).round(2).to_dict(),
        "duplicates": int(df.duplicated().sum()),
    }


def get_history_duration(df: pd.DataFrame, date_column: str) -> dict[str, Any]:
    """Calcule la durée historique couverte et avertit si elle est < 24 mois."""
    if date_column not in df.columns:
        raise ValueError(f"Colonne date '{date_column}' introuvable dans le DataFrame.")

    series = pd.to_datetime(df[date_column], errors="coerce", format="mixed").dropna()
    if series.empty:
        raise ValueError(f"Aucune date valide trouvée dans la colonne '{date_column}'.")

    min_dt = series.min()
    max_dt = series.max()
    days_covered = int((max_dt - min_dt).days) + 1
    months_span = int((max_dt.year - min_dt.year) * 12 + (max_dt.month - min_dt.month) + 1)
    n_periods_monthly = int(series.dt.to_period("M").nunique())

    sufficient = months_span >= MIN_HISTORY_MONTHS
    if not sufficient:
        msg = (
            f"AVERTISSEMENT : Historique de {months_span} mois (< {MIN_HISTORY_MONTHS} mois recommandés). "
            "La saisonnalité annuelle complète risque d'être partielle."
        )
        warnings.warn(msg, UserWarning, stacklevel=2)
        print(msg)
    else:
        print(
            f"CONFIRMATION : Historique suffisant ({months_span} mois >= {MIN_HISTORY_MONTHS} mois recommandés)."
        )

    return {
        "date_column": date_column,
        "min_date": str(min_dt),
        "max_date": str(max_dt),
        "days_covered": days_covered,
        "months_span": months_span,
        "n_monthly_periods": n_periods_monthly,
        "is_sufficient_24m": sufficient,
    }


def validate_required_columns(mapping: dict[str, Any]) -> dict[str, Any]:
    """Valide la présence des colonnes obligatoires : date, (produit OU catégorie), (quantité OU montant)."""
    errors: list[str] = []
    if not mapping.get("date"):
        errors.append("Colonne 'date' manquante.")
    if not mapping.get("product") and not mapping.get("category"):
        errors.append("Colonne 'product' OU 'category' requise.")
    if not mapping.get("quantity") and not mapping.get("revenue"):
        errors.append("Colonne 'quantity' OU 'revenue' requise.")

    if errors:
        raise ValueError("Validation des colonnes obligatoires échouée : " + " | ".join(errors))
    return mapping


def manual_column_mapping(
    df: pd.DataFrame,
    detected_columns: dict[str, Any],
    overrides: dict[str, str | None] | None = None,
    interactive: bool = False,
) -> dict[str, Any]:
    """Permet d'ajuster manuellement le mapping détecté et valide les colonnes requises."""
    mapping: dict[str, Any] = {
        "date": detected_columns.get("date", {}).get("column"),
        "product": detected_columns.get("product", {}).get("column"),
        "category": detected_columns.get("category", {}).get("column"),
        "quantity": detected_columns.get("quantity", {}).get("column"),
        "revenue": detected_columns.get("revenue", {}).get("column"),
        "price": detected_columns.get("price", {}).get("column"),
        "optional": detected_columns.get("optional", {}),
    }

    if overrides:
        for key, col_name in overrides.items():
            if col_name is not None and col_name not in df.columns:
                raise ValueError(f"Colonne '{col_name}' absente du DataFrame.")
            mapping[key] = col_name

    if interactive:
        print("Colonnes disponibles :", list(df.columns))
        print("Colonnes facultatives détectées :", mapping["optional"])
        for field in ("date", "product", "category", "quantity", "revenue"):
            current = mapping.get(field)
            resp = input(f"Colonne pour '{field}' [actuel={current}] (Entrée pour garder) : ").strip()
            if resp:
                if resp not in df.columns:
                    raise ValueError(f"Colonne '{resp}' absente du DataFrame.")
                mapping[field] = resp

    return validate_required_columns(mapping)


def load_raw_dataset(file_path: str | Path, **kwargs: Any) -> pd.DataFrame:
    """Charge un fichier de données brutes (CSV ou Excel) sans le modifier.

    Args:
        file_path: Chemin vers le fichier à charger.
        **kwargs: Arguments supplémentaires transmis à ``pd.read_csv`` ou ``pd.read_excel``.

    Returns:
        DataFrame pandas contenant les données brutes.

    Raises:
        FileNotFoundError: Si le fichier n'existe pas.
        ValueError: Si le format n'est pas supporté ou si le fichier est vide/invalide.
    """
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Fichier introuvable : {path}")

    suffix = path.suffix.lower()
    try:
        if suffix == ".csv":
            df = pd.read_csv(path, **kwargs)
        elif suffix in {".xlsx", ".xls"}:
            df = pd.read_excel(path, **kwargs)
        else:
            raise ValueError(
                f"Format de fichier non supporté ({suffix}). Formats acceptés : .csv, .xlsx, .xls"
            )
    except Exception as exc:
        if isinstance(exc, (FileNotFoundError, ValueError)):
            raise
        raise ValueError(f"Impossible de lire le fichier '{path}' : {exc}") from exc

    if df.empty:
        raise ValueError(f"Le fichier '{path}' est vide.")

    return df


def detect_date_columns(df: pd.DataFrame) -> list[str]:
    """Détecte automatiquement les colonnes susceptibles de contenir des dates.

    Combine la vérification des types datetime existants et une tentative de parsing
    sur les colonnes textuelles dont le nom ou le contenu évoque une date.
    """
    date_cols: list[str] = []
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            date_cols.append(col)
            continue

        if pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col]):
            sample = df[col].dropna().astype(str).head(100)
            if sample.empty:
                continue
            parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
            if parsed.notna().mean() >= 0.8:
                date_cols.append(col)
    return date_cols


def detect_identifier_or_category_columns(df: pd.DataFrame) -> dict[str, list[str]]:
    """Identifie de manière heuristique les colonnes produits/catégories sans noms codés en dur."""
    product_like: list[str] = []
    category_like: list[str] = []

    for col in df.columns:
        col_lower = str(col).lower()
        if any(tok in col_lower for tok in ("product", "stock", "sku", "item", "description")):
            product_like.append(col)
        elif any(tok in col_lower for tok in ("categ", "group", "type", "segment")):
            category_like.append(col)

    return {"product_columns": product_like, "category_columns": category_like}


def summarize_dataset(df: pd.DataFrame, file_path: str | Path) -> dict[str, Any]:
    """Produit un résumé complet et générique d'un DataFrame et de son fichier source."""
    path = Path(file_path)
    size_mb = path.stat().st_size / (1024 * 1024) if path.exists() else 0.0

    missing_pct = (df.isna().mean() * 100).round(2).to_dict()
    duplicates_count = int(df.duplicated().sum())

    date_cols = detect_date_columns(df)
    date_ranges: dict[str, dict[str, Any]] = {}
    for col in date_cols:
        series = pd.to_datetime(df[col], errors="coerce", format="mixed").dropna()
        if not series.empty:
            min_dt = series.min()
            max_dt = series.max()
            months_span = (max_dt.year - min_dt.year) * 12 + (max_dt.month - min_dt.month) + 1
            date_ranges[col] = {
                "min": str(min_dt),
                "max": str(max_dt),
                "months_span": int(months_span),
            }
            if months_span < MIN_HISTORY_MONTHS:
                warnings.warn(
                    f"Historique insuffisant pour '{path.name}' (colonne '{col}') : "
                    f"{months_span} mois détectés (< {MIN_HISTORY_MONTHS} mois recommandés).",
                    UserWarning,
                    stacklevel=2,
                )

    detected_entities = detect_identifier_or_category_columns(df)
    unique_counts = {
        col: int(df[col].nunique(dropna=True))
        for col in (detected_entities["product_columns"] + detected_entities["category_columns"])
    }

    return {
        "file_name": path.name,
        "file_size_mb": round(size_mb, 2),
        "n_rows": int(df.shape[0]),
        "n_cols": int(df.shape[1]),
        "columns": list(df.columns),
        "dtypes": {str(k): str(v) for k, v in df.dtypes.items()},
        "missing_pct": missing_pct,
        "duplicates": duplicates_count,
        "date_ranges": date_ranges,
        "entity_unique_counts": unique_counts,
    }
