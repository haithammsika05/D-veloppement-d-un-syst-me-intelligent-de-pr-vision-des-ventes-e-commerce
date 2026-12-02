"""Configuration globale du projet de prévision des ventes e-commerce."""

from pathlib import Path

# Graine aléatoire globale pour la reproductibilité
RANDOM_SEED: int = 42

# Seuil minimal d'historique recommandé (en mois)
MIN_HISTORY_MONTHS: int = 24

# Répertoires principaux du projet
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
EXTERNAL_DATA_DIR: Path = DATA_DIR / "external"

ONLINE_RETAIL_DIR: Path = RAW_DATA_DIR / "online_retail"
OLIST_DIR: Path = RAW_DATA_DIR / "olist"

REPORTS_DIR: Path = PROJECT_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"
RESULTS_DIR: Path = REPORTS_DIR / "results"
NOTEBOOKS_DIR: Path = PROJECT_ROOT / "notebooks"

# Sources officielles des datasets
ONLINE_RETAIL_URL: str = (
    "https://archive.ics.uci.edu/static/public/352/online+retail.zip"
)
OLIST_KAGGLE_DATASET: str = "olistbr/brazilian-ecommerce"
OLIST_KAGGLE_URL: str = (
    "https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce"
)
