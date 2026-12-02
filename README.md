# Système intelligent de prévision des ventes e-commerce

Projet universitaire (module IA générative) visant à concevoir un système généraliste de prévision des ventes e-commerce basé sur 2 ans d'historique, avec une couche LLM pour l'interprétation des résultats chiffrés.

## Structure du projet

```text
ecommerce_sales_forecasting/
├── data/
│   ├── raw/
│   │   ├── online_retail/
│   │   └── olist/
│   ├── processed/
│   └── external/
├── notebooks/
│   └── 01_initialisation_datasets.ipynb
├── src/
│   ├── __init__.py
│   ├── config.py
│   └── data_utils.py
├── reports/
│   ├── figures/
│   └── results/
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation et lancement (Windows PowerShell)

1. Activer l'environnement virtuel :
```powershell
.\ecommerce_sales_forecasting\.venv\Scripts\Activate.ps1
```

2. Lancer Jupyter Notebook (ou ouvrir `notebooks/01_initialisation_datasets.ipynb` dans VS Code avec le kernel `Python (Ecommerce-Sales-Forecasting)`) :
```powershell
jupyter notebook ecommerce_sales_forecasting\notebooks\01_initialisation_datasets.ipynb
```

## Datasets utilisés

1. **UCI Online Retail** : https://archive.ics.uci.edu/dataset/352/online+retail (téléchargé automatiquement dans `data/raw/online_retail/`).
2. **Olist Brazilian E-commerce** : https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce
   - Si les fichiers ne sont pas présents dans `data/raw/olist/`, téléchargez l'archive depuis Kaggle (compte gratuit requis), décompressez-la et placez les fichiers `.csv` dans `ecommerce_sales_forecasting/data/raw/olist/`.
