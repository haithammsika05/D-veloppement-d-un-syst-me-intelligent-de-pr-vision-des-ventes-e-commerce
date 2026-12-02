# Rapport d'évaluation des modèles de prévision

- **Modèle sélectionné** : `Random_Forest`
- **Métrique principale** : `MAE` = `4028.3551`
- **RMSE** : `7271.3708`
- **MAPE (%)** : `36.5461`
- **WAPE (%)** : `42.4893`
- **MAE Baseline (Seasonal Naive)** : `6978.9504`
- **Amélioration vs Baseline (%)** : `42.28`
- **Période de test** : `2011-09-07 -> 2011-12-09`

## Classement complet

         model frequency  n_obs       mae       rmse  mape_pct  wape_pct  mape_excluded_zeros  mae_improvement_vs_baseline_pct  rank
 Random_Forest     daily     94 4028.3551  7271.3708   36.5461   42.4893                   13                            42.28     1
       Prophet     daily     94 4862.8558  8038.4502   43.2964   51.2913                   13                            30.32     2
       XGBoost     daily     94 5062.2517  8146.8166   48.2365   53.3944                   13                            27.46     3
        SARIMA     daily     94 5383.9116  8614.8268   47.8586   56.7872                   13                            22.85     4
Seasonal_Naive     daily     94 6978.9504 12168.2474   74.6566   73.6109                   13                             0.00     5
  Holt_Winters     daily     94 7763.9823 10748.1525   71.6376   81.8911                   13                           -11.25     6