# Architecture & contrats d'interface

Ce document fixe les **contrats** entre les 4 features : chacun implémente ses fichiers
sans casser les signatures publiques définies ici (les stubs du squelette les matérialisent).

## Vue d'ensemble du pipeline

```
data/raw/telco-customer-churn.csv        (git-ignoré ; via download_telco() ou manuellement)
        │
        ▼  data.loader.load_telco()                  → DataFrame brut (7 043 × 21)
        ▼  data.preprocessing.clean_telco()          → types propres, TotalCharges numérique
        ▼  data.preprocessing.encode_features()      → 100 % numérique, sans TotalCharges
        ▼  data.preprocessing.train_test_split_survival()
        │      → SurvivalSplit(X_train, X_test, duration_train, duration_test,
        │                event_train, event_test)    [split stratifié sur l'événement]
        ▼
┌─────────────────────────────┐   ┌────────────────────────────────┐
│ models.baselines    (F2)    │   │ models.deep_models  (F3)       │
│ CoxPHModel                  │   │ DeepSurvModel                  │
│ RandomForestSurvival        │   │ LogisticHazardModel / DeepHit  │
└──────────────┬──────────────┘   └───────────────┬────────────────┘
               │   même contrat : fit / predict_survival / predict_risk
               ▼
┌────────────────────────────────────────────────────────────────┐
│ evaluation.metrics  (F4) : make_time_grid, concordance_index,  │
│   integrated_brier_score, calibration_curve                    │
│ evaluation.compare  (F4) : evaluate_model, compare_models,     │
│   cross_validate_survival                                      │
└──────────────┬─────────────────────────────────────────────────┘
               ▼
   app/streamlit_app.py (démo interactive)  +  docs/rapport.md
```

## Contrat de données (Feature 1)

**Entrée** — CSV Telco Customer Churn brut. Colonnes clés :

- `tenure` (int) : durée d'abonnement en mois — la **variable de temps** ;
- `Churn` (`"Yes"`/`"No"`) : l'**événement** — 1 si résiliation observée, 0 si censuré ;
- `TotalCharges` : chaîne contenant des vides → à convertir en numérique ;
- `customerID` : identifiant sans valeur prédictive → retiré.

**Sortie** — `data.preprocessing.SurvivalSplit` (dataclass) :

| Champ | Type | Sémantique |
|---|---|---|
| `X_train`, `X_test` | `pd.DataFrame` | features **100 % numériques**, mêmes colonnes |
| `duration_train`, `duration_test` | `np.ndarray` (float) | durées observées en mois (`tenure`), ≥ 0 |
| `event_train`, `event_test` | `np.ndarray` (int) | **1 = churn observé**, 0 = censuré à droite |

Règles : split **stratifié sur l'événement** (`test_size=0.2`, `seed=42`) ; normalisation
ajustée **sur le train uniquement** (aucune fuite de données vers le test).

> **Décision #7 — `TotalCharges` retiré des features.** `TotalCharges ≈ tenure ×
> MonthlyCharges` (corrélation 0,9996). Comme `tenure` est la durée cible, cette variable
> fuit la durée et gonfle artificiellement le C-index. `clean_telco()` continue de la
> nettoyer et de la valider pour l'EDA, mais `encode_features()` la retire. Baselines
> rejouées sans elle : **Cox PH 0,848**, **RSF 0,833** (contre 0,892 / 0,897 avec).

### Prétraitement réutilisable (Feature 4)

- `split_unscaled_survival()` : conserve le découpage stratifié historique,
  avant normalisation des features.
- `FittedFeatureScaler.fit(train)` apprend la normalisation sur le train.
  `transform(data)` réutilise les paramètres appris et conserve les colonnes.
- `train_test_split_survival()` conserve sa signature et son comportement
  historique : découpage suivi d'une normalisation ajustée sur le train.
- Le normaliseur associé à chaque modèle est sauvegardé pour l'inférence.
  L'encodage reste commun, mais les paramètres de normalisation peuvent
  différer entre les baselines et les modèles deep.

## Contrat des modèles (Features 2 & 3)

Tout modèle (baseline ou deep) expose **exactement** ces trois méthodes :

```python
def fit(self, X: pd.DataFrame, duration: np.ndarray, event: np.ndarray) -> Self:
    """Ajuste le modèle ; renvoie self."""

def predict_survival(self, X: pd.DataFrame, times: np.ndarray) -> np.ndarray:
    """S(t | x) pour chaque échantillon et chaque instant de `times`.
    Retour : tableau (n_samples, len(times)), valeurs dans [0, 1]."""

def predict_risk(self, X: pd.DataFrame) -> np.ndarray:
    """Score de risque par échantillon : tableau (n_samples,),
    CROISSANT = plus de risque (sémantique attendue par le C-index)."""
```

Notes d'implémentation :

- **Cox PH** : `lifelines.CoxPHFitter` (recoller `X` + `duration` + `event` en un seul
  DataFrame en interne) ;
- **RSF** : `sksurv.ensemble.RandomSurvivalForest` avec `y` structuré
  `[("event", bool), ("time", float)]`, `random_state` fixé ; interpoler les courbes de
  survie sur la grille `times` ;
- **DeepSurv** : `pycox.models.CoxPH` + `torchtuples.practical.MLPVanilla` ; les risques
  de base (Breslow) sont calculés après l'entraînement pour produire `S(t | x)` ;
  `predict_risk` renvoie le risque partiel `exp(βᵀx)` ;
- **Logistic-Hazard** (choix retenu pour le temps discret) : `pycox.models.LogisticHazard`
  avec `LabTransDiscreteTime(n_time_bins)` ajusté sur `duration_train` ; `predict_survival`
  interpole la courbe discrète sur la grille commune `times` (marche d'escalier, `S(0)=1`) ;
  `predict_risk = 1 − S(t*)` à un horizon de référence (quantile 0,75 des durées
  d'entraînement) ;
- **DeepHit** : variante optionnelle (bonus) non implémentée ; la classe reste disponible
  mais lève `NotImplementedError` ;
- **Graines** : `models.deep_models.set_seed(42)` avant chaque entraînement ; early
  stopping via `torchtuples.callbacks.EarlyStopping` quand `val_data` est fourni ;
- **Sauvegarde** : dossier `models/` (git-ignoré) — joblib pour les baselines
  (`save_model`/`load_model`), fichier `.pt` unique pour les modèles deep
  (config + `state_dict` + risques de base/cuts) via les méthodes `save`/`load`.

## Contrat d'évaluation (Feature 4)

- `make_time_grid(duration_train, n_points=20)` : grille régulière entre les
  quantiles 10 % et 75 % des durées d'entraînement, commune à tous les modèles.
  Le support temporel est vérifié avant l'évaluation.
- `concordance_index(risk, duration, event)` : C-index de Harrell ; un score de
  risque plus élevé correspond à une survie plus courte.
- `integrated_brier_score(...)` : IBS obtenu avec scikit-survival, pondération
  IPCW et estimation de la distribution de censure sur le train uniquement.
  L'IBS mesure la qualité globale des probabilités de survie (plus bas = mieux).
- `calibration_curve(risk, duration, event, n_bins=10, *, horizon)` : calibration
  à horizon fixé. `risk` contient les probabilités `1 - S(horizon | x)`.
  Les groupes sont construits par quantiles, avec gestion des ex aequo.
  Le risque observé est estimé par `1 - S_KM(horizon)` dans chaque groupe.
  Le résultat contient `risk_pred`, `churn_obs` et `n`.
  Un suivi insuffisant entraîne une erreur explicite.
- `evaluate_model(..., *, duration_train, event_train, calibration_horizon=24.0)` :
  évaluation d'un modèle ajusté. Retour : `c_index`, `ibs`, `calibration_mae`
  (écart absolu pondéré par les effectifs des groupes) et `c_index_at_horizon`.
  Les deux paramètres de survie du train sont nécessaires à l'IPCW.
- `compare_models(results)` : tableau comparatif trié par C-index décroissant.
- `fit_model(..., *, validation_fraction=0.0, seed=42)` : entraîne un modèle
  sur des features non normalisées et retourne son normaliseur ajusté.
  Si une validation interne est demandée, elle est extraite avant normalisation.
- `cross_validate_survival(..., n_splits=5, seed=42, *, validation_fraction=0.0,
  calibration_horizon=24.0, n_points=20)` : CV sur le train non normalisé du
  holdout, avec un nouveau modèle et un nouveau normaliseur par fold.
  Chaque fold comporte une grille commune aux modèles ; l'IPCW utilise la
  référence d'entraînement complète du fold.
  Chaque modèle deep utilise 15 % de validation interne pour l'early stopping.
  Le meilleur modèle est sélectionné selon l'IBS moyen en CV, jamais selon
  ses performances sur le test final.

## Répartition feature ↔ fichiers

| Feature | Branche | Fichiers |
|---|---|---|
| 1 — Données & EDA | `feature/1-data-eda` | `src/data/*`, `notebooks/01_eda_telco.ipynb`, `tests/test_loader.py`, `tests/test_preprocessing.py` |
| 2 — Baselines | `feature/2-baselines` | `src/models/baselines.py`, `tests/test_baselines.py` |
| 3 — Deep learning | `feature/3-deep-models` | `src/models/deep_models.py`, `tests/test_deep_models.py` |
| 4 — Évaluation, app, rapport | `feature/4-evaluation-app-report` | `src/evaluation/*`, `app/streamlit_app.py`, `tests/test_metrics.py`, `tests/test_compare.py`, `tests/test_app.py`, `docs/rapport.md`, `README.md` |

## Règles transverses

- `seed = 42` partout (split, modèles, CV) ;
- les stubs lèvent `NotImplementedError("TODO(feature-n)")` : chaque feature **remplace**
  ses stubs et **étend** ses tests ; les signatures publiques ne changent pas sans
  discussion (mise à jour de ce document dans la PR) ;
- `data/raw/*`, `data/processed/*`, `models/` et les artefacts lourds ne sont pas versionnés ;
- environnement cible : **Python 3.10 à 3.12** (CI sur 3.11) — contrainte numpy<2.0
  (compatibilité pycox).
