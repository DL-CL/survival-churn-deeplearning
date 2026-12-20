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
        ▼  data.preprocessing.split_unscaled_survival()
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
  `predict_risk` renvoie le risque relatif `exp(fθ(x))`, où `fθ` représente le réseau neuronal ;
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

## Pipeline expérimental (Feature 4)

Le module `src/evaluation/experiment.py` orchestre les expériences
de survie, la sélection du modèle et la sauvegarde des artefacts.

### Validation croisée

L'étape `cv` utilise exclusivement l'ensemble d'entraînement
du découpage principal.

- Découpage stratifié 80/20 avec une graine fixée à 42.
- Validation croisée stratifiée à cinq plis.
- Partitions externes communes aux quatre modèles.
- Nouvelle instance du modèle pour chaque pli.
- Normalisation ajustée indépendamment dans chaque partition.
- Validation interne de 15 % pour les modèles neuronaux.
- Grille temporelle commune de 20 instants par pli.
- Estimation de la censure IPCW sur le train de référence.
- Sélection selon le plus faible IBS moyen.

La sélection est enregistrée avant l'évaluation finale.

### Évaluation finale

L'étape `holdout` nécessite une validation croisée complète
et une sélection cohérente avec les résultats enregistrés.

Les quatre modèles sont évalués sur les mêmes 1 409 clients.

Les modèles classiques utilisent les 5 634 observations
d'entraînement. Les modèles neuronaux utilisent 4 788 observations
pour l'ajustement et 846 pour la validation interne.

La grille temporelle de référence comporte 20 instants
entre 2 et 55 mois.

Les métriques enregistrées sont :

| Métrique | Définition |
|---|---|
| `c_index` | C-index de Harrell sur le risque natif |
| `ibs` | Score de Brier intégré avec pondération IPCW |
| `calibration_mae` | Erreur de calibration pondérée à 24 mois |
| `c_index_at_horizon` | C-index utilisant le risque à 24 mois |

Le C-index à horizon fixe utilise le score commun `1 - S(24)`.
Il se distingue d'une AUC dépendante du temps.

### Organisation des résultats

Le pipeline expérimental génère localement le répertoire `models/`.

| Fichier ou dossier | Contenu |
|---|---|
| `metadata.json` | Paramètres, versions et empreintes de l'expérience |
| `cv/` | Résultats par modèle et par pli |
| `cv_summary.csv` | Moyennes et écarts-types des métriques |
| `selection.json` | Modèle sélectionné et critère de sélection |
| `holdout_metrics.csv` | Performances finales sur le test |
| `survival_curves.csv` | Survies moyennes prédites et Kaplan-Meier |
| `calibration.csv` | Groupes de calibration et effectifs |
| `manifest.json` | Description des artefacts nécessaires à l'inférence |
| `artifacts/` | Modèles entraînés et normaliseurs associés |

Les résultats expérimentaux et les modèles entraînés sont exclus
du versionnement Git.

### Contrat du manifeste d'inférence

Le fichier `models/manifest.json` contient les informations suivantes :

| Champ | Description |
|---|---|
| `schema_version` | Version du schéma du manifeste |
| `winner` | Modèle sélectionné en validation croisée |
| `calibration_horizon` | Horizon de calibration de référence |
| `validated_time_max` | Borne temporelle supérieure de référence |
| `features` | Liste ordonnée des variables prédictives |
| `models` | Description des quatre modèles et de leurs fichiers |

Chaque entrée de `models` contient le libellé du modèle,
son format de sérialisation, le chemin du modèle et celui
du normaliseur associé.

Les modèles classiques et les normaliseurs utilisent le format
`.joblib`. Les réseaux neuronaux utilisent le format `.pt`.

Le normaliseur propre à chaque modèle est réutilisé lors de
l'inférence afin de préserver les transformations apprises
pendant l'entraînement.

Les artefacts sérialisés doivent provenir d'une source de confiance.

## Application Streamlit (Feature 4)

Le point d'entrée de la démonstration est `app/streamlit_app.py`.

### Fonctions principales

| Fonction | Responsabilité |
|---|---|
| `load_artifacts()` | Chargement des modèles, normaliseurs et manifeste |
| `build_profile_input()` | Construction du profil client |
| `encode_profile()` | Encodage compatible avec l'entraînement |
| `predict_curve()` | Calcul et validation de la survie individuelle |
| `percent()` | Formatage des probabilités |
| `render_survival_curve()` | Visualisation et comparaison interactive |
| `main()` | Initialisation et orchestration de l'application |

### Chaîne d'inférence

1. Construction du profil client depuis la barre latérale.
2. Validation et encodage avec le prétraitement de la Feature 1.
3. Vérification des 21 variables et de leur ordre.
4. Application du normaliseur associé à chaque modèle.
5. Prédiction des probabilités de survie.
6. Calcul du risque cumulé et de la durée médiane.
7. Visualisation interactive avec Altair et export CSV.

Aucun réentraînement ni ajustement du normaliseur n'est réalisé
pendant l'inférence.

### Contrôles de cohérence

Le chargement vérifie le manifeste, la présence des quatre modèles,
les chemins des artefacts et la correspondance des variables.

Les prédictions doivent être finies, comprises entre 0 et 1 et
non croissantes dans le temps, avec une tolérance numérique.

### Interprétation des prédictions

L'horizon sélectionnable s'étend de 2 à 55 mois pour les artefacts
de référence. L'horizon initial est fixé à 24 mois.

Le risque cumulé de résiliation est calculé par `1 - S(t)`.

La médiane correspond au premier mois de la grille affichée
où la survie atteint 50 % ou moins.

Si ce seuil n'est pas atteint, l'application affiche « Non atteinte ».

Les durées sont mesurées depuis la souscription.

Le modèle par défaut est déterminé par le champ `winner`
du manifeste.

### Export CSV

L'export contient les prédictions mensuelles des quatre modèles.

| Colonne | Description |
|---|---|
| `mois` | Temps depuis la souscription |
| `maintien` | Probabilité de survie |
| `risque` | Probabilité cumulée de résiliation |
| `modele` | Libellé du modèle |

## Génération des figures scientifiques (Feature 4)

Le script `scripts/generate_figures.py` produit les figures du
rapport à partir du dataset et des résultats expérimentaux existants.

Il vérifie notamment :

- l'empreinte SHA-256 du dataset ;
- les effectifs des partitions ;
- la cohérence des probabilités de survie ;
- les erreurs de calibration pondérées ;
- les moyennes et écarts-types des cinq plis ;
- la cohérence du modèle sélectionné.

Les figures sont générées sans réentraînement des modèles.

| Fichier | Contenu |
|---|---|
| `01_kaplan_meier_contract.png` | Survie par type de contrat |
| `02_survival_comparison.png` | Survies prédites et observée |
| `03_calibration_24m.png` | Calibration à 24 mois |
| `04_cross_validation.png` | Performances en validation croisée |

Les figures PNG sont enregistrées dans `docs/figures/`
avec une résolution de 300 DPI.

Elles sont versionnées pour permettre la consultation directe
du rapport scientifique sur GitHub.

## Tests et intégration continue (Feature 4)

Les tests automatisés utilisent des données synthétiques.

| Fichier | Couverture principale |
|---|---|
| `tests/test_metrics.py` | Métriques, calibration et cas limites |
| `tests/test_compare.py` | Comparaison et validation croisée |
| `tests/test_preprocessing.py` | Normalisation et découpage |
| `tests/test_experiment.py` | Sélection, reprise et artefacts |
| `tests/test_app.py` | Prédictions et interactions Streamlit |

Les interactions principales de l'application sont vérifiées
avec `streamlit.testing.v1.AppTest`.

La CI exécute Ruff et pytest sans nécessiter le dataset réel
ni les modèles entraînés.

## Répartition feature ↔ fichiers

| Feature | Branche | Fichiers |
|---|---|---|
| 1 — Données & EDA | `feature/1-data-eda` | `src/data/*`, `notebooks/01_eda_telco.ipynb`, `tests/test_loader.py`, `tests/test_preprocessing.py` |
| 2 — Baselines | `feature/2-baselines` | `src/models/baselines.py`, `tests/test_baselines.py` |
| 3 — Deep learning | `feature/3-deep-models` | `src/models/deep_models.py`, `tests/test_deep_models.py` |
| 4 — Évaluation, app, rapport | `feature/4-evaluation-app-report` | `src/evaluation/*`, `src/data/preprocessing.py`, `app/streamlit_app.py`, `scripts/generate_figures.py`, `docs/figures/*`, `tests/test_metrics.py`, `tests/test_compare.py`, `tests/test_experiment.py`, `tests/test_app.py`, `tests/test_preprocessing.py`, `docs/rapport.md`, `docs/architecture.md`, `README.md`, `CHANGELOG.md`, `requirements.txt` |

## Règles transverses

- `seed = 42` partout (split, modèles, CV) ;
- les stubs lèvent `NotImplementedError("TODO(feature-n)")` : chaque feature **remplace**
  ses stubs et **étend** ses tests ; les signatures publiques ne changent pas sans
  discussion (mise à jour de ce document dans la PR) ;
- `data/raw/*`, `data/processed/*`, `models/` et les artefacts lourds ne sont pas versionnés ;
- environnement cible : **Python 3.10 à 3.12** (CI sur 3.11) — contrainte numpy<2.0
  (compatibilité pycox).
