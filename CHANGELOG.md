# Changelog

Toutes les modifications notables de ce projet sont documentées dans ce fichier.
Format inspiré de [Keep a Changelog](https://keepachangelog.com/fr/1.1.0/) ;
versionnement selon [SemVer](https://semver.org/lang/fr/).

## [Non publié]

### Ajouté

- Baselines de survie (`src/models/baselines.py`) : Cox PH (lifelines) et Random
  Survival Forest (scikit-survival), contrat `fit` / `predict_survival` / `predict_risk`,
  sauvegarde et chargement joblib (`save_model`, `load_model`).

- Modèles deep (`src/models/deep_models.py`) : DeepSurv (`pycox.models.CoxPH`) et
  Logistic-Hazard (`pycox.models.LogisticHazard`), contrat commun, early stopping,
  graines fixées et sauvegarde/chargement `.pt`. DeepHit reste optionnel (bonus).
  Évaluation holdout sans `TotalCharges` : Logistic-Hazard C-index 0,8535 / IBS 0,0869 ;
  DeepSurv 0,8407 / 0,0883 (voir `docs/rapport.md`).

- Squelette du projet : `src/` (data, models, evaluation), `tests/`, `app/`, `docs/`,
  `notebooks/`, `data/raw|processed/`.
- Workflow CI (ruff + pytest) sur les PR et pushes vers `main`, `develop`, `release/**`,
  `hotfix/**`.
- Gitflow manuel (`main`, `develop`, `feature/*`, `release/*`, `hotfix/*`) documenté dans
  `CONTRIBUTING.md`, runbook release/hotfix dans `docs/RELEASE.md`.
- Stubs typés (fonctions vides + docstrings) fixant les contrats d'interface entre les
  4 features — voir `docs/architecture.md`.
- Templates d'issues (feature, bug) et de pull request ; labels `merge-order-1` à
  `merge-order-4`.

### Modifié

- `encode_features()` retire `TotalCharges` des features : `TotalCharges ≈ tenure ×
  MonthlyCharges` (corrélation 0,9996) fuit la durée de survie (issue #7). Baselines
  rejouées sans cette variable : Cox PH 0,848, RSF 0,833.

## [0.1.0] - 2026-11-16

### Ajouté

- Initialisation du dépôt : README, licence MIT, branche par défaut `develop`.
