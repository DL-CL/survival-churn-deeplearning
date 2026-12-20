# Changelog

Toutes les modifications notables de ce projet sont documentées dans ce fichier.
Format inspiré de [Keep a Changelog](https://keepachangelog.com/fr/1.1.0/) ;
versionnement selon [SemVer](https://semver.org/lang/fr/).

## [Non publié]

### Ajouté

- Évaluation comparative de survie (Feature 4) :
  C-index de Harrell, score de Brier intégré avec pondération IPCW,
  calibration à horizon fixe par Kaplan-Meier et erreur absolue
  moyenne pondérée par les effectifs des groupes.

- Validation croisée stratifiée à cinq plis sur les quatre modèles,
  avec normalisation indépendante par partition et sélection selon
  le plus faible IBS moyen.

- Pipeline expérimental reproductible (`src/evaluation/experiment.py`) :
  entraînement, validation croisée, évaluation finale, reprise des
  expériences compatibles, métadonnées et sauvegarde des artefacts.

- Résultats de référence de la Feature 4 : DeepSurv sélectionné
  avec un IBS moyen de 0,0857 en validation croisée.
  Sur les 1 409 clients du test, C-index de 0,8569,
  IBS de 0,0868 et MAE de calibration à 24 mois de 0,0357.

- Application Streamlit permettant la configuration d'un profil client,
  l'estimation de la survie personnalisée, la comparaison interactive
  des quatre modèles, le choix de l'horizon de prédiction,
  l'affichage de la médiane et l'export des courbes au format CSV.

- Visualisations interactives avec Altair et déclaration explicite
  de la dépendance dans `requirements.txt`.

- Génération reproductible de quatre figures scientifiques avec
  `scripts/generate_figures.py` : Kaplan-Meier par contrat,
  comparaison des survies, calibration et validation croisée.

- Tests automatisés des métriques, de la comparaison, de la validation
  croisée, du pipeline expérimental, des normaliseurs et des
  interactions Streamlit sur données synthétiques.

- Rapport scientifique final intégrant la méthodologie, les résultats,
  les figures, l'analyse critique, les limites et les perspectives.

- Baselines de survie (`src/models/baselines.py`) : Cox PH (lifelines) et Random
  Survival Forest (scikit-survival), contrat `fit` / `predict_survival` / `predict_risk`,
  sauvegarde et chargement joblib (`save_model`, `load_model`).

- Modèles deep (`src/models/deep_models.py`) : DeepSurv (`pycox.models.CoxPH`) et
  Logistic-Hazard (`pycox.models.LogisticHazard`), contrat commun, early stopping,
  graines fixées et sauvegarde/chargement `.pt`. DeepHit reste optionnel (bonus).
  Évaluation préliminaire de la Feature 3 sans `TotalCharges` : Logistic-Hazard C-index 0,8535 / IBS 0,0869 ;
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

- Prétraitement étendu avec `split_unscaled_survival()` et
  `FittedFeatureScaler` pour la validation croisée et l'inférence,
  avec maintien du contrat historique de `train_test_split_survival()`.

- Contrats d'évaluation précisés dans `docs/architecture.md`,
  notamment les paramètres d'entraînement nécessaires à l'IPCW
  et l'horizon de calibration.

- README complété avec les instructions d'installation,
  de reproduction des expériences et de lancement de l'application.

- Résultats expérimentaux consolidés dans `docs/rapport.md` selon
  le protocole final de la Feature 4, avec une grille commune
  de 20 instants pour l'évaluation de l'IBS.

- `encode_features()` retire `TotalCharges` des features : `TotalCharges ≈ tenure ×
  MonthlyCharges` (corrélation 0,9996) fuit la durée de survie (issue #7). Baselines
  rejouées sans cette variable : Cox PH 0,848, RSF 0,833.

## [0.1.0] - 2026-11-16

### Ajouté

- Initialisation du dépôt : README, licence MIT, branche par défaut `develop`.
