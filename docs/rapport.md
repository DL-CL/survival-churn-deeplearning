# Rapport final — Analyse de survie avec Deep Learning

> Document à compléter par la **feature 4** (issue « [Feature 4/4] Évaluation, démo et
> rapport »). Ce squelette fixe le plan du rapport ; chaque section est remplie au fil
> des features 1 à 3.

## 1. Contexte et problématique

Prédire **quand** un client résilie (churn), et pas seulement **si** : l'analyse de survie
gère explicitement la **censure** (clients encore actifs en fin d'observation).
Jeu de données : Telco Customer Churn.

## 2. Données

- Source, dictionnaire de variables, volume (7 043 clients × 21 colonnes).
- Variable de temps : `tenure` (mois) ; événement : `Churn` (Yes/No).
- Taux de censure global et par segment : _à remplir (feature 1)_.

## 3. Méthodologie

- Nettoyage, encodage, normalisation : `clean_telco` puis `encode_features` (21 features
  numériques, sans `TotalCharges` — décision #7) ; normalisation ajustée sur le train.
- Split train/test stratifié sur l'événement, seed 42 (80/20).
- Discrétisation du temps pour Logistic-Hazard : `LabTransDiscreteTime(100)` ajustée sur
  les durées d'entraînement.

## 4. Modèles

1. **Cox PH** (lifelines) — baseline statistique.
2. **Random Survival Forest** (scikit-survival) — baseline non paramétrique.
3. **DeepSurv** (pycox) — réseau de neurones + perte de Cox.
4. **Logistic-Hazard** (pycox) — temps discret (choix retenu ; DeepHit reste optionnel).

## 5. Résultats

| Modèle | C-index ↑ | Brier intégré ↓ | Calibration |
|---|---|---|---|
| Cox PH | 0,8475 | 0,0928 | — (feature 4) |
| Random Survival Forest | 0,8334 | 0,0953 | — (feature 4) |
| DeepSurv | 0,8407 | 0,0883 | — (feature 4) |
| Logistic-Hazard | **0,8535** | **0,0869** | — (feature 4) |

Protocole : holdout 80/20 (seed 42), features sans `TotalCharges`. Les baselines sont
entraînées sur le train complet ; les modèles deep utilisent 15 % du train pour
l'early stopping (patience 10, max 100 époques). IBS calculé sur les quantiles
10/25/50/75 des durées d'entraînement. Logistic-Hazard obtient le meilleur C-index et
le meilleur IBS ; DeepSurv améliore l'IBS par rapport aux baselines mais reste
légèrement sous Cox PH en C-index.

À compléter : courbes de Kaplan-Meier par segment, courbes de calibration, validation
croisée (5 folds), interprétation.

## 6. Application de démonstration

Application Streamlit : profil client → courbe de survie personnalisée `S(t | profil)`,
score de risque, survie médiane. _À documenter (feature 4)._

## 7. Limites et perspectives

À compléter : hypothèses des modèles (PH, proportionnalité), qualité des données,
extrapolation temporelle, données actualisées.
