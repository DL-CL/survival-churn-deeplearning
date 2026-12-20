# Survival Churn — Analyse de survie avec Deep Learning

**Mini-projet de fin de module Deep Learning — Data Science**

Ce projet étudie la résiliation des abonnements clients (*customer churn*)
à l'aide de méthodes statistiques et de réseaux de neurones spécialisés
dans l'analyse de survie.

Il permet d'estimer la probabilité de maintien d'un abonnement au cours
du temps, en tenant compte des clients encore actifs à la fin de leur
période d'observation.

Le projet comprend un pipeline de préparation des données, quatre modèles
de survie, une évaluation comparative reproductible et une application
interactive Streamlit.

[Rapport scientifique](docs/rapport.md) ·
[Architecture](docs/architecture.md) ·
[Analyse exploratoire](notebooks/01_eda_telco.ipynb) ·
[Guide de contribution](CONTRIBUTING.md) ·
[Changelog](CHANGELOG.md)

---

## Fonctionnalités

- Chargement, validation et nettoyage du dataset Telco Customer Churn.
- Analyse exploratoire avec Kaplan-Meier et tests log-rank.
- Gestion explicite de la censure à droite.
- Encodage et normalisation des variables explicatives.
- Entraînement de quatre modèles de survie.
- Validation croisée stratifiée à cinq plis.
- Évaluation par C-index, Brier intégré et calibration à 24 mois.
- Sélection du modèle selon l'IBS moyen en validation croisée.
- Sauvegarde des modèles et des normaliseurs associés.
- Génération reproductible des figures scientifiques.
- Application Streamlit avec comparaison interactive et export CSV.
- Tests automatisés et intégration continue avec GitHub Actions.

---

## Jeu de données

Source — [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn).

| Caractéristique | Valeur |
|---|---:|
| Clients | 7 043 |
| Colonnes brutes | 21 |
| Résiliations observées | 1 869 |
| Observations censurées | 5 174 |
| Taux de censure | 73,46 % |
| Durées observées | 0 à 72 mois |
| Variables prédictives après encodage | 21 |

Les principales variables utilisées pour définir le problème de survie sont :

- `tenure` : durée observée de l'abonnement en mois ;
- `Churn` : événement de résiliation observé.

La variable `TotalCharges` est exclue des prédicteurs en raison
de sa forte dépendance à la durée d'abonnement.

L'identifiant `customerID` et les variables cibles sont également
exclus de la matrice des prédicteurs.

Les données brutes sont téléchargées localement et exclues du
versionnement Git.

---

## Modèles étudiés

| Modèle | Approche | Bibliothèque |
|---|---|---|
| Cox PH | Modèle semi-paramétrique à risques proportionnels | lifelines |
| Random Survival Forest | Ensemble d'arbres de survie | scikit-survival |
| DeepSurv | Réseau de neurones fondé sur le modèle de Cox | pycox et PyTorch |
| Logistic-Hazard | Réseau de neurones en temps discret | pycox et PyTorch |

Chaque modèle expose une interface commune composée de trois méthodes :

```python
model.fit(X_train, duration_train, event_train)
model.predict_survival(X_test, times)
model.predict_risk(X_test)
```

DeepHit demeure une extension optionnelle.
Les expériences présentées concernent exclusivement les quatre modèles
du tableau.

---

## Architecture du pipeline

```mermaid
flowchart TD
    A[Telco Customer Churn] --> B[Nettoyage et encodage]
    B --> C[Découpage stratifié 80/20]
    C --> D[Entraînement 80 %]
    C --> E[Test 20 %]
    D --> F[Validation croisée à cinq plis]
    F --> G[Sélection par IBS moyen]
    G --> H[Ajustement final des quatre modèles]
    D --> H
    H --> I[Évaluation finale]
    E --> I
    H --> J[Modèles et normaliseurs]
    I --> K[Métriques et figures]
    J --> L[Application Streamlit]
    K --> M[Rapport scientifique]
```

La normalisation est ajustée séparément sur les données d'entraînement
de chaque partition.

Les modèles neuronaux utilisent une validation interne pour l'arrêt
anticipé. Le jeu de test externe est exclu de la sélection du modèle
de la Feature 4.

Les contrats d'interface sont détaillés dans
[docs/architecture.md](docs/architecture.md).

---

## Résultats expérimentaux

### Protocole

| Paramètre | Configuration |
|---|---|
| Découpage principal | 80 % entraînement / 20 % test |
| Entraînement | 5 634 clients |
| Test | 1 409 clients |
| Validation croisée | 5 plis stratifiés |
| Graine aléatoire | 42 |
| Validation interne des modèles neuronaux | 15 % |
| Grille temporelle | 20 instants |
| Fenêtre IBS du test | 2 à 55 mois |
| Horizon de calibration | 24 mois |
| Critère de sélection | IBS moyen en validation croisée |

### Validation croisée

Les résultats correspondent à la moyenne et à l'écart-type des cinq plis.

| Modèle | C-index ↑ | IBS ↓ |
|---|---:|---:|
| **DeepSurv** | **0,8622 ± 0,0073** | **0,0857 ± 0,0035** |
| Logistic-Hazard | 0,8533 ± 0,0045 | 0,0879 ± 0,0030 |
| Cox PH | 0,8597 ± 0,0037 | 0,0921 ± 0,0020 |
| Random Survival Forest | 0,8421 ± 0,0059 | 0,0959 ± 0,0028 |

![Validation croisée des modèles](docs/figures/04_cross_validation.png)

### Évaluation finale sur le jeu de test

| Modèle | C-index ↑ | IBS ↓ | MAE calibration à 24 mois ↓ |
|---|---:|---:|---:|
| **DeepSurv** | **0,8569** | **0,0868** | **0,0357** |
| Logistic-Hazard | 0,8539 | 0,0889 | 0,0448 |
| Cox PH | 0,8475 | 0,0965 | 0,0439 |
| Random Survival Forest | 0,8334 | 0,0985 | 0,0360 |

- Le **C-index de Harrell** mesure la capacité de classement des risques.
- L'**Integrated Brier Score (IBS)** mesure l'erreur probabiliste globale
  sur la fenêtre temporelle, avec pondération IPCW.
- La **MAE de calibration** mesure l'écart absolu moyen pondéré entre
  les risques prédits et observés à 24 mois.

Les flèches ↑ et ↓ indiquent respectivement les métriques à maximiser
et à minimiser.

**DeepSurv est sélectionné selon le plus faible IBS moyen en validation
croisée.** Il est proposé par défaut dans l'application.

### Comparaison des courbes de survie

![Comparaison des courbes de survie](docs/figures/02_survival_comparison.png)

Les courbes représentent les probabilités moyennes de maintien prédites
sur le jeu de test et l'estimation de Kaplan-Meier correspondante.

Les résultats détaillés, les courbes de calibration, les formulations
mathématiques et les limites méthodologiques sont disponibles dans le
[rapport scientifique complet](docs/rapport.md).

---

## Installation

### Prérequis

- Git.
- Python 3.10 à 3.12.
- Python 3.11 recommandé pour correspondre à l'environnement de CI.
- Une connexion internet pour l'installation et le téléchargement initial
  des données.

Les expériences de référence ont été réalisées avec Python 3.11.9
sur CPU. Aucun GPU n'est nécessaire pour reproduire ce parcours.

### 1. Cloner le dépôt

```bash
git clone https://github.com/DL-CL/survival-churn-deeplearning.git

cd survival-churn-deeplearning
```

Utiliser une branche ou une version contenant la Feature 4 pour
exécuter le pipeline complet.

### 2. Créer un environnement virtuel

#### Windows — Git Bash

```bash
py -3.11 -m venv .venv

source .venv/Scripts/activate
```

#### Linux ou macOS — Bash

```bash
python3.11 -m venv .venv

source .venv/bin/activate
```

### 3. Installer les dépendances

```bash
python -m pip install --upgrade pip

python -m pip install -r requirements.txt

python -m pip check
```

Les dépendances du projet sont déclarées dans
[requirements.txt](requirements.txt).

Les versions utilisées lors des expériences de référence sont documentées
dans la section Reproductibilité du rapport scientifique.

### 4. Vérifier l'installation

```bash
python --version

ruff check .

python -m pytest -q
```

Les tests automatisés utilisent des données synthétiques.

Ils peuvent être exécutés avant le téléchargement du dataset et
l'entraînement des modèles.

---

## Reproduire les expériences

Les commandes suivantes sont prévues pour Git Bash ou Bash,
depuis la racine du dépôt, avec l'environnement virtuel activé.

Pour une première exécution, utiliser un répertoire de résultats vide.

### 1. Télécharger les données

```bash
PYTHONPATH=src python -c "from data.loader import download_telco; print(download_telco())"
```

Le fichier attendu est :

```text
data/raw/telco-customer-churn.csv
```

En cas de téléchargement manuel, placer le CSV Telco à cet emplacement
en respectant le nom attendu.

### 2. Exécuter la validation croisée

```bash
PYTHONPATH=src python -u -m evaluation.experiment --stage cv
```

Cette étape effectue la validation croisée des quatre modèles et
enregistre les résultats par pli.

Le meilleur modèle est déterminé selon le plus faible IBS moyen.

Les principaux fichiers produits sont :

```text
models/
├── metadata.json
├── cv/
│   ├── cox_ph.csv
│   ├── rsf.csv
│   ├── deepsurv.csv
│   └── logistic_hazard.csv
├── cv_summary.csv
└── selection.json
```

En cas d'interruption de la validation croisée, une reprise est
possible lorsque les résultats existants et les métadonnées
sont compatibles.

```bash
PYTHONPATH=src python -u -m evaluation.experiment --stage cv --resume
```

### 3. Entraîner et évaluer les modèles finaux

Après la validation croisée complète :

```bash
PYTHONPATH=src python -u -m evaluation.experiment --stage holdout
```

Cette étape entraîne les quatre modèles finaux et les évalue
sur les 1 409 clients du jeu de test.

Elle produit notamment :

```text
models/
├── artifacts/
│   ├── cox_ph.joblib
│   ├── cox_ph.scaler.joblib
│   ├── rsf.joblib
│   ├── rsf.scaler.joblib
│   ├── deepsurv.pt
│   ├── deepsurv.scaler.joblib
│   ├── logistic_hazard.pt
│   └── logistic_hazard.scaler.joblib
├── manifest.json
├── holdout_metrics.csv
├── calibration.csv
└── survival_curves.csv
```

Les modèles et leurs normaliseurs sont conservés localement pour
l'inférence.

### 4. Générer les figures scientifiques

```bash
python scripts/generate_figures.py
```

Le script vérifie la cohérence des résultats et génère quatre figures
PNG haute résolution.

| Figure | Contenu |
|---|---|
| [Kaplan-Meier](docs/figures/01_kaplan_meier_contract.png) | Survie par type de contrat |
| [Survie comparative](docs/figures/02_survival_comparison.png) | Prédictions moyennes et survie observée |
| [Calibration](docs/figures/03_calibration_24m.png) | Calibration des quatre modèles à 24 mois |
| [Validation croisée](docs/figures/04_cross_validation.png) | Performances et variabilité entre plis |

### 5. Consulter les options du pipeline

```bash
PYTHONPATH=src python -m evaluation.experiment --help
```

Le pipeline accepte les options suivantes :

| Option | Description |
|---|---|
| `--stage` | Étape expérimentale `cv` ou `holdout` |
| `--dataset` | Chemin du fichier CSV |
| `--output-dir` | Répertoire des résultats |
| `--resume` | Reprise d'une validation croisée compatible |

L'application et le générateur de figures utilisent par défaut le
répertoire `models/` situé à la racine du projet.

---

## Application Streamlit

### Lancement

Après génération des modèles et du manifeste :

```bash
streamlit run app/streamlit_app.py
```

Ouvrir l'adresse locale indiquée dans le terminal, généralement
[http://localhost:8501](http://localhost:8501).

### Fonctionnalités de la démonstration

L'application permet de :

- configurer un profil client dans la barre latérale ;
- sélectionner un modèle principal ;
- ajuster l'horizon de prédiction entre 2 et 55 mois ;
- visualiser une courbe de survie personnalisée ;
- comparer simultanément les quatre modèles ;
- consulter la probabilité de résiliation et de maintien ;
- afficher la durée médiane de survie lorsqu'elle est atteinte ;
- explorer les prédictions avec des infobulles interactives ;
- exporter les courbes mensuelles au format CSV.

### Exemple de prédiction

Pour le profil initial de la démonstration, avec un contrat mensuel,
une connexion DSL et une facture de 65 dollars, les autres paramètres
conservant leurs valeurs par défaut, DeepSurv produit les estimations
suivantes.

| Indicateur | Valeur |
|---|---:|
| Risque de résiliation à 24 mois | 52,21 % |
| Probabilité de maintien à 24 mois | 47,79 % |
| Durée médiane estimée | 22 mois |

Les durées sont mesurées depuis la souscription.

L'application fournit une estimation exploratoire associée à un profil.
Une modification des caractéristiques du client ne permet pas
d'identifier l'effet causal d'une intervention commerciale.

---

## Structure du dépôt

```text
survival-churn-deeplearning/
├── .github/
│   ├── workflows/
│   └── ISSUE_TEMPLATE/
├── app/
│   └── streamlit_app.py
├── data/
│   ├── raw/
│   └── processed/
├── docs/
│   ├── figures/
│   ├── architecture.md
│   ├── rapport.md
│   └── RELEASE.md
├── models/                   # Généré localement
├── notebooks/
│   └── 01_eda_telco.ipynb
├── scripts/
│   └── generate_figures.py
├── src/
│   ├── data/
│   │   ├── loader.py
│   │   └── preprocessing.py
│   ├── models/
│   │   ├── baselines.py
│   │   └── deep_models.py
│   └── evaluation/
│       ├── metrics.py
│       ├── compare.py
│       └── experiment.py
├── tests/
├── CHANGELOG.md
├── CONTRIBUTING.md
├── LICENSE
├── README.md
├── pyproject.toml
└── requirements.txt
```

---

## Tests et qualité du code

### Exécuter tous les tests

```bash
python -m pytest -v
```

### Exécuter les tests de l'évaluation et de l'application

```bash
python -m pytest \
    tests/test_metrics.py \
    tests/test_compare.py \
    tests/test_experiment.py \
    tests/test_app.py -v
```

### Vérifier la qualité du code

```bash
ruff check .
```

La validation locale de la Feature 4 a abouti à 251 tests réussis.

Les tests couvrent notamment les métriques de survie, les cas limites,
la validation croisée, la normalisation, la sélection des modèles,
les artefacts et les interactions Streamlit.

Le workflow [GitHub Actions](.github/workflows/ci.yml)
exécute automatiquement Ruff et pytest sur Python 3.11 pour
les Pull Requests et les branches configurées.

---

## Reproductibilité et limites

Le pipeline enregistre les paramètres expérimentaux, les versions
des bibliothèques et les empreintes des données et du code.

La graine aléatoire de référence est fixée à 42.

Les versions logicielles, le matériel et les conditions d'exécution
peuvent entraîner de légères variations des résultats neuronaux.

Le dataset constitue un instantané de la clientèle.
Certaines caractéristiques peuvent avoir évolué depuis la souscription.

Le taux élevé de censure et l'absence d'une cohorte externe limitent
également la portée des conclusions.

Ces limites et les perspectives d'amélioration sont détaillées dans
le [rapport scientifique](docs/rapport.md).

---

## Technologies

| Domaine | Technologies |
|---|---|
| Langage | Python |
| Manipulation des données | pandas, NumPy |
| Prétraitement | scikit-learn |
| Analyse de survie | lifelines, scikit-survival |
| Deep Learning | PyTorch, pycox, torchtuples |
| Visualisation | Matplotlib, Seaborn, Altair |
| Application | Streamlit |
| Sérialisation | joblib, PyTorch |
| Tests et qualité | pytest, Ruff |
| Intégration continue | GitHub Actions |
| Gestion de versions | Git, GitHub |

---

## Organisation du projet

Le développement suit un workflow Gitflow manuel.

| Feature | Responsabilité |
|---|---|
| 1 | Chargement, prétraitement et analyse exploratoire |
| 2 | Modèles de référence Cox PH et Random Survival Forest |
| 3 | Modèles neuronaux DeepSurv et Logistic-Hazard |
| 4 | Évaluation, expérimentation, démonstration et rapport final |

Les branches principales sont :

- `main` pour les versions publiées ;
- `develop` pour l'intégration ;
- `feature/*` pour les fonctionnalités ;
- `release/*` pour la stabilisation des versions ;
- `hotfix/*` pour les corrections urgentes.

Consulter les documents suivants pour les procédures de contribution
et de publication :

- [Guide de contribution](CONTRIBUTING.md)
- [Architecture et contrats d'interface](docs/architecture.md)
- [Procédure de release](docs/RELEASE.md)
- [Historique des modifications](CHANGELOG.md)

---

## Licence

Le code source du projet est distribué sous licence
[MIT](LICENSE).
