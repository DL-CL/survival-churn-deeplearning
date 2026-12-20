# Analyse de survie appliquée à la résiliation client

## Comparaison des approches statistiques et des réseaux de neurones

**Mini-projet de fin de module — Deep Learning**

Jeu de données : Telco Customer Churn<br>
Modèles étudiés : Cox PH, Random Survival Forest, DeepSurv et Logistic-Hazard<br>
Environnement expérimental : Python 3.11.9 — CPU

---

## Résumé

La résiliation client (*customer churn*) constitue un enjeu important
pour les entreprises proposant des services par abonnement.
L'analyse de survie permet d'estimer l'évolution du risque de résiliation
au cours du temps tout en tenant compte des observations censurées.

Cette étude compare quatre modèles de survie sur le jeu de données
Telco Customer Churn, composé de 7 043 clients, dont 73,46 % présentent
une observation censurée à droite.

Le protocole expérimental repose sur une validation croisée stratifiée
à cinq plis, suivie d'une évaluation sur un ensemble de test de
1 409 clients. Les performances sont mesurées par le C-index de Harrell,
le score de Brier intégré (IBS) et une erreur de calibration à 24 mois.

DeepSurv obtient le plus faible IBS moyen en validation croisée
(0,0857 ± 0,0035). Sur le jeu de test, il atteint un C-index de 0,8569,
un IBS de 0,0868 et une erreur absolue moyenne de calibration pondérée
de 3,57 points de pourcentage à 24 mois.

Une application Streamlit permet d'explorer les prédictions individuelles,
de comparer les quatre modèles et d'exporter les courbes de survie.

Ces résultats doivent être interprétés dans le contexte d'un jeu de
données transversal et d'un taux de censure élevé.

**Mots-clés** — Analyse de survie, churn, censure à droite, Cox PH,
Random Survival Forest, DeepSurv, Logistic-Hazard, calibration, IPCW.

---

## Sommaire

1. Contexte et problématique
2. Données et analyse exploratoire
3. Préparation des données
4. Modèles de survie
5. Métriques d'évaluation
6. Protocole expérimental
7. Résultats et analyse comparative
8. Application Streamlit
9. Reproductibilité
10. Limites et perspectives
11. Conclusion
12. Références

---

## 1. Contexte et problématique

### 1.1. Motivation

La fidélisation des clients représente un enjeu stratégique pour les
opérateurs de télécommunications.

Une approche de classification binaire permet d'estimer la probabilité
de résiliation selon une cible définie. L'analyse de survie apporte
une dimension temporelle supplémentaire et permet de prendre en compte
les clients dont la date de résiliation demeure inconnue.

Cette approche peut notamment contribuer à :

- identifier les profils associés à un risque élevé de résiliation ;
- estimer la probabilité de maintien à différents horizons ;
- analyser les différences de survie entre segments de clientèle ;
- orienter la réflexion sur les stratégies de fidélisation.

### 1.2. Question de recherche

Dans quelle mesure les modèles de survie fondés sur les réseaux de
neurones améliorent-ils la prédiction de la résiliation client par
rapport aux approches statistiques et aux méthodes d'ensemble ?

L'étude examine trois dimensions complémentaires :

- la capacité à ordonner les clients selon leur risque ;
- la qualité des probabilités de survie estimées au cours du temps ;
- l'accord entre les risques prédits et les risques observés.

### 1.3. Formalisation du problème

Pour chaque client, on considère :

- $T$ : le temps jusqu'à la résiliation ;
- $C$ : le temps de censure ;
- $X$ : le vecteur des caractéristiques du client.

La durée effectivement observée est :

$$
Y = \min(T,C)
$$

L'indicateur d'événement est défini par :

$$
\delta = \mathbb{1}(T \leq C)
$$

Lorsque $\delta = 1$, la résiliation est observée.
Lorsque $\delta = 0$, le client est censuré à droite.

La fonction de survie conditionnelle est :

$$
S(t \mid X) = P(T > t \mid X)
$$

La probabilité cumulée de résiliation à l'horizon $t$ est :

$$
F(t \mid X) = 1 - S(t \mid X)
$$

La durée médiane de survie est définie par :

$$
t_{0.5} = \inf \{ t : S(t \mid X) \leq 0.5 \}
$$

Lorsque ce seuil n'est pas atteint sur la période étudiée,
la médiane est déclarée non atteinte.

---

## 2. Données et analyse exploratoire

### 2.1. Présentation du jeu de données

Le projet utilise le jeu de données
[Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn).

Chaque observation correspond à un client et décrit ses caractéristiques
personnelles, contractuelles, financières et techniques.

| Caractéristique | Valeur |
|---|---:|
| Nombre de clients | 7 043 |
| Nombre de colonnes brutes | 21 |
| Nombre de résiliations observées | 1 869 |
| Nombre de clients censurés | 5 174 |
| Taux de résiliation observée | 26,54 % |
| Taux de censure | 73,46 % |
| Durée minimale observée | 0 mois |
| Durée maximale observée | 72 mois |
| Nombre de variables prédictives après encodage | 21 |

### 2.2. Principales variables

| Variable | Description | Utilisation |
|---|---|---|
| `customerID` | Identifiant du client | Exclu |
| `tenure` | Ancienneté en mois | Durée observée |
| `Churn` | Résiliation observée | Indicateur d'événement |
| `Contract` | Type de contrat | Variable prédictive |
| `MonthlyCharges` | Facturation mensuelle | Variable prédictive |
| `TotalCharges` | Montant cumulé facturé | Exclu des prédicteurs |
| `InternetService` | Type de connexion | Variable prédictive |
| `PaymentMethod` | Moyen de paiement | Variable prédictive |
| `TechSupport` | Assistance technique | Variable prédictive |
| `OnlineSecurity` | Sécurité en ligne | Variable prédictive |
| `SeniorCitizen` | Indicateur de senior | Variable prédictive |

Le jeu de données comprend également des informations relatives aux
services souscrits, à la téléphonie et à la situation personnelle.

### 2.3. Analyse de la censure

Un client encore actif à la fin de sa période d'observation apporte
une information partielle sur sa durée de vie.

Par exemple, un client censuré après 18 mois est connu comme étant
resté abonné pendant cette période. Sa date ultérieure de résiliation
reste inconnue.

Le taux de censure global de 73,46 % justifie l'utilisation de méthodes
adaptées aux données censurées.

La répartition par type de contrat est la suivante.

| Contrat | Clients | Résiliations | Censurés | Taux de censure |
|---|---:|---:|---:|---:|
| Mensuel | 3 875 | 1 655 | 2 220 | 57,29 % |
| Un an | 1 473 | 166 | 1 307 | 88,73 % |
| Deux ans | 1 695 | 48 | 1 647 | 97,17 % |
| **Total** | **7 043** | **1 869** | **5 174** | **73,46 %** |

Ces proportions décrivent les observations disponibles.
Elles ne constituent pas directement des probabilités de survie
à un horizon commun.

### 2.4. Estimation de Kaplan-Meier

L'estimateur non paramétrique de Kaplan-Meier permet d'estimer
la fonction de survie en tenant compte de la censure à droite.

$$
\widehat{S}(t) =
\prod_{t_j \leq t}
\left(1-\frac{d_j}{n_j}\right)
$$

où :

- $t_j$ désigne un instant de résiliation observé ;
- $d_j$ représente le nombre de résiliations à cet instant ;
- $n_j$ représente le nombre de clients encore à risque juste avant cet instant.

![Courbes de Kaplan-Meier par contrat](figures/01_kaplan_meier_contract.png)

*Figure 1 — Survie estimée par type de contrat sur l'ensemble des
7 043 clients. Les zones ombrées représentent les intervalles de
confiance ponctuels à 95 %.*

Les clients associés à un contrat mensuel présentent une diminution
plus rapide de leur probabilité de maintien.

Les contrats annuels et bisannuels sont associés à une survie estimée
plus élevée. Les écarts observés sont particulièrement visibles
aux horizons intermédiaires et longs.

L'interprétation des dernières périodes de suivi exige davantage
de prudence en raison de la diminution du nombre de clients à risque.

Ces observations sont descriptives. Elles ne démontrent pas qu'un
changement de contrat provoquerait une diminution du risque individuel.

Les analyses exploratoires complémentaires, notamment les tests
log-rank et la correction de Bonferroni, sont disponibles dans le
[notebook d'analyse exploratoire](../notebooks/01_eda_telco.ipynb).

---

## 3. Préparation des données

### 3.1. Chargement et nettoyage

La préparation repose sur les modules :

- [`src/data/loader.py`](../src/data/loader.py) ;
- [`src/data/preprocessing.py`](../src/data/preprocessing.py).

Les principales opérations comprennent :

1. La validation du schéma du fichier CSV.
2. Le contrôle des types et des valeurs manquantes.
3. Le traitement des valeurs vides de `TotalCharges`.
4. La suppression de l'identifiant `customerID`.
5. La création des durées et des indicateurs d'événement.
6. L'encodage numérique des variables explicatives.

Les 11 observations présentant une ancienneté nulle sont conservées.
Elles correspondent toutes à des observations censurées.
Aucune résiliation n'est observée au mois zéro.

### 3.2. Prévention des fuites de données

La variable `TotalCharges` est fortement liée à la durée d'abonnement.

Elle peut être approximée par :

$$
\text{TotalCharges} \approx
\text{tenure} \times \text{MonthlyCharges}
$$

Son utilisation comme prédicteur introduirait une information
indirectement liée à la durée cible.

Conformément à la décision du projet relative à l'issue #7,
cette variable est nettoyée pour l'analyse exploratoire puis exclue
des variables utilisées par les modèles.

Les variables `tenure` et `Churn` sont également séparées de la
matrice des prédicteurs.

### 3.3. Encodage et normalisation

Les variables catégorielles sont transformées en indicateurs numériques
selon les modalités définies par le prétraitement.

La matrice finale contient 21 variables prédictives.

Les variables continues sont standardisées selon :

$$
z = \frac{x-\mu_{\text{train}}}{\sigma_{\text{train}}}
$$

Les paramètres de normalisation sont estimés exclusivement sur les
observations utilisées pour l'ajustement du modèle concerné.

Les indicateurs binaires conservent leurs valeurs 0 et 1.

La classe `FittedFeatureScaler` permet de réutiliser les paramètres de
transformation et de vérifier l'ordre des colonnes lors de l'inférence.

### 3.4. Découpage des données

Le découpage principal est stratifié sur l'indicateur de résiliation,
avec une graine aléatoire fixée à 42.

| Ensemble | Clients | Résiliations | Censurés |
|---|---:|---:|---:|
| Entraînement | 5 634 | 1 495 | 4 139 |
| Test | 1 409 | 374 | 1 035 |
| **Total** | **7 043** | **1 869** | **5 174** |

La validation croisée est réalisée uniquement sur les 5 634 clients
de l'ensemble d'entraînement.

La sélection du modèle de la Feature 4 repose exclusivement sur les
résultats de cette validation croisée.

---

## 4. Modèles de survie

Les quatre modèles exposent une interface commune :

- `fit()` pour l'entraînement ;
- `predict_survival()` pour l'estimation de la survie ;
- `predict_risk()` pour le classement des risques.

Cette uniformisation facilite l'évaluation comparative et
l'intégration dans l'application.

### 4.1. Cox Proportional Hazards

Le modèle semi-paramétrique de Cox constitue la référence statistique.

Sa fonction de risque instantané conditionnel est :

$$
h(t \mid X) = h_0(t)\exp(\beta^\top X)
$$

où $h_0(t)$ est le risque de base et $\beta$ représente les coefficients
associés aux variables explicatives.

La survie conditionnelle s'écrit :

$$
S(t \mid X) = S_0(t)^{\exp(\beta^\top X)}
$$

Le modèle repose sur l'hypothèse de proportionnalité des risques.

Son principal avantage réside dans l'interprétation des coefficients
et des rapports de risques.

L'implémentation utilise `lifelines.CoxPHFitter` avec une pénalisation
de 0,1.

### 4.2. Random Survival Forest

Random Survival Forest (RSF) adapte les méthodes de forêts aléatoires
aux données de survie censurées.

Le modèle construit plusieurs arbres de survie à partir
d'échantillons bootstrap et de sous-ensembles de variables.

Dans l'implémentation utilisée, les fonctions de survie individuelles
des arbres sont agrégées pour obtenir la prédiction de la forêt.

$$
\widehat{S}_{RSF}(t \mid X)
=
\frac{1}{B}
\sum_{b=1}^{B}
\widehat{S}_b(t \mid X)
$$

Cette méthode permet de représenter des interactions et des relations
non linéaires sans imposer l'hypothèse de risques proportionnels.

L'implémentation utilise `scikit-survival` avec 100 arbres et
une graine aléatoire fixée à 42.

### 4.3. DeepSurv

DeepSurv étend le modèle de Cox en remplaçant le prédicteur linéaire
par une fonction estimée à l'aide d'un réseau de neurones.

$$
h(t \mid X) = h_0(t)\exp(f_\theta(X))
$$

La fonction $f_\theta$ est représentée par un perceptron multicouche.

Le principe de l'apprentissage repose sur la minimisation de
l'opposé de la log-vraisemblance partielle de Cox.

En l'absence d'ex aequo, cette perte s'écrit :

$$
\mathcal{L}(\theta)
=
-\sum_{i:\delta_i=1}
\left[
f_\theta(X_i)
-
\log\left(
\sum_{j \in R_i}\exp(f_\theta(X_j))
\right)
\right]
$$

où $R_i$ représente l'ensemble des individus encore à risque
à l'instant de l'événement $i$.

Les risques de base sont estimés après l'entraînement afin d'obtenir
les probabilités de survie individuelles.

DeepSurv permet une relation non linéaire entre les caractéristiques
et le log-risque tout en conservant l'hypothèse de proportionnalité
des risques.

### 4.4. Logistic-Hazard

Logistic-Hazard représente le temps sous forme discrète.

Pour chaque intervalle temporel, le réseau estime une probabilité
conditionnelle de résiliation :

$$
h_k(X) =
P(t_{k-1} < T \leq t_k \mid T > t_{k-1}, X)
$$

La probabilité de survie cumulée est obtenue par :

$$
S(t_k \mid X)
=
\prod_{j=1}^{k}(1-h_j(X))
$$

Cette formulation permet de représenter une évolution du risque
dépendante du temps sans imposer la structure proportionnelle
du modèle de Cox.

La discrétisation est réalisée avec `LabTransDiscreteTime`
et 100 points de discrétisation ajustés sur les durées
d'entraînement.

DeepHit demeure une extension optionnelle du projet.
Il n'est pas inclus dans les résultats expérimentaux présentés.

### 4.5. Synthèse des hyperparamètres

| Paramètre | Cox PH | RSF | DeepSurv | Logistic-Hazard |
|---|---|---|---|---|
| Bibliothèque | lifelines | scikit-survival | pycox | pycox |
| Pénalisation | 0,1 | — | — | — |
| Nombre d'arbres | — | 100 | — | — |
| Couches cachées | — | — | 64, 32 | 64, 32 |
| Dropout | — | — | 0,1 | 0,1 |
| Taux d'apprentissage | — | — | 0,001 | 0,001 |
| Taille de batch | — | — | 256 | 256 |
| Époques maximales | — | — | 100 | 100 |
| Patience | — | — | 10 | 10 |
| Discrétisation temporelle | — | — | — | 100 |
| Validation interne | — | — | 15 % | 15 % |

Les implémentations sont disponibles dans
[`baselines.py`](../src/models/baselines.py) et
[`deep_models.py`](../src/models/deep_models.py).

---

## 5. Métriques d'évaluation

### 5.1. C-index de Harrell

Le C-index mesure la capacité d'un modèle à classer correctement
les individus selon leur risque de résiliation.

Pour les paires comparables, il évalue la concordance entre
l'ordre des risques prédits et celui des événements observés.

$$
C =
\frac{N_{\text{concordantes}}
+ 0.5N_{\text{risques égaux}}}
{N_{\text{comparables}}}
$$

Une valeur de 0,5 correspond à un classement aléatoire en moyenne.
Une valeur de 1 correspond à une concordance parfaite.

Le calcul principal utilise les scores de risque natifs des modèles.

| Modèle | Score de risque |
|---|---|
| Cox PH | Risque relatif |
| RSF | Score de mortalité de la forêt |
| DeepSurv | Risque relatif neuronal |
| Logistic-Hazard | Risque cumulé à un horizon de référence |

Pour Logistic-Hazard, l'horizon de référence correspond au
75e percentile des durées utilisées pour son ajustement.

Une analyse complémentaire utilise le score commun
$1-S(24 \mid X)$ pour les quatre modèles.

Le résultat complémentaire est un C-index de Harrell calculé avec
un score de risque à horizon fixe. Il ne correspond pas à une
AUC dépendante du temps.

### 5.2. Score de Brier intégré

Le score de Brier mesure l'erreur quadratique des probabilités
de survie estimées.

En présence de censure à droite, une pondération par l'inverse
de la probabilité de non-censure (IPCW) est utilisée.

L'estimation de la distribution de censure repose sur la méthode
de Kaplan-Meier appliquée aux données d'entraînement de référence.

Le score de Brier intégré est défini sur une fenêtre temporelle
d'évaluation :

$$
IBS =
\frac{1}{t_{\max}-t_{\min}}
\int_{t_{\min}}^{t_{\max}} BS(t)\,dt
$$

L'intégration numérique repose sur la règle des trapèzes.

Un IBS faible indique une meilleure qualité globale des probabilités
de survie. Cette métrique reflète plusieurs propriétés des prédictions,
dont leur calibration et leur capacité de discrimination.

L'implémentation utilise la fonction
`sksurv.metrics.integrated_brier_score` de la bibliothèque
`scikit-survival`.

### 5.3. Calibration à 24 mois

La calibration mesure l'accord entre les probabilités prédites
et les fréquences d'événements estimées.

Pour chaque client, le risque de résiliation à 24 mois est calculé par :

$$
\widehat{p}_i = 1-\widehat{S}(24 \mid X_i)
$$

Les clients sont répartis en groupes selon les quantiles des
risques prédits, avec un maximum de dix groupes et une gestion
des valeurs ex aequo.

Dans chaque groupe $g$, le risque observé est estimé par :

$$
\widehat{o}_g = 1-\widehat{S}_{KM,g}(24)
$$

L'erreur absolue moyenne de calibration pondérée est calculée par :

$$
MAE_{\text{cal}}
=
\frac{\sum_{g=1}^{G}n_g
\left|\overline{p}_g-\widehat{o}_g\right|}
{\sum_{g=1}^{G}n_g}
$$

où $n_g$ est l'effectif du groupe et $\overline{p}_g$
son risque moyen prédit.

Cette mesure dépend de l'horizon choisi et de la constitution
des groupes. Les groupes peuvent différer entre les modèles.

---

## 6. Protocole expérimental

### 6.1. Organisation générale

Le protocole de la Feature 4 suit les étapes suivantes :

1. Chargement et nettoyage des données.
2. Encodage des variables et exclusion de `TotalCharges`.
3. Découpage stratifié entraînement/test en proportions 80/20.
4. Validation croisée à cinq plis sur l'ensemble d'entraînement.
5. Sélection du modèle selon le plus faible IBS moyen.
6. Ajustement final des quatre modèles.
7. Évaluation sur les 1 409 clients du test.
8. Sauvegarde et rechargement des modèles et normaliseurs.
9. Génération des figures et intégration dans Streamlit.

### 6.2. Validation croisée

La validation croisée utilise cinq plis stratifiés selon l'événement,
avec mélange des observations et graine aléatoire fixée à 42.

Les quatre modèles utilisent les mêmes partitions externes.

| Pli | Entraînement de référence | Évaluation | Fenêtre IBS |
|---|---:|---:|---|
| 1 | 4 507 | 1 127 | 2–55 mois |
| 2 | 4 507 | 1 127 | 2–55 mois |
| 3 | 4 507 | 1 127 | 2–56 mois |
| 4 | 4 507 | 1 127 | 2–55 mois |
| 5 | 4 508 | 1 126 | 2–56 mois |

Les paramètres de normalisation sont réestimés dans chaque pli.

Pour les modèles neuronaux, une validation interne stratifiée de
15 % est réservée à l'arrêt anticipé (*early stopping*).

Les observations du pli externe d'évaluation n'interviennent
ni dans la normalisation ni dans l'arrêt anticipé.

### 6.3. Grille temporelle

Une grille commune de 20 instants régulièrement espacés est construite
entre les quantiles 10 % et 75 % des durées d'entraînement de référence.

$$
t_{\min}=Q_{0.10}(Y_{\text{train}})
$$

$$
t_{\max}=Q_{0.75}(Y_{\text{train}})
$$

Pour l'évaluation finale, cette fenêtre s'étend de 2 à 55 mois.

La grille est commune aux quatre modèles pour une partition donnée.
Elle est recalculée dans chaque pli selon les durées disponibles
dans son ensemble d'entraînement.

Les contrôles portent notamment sur le support temporel des données
d'évaluation et sur la positivité de la probabilité estimée de
non-censure.

Pour les quatre modèles, la distribution de censure utilisée par
l'IPCW est estimée sur le même ensemble d'entraînement de référence
au sein de chaque partition.

### 6.4. Ajustement final

| Modèle | Ajustement | Validation interne | Test |
|---|---:|---:|---:|
| Cox PH | 5 634 | — | 1 409 |
| Random Survival Forest | 5 634 | — | 1 409 |
| DeepSurv | 4 788 | 846 | 1 409 |
| Logistic-Hazard | 4 788 | 846 | 1 409 |

Les modèles neuronaux utilisent une partie des données d'entraînement
pour contrôler le surapprentissage.

Cette différence de taille d'ajustement entre les familles de modèles
doit être prise en compte dans l'interprétation des résultats.

---

## 7. Résultats et analyse comparative

### 7.1. Validation croisée à cinq plis

Les résultats sont présentés sous la forme moyenne ± écart-type
des cinq plis.

| Modèle | C-index ↑ | IBS ↓ | MAE calibration à 24 mois ↓ |
|---|---:|---:|---:|
| **DeepSurv** | **0,8622 ± 0,0073** | **0,0857 ± 0,0035** | 0,0321 ± 0,0050 |
| Logistic-Hazard | 0,8533 ± 0,0045 | 0,0879 ± 0,0030 | 0,0417 ± 0,0075 |
| Cox PH | 0,8597 ± 0,0037 | 0,0921 ± 0,0020 | 0,0537 ± 0,0088 |
| Random Survival Forest | 0,8421 ± 0,0059 | 0,0959 ± 0,0028 | **0,0317 ± 0,0087** |

![Performances en validation croisée](figures/04_cross_validation.png)

*Figure 2 — Comparaison du C-index et du score de Brier intégré.
Les points représentent les scores individuels des plis.
Les losanges représentent les moyennes et les barres les écarts-types.*

DeepSurv obtient le plus faible IBS moyen et le meilleur C-index moyen.

Cox PH présente une discrimination proche de celle de DeepSurv
et une variabilité plus faible sur le C-index.

Logistic-Hazard se classe deuxième selon l'IBS moyen.

Random Survival Forest présente la plus faible erreur moyenne de
calibration à 24 mois, malgré des performances inférieures sur les
deux autres métriques principales.

### 7.2. Sélection du modèle

Le critère de sélection retenu avant l'évaluation finale est
la minimisation de l'IBS moyen en validation croisée.

$$
m^* =
\arg\min_m
\frac{1}{5}\sum_{k=1}^{5} IBS_{m,k}
$$

Selon ce critère, **DeepSurv est sélectionné** avec un IBS moyen
de 0,085671.

Cette décision est enregistrée dans `models/selection.json`
avant l'évaluation finale sur le jeu de test.

### 7.3. Résultats sur le jeu de test

Le tableau suivant constitue la comparaison finale des quatre modèles
selon le protocole unifié de la Feature 4.

| Modèle | C-index ↑ | IBS ↓ | MAE calibration à 24 mois ↓ |
|---|---:|---:|---:|
| **DeepSurv** | **0,8569** | **0,0868** | **0,0357** |
| Logistic-Hazard | 0,8539 | 0,0889 | 0,0448 |
| Cox PH | 0,8475 | 0,0965 | 0,0439 |
| Random Survival Forest | 0,8334 | 0,0985 | 0,0360 |

Les symboles ↑ et ↓ indiquent respectivement les métriques à maximiser
et à minimiser.

DeepSurv obtient les meilleures valeurs ponctuelles sur les trois
métriques du jeu de test.

Par rapport à Cox PH, la diminution relative de l'IBS est d'environ 10 %.

La différence entre DeepSurv et Logistic-Hazard reste plus limitée,
avec un écart absolu d'environ 0,0020 sur l'IBS.

Ces écarts constituent des observations expérimentales.
Aucun test de significativité des différences de performance
entre modèles n'a été réalisé.

### 7.4. Analyse complémentaire du C-index

Les scores de risque natifs n'ont pas exactement la même définition
pour les quatre modèles.

Une comparaison complémentaire est réalisée en utilisant comme score
commun le risque cumulé de résiliation à 24 mois.

| Modèle | C-index natif | C-index avec risque à 24 mois |
|---|---:|---:|
| DeepSurv | 0,8569 | 0,8569 |
| Logistic-Hazard | 0,8539 | 0,8515 |
| Cox PH | 0,8475 | 0,8475 |
| Random Survival Forest | 0,8334 | 0,8393 |

Le classement des modèles reste identique sur le jeu de test
selon cette analyse complémentaire.

Pour Cox PH et DeepSurv, le résultat est cohérent avec la structure
proportionnelle des risques, qui conserve l'ordre des risques
à un horizon fixé lorsque la transformation est strictement monotone.

### 7.5. Comparaison des courbes de survie

![Survie moyenne prédite et survie observée](figures/02_survival_comparison.png)

*Figure 3 — Moyenne des probabilités de survie individuelles
des quatre modèles et estimation de Kaplan-Meier sur les 1 409 clients
du test. Les segments relient les 20 instants d'évaluation.*

La survie moyenne prédite par un modèle est calculée par :

$$
\overline{S}(t)=
\frac{1}{n}\sum_{i=1}^{n}\widehat{S}(t \mid X_i)
$$

Les modèles produisent des estimations relativement proches
au début de la période étudiée.

Les différences deviennent plus importantes aux horizons longs.

À 55 mois, les résultats sont les suivants.

| Modèle | Survie moyenne | Écart absolu avec Kaplan-Meier |
|---|---:|---:|
| Kaplan-Meier | 68,13 % | Référence |
| Random Survival Forest | 66,73 % | 1,40 point |
| Cox PH | 58,98 % | 9,15 points |
| DeepSurv | 56,36 % | 11,77 points |
| Logistic-Hazard | 54,06 % | 14,06 points |

À cet horizon, Random Survival Forest fournit la moyenne prédite
la plus proche de l'estimation de Kaplan-Meier.

Les quatre modèles présentent une survie moyenne inférieure
à la référence de Kaplan-Meier à 55 mois.

Cette observation met en évidence une limite des prédictions
aux horizons longs, notamment pour les réseaux de neurones.

La proximité entre deux courbes moyennes ne garantit pas
la précision des probabilités individuelles.

L'IBS évalue les erreurs probabilistes individuelles sur l'ensemble
de la fenêtre temporelle, ce qui explique que son classement puisse
différer de celui obtenu par comparaison des moyennes à un instant donné.

### 7.6. Analyse de la calibration

![Calibration à 24 mois](figures/03_calibration_24m.png)

*Figure 4 — Risques prédits et risques observés à 24 mois.
Chaque point représente un groupe de clients.
La diagonale en pointillés correspond à une calibration parfaite.*

Les points situés au-dessus de la diagonale correspondent à une
sous-estimation du risque de résiliation.

Les points situés en dessous correspondent à une surestimation
du risque.

| Modèle | Erreur moyenne pondérée en points de pourcentage |
|---|---:|
| DeepSurv | 3,57 |
| Random Survival Forest | 3,60 |
| Cox PH | 4,39 |
| Logistic-Hazard | 4,48 |

DeepSurv et Random Survival Forest présentent des erreurs de
calibration très proches à 24 mois.

Certains groupes à risque élevé restent éloignés de la diagonale,
notamment pour les modèles neuronaux.

L'analyse graphique complète donc les résultats numériques en
identifiant les régions de risque dans lesquelles les probabilités
estimées sont moins fiables.

### 7.7. Comparaison avec les résultats préliminaires

Les expériences de la Feature 3 utilisaient une grille de quatre
instants correspondant aux quantiles 10 %, 25 %, 50 % et 75 %
des durées d'entraînement.

La Feature 4 utilise une grille régulière de 20 instants entre
les quantiles 10 % et 75 %, une validation croisée et une gestion
explicite de la normalisation dans les partitions d'entraînement.

Les C-index des deux modèles classiques retrouvent les valeurs
préliminaires à la précision publiée.

Les résultats des modèles neuronaux présentent des différences,
notamment pour DeepSurv.

Le changement de grille peut modifier l'IBS. Les différences de
C-index neuronal peuvent également dépendre des conditions
d'entraînement, de la normalisation et de l'environnement logiciel.

Une attribution précise de chaque différence nécessiterait
des expériences contrôlées supplémentaires.

Les résultats de la présente section constituent la référence
du protocole final.

---

## 8. Application Streamlit

### 8.1. Objectif

L'application interactive permet d'explorer la survie estimée d'un
client en fonction de ses caractéristiques.

Elle est implémentée dans
[`app/streamlit_app.py`](../app/streamlit_app.py).

### 8.2. Fonctionnalités

L'utilisateur peut notamment :

- sélectionner le type de contrat ;
- modifier le montant de la facture mensuelle ;
- choisir la connexion internet et les services associés ;
- renseigner les caractéristiques personnelles du client ;
- sélectionner un modèle principal ;
- ajuster l'horizon de prédiction entre 2 et 55 mois ;
- comparer simultanément les quatre modèles ;
- explorer les courbes à l'aide d'infobulles ;
- exporter les prédictions mensuelles au format CSV.

DeepSurv est proposé par défaut conformément au résultat
de la validation croisée.

### 8.3. Indicateurs affichés

L'application présente trois indicateurs principaux :

- la probabilité cumulée de résiliation à l'horizon choisi ;
- la probabilité de maintien à cet horizon ;
- la durée médiane de survie estimée.

La médiane est calculée sur la grille mensuelle affichée,
jusqu'à 55 mois.

Si la probabilité de survie demeure supérieure à 50 % sur cette
période, l'application affiche « Non atteinte ».

### 8.4. Exemple de simulation

Pour le profil initial de l'application, comprenant notamment
un contrat mensuel, une connexion DSL et une facture mensuelle
de 65 dollars, les résultats à 24 mois sont les suivants.

Les autres caractéristiques conservent les valeurs par défaut
de l'interface.

| Modèle | Résiliation | Maintien | Médiane |
|---|---:|---:|---|
| Cox PH | 41,47 % | 58,53 % | 34 mois |
| Random Survival Forest | 36,13 % | 63,87 % | Non atteinte |
| DeepSurv | 52,21 % | 47,79 % | 22 mois |
| Logistic-Hazard | 65,96 % | 34,04 % | 14 mois |

Cet exemple illustre les différences de prédiction individuelle
entre les modèles.

Le choix du meilleur modèle repose sur les performances mesurées
sur les ensembles d'évaluation, indépendamment de cet exemple.

### 8.5. Interprétation des prédictions

Les durées sont exprimées depuis la souscription.

L'application estime une fonction de survie associée à un profil.
Elle ne fournit pas directement la durée restante d'un abonnement
déjà en cours.

La modification d'une caractéristique dans l'interface permet
d'explorer la sensibilité des prédictions.

Elle ne constitue pas une estimation de l'effet causal d'une
intervention commerciale.

---

## 9. Reproductibilité

### 9.1. Environnement expérimental

| Composant | Version ou configuration |
|---|---|
| Python | 3.11.9 |
| NumPy | 1.26.4 |
| pandas | 2.3.3 |
| scikit-learn | 1.7.2 |
| scikit-survival | 0.26.0 |
| lifelines | 0.30.3 |
| pycox | 0.3.0 |
| PyTorch | 2.16.0 |
| torchtuples | 0.2.2 |
| Streamlit | 1.68.0 |
| Altair | 6.4.0 |
| Matplotlib | 3.11.2 |
| joblib | 1.6.0 |
| Calcul | CPU |
| Threads PyTorch | 4 |
| Graine aléatoire | 42 |

### 9.2. Exécution du pipeline

Après installation des dépendances et activation de l'environnement
virtuel, les commandes suivantes permettent de reproduire les
expériences depuis la racine du dépôt, dans Git Bash ou Bash.

```bash
PYTHONPATH=src python -c "from data.loader import download_telco; print(download_telco())"

PYTHONPATH=src python -m evaluation.experiment --stage cv

PYTHONPATH=src python -m evaluation.experiment --stage holdout

python scripts/generate_figures.py

streamlit run app/streamlit_app.py
```

Ces commandes supposent un répertoire de résultats initialement
vide pour une nouvelle expérience.

La validation croisée doit être terminée avant l'évaluation finale.

Le pipeline expérimental est disponible dans
[`src/evaluation/experiment.py`](../src/evaluation/experiment.py).

### 9.3. Traçabilité des expériences

Les résultats générés localement comprennent notamment :

| Fichier | Contenu |
|---|---|
| `models/metadata.json` | Configuration et empreintes de l'expérience |
| `models/cv/` | Résultats individuels des cinq plis |
| `models/cv_summary.csv` | Moyennes et écarts-types |
| `models/selection.json` | Modèle sélectionné et critère |
| `models/holdout_metrics.csv` | Performances finales |
| `models/calibration.csv` | Groupes de calibration |
| `models/survival_curves.csv` | Courbes moyennes et Kaplan-Meier |
| `models/manifest.json` | Description des artefacts d'inférence |
| `models/artifacts/` | Modèles et normaliseurs sauvegardés |

Empreinte SHA-256 du dataset utilisé :

```text
16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91
```

Les quatre modèles entraînés et leurs normaliseurs ont été rechargés
afin de vérifier la reproduction des métriques de référence.

Les données brutes et les artefacts entraînés sont exclus du dépôt Git.

Les figures sont générées par
[`scripts/generate_figures.py`](../scripts/generate_figures.py)
à partir des résultats expérimentaux enregistrés.

### 9.4. Assurance qualité

La suite de tests couvre notamment :

- le chargement et le prétraitement des données ;
- les interfaces des modèles de survie ;
- les métriques et les cas limites ;
- la validation croisée et la prévention des fuites ;
- la sélection du modèle ;
- la sauvegarde des artefacts ;
- les interactions principales de l'application Streamlit.

Les tests automatisés utilisent des données synthétiques et ne
nécessitent pas le téléchargement du dataset réel.

Les contrôles peuvent être exécutés avec :

```bash
ruff check .
python -m pytest -q
python -m pip check
```

Au cours de la validation locale de la Feature 4, les 251 tests
du projet ont réussi.

### 9.5. Audit de reproductibilité dans un environnement vierge

Un audit complémentaire a été réalisé à partir d'un nouveau clone
local du dépôt Git, au commit `e421690`, afin de vérifier que les
résultats expérimentaux pouvaient être reproduits à partir des
fichiers versionnés.

Un environnement virtuel Python indépendant a été créé et les
dépendances ont été installées à partir de `requirements.txt`.
Le clone ne contenait initialement ni données brutes, ni modèles
entraînés, ni fichiers de résultats du répertoire `models/`.
Les figures scientifiques versionnées ont servi de référence
pour la vérification graphique.

#### Vérification du protocole expérimental

Les opérations suivantes ont été réalisées successivement :

- installation et vérification des dépendances ;
- exécution des 251 tests automatisés avec succès ;
- téléchargement du jeu de données et vérification de son
  empreinte SHA-256 ;
- reproduction du découpage en 5 634 observations d'entraînement
  et 1 409 observations de test ;
- réexécution des 20 entraînements de validation croisée
  correspondant aux quatre modèles et aux cinq plis ;
- réentraînement final des quatre modèles ;
- régénération des modèles sauvegardés et de leurs normaliseurs ;
- régénération des quatre figures scientifiques ;
- vérification de l'application Streamlit avec les modèles
  nouvellement entraînés.

#### Comparaison numérique des résultats

Les résultats numériques ont été comparés à ceux de l'expérience
de référence après alignement des observations et des modèles.

La comparaison utilise `numpy.testing.assert_allclose` avec une
tolérance relative de `1e-10` et une tolérance absolue de `1e-12`.

| Résultats comparés | Écart absolu maximal |
|---|---:|
| Scores des 20 évaluations en validation croisée | 2,43 × 10⁻¹⁷ |
| Synthèse de la validation croisée | 1,73 × 10⁻¹⁸ |
| Métriques finales sur le jeu de test | 0 |
| Courbes moyennes de survie | 2,22 × 10⁻¹⁶ |
| Résultats de calibration | 1,39 × 10⁻¹⁷ |

Tous les écarts observés respectent les tolérances définies.
Les différences résiduelles sont compatibles avec les effets
d'arrondi des calculs en virgule flottante.

DeepSurv a de nouveau été sélectionné avec un IBS moyen de
0,085671 en validation croisée. Les métriques finales sur le jeu
de test ont été reproduites sans écart numérique observé.

#### Vérification des figures et de l'application

Les quatre figures scientifiques ont été régénérées sans
différence détectée par Git par rapport aux fichiers versionnés.

L'application Streamlit a également été exécutée avec les quatre
modèles réentraînés et leurs normaliseurs. Les prédictions du
profil par défaut et le tableau comparatif ont été reproduits
avec succès.

#### Portée et limites de l'audit

Cet audit confirme la reproductibilité numérique locale du
protocole expérimental dans les conditions évaluées.

Les deux expériences ont été réalisées sur la même machine,
avec le même système d'exploitation, la même version de Python
et les mêmes versions des principales bibliothèques.

La reproductibilité sur d'autres architectures matérielles,
systèmes d'exploitation ou versions de dépendances reste
à évaluer.

Cette vérification ne constitue pas non plus une validation
externe des performances prédictives sur une nouvelle population
de clients.

---

## 10. Limites et perspectives

### 10.1. Limites des données

Le dataset Telco Customer Churn est fourni sous la forme d'un
instantané de la clientèle.

L'historique complet des changements de contrat, des services et
des caractéristiques financières n'est pas disponible.

Certaines variables peuvent donc décrire une situation observée
après la souscription.

Cette contrainte limite l'interprétation des performances comme
des prédictions prospectives réalisables dès l'entrée du client.

L'exclusion de `TotalCharges` réduit une source importante de fuite
de la durée, mais elle ne garantit pas que toutes les autres variables
auraient été disponibles au début de l'abonnement.

### 10.2. Censure et horizons temporels

Le taux de censure élevé peut affecter la précision des estimations,
particulièrement aux horizons longs.

Les méthodes utilisées reposent sur des hypothèses concernant
le mécanisme de censure.

L'estimation marginale de la distribution de censure utilisée
pour l'IPCW peut être insuffisante si la censure dépend fortement
des caractéristiques individuelles.

Le C-index de Harrell peut également présenter un biais optimiste
lorsque la proportion de censure est importante.

Ces limites motivent l'utilisation complémentaire de plusieurs
métriques et la restriction de la fenêtre d'évaluation.

### 10.3. Hypothèses des modèles

Cox PH et DeepSurv reposent sur l'hypothèse de proportionnalité
des risques.

La flexibilité du réseau de neurones de DeepSurv concerne la relation
entre les caractéristiques et le risque relatif.

Une vérification approfondie de la proportionnalité des risques
constitue une perspective méthodologique complémentaire.

Logistic-Hazard dépend du choix de la discrétisation temporelle,
tandis que Random Survival Forest dépend notamment des paramètres
de construction des arbres.

### 10.4. Limites de l'évaluation

Le protocole utilise une partition principale et cinq plis de
validation croisée avec une graine fixée.

Les écarts-types décrivent la variabilité observée entre les plis.
Ils ne constituent pas des intervalles de confiance.

Le jeu de test avait déjà été utilisé pour les évaluations
préliminaires des features précédentes.

Bien que la sélection de la Feature 4 repose sur la validation
croisée, une validation externe sur de nouvelles observations
serait nécessaire pour confirmer la généralisation des résultats.

Les performances restent également dépendantes des hyperparamètres
retenus et des conditions d'entraînement des réseaux de neurones.

### 10.5. Perspectives

Plusieurs prolongements peuvent être envisagés :

- évaluer les modèles sur une cohorte indépendante et temporellement ultérieure ;
- comparer le C-index de Harrell au C-index IPCW de Uno ;
- étudier la calibration à plusieurs horizons ;
- estimer l'incertitude des différences de performance par bootstrap apparié ;
- répéter les expériences avec plusieurs graines aléatoires ;
- optimiser les hyperparamètres dans une validation croisée imbriquée ;
- intégrer des variables explicatives dépendantes du temps ;
- évaluer DeepHit comme modèle supplémentaire ;
- étudier l'explicabilité des prédictions individuelles ;
- développer une estimation conditionnelle de la durée restante
  pour les clients déjà actifs.

---

## 11. Conclusion

Cette étude a permis de mettre en place un pipeline complet
d'analyse de survie appliqué à la résiliation client.

Les quatre modèles ont été évalués selon un protocole commun
intégrant la gestion de la censure, la prévention des fuites de
données, la validation croisée et la calibration.

DeepSurv obtient le meilleur IBS moyen en validation croisée
et les meilleures performances ponctuelles sur les trois métriques
principales du jeu de test.

Logistic-Hazard fournit également des résultats compétitifs.
Cox PH conserve une discrimination élevée malgré une structure
plus simple et plus interprétable.

Random Survival Forest présente une calibration compétitive à
24 mois et une meilleure proximité avec la survie moyenne observée
à 55 mois.

Ces résultats soulignent l'intérêt d'une évaluation multidimensionnelle
des modèles de survie.

Dans le cadre expérimental retenu, DeepSurv constitue le modèle
sélectionné pour la démonstration interactive.

Une validation prospective sur des données longitudinales reste
nécessaire avant toute utilisation opérationnelle des prédictions
dans une stratégie de fidélisation.

---

## 12. Références

1. Kaplan, E. L. et Meier, P. (1958).
   *Nonparametric Estimation from Incomplete Observations*.
   Journal of the American Statistical Association, 53(282), 457–481.
   [DOI](https://doi.org/10.1080/01621459.1958.10501452)

2. Cox, D. R. (1972).
   *Regression Models and Life-Tables*.
   Journal of the Royal Statistical Society, Series B, 34(2), 187–220.
   [DOI](https://doi.org/10.1111/j.2517-6161.1972.tb00899.x)

3. Ishwaran, H., Kogalur, U. B., Blackstone, E. H. et Lauer, M. S. (2008).
   *Random Survival Forests*.
   The Annals of Applied Statistics, 2(3), 841–860.
   [Article](https://arxiv.org/abs/0811.1645)

4. Katzman, J. L. et al. (2018).
   *DeepSurv: Personalized Treatment Recommender System Using a Cox
   Proportional Hazards Deep Neural Network*.
   BMC Medical Research Methodology, 18, 24.
   [DOI](https://doi.org/10.1186/s12874-018-0482-1)

5. Kvamme, H. et Borgan, Ø. (2021).
   *Continuous and Discrete-Time Survival Prediction with Neural Networks*.
   Lifetime Data Analysis, 27, 710–736.
   [Article](https://arxiv.org/abs/1910.06724)

6. Graf, E., Schmoor, C., Sauerbrei, W. et Schumacher, M. (1999).
   *Assessment and Comparison of Prognostic Classification Schemes
   for Survival Data*.
   Statistics in Medicine, 18(17–18), 2529–2545.

7. [Documentation de scikit-survival](https://scikit-survival.readthedocs.io/)
8. [Documentation de lifelines](https://lifelines.readthedocs.io/)
9. [Bibliothèque pycox](https://github.com/havakv/pycox)
10. [Telco Customer Churn — Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
