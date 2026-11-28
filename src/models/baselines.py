"""Modèles de survie de référence : Cox PH et Random Survival Forest (Feature 2).

Contrat commun (voir ``docs/architecture.md``) : chaque modèle expose
``fit(X, duration, event)``, ``predict_survival(X, times)`` et ``predict_risk(X)``.
Ces baselines servent de référence pour juger les modèles deep learning (Feature 3).
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from sksurv.ensemble import RandomSurvivalForest
from sksurv.util import Surv

#: Noms de colonnes internes ajoutés pour lifelines (évitent toute collision avec les features).
_DURATION_COL = "__duration__"
_EVENT_COL = "__event__"


# ---------------------------------------------------------------------------
# Validation des entrées (partagée par les deux modèles)
# ---------------------------------------------------------------------------


def _check_fit_inputs(
    X: pd.DataFrame, duration: np.ndarray, event: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Valide les données d'entraînement et renvoie ``(duration, event)`` normalisés.

    Raises:
        TypeError: si ``X`` n'est pas un DataFrame.
        ValueError: si les tailles diffèrent, si ``X`` n'est pas numérique ou contient des
            valeurs manquantes/infinies, si une durée est négative, si ``event`` n'est pas
            dans {0, 1} ou si aucun événement n'est observé.
    """
    if not isinstance(X, pd.DataFrame):
        raise TypeError("X doit être un pandas.DataFrame.")

    duration = np.asarray(duration, dtype=float)
    event = np.asarray(event)

    if duration.ndim != 1 or event.ndim != 1:
        raise ValueError("duration et event doivent être des tableaux à une dimension.")
    if not len(X) == len(duration) == len(event):
        raise ValueError(
            f"X, duration et event doivent avoir la même longueur "
            f"({len(X)}, {len(duration)}, {len(event)})."
        )
    if len(X) == 0 or X.shape[1] == 0:
        raise ValueError("X est vide : il faut au moins une ligne et une colonne.")
    if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in X.dtypes):
        raise ValueError("Les features X doivent être 100 % numériques.")
    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("X contient des valeurs manquantes ou infinies.")
    if not np.isfinite(duration).all() or (duration < 0).any():
        raise ValueError("duration doit être finie et positive ou nulle.")
    if not np.isin(event, (0, 1)).all():
        raise ValueError("event doit contenir uniquement 0 (censuré) ou 1 (churn observé).")

    event = event.astype(int)
    if event.sum() == 0:
        raise ValueError("Aucun événement observé : impossible d'ajuster un modèle de survie.")

    return duration, event


def _prepare_features(X: pd.DataFrame, feature_names: list[str]) -> pd.DataFrame:
    """Vérifie ``X`` à la prédiction et le remet dans l'ordre des colonnes d'entraînement."""
    if not isinstance(X, pd.DataFrame):
        raise TypeError("X doit être un pandas.DataFrame.")

    missing = [col for col in feature_names if col not in X.columns]
    if missing:
        raise ValueError(f"Colonnes manquantes dans X : {missing}")

    out = X[feature_names].reset_index(drop=True).astype(float)
    if not np.isfinite(out.to_numpy()).all():
        raise ValueError("X contient des valeurs manquantes ou infinies.")
    return out


def _check_times(times: np.ndarray) -> np.ndarray:
    """Valide la grille d'instants : 1D, non vide, finie, ≥ 0, croissante (ex æquo permis)."""
    times = np.asarray(times, dtype=float)
    if times.ndim != 1 or times.size == 0:
        raise ValueError("times doit être un tableau à une dimension non vide.")
    if not np.isfinite(times).all() or (times < 0).any():
        raise ValueError("times doit contenir des instants finis et positifs ou nuls.")
    if (np.diff(times) < 0).any():
        raise ValueError("times doit être trié par ordre croissant.")
    return times


def _check_fitted(owner: object) -> None:
    """Lève ``RuntimeError`` si le modèle n'a pas encore été ajusté."""
    if getattr(owner, "model", None) is None:
        raise RuntimeError("Le modèle n'est pas ajusté : appelez fit() d'abord.")


# ---------------------------------------------------------------------------
# Cox PH
# ---------------------------------------------------------------------------


class CoxPHModel:
    """Cox à risques proportionnels (lifelines), baseline statistique classique.

    Attributes:
        penalizer: force de la régularisation L2 (ridge) de lifelines.
        model: modèle lifelines sous-jacent (``None`` avant ``fit``).
        feature_names_: noms des colonnes vues à l'entraînement (``None`` avant ``fit``).
        used_features_: colonnes réellement utilisées par Cox (``None`` avant ``fit``).
            Les colonnes constantes sont ignorées : leur variance nulle fait échouer
            lifelines (division par zéro lors de la normalisation interne).
    """

    def __init__(self, penalizer: float = 0.1) -> None:
        """Initialise le modèle.

        Args:
            penalizer: force de la régularisation L2 de lifelines.
        """
        self.penalizer = penalizer
        self.model = None
        self.feature_names_: list[str] | None = None
        self.used_features_: list[str] | None = None

    def fit(self, X: pd.DataFrame, duration: np.ndarray, event: np.ndarray) -> CoxPHModel:
        """Ajuste le modèle sur les données d'entraînement.

        Args:
            X: features d'entraînement (numériques).
            duration: durées observées (mois).
            event: événements (1 = churn observé, 0 = censuré).

        Returns:
            Le modèle ajusté (``self``).
        """
        duration, event = _check_fit_inputs(X, duration, event)

        used = [col for col in X.columns if X[col].nunique() > 1]
        if not used:
            raise ValueError("Toutes les colonnes de X sont constantes : ajustement impossible.")

        data = X[used].reset_index(drop=True).astype(float)
        data[_DURATION_COL] = duration
        data[_EVENT_COL] = event

        model = CoxPHFitter(penalizer=self.penalizer)
        model.fit(data, duration_col=_DURATION_COL, event_col=_EVENT_COL)

        self.model = model
        self.feature_names_ = list(X.columns)
        self.used_features_ = used
        return self

    def predict_survival(self, X: pd.DataFrame, times: np.ndarray) -> np.ndarray:
        """Prédit la fonction de survie ``S(t | x)`` aux instants ``times``.

        Calcule ``S(t | x) = exp(-H0(t) · exp(β·x))`` où ``H0`` est le risque cumulé de
        base de lifelines, interpolé **en escalier** (``H0 = 0`` avant le premier événement,
        donc ``S = 1``). lifelines renvoie sinon la valeur du premier événement pour les
        instants qui le précèdent, ce qui donnerait ``S(0) < 1``.

        Args:
            X: features (n échantillons).
            times: instants d'évaluation (mois), triés par ordre croissant.

        Returns:
            Tableau ``(n, len(times))`` avec ``S(t)`` ∈ [0, 1].
        """
        _check_fitted(self)
        times = _check_times(times)

        baseline = self.model.baseline_cumulative_hazard_
        grid = baseline.index.to_numpy(dtype=float)
        cumulative = baseline.iloc[:, 0].to_numpy(dtype=float)

        # Dernier instant de la grille ≤ t ; avant le premier événement, H0 = 0.
        idx = np.searchsorted(grid, times, side="right") - 1
        baseline_at_times = np.where(idx >= 0, cumulative[np.maximum(idx, 0)], 0.0)

        partial_hazard = self.predict_risk(X)
        survival = np.exp(-np.outer(partial_hazard, baseline_at_times))
        return np.clip(survival, 0.0, 1.0)

    def predict_risk(self, X: pd.DataFrame) -> np.ndarray:
        """Prédit un score de risque par échantillon (croissant = plus risqué).

        Le score est le risque partiel ``exp(β·x)`` de Cox.

        Args:
            X: features (n échantillons).

        Returns:
            Tableau ``(n,)`` de scores de risque.
        """
        _check_fitted(self)
        risk = self.model.predict_partial_hazard(self._features(X))
        return np.asarray(risk, dtype=float).ravel()

    def _features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Valide ``X`` et ne garde que les colonnes utilisées à l'entraînement, dans l'ordre."""
        return _prepare_features(X, self.feature_names_)[self.used_features_]


# ---------------------------------------------------------------------------
# Random Survival Forest
# ---------------------------------------------------------------------------


class RandomForestSurvival:
    """Random Survival Forest (scikit-survival), baseline non paramétrique.

    Attributes:
        n_estimators: nombre d'arbres de la forêt.
        random_state: graine aléatoire (reproductibilité).
        model: modèle scikit-survival sous-jacent (``None`` avant ``fit``).
        feature_names_: noms des colonnes vues à l'entraînement (``None`` avant ``fit``).
    """

    def __init__(self, n_estimators: int = 100, random_state: int = 42) -> None:
        """Initialise le modèle.

        Args:
            n_estimators: nombre d'arbres.
            random_state: graine aléatoire.
        """
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.model = None
        self.feature_names_: list[str] | None = None

    def fit(
        self, X: pd.DataFrame, duration: np.ndarray, event: np.ndarray
    ) -> RandomForestSurvival:
        """Ajuste la forêt sur les données d'entraînement.

        Args:
            X: features d'entraînement (numériques).
            duration: durées observées (mois).
            event: événements (1 = churn observé, 0 = censuré).

        Returns:
            Le modèle ajusté (``self``).
        """
        duration, event = _check_fit_inputs(X, duration, event)

        y = Surv.from_arrays(event=event.astype(bool), time=duration)
        model = RandomSurvivalForest(
            n_estimators=self.n_estimators,
            random_state=self.random_state,
            n_jobs=-1,
        )
        model.fit(X.to_numpy(dtype=float), y)

        self.model = model
        self.feature_names_ = list(X.columns)
        return self

    def predict_survival(self, X: pd.DataFrame, times: np.ndarray) -> np.ndarray:
        """Prédit la fonction de survie ``S(t | x)`` aux instants ``times``.

        Les courbes de la forêt sont des fonctions en escalier définies aux instants
        d'événements d'entraînement ; on les interpole sur la grille ``times`` :
        ``S = 1`` avant le premier instant, dernière valeur connue après le dernier.

        Args:
            X: features (n échantillons).
            times: instants d'évaluation (mois), triés par ordre croissant.

        Returns:
            Tableau ``(n, len(times))`` avec ``S(t)`` ∈ [0, 1].
        """
        _check_fitted(self)
        times = _check_times(times)
        features = _prepare_features(X, self.feature_names_)

        # (n, n_instants_uniques) : survie aux instants d'entraînement de la forêt.
        curves = self.model.predict_survival_function(
            features.to_numpy(dtype=float), return_array=True
        )
        grid = np.asarray(self.model.unique_times_, dtype=float)

        # Interpolation en escalier : dernier instant de la grille ≤ t.
        idx = np.searchsorted(grid, times, side="right") - 1
        known = idx >= 0

        survival = np.ones((len(features), len(times)), dtype=float)
        survival[:, known] = curves[:, idx[known]]
        return np.clip(survival, 0.0, 1.0)

    def predict_risk(self, X: pd.DataFrame) -> np.ndarray:
        """Prédit un score de risque par échantillon (croissant = plus risqué).

        Le score est la mortalité attendue de scikit-survival (somme du risque cumulé).

        Args:
            X: features (n échantillons).

        Returns:
            Tableau ``(n,)`` de scores de risque.
        """
        _check_fitted(self)
        features = _prepare_features(X, self.feature_names_)
        risk = self.model.predict(features.to_numpy(dtype=float))
        return np.asarray(risk, dtype=float).ravel()


# ---------------------------------------------------------------------------
# Sauvegarde / chargement
# ---------------------------------------------------------------------------


def save_model(model: object, path: Path | str) -> None:
    """Sauvegarde un modèle ajusté sur disque (joblib), dossier ``models/`` (git-ignoré).

    Args:
        model: instance ajustée du modèle.
        path: chemin de sortie (les dossiers parents sont créés si besoin).

    Raises:
        ValueError: si le modèle n'a pas encore été ajusté.
    """
    if getattr(model, "model", True) is None:
        raise ValueError("Le modèle n'est pas ajusté : rien à sauvegarder.")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_model(path: Path | str) -> object:
    """Recharge un modèle sauvegardé avec :func:`save_model`.

    Ne chargez que des fichiers de confiance : joblib s'appuie sur pickle, qui peut
    exécuter du code arbitraire à la lecture.

    Args:
        path: chemin du modèle sauvegardé.

    Returns:
        L'instance rechargée.

    Raises:
        FileNotFoundError: si le fichier est absent.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Modèle introuvable : {path}")
    return joblib.load(path)
