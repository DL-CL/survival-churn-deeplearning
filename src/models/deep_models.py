"""Modèles de survie en deep learning (Feature 3).

Contrat commun (voir ``docs/architecture.md``) :
``fit(X, duration, event)``, ``predict_survival(X, times)``, ``predict_risk(X)``,
plus ``save(path)`` / ``load(path)`` et ``set_seed(seed)``.

Choix d'implémentation :

- **DeepSurv** : ``pycox.models.CoxPH`` + MLP (``torchtuples.practical.MLPVanilla``).
  Les risques de base (Breslow) sont calculés après l'entraînement pour produire
  ``S(t | x)``. ``predict_risk`` renvoie le risque partiel ``exp(beta^T x)``.
- **Logistic-Hazard** : ``pycox.models.LogisticHazard`` avec discrétisation
  ``LabTransDiscreteTime`` ajustée sur les durées d'entraînement. C'est le modèle à
  temps discret retenu pour la Feature 3 ; ``DeepHitModel`` reste un bonus optionnel
  non implémenté.
- **Early stopping** : callback ``torchtuples.callbacks.EarlyStopping`` lorsque
  ``val_data`` est fourni à ``fit``.
- **Reproductibilité** : ``set_seed`` est appelé avant chaque entraînement.
- **Sauvegarde** : un fichier ``.pt`` unique contenant la configuration, le
  ``state_dict`` du réseau et l'état nécessaire aux prédictions (risques de base
  pour DeepSurv, cuts pour Logistic-Hazard).
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torchtuples as tt
from pycox.models import CoxPH, LogisticHazard
from pycox.preprocessing.label_transforms import LabTransDiscreteTime
from torchtuples.practical import MLPVanilla

DEFAULT_SEED = 42
DEFAULT_HIDDEN_LAYERS: tuple[int, ...] = (64, 32)
DEFAULT_DROPOUT = 0.1
DEFAULT_MAX_EPOCHS = 100
DEFAULT_BATCH_SIZE = 256
DEFAULT_PATIENCE = 10
DEFAULT_LEARNING_RATE = 1e-3
DEFAULT_N_TIME_BINS = 100
DEFAULT_RISK_QUANTILE = 0.75


def set_seed(seed: int = DEFAULT_SEED) -> None:
    """Fixe les graines Python, NumPy et PyTorch pour des résultats reproductibles.

    Args:
        seed: Graine entière. Par défaut ``42``.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------------
# Validation des entrées
# ---------------------------------------------------------------------------


def _validate_x(
    X: pd.DataFrame,
    feature_names: list[str] | None = None,
    *,
    allow_single_row: bool = False,
) -> tuple[np.ndarray, list[str]]:
    """Valide ``X`` et renvoie ``(valeurs float32, noms de colonnes)``."""
    if not isinstance(X, pd.DataFrame):
        raise TypeError("'X' doit être un DataFrame pandas.")
    if X.empty:
        raise ValueError("'X' ne doit pas être vide.")

    if feature_names is None:
        if X.shape[1] == 0:
            raise ValueError("'X' doit contenir au moins une feature.")
        if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in X.dtypes):
            raise TypeError("'X' doit contenir uniquement des colonnes numériques.")
        columns = list(X.columns)
        values = X.to_numpy(dtype=np.float32, copy=True)
    else:
        missing = [name for name in feature_names if name not in X.columns]
        if missing:
            raise ValueError(f"Colonnes manquantes dans 'X' : {missing}.")
        columns = list(feature_names)
        values = X.loc[:, columns].to_numpy(dtype=np.float32, copy=True)

    if not np.isfinite(values).all():
        raise ValueError("'X' contient des valeurs non finies.")
    if not allow_single_row and len(values) < 2:
        raise ValueError("Au moins deux observations sont nécessaires pour l'entraînement.")
    return values, columns


def _as_1d_float(values: Any, name: str) -> np.ndarray:
    """Convertit ``values`` en vecteur 1D de flottants finis."""
    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError(f"'{name}' doit être un tableau 1D.")
    try:
        array = array.astype(float)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"'{name}' doit être numérique.") from exc
    if not np.isfinite(array).all():
        raise ValueError(f"'{name}' contient des valeurs non finies.")
    return array


def _as_1d_event(values: Any, n_samples: int) -> np.ndarray:
    """Valide un vecteur d'événements 0/1."""
    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError("'event' doit être un tableau 1D.")
    if len(array) != n_samples:
        raise ValueError("'event' et 'duration' doivent avoir la même longueur.")
    if not np.isin(array, (0, 1)).all():
        raise ValueError("'event' doit contenir uniquement 0/1.")
    event = array.astype(int)
    if event.sum() == 0:
        raise ValueError("'event' doit contenir au moins un événement (1).")
    return event


def _check_fit_inputs(
    X: pd.DataFrame,
    duration: Any,
    event: Any,
    feature_names: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Valide les entrées d'entraînement et les convertit en tableaux NumPy."""
    values, columns = _validate_x(X, feature_names, allow_single_row=False)
    durations = _as_1d_float(duration, "duration")
    if len(durations) != len(values):
        raise ValueError("'duration' et 'X' doivent avoir le même nombre de lignes.")
    if (durations < 0).any():
        raise ValueError("'duration' doit être positive ou nulle.")
    if durations.max() <= 0:
        raise ValueError("'duration' doit contenir au moins une valeur > 0.")
    events = _as_1d_event(event, len(durations))
    return values, durations.astype(np.float32), events.astype(np.float32), columns


def _check_val_data(
    val_data: tuple[pd.DataFrame, Any, Any] | None,
    feature_names: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Valide ``(X_val, duration_val, event_val)`` et aligne les colonnes."""
    if val_data is None:
        return None
    if not isinstance(val_data, (tuple, list)) or len(val_data) != 3:
        raise ValueError(
            "'val_data' doit être un tuple (X_val, duration_val, event_val)."
        )
    X_val, duration_val, event_val = val_data
    X_values, durations, events, _ = _check_fit_inputs(
        X_val,
        duration_val,
        event_val,
        feature_names=feature_names,
    )
    return X_values, durations, events


def _check_predict_inputs(X: pd.DataFrame, feature_names: list[str]) -> np.ndarray:
    """Valide ``X`` pour la prédiction et renvoie les valeurs float32."""
    values, _ = _validate_x(X, feature_names, allow_single_row=True)
    return values


def _check_times(times: Any) -> np.ndarray:
    """Valide une grille de temps croissante, positive et finie."""
    array = np.asarray(times)
    if array.ndim != 1:
        raise ValueError("'times' doit être un tableau 1D.")
    if len(array) == 0:
        raise ValueError("'times' ne doit pas être vide.")
    try:
        array = array.astype(float)
    except (TypeError, ValueError) as exc:
        raise TypeError("'times' doit être numérique.") from exc
    if not np.isfinite(array).all():
        raise ValueError("'times' contient des valeurs non finies.")
    if (array < 0).any():
        raise ValueError("'times' doit être positif ou nul.")
    if np.any(np.diff(array) < 0):
        raise ValueError("'times' doit être trié par ordre croissant.")
    return array


# ---------------------------------------------------------------------------
# Utilitaires de prédiction
# ---------------------------------------------------------------------------


def _step_interpolate(
    grid: np.ndarray,
    values: np.ndarray,
    times: np.ndarray,
) -> np.ndarray:
    """Interpole des courbes de survie par marche d'escalier.

    Args:
        grid: Temps de la grille pycox, croissants.
        values: Valeurs de survie de forme ``(n_grid, n_samples)``.
        times: Temps demandés, croissants.

    Returns:
        Tableau ``(n_samples, len(times))`` dans ``[0, 1]``. Avant le premier
        point de la grille, ``S(t) = 1`` ; après le dernier, la dernière valeur
        est prolongée. ``S(0) = 1`` par convention.
    """
    grid = np.asarray(grid, dtype=float)
    values = np.asarray(values, dtype=float)
    if len(grid) == 0:
        raise ValueError("La grille de survie est vide.")
    if values.shape[0] != len(grid):
        raise ValueError("La grille et les valeurs de survie n'ont pas la même longueur.")

    indices = np.searchsorted(grid, times, side="right") - 1
    known = indices >= 0
    survival = np.ones((values.shape[1], len(times)), dtype=float)
    if known.any():
        survival[:, known] = values[indices[known]].T
    # pycox peut placer une première masse en 0 ; le contrat exige S(0) = 1.
    survival[:, times == 0] = 1.0
    return np.clip(survival, 0.0, 1.0)


def _survival_from_df(survival_df: pd.DataFrame, times: np.ndarray) -> np.ndarray:
    """Convertit un DataFrame pycox ``(temps, échantillons)`` en ``(n, times)``."""
    return _step_interpolate(
        survival_df.index.to_numpy(dtype=float),
        survival_df.to_numpy(dtype=float),
        times,
    )


def _default_risk_horizon(duration: np.ndarray) -> float:
    """Horizon de référence pour ``1 - S(t*)`` (quantile 0,75 des durées)."""
    horizon = float(np.quantile(duration, DEFAULT_RISK_QUANTILE))
    if horizon <= 0:
        horizon = float(np.max(duration))
    if horizon <= 0:
        horizon = 1.0
    return horizon


# ---------------------------------------------------------------------------
# Classe de base
# ---------------------------------------------------------------------------


class _BaseDeepSurvivalModel:
    """Base commune aux modèles deep : validation, graines, sauvegarde."""

    model_type: str = "base"

    def __init__(
        self,
        hidden_layers: tuple[int, ...] = DEFAULT_HIDDEN_LAYERS,
        dropout: float = DEFAULT_DROPOUT,
        seed: int = DEFAULT_SEED,
        max_epochs: int = DEFAULT_MAX_EPOCHS,
        batch_size: int = DEFAULT_BATCH_SIZE,
        early_stopping_patience: int = DEFAULT_PATIENCE,
        learning_rate: float = DEFAULT_LEARNING_RATE,
        verbose: bool = False,
    ) -> None:
        layers = tuple(int(layer) for layer in hidden_layers)
        if not layers or any(layer <= 0 for layer in layers):
            raise ValueError("'hidden_layers' doit contenir des entiers positifs.")
        if not 0 <= dropout < 1:
            raise ValueError("'dropout' doit être dans [0, 1).")
        if max_epochs <= 0:
            raise ValueError("'max_epochs' doit être > 0.")
        if batch_size < 2:
            raise ValueError("'batch_size' doit être >= 2 (batch norm).")
        if early_stopping_patience <= 0:
            raise ValueError("'early_stopping_patience' doit être > 0.")
        if learning_rate <= 0:
            raise ValueError("'learning_rate' doit être > 0.")

        self.hidden_layers = layers
        self.dropout = float(dropout)
        self.seed = int(seed)
        self.max_epochs = int(max_epochs)
        self.batch_size = int(batch_size)
        self.early_stopping_patience = int(early_stopping_patience)
        self.learning_rate = float(learning_rate)
        self.verbose = bool(verbose)

        self.model: CoxPH | LogisticHazard | None = None
        self.feature_names_: list[str] | None = None
        self.duration_train_: np.ndarray | None = None
        self.risk_horizon_: float | None = None

    # -- configuration -----------------------------------------------------

    def _config(self) -> dict[str, Any]:
        """Hyperparamètres nécessaires à la reconstruction du modèle."""
        return {
            "hidden_layers": self.hidden_layers,
            "dropout": self.dropout,
            "seed": self.seed,
            "max_epochs": self.max_epochs,
            "batch_size": self.batch_size,
            "early_stopping_patience": self.early_stopping_patience,
            "learning_rate": self.learning_rate,
            "verbose": self.verbose,
        }

    def _make_net(self, n_features: int, out_features: int, *, output_bias: bool) -> MLPVanilla:
        """Construit le MLP commun aux deux modèles."""
        return MLPVanilla(
            n_features,
            self.hidden_layers,
            out_features,
            batch_norm=True,
            dropout=self.dropout,
            output_bias=output_bias,
        )

    # -- contrat public ----------------------------------------------------

    def fit(
        self,
        X: pd.DataFrame,
        duration: Any,
        event: Any,
        val_data: tuple[pd.DataFrame, Any, Any] | None = None,
    ) -> _BaseDeepSurvivalModel:
        """Ajuste le modèle.

        Args:
            X: Features numériques.
            duration: Durées de survie (positives ou nulles).
            event: Indicateur d'événement (1 = churn observé, 0 = censuré).
            val_data: Optionnel, ``(X_val, duration_val, event_val)`` pour
                l'early stopping.

        Returns:
            ``self``.
        """
        X_values, durations, events, feature_names = _check_fit_inputs(X, duration, event)
        val = _check_val_data(val_data, feature_names)

        set_seed(self.seed)
        self.model = None
        self.feature_names_ = feature_names
        self.duration_train_ = durations.copy()
        self.risk_horizon_ = _default_risk_horizon(durations)
        self._fit(X_values, durations, events, val)
        return self

    def predict_survival(self, X: pd.DataFrame, times: Any) -> np.ndarray:
        """Renvoie ``S(t | x)`` de forme ``(n_samples, len(times))``."""
        raise NotImplementedError

    def predict_risk(self, X: pd.DataFrame) -> np.ndarray:
        """Renvoie un score de risque croissant avec le risque de churn."""
        raise NotImplementedError

    # -- hooks sous-classes ------------------------------------------------

    def _fit(
        self,
        X: np.ndarray,
        duration: np.ndarray,
        event: np.ndarray,
        val_data: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    ) -> None:
        raise NotImplementedError

    def _save_extra(self) -> dict[str, Any]:
        """État spécifique au modèle à sauvegarder."""
        return {}

    def _load_state(self, payload: dict[str, Any]) -> None:
        """Reconstruit le modèle pycox depuis un payload sauvegardé."""
        raise NotImplementedError

    # -- persistance -------------------------------------------------------

    def _require_fitted(self) -> None:
        if self.model is None or self.feature_names_ is None:
            raise RuntimeError("Le modèle doit être entraîné avec fit() avant de prédire.")

    def save(self, path: str | Path) -> None:
        """Sauvegarde le modèle et son état de prédiction dans un fichier ``.pt``."""
        self._require_fitted()
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)

        payload: dict[str, Any] = {
            "model_type": self.model_type,
            "config": self._config(),
            "state_dict": self.model.net.state_dict(),
            "feature_names": list(self.feature_names_ or []),
            "duration_train": self.duration_train_,
            "risk_horizon": self.risk_horizon_,
        }
        payload.update(self._save_extra())
        torch.save(payload, target)

    @classmethod
    def load(cls, path: str | Path) -> _BaseDeepSurvivalModel:
        """Charge un modèle sauvegardé avec :meth:`save`."""
        source = Path(path)
        if not source.is_file():
            raise FileNotFoundError(f"Fichier modèle introuvable : {source}")

        payload = torch.load(source, map_location="cpu", weights_only=False)
        saved_type = payload.get("model_type")
        if saved_type != cls.model_type:
            raise ValueError(
                f"Type de modèle incompatible : {saved_type!r} au lieu de "
                f"{cls.model_type!r}."
            )

        model = cls(**payload["config"])
        model.feature_names_ = list(payload["feature_names"])
        model.duration_train_ = np.asarray(payload["duration_train"], dtype=float)
        model.risk_horizon_ = float(payload["risk_horizon"])
        model._load_state(payload)
        return model


# ---------------------------------------------------------------------------
# DeepSurv
# ---------------------------------------------------------------------------


class DeepSurvModel(_BaseDeepSurvivalModel):
    """DeepSurv : réseau de Cox à risque proportionnel via ``pycox.models.CoxPH``."""

    model_type = "deepsurv"

    def _fit(
        self,
        X: np.ndarray,
        duration: np.ndarray,
        event: np.ndarray,
        val_data: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    ) -> None:
        net = self._make_net(X.shape[1], 1, output_bias=False)
        optimizer = torch.optim.Adam(net.parameters(), lr=self.learning_rate)
        model = CoxPH(net, optimizer)

        callbacks = None
        val_tuple = None
        if val_data is not None:
            X_val, duration_val, event_val = val_data
            callbacks = [
                tt.callbacks.EarlyStopping(patience=self.early_stopping_patience)
            ]
            val_tuple = (X_val, (duration_val, event_val))

        model.fit(
            X,
            (duration, event),
            batch_size=self.batch_size,
            epochs=self.max_epochs,
            callbacks=callbacks,
            verbose=self.verbose,
            val_data=val_tuple,
        )
        # Indispensable pour predict_survival : S(t | x) = exp(-H0(t) * exp(beta^T x)).
        model.compute_baseline_hazards()
        self.model = model

    def predict_survival(self, X: pd.DataFrame, times: Any) -> np.ndarray:
        """Prédit les courbes de survie ``S(t | x)`` sur la grille ``times``."""
        self._require_fitted()
        times_array = _check_times(times)
        X_values = _check_predict_inputs(X, self.feature_names_ or [])
        survival_df = self.model.predict_surv_df(X_values)
        return _survival_from_df(survival_df, times_array)

    def predict_risk(self, X: pd.DataFrame) -> np.ndarray:
        """Risque partiel ``exp(beta^T x)`` (croissant = plus risqué)."""
        self._require_fitted()
        X_values = _check_predict_inputs(X, self.feature_names_ or [])
        log_risk = self.model.predict(
            X_values,
            batch_size=self.batch_size,
            numpy=True,
        )
        log_risk = np.asarray(log_risk, dtype=float).reshape(-1)
        return np.exp(np.clip(log_risk, -50.0, 50.0))

    def _save_extra(self) -> dict[str, Any]:
        baseline = self.model.baseline_hazards_
        return {
            "baseline_times": baseline.index.to_numpy(dtype=float),
            "baseline_values": baseline.to_numpy(dtype=float),
        }

    def _load_state(self, payload: dict[str, Any]) -> None:
        feature_names = self.feature_names_ or []
        net = self._make_net(len(feature_names), 1, output_bias=False)
        net.load_state_dict(payload["state_dict"])
        net.eval()

        optimizer = torch.optim.Adam(net.parameters(), lr=self.learning_rate)
        model = CoxPH(net, optimizer)
        times = np.asarray(payload["baseline_times"], dtype=float)
        values = np.asarray(payload["baseline_values"], dtype=float)
        baseline = pd.Series(values, index=times, name="baseline_hazards")
        model.baseline_hazards_ = baseline
        model.baseline_cumulative_hazards_ = baseline.cumsum().rename(
            "baseline_cumulative_hazards"
        )
        self.model = model


# ---------------------------------------------------------------------------
# Logistic-Hazard
# ---------------------------------------------------------------------------


class LogisticHazardModel(_BaseDeepSurvivalModel):
    """Modèle à temps discret Logistic-Hazard via ``pycox.models.LogisticHazard``."""

    model_type = "logistic_hazard"

    def __init__(
        self,
        hidden_layers: tuple[int, ...] = DEFAULT_HIDDEN_LAYERS,
        dropout: float = DEFAULT_DROPOUT,
        seed: int = DEFAULT_SEED,
        max_epochs: int = DEFAULT_MAX_EPOCHS,
        batch_size: int = DEFAULT_BATCH_SIZE,
        early_stopping_patience: int = DEFAULT_PATIENCE,
        learning_rate: float = DEFAULT_LEARNING_RATE,
        verbose: bool = False,
        n_time_bins: int = DEFAULT_N_TIME_BINS,
    ) -> None:
        super().__init__(
            hidden_layers=hidden_layers,
            dropout=dropout,
            seed=seed,
            max_epochs=max_epochs,
            batch_size=batch_size,
            early_stopping_patience=early_stopping_patience,
            learning_rate=learning_rate,
            verbose=verbose,
        )
        if n_time_bins < 2:
            raise ValueError("'n_time_bins' doit être >= 2.")
        self.n_time_bins = int(n_time_bins)
        self.labtrans_: LabTransDiscreteTime | None = None

    def _config(self) -> dict[str, Any]:
        config = super()._config()
        config["n_time_bins"] = self.n_time_bins
        return config

    def _fit(
        self,
        X: np.ndarray,
        duration: np.ndarray,
        event: np.ndarray,
        val_data: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    ) -> None:
        labtrans = LogisticHazard.label_transform(self.n_time_bins)
        idx_durations, events = labtrans.fit_transform(duration, event)

        net = self._make_net(X.shape[1], labtrans.out_features, output_bias=True)
        optimizer = torch.optim.Adam(net.parameters(), lr=self.learning_rate)
        model = LogisticHazard(net, optimizer, duration_index=labtrans.cuts)

        callbacks = None
        val_tuple = None
        if val_data is not None:
            X_val, duration_val, event_val = val_data
            callbacks = [
                tt.callbacks.EarlyStopping(patience=self.early_stopping_patience)
            ]
            val_tuple = (X_val, labtrans.transform(duration_val, event_val))

        model.fit(
            X,
            (idx_durations, events),
            batch_size=self.batch_size,
            epochs=self.max_epochs,
            callbacks=callbacks,
            verbose=self.verbose,
            val_data=val_tuple,
        )
        self.labtrans_ = labtrans
        self.model = model

    def predict_survival(self, X: pd.DataFrame, times: Any) -> np.ndarray:
        """Prédit ``S(t | x)`` par interpolation de la grille discrète."""
        self._require_fitted()
        times_array = _check_times(times)
        X_values = _check_predict_inputs(X, self.feature_names_ or [])
        survival_df = self.model.predict_surv_df(X_values)
        return _survival_from_df(survival_df, times_array)

    def predict_risk(self, X: pd.DataFrame) -> np.ndarray:
        """Risque cumulé ``1 - S(t*)`` à l'horizon de référence."""
        self._require_fitted()
        if self.risk_horizon_ is None:
            raise RuntimeError("Horizon de risque indisponible ; réentraîner le modèle.")
        X_values = _check_predict_inputs(X, self.feature_names_ or [])
        survival_df = self.model.predict_surv_df(X_values)
        horizon = np.asarray([self.risk_horizon_], dtype=float)
        survival = _survival_from_df(survival_df, horizon)[:, 0]
        return 1.0 - survival

    def _save_extra(self) -> dict[str, Any]:
        if self.labtrans_ is None:
            raise RuntimeError("Transformations de durée indisponibles.")
        return {"cuts": self.labtrans_.cuts}

    def _load_state(self, payload: dict[str, Any]) -> None:
        cuts = np.asarray(payload["cuts"], dtype=float)
        labtrans = LogisticHazard.label_transform(cuts)
        feature_names = self.feature_names_ or []
        net = self._make_net(len(feature_names), labtrans.out_features, output_bias=True)
        net.load_state_dict(payload["state_dict"])
        net.eval()

        optimizer = torch.optim.Adam(net.parameters(), lr=self.learning_rate)
        model = LogisticHazard(net, optimizer, duration_index=labtrans.cuts)
        self.labtrans_ = labtrans
        self.model = model


# ---------------------------------------------------------------------------
# DeepHit (bonus optionnel)
# ---------------------------------------------------------------------------


class DeepHitModel:
    """DeepHit (bonus optionnel) — non implémenté en Feature 3.

    Le modèle à temps discret retenu est :class:`LogisticHazardModel`. Cette
    classe conserve l'interface publique pour une éventuelle implémentation
    ultérieure, mais toutes ses méthodes lèvent ``NotImplementedError``.
    """

    def fit(self, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError("DeepHitModel est optionnel (bonus) et non implémenté.")

    def predict_survival(self, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError("DeepHitModel est optionnel (bonus) et non implémenté.")

    def predict_risk(self, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError("DeepHitModel est optionnel (bonus) et non implémenté.")

    def save(self, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError("DeepHitModel est optionnel (bonus) et non implémenté.")

    @classmethod
    def load(cls, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError("DeepHitModel est optionnel (bonus) et non implémenté.")
