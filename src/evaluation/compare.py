"""Évaluation comparative des modèles de survie (Feature 4)."""

from __future__ import annotations

import logging
from collections.abc import Callable
from numbers import Integral, Real

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from data.preprocessing import FittedFeatureScaler
from evaluation.metrics import (
    _validate_outcomes,
    calibration_curve,
    concordance_index,
    integrated_brier_score,
    make_time_grid,
)


def evaluate_model(
    model: object,
    X_test: pd.DataFrame,
    duration_test: np.ndarray,
    event_test: np.ndarray,
    times: np.ndarray,
    *,
    duration_train: np.ndarray,
    event_train: np.ndarray,
    calibration_horizon: float = 24.0,
) -> dict[str, float]:
    """Évalue un modèle ajusté sans le réentraîner.

    Les données d'entraînement servent uniquement à l'estimation IPCW.
    La calibration utilise le risque prédit à un horizon commun.
    """
    if not isinstance(X_test, pd.DataFrame) or X_test.empty:
        raise ValueError("X_test doit être un DataFrame non vide.")

    times = np.asarray(times, dtype=float)

    if (
        times.ndim != 1
        or len(times) < 2
        or not np.isfinite(times).all()
        or (times < 0).any()
        or (np.diff(times) <= 0).any()
    ):
        raise ValueError("La grille temporelle doit être finie et strictement croissante.")

    if (
        isinstance(calibration_horizon, bool)
        or not isinstance(calibration_horizon, Real)
        or not np.isfinite(calibration_horizon)
        or calibration_horizon <= 0
        or not times[0] <= calibration_horizon <= times[-1]
    ):
        raise ValueError("L'horizon de calibration doit appartenir à la grille.")

    native_risk = model.predict_risk(X_test)

    # Prédire une seule fois sur la grille incluant l'horizon de calibration.
    prediction_times = np.unique(np.append(times, calibration_horizon))

    survival = np.asarray(
        model.predict_survival(X_test, prediction_times),
        dtype=float,
    )

    expected_shape = (len(X_test), len(prediction_times))

    if survival.shape != expected_shape:
        raise ValueError(
            f"Dimensions de survie incorrectes : {survival.shape}, "
            f"attendu {expected_shape}."
        )

    if not np.isfinite(survival).all():
        raise ValueError("Les probabilités de survie doivent être finies.")

    if ((survival < 0) | (survival > 1)).any():
        raise ValueError("Les probabilités de survie doivent appartenir à [0, 1].")

    if (np.diff(survival, axis=1) > 1e-7).any():
        raise ValueError("Les courbes de survie doivent être non croissantes.")

    grid_indices = np.searchsorted(prediction_times, times)
    horizon_index = np.searchsorted(prediction_times, calibration_horizon)

    horizon_risk = 1.0 - survival[:, horizon_index]

    c_index = concordance_index(
        native_risk, duration_test, event_test
    )

    ibs = integrated_brier_score(
        duration_train,
        event_train,
        duration_test,
        event_test,
        survival[:, grid_indices],
        times,
    )

    calibration = calibration_curve(
        horizon_risk,
        duration_test,
        event_test,
        horizon=calibration_horizon,
    )

    calibration_mae = float(
        np.average(
            np.abs(calibration["risk_pred"] - calibration["churn_obs"]),
            weights=calibration["n"],
        )
    )

    return {
        "c_index": c_index,
        "ibs": ibs,
        "calibration_mae": calibration_mae,
        "c_index_at_horizon": concordance_index(
            horizon_risk, duration_test, event_test
        ),
    }


def compare_models(
    results: dict[str, dict[str, float]],
) -> pd.DataFrame:
    """Assemble un tableau comparatif, trié par C-index décroissant."""
    if not results:
        raise ValueError("Aucun résultat de modèle fourni.")

    expected_metrics = set(next(iter(results.values())))

    if "c_index" not in expected_metrics:
        raise ValueError("La métrique c_index est obligatoire.")

    for name, metrics in results.items():
        if set(metrics) != expected_metrics:
            raise ValueError(
                f"Les métriques du modèle {name} ne sont pas homogènes."
            )

        for value in metrics.values():
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not np.isfinite(value)
            ):
                raise ValueError(f"Métrique invalide pour {name}.")

    table = pd.DataFrame.from_dict(results, orient="index")
    table.index.name = "model"

    return table.sort_index().sort_values(
        "c_index",
        ascending=False,
        kind="stable",
    )


def fit_model(
    model: object,
    X_train: pd.DataFrame,
    duration_train: np.ndarray,
    event_train: np.ndarray,
    *,
    validation_fraction: float = 0.0,
    seed: int = 42,
) -> FittedFeatureScaler:
    """Entraîne un modèle sur des features encodées mais non normalisées.

    Une validation interne optionnelle est réservée avant toute normalisation.
    Le normaliseur retourné correspond exactement au modèle ajusté.
    """
    duration, event = _validate_outcomes(duration_train, event_train)

    if not isinstance(X_train, pd.DataFrame) or len(X_train) != len(duration):
        raise ValueError("Les features et les cibles doivent être alignées.")

    if {"customerID", "TotalCharges", "tenure", "Churn"} & set(X_train.columns):
        raise ValueError("Les features contiennent des variables interdites.")

    if (
        isinstance(validation_fraction, bool)
        or not isinstance(validation_fraction, Real)
        or not np.isfinite(validation_fraction)
        or not 0 <= validation_fraction < 1
    ):
        raise ValueError("validation_fraction doit appartenir à [0, 1).")

    event = event.astype(int)

    if validation_fraction == 0:
        scaler = FittedFeatureScaler.fit(X_train)
        model.fit(scaler.transform(X_train), duration, event)

        return scaler

    X_fit, X_val, d_fit, d_val, e_fit, e_val = train_test_split(
        X_train,
        duration,
        event,
        test_size=validation_fraction,
        random_state=seed,
        stratify=event,
    )

    scaler = FittedFeatureScaler.fit(X_fit)

    model.fit(
        scaler.transform(X_fit),
        d_fit,
        e_fit,
        val_data=(scaler.transform(X_val), d_val, e_val),
    )

    return scaler


def cross_validate_survival(
    model_factory: Callable[[], object],
    X: pd.DataFrame,
    duration: np.ndarray,
    event: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
    *,
    validation_fraction: float = 0.0,
    calibration_horizon: float = 24.0,
    n_points: int = 20,
) -> pd.DataFrame:
    """Validation croisée stratifiée sur les données non normalisées.

    X doit appartenir au train du holdout final. Chaque fold dispose
    d'un nouveau modèle et de son propre normaliseur.
    """
    duration, event = _validate_outcomes(duration, event)

    if not isinstance(X, pd.DataFrame) or len(X) != len(duration):
        raise ValueError("Les features et les cibles doivent être alignées.")

    if (
        isinstance(n_splits, bool)
        or not isinstance(n_splits, Integral)
        or n_splits < 2
    ):
        raise ValueError("n_splits doit être un entier supérieur ou égal à 2.")

    if not event.any():
        raise ValueError("La validation croisée nécessite des événements observés.")

    _, counts = np.unique(event, return_counts=True)

    if counts.min() < n_splits:
        raise ValueError("Effectif insuffisant pour la stratification des folds.")

    splitter = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=seed,
    )

    logger = logging.getLogger(__name__)
    rows = []

    for fold, (train_idx, eval_idx) in enumerate(
        splitter.split(X, event),
        start=1,
    ):
        logger.info("Validation croisée : fold %d/%d", fold, n_splits)

        X_train = X.iloc[train_idx]
        X_eval = X.iloc[eval_idx]

        d_train, e_train = duration[train_idx], event[train_idx]
        d_eval, e_eval = duration[eval_idx], event[eval_idx]

        times = make_time_grid(d_train, n_points=n_points)

        model = model_factory()

        scaler = fit_model(
            model,
            X_train,
            d_train,
            e_train,
            validation_fraction=validation_fraction,
            seed=seed,
        )

        metrics = evaluate_model(
            model,
            scaler.transform(X_eval),
            d_eval,
            e_eval,
            times,
            duration_train=d_train,
            event_train=e_train,
            calibration_horizon=calibration_horizon,
        )

        rows.append({
            "fold": fold,
            **metrics,
            "time_min": float(times[0]),
            "time_max": float(times[-1]),
            "n_reference_train": len(train_idx),
            "n_eval": len(eval_idx),
        })

    return pd.DataFrame(rows)
