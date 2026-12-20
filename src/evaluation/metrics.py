"""Métriques d'évaluation pour l'analyse de survie (Feature 4)."""

from __future__ import annotations

from numbers import Integral, Real

import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from sksurv.metrics import concordance_index_censored
from sksurv.metrics import integrated_brier_score as sksurv_ibs
from sksurv.nonparametric import CensoringDistributionEstimator
from sksurv.util import Surv


def _numeric_vector(values: np.ndarray, name: str) -> np.ndarray:
    """Valide un vecteur numérique, non vide et fini."""
    array = np.asarray(values)

    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"{name} doit être un vecteur non vide.")

    if array.dtype.kind not in "iuf":
        raise ValueError(f"{name} doit être numérique.")

    array = array.astype(float)

    if not np.isfinite(array).all():
        raise ValueError(f"{name} contient des valeurs non finies.")

    return array


def _validate_outcomes(
    duration: np.ndarray,
    event: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Valide les durées observées et les événements binaires."""
    duration = _numeric_vector(duration, "duration")
    event = np.asarray(event)

    if (duration < 0).any():
        raise ValueError("Les durées doivent être positives ou nulles.")

    if event.ndim != 1 or len(event) != len(duration):
        raise ValueError("duration et event doivent avoir la même longueur.")

    if event.dtype.kind not in "biuf" or not np.isin(event, [0, 1]).all():
        raise ValueError("event doit contenir uniquement 0 ou 1.")

    return duration, event.astype(bool)


def make_time_grid(
    duration_train: np.ndarray,
    n_points: int = 20,
) -> np.ndarray:
    """Construit une grille entre les quantiles 10 % et 75 % du train."""
    duration = _numeric_vector(duration_train, "duration_train")

    if (duration < 0).any():
        raise ValueError("Les durées doivent être positives ou nulles.")

    if (
        isinstance(n_points, bool)
        or not isinstance(n_points, Integral)
        or n_points < 2
    ):
        raise ValueError("n_points doit être un entier supérieur ou égal à 2.")

    lower, upper = np.quantile(duration, [0.10, 0.75])

    if lower >= upper:
        raise ValueError("La fenêtre temporelle est dégénérée.")

    return np.linspace(lower, upper, n_points)


def concordance_index(
    risk: np.ndarray,
    duration: np.ndarray,
    event: np.ndarray,
) -> float:
    """Calcule le C-index de Harrell, avec un risque croissant."""
    duration, event = _validate_outcomes(duration, event)
    risk = _numeric_vector(risk, "risk")

    if len(risk) != len(duration):
        raise ValueError("risk et duration doivent avoir la même longueur.")

    if not event.any():
        raise ValueError("Le C-index nécessite des événements observés.")

    score = float(
        concordance_index_censored(event, duration, risk)[0]
    )

    if not np.isfinite(score):
        raise ValueError("Le C-index ne peut pas être estimé.")

    return score


def integrated_brier_score(
    duration_train: np.ndarray,
    event_train: np.ndarray,
    duration_test: np.ndarray,
    event_test: np.ndarray,
    survival_estimates: np.ndarray,
    times: np.ndarray,
) -> float:
    """Calcule l'IBS avec estimation IPCW de la censure sur le train."""
    d_train, e_train = _validate_outcomes(duration_train, event_train)
    d_test, e_test = _validate_outcomes(duration_test, event_test)
    times = _numeric_vector(times, "times")

    if len(times) < 2 or (np.diff(times) <= 0).any():
        raise ValueError("times doit être strictement croissant, avec au moins 2 points.")

    if times[0] < d_test.min() or times[-1] >= d_test.max():
        raise ValueError("La grille doit appartenir au support temporel du test.")

    if d_test.max() > d_train.max():
        raise ValueError("Le suivi du test dépasse le support du train.")

    estimates = np.asarray(survival_estimates)

    if estimates.dtype.kind not in "iuf":
        raise ValueError("Les probabilités de survie doivent être numériques.")

    estimates = estimates.astype(float)

    if estimates.shape != (len(d_test), len(times)):
        raise ValueError("Dimensions incorrectes des probabilités de survie.")

    if not np.isfinite(estimates).all():
        raise ValueError("Les probabilités de survie doivent être finies.")

    if ((estimates < 0) | (estimates > 1)).any():
        raise ValueError("Les probabilités de survie doivent appartenir à [0, 1].")

    if (np.diff(estimates, axis=1) > 1e-7).any():
        raise ValueError("Les courbes de survie doivent être non croissantes.")

    y_train = Surv.from_arrays(e_train, d_train)
    y_test = Surv.from_arrays(e_test, d_test)

    censoring = CensoringDistributionEstimator().fit(y_train)

    if (censoring.predict_proba(times) <= 0).any():
        raise ValueError("La probabilité de non-censure est nulle sur la grille.")

    relevant_events = d_test[e_test & (d_test <= times[-1])]

    if relevant_events.size:
        if (censoring.predict_proba(relevant_events) <= 0).any():
            raise ValueError("Pondération IPCW non définie pour certains événements.")

    score = float(sksurv_ibs(y_train, y_test, estimates, times))

    if not np.isfinite(score):
        raise ValueError("L'IBS ne peut pas être estimé.")

    return score


def calibration_curve(
    risk: np.ndarray,
    duration: np.ndarray,
    event: np.ndarray,
    n_bins: int = 10,
    *,
    horizon: float,
) -> pd.DataFrame:
    """Compare les risques prédits et observés à un horizon fixé.

    risk contient les probabilités de churn 1 - S(horizon | x).
    Le risque observé est estimé par Kaplan-Meier dans chaque groupe.
    Les groupes de risque sont construits par quantiles.
    """
    duration, event = _validate_outcomes(duration, event)
    risk = _numeric_vector(risk, "risk")

    if len(risk) != len(duration):
        raise ValueError("risk et duration doivent avoir la même longueur.")

    if ((risk < 0) | (risk > 1)).any():
        raise ValueError("risk doit contenir des probabilités dans [0, 1].")

    if (
        isinstance(n_bins, bool)
        or not isinstance(n_bins, Integral)
        or n_bins < 1
    ):
        raise ValueError("n_bins doit être un entier strictement positif.")

    if (
        isinstance(horizon, bool)
        or not isinstance(horizon, Real)
        or not np.isfinite(horizon)
        or horizon <= 0
        or horizon > duration.max()
    ):
        raise ValueError("horizon doit être positif et dans le support observé.")

    if len(np.unique(risk)) == 1 or n_bins == 1:
        groups = np.zeros(len(risk), dtype=int)
    else:
        groups = np.asarray(
            pd.qcut(
                risk,
                q=min(n_bins, len(risk)),
                labels=False,
                duplicates="drop",
            )
        )

    if not np.isfinite(groups).all():
        raise ValueError("Impossible de construire les groupes de calibration.")

    rows = []

    for group in np.unique(groups):
        mask = groups == group

        km = KaplanMeierFitter()
        km.fit(duration[mask], event_observed=event[mask])

        if horizon > duration[mask].max():
            last_survival = float(km.survival_function_.iloc[-1, 0])

            if last_survival > 0:
                raise ValueError(
                    f"Suivi insuffisant dans le groupe {group} "
                    f"pour estimer le risque à {horizon} mois."
                )

        observed = 1.0 - float(km.predict(horizon))

        rows.append({
            "risk_pred": float(risk[mask].mean()),
            "churn_obs": observed,
            "n": int(mask.sum()),
        })

    return pd.DataFrame(
        rows,
        columns=["risk_pred", "churn_obs", "n"],
    ).sort_values("risk_pred").reset_index(drop=True)
