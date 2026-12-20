"""Tests de l'évaluation comparative des modèles de survie."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedKFold

from evaluation.compare import (
    compare_models,
    cross_validate_survival,
    evaluate_model,
    fit_model,
)


class PerfectModel:
    """Modèle factice aux prédictions connues, réservé aux tests."""

    def __init__(self, duration: np.ndarray) -> None:
        self.duration = duration
        self.survival_calls = 0
        self.prediction_times = None

    def fit(self, *args: object) -> None:
        raise AssertionError("evaluate_model ne doit pas réentraîner le modèle.")

    def predict_risk(self, X: pd.DataFrame) -> np.ndarray:
        return -self.duration

    def predict_survival(
        self, X: pd.DataFrame, times: np.ndarray
    ) -> np.ndarray:
        self.survival_calls += 1
        self.prediction_times = times
        return (self.duration[:, None] > times).astype(float)


class ConstantModel(PerfectModel):
    """Modèle factice avec une probabilité de survie constante."""

    def predict_survival(
        self, X: pd.DataFrame, times: np.ndarray
    ) -> np.ndarray:
        return np.full((len(X), len(times)), 0.8)


class InvalidModel(PerfectModel):
    """Modèle factice renvoyant une matrice invalide."""

    def __init__(
        self, duration: np.ndarray, survival: np.ndarray
    ) -> None:
        super().__init__(duration)
        self.survival = survival

    def predict_survival(
        self, X: pd.DataFrame, times: np.ndarray
    ) -> np.ndarray:
        return self.survival


def test_evaluate_model_reference() -> None:
    X = pd.DataFrame({"feature": [0.1, 0.2, 0.3]})
    duration = np.array([1.0, 3.0, 5.0])
    event = np.ones(3, dtype=int)
    model = PerfectModel(duration)

    result = evaluate_model(
        model,
        X,
        duration,
        event,
        np.array([1.0, 2.0, 4.0]),
        duration_train=duration,
        event_train=event,
        calibration_horizon=2.5,
    )

    assert result["c_index"] == pytest.approx(1.0)
    assert result["ibs"] == pytest.approx(0.0)
    assert result["calibration_mae"] == pytest.approx(0.0)
    assert result["c_index_at_horizon"] == pytest.approx(5 / 6)

    assert model.survival_calls == 1
    assert np.array_equal(
        model.prediction_times,
        np.array([1.0, 2.0, 2.5, 4.0]),
    )


def test_evaluate_model_ipcw_reference() -> None:
    X = pd.DataFrame({"feature": np.arange(5)})
    duration = np.array([1.0, 2.0, 4.0, 6.0, 8.0])

    result = evaluate_model(
        ConstantModel(duration),
        X,
        duration,
        np.ones(5, dtype=int),
        np.array([1.0, 3.0, 5.0]),
        duration_train=duration,
        event_train=np.array([1, 0, 1, 1, 1]),
        calibration_horizon=3,
    )

    assert result["c_index"] == pytest.approx(1.0)
    assert result["ibs"] == pytest.approx(0.328)
    assert result["calibration_mae"] == pytest.approx(0.2)
    assert result["c_index_at_horizon"] == pytest.approx(0.5)


@pytest.mark.parametrize(
    "survival",
    [
        np.zeros((2, 3)),
        np.full((3, 3), np.nan),
        np.full((3, 3), 1.1),
        np.full((3, 3), -0.1),
        np.tile([0.2, 0.4, 0.8], (3, 1)),
    ],
)
def test_evaluate_model_rejects_invalid_survival(
    survival: np.ndarray,
) -> None:
    X = pd.DataFrame({"feature": [0.1, 0.2, 0.3]})
    duration = np.array([1.0, 3.0, 5.0])
    event = np.ones(3, dtype=int)

    with pytest.raises(ValueError):
        evaluate_model(
            InvalidModel(duration, survival),
            X,
            duration,
            event,
            np.array([1.0, 2.0, 4.0]),
            duration_train=duration,
            event_train=event,
            calibration_horizon=2,
        )


@pytest.mark.parametrize("horizon", [0, 0.5, 5, np.nan])
def test_evaluate_model_rejects_invalid_horizon(
    horizon: float,
) -> None:
    X = pd.DataFrame({"feature": [0.1, 0.2, 0.3]})
    duration = np.array([1.0, 3.0, 5.0])
    event = np.ones(3, dtype=int)

    with pytest.raises(ValueError):
        evaluate_model(
            PerfectModel(duration),
            X,
            duration,
            event,
            np.array([1.0, 2.0, 4.0]),
            duration_train=duration,
            event_train=event,
            calibration_horizon=horizon,
        )


def test_compare_models_sorting() -> None:
    results = {
        "cox": {"c_index": 0.8, "ibs": 0.12},
        "rsf": {"c_index": 0.7, "ibs": 0.15},
        "deepsurv": {"c_index": 0.85, "ibs": 0.10},
        "logistic_hazard": {"c_index": 0.9, "ibs": 0.09},
    }

    table = compare_models(results)

    assert table.shape == (4, 2)
    assert table.index.name == "model"
    assert table.index.tolist() == [
        "logistic_hazard", "deepsurv", "cox", "rsf"
    ]
    assert table.loc["cox", "ibs"] == pytest.approx(0.12)


def test_compare_models_deterministic_ties() -> None:
    table = compare_models({
        "z": {"c_index": 0.8},
        "a": {"c_index": 0.8},
    })

    assert table.index.tolist() == ["a", "z"]


@pytest.mark.parametrize(
    "results",
    [
        {},
        {"cox": {"ibs": 0.1}},
        {"cox": {"c_index": np.nan}},
        {"cox": {"c_index": np.inf}},
        {
            "cox": {"c_index": 0.8, "ibs": 0.1},
            "rsf": {"c_index": 0.9},
        },
    ],
)
def test_compare_models_rejects_invalid_results(
    results: dict[str, dict[str, float]],
) -> None:
    with pytest.raises(ValueError):
        compare_models(results)


class TrackingModel:
    """Modèle factice enregistrant les données réellement utilisées."""

    def __init__(self) -> None:
        self.X_fit = None
        self.X_val = None
        self.X_eval = None
        self.duration_fit = None
        self.event_fit = None

    def fit(
        self,
        X: pd.DataFrame,
        duration: np.ndarray,
        event: np.ndarray,
        val_data=None,
    ) -> TrackingModel:
        self.X_fit = X.copy()
        self.duration_fit = duration.copy()
        self.event_fit = event.copy()

        if val_data is not None:
            self.X_val = val_data[0].copy()

        return self

    def predict_risk(self, X: pd.DataFrame) -> np.ndarray:
        self.X_eval = X.copy()
        return np.zeros(len(X))

    def predict_survival(
        self, X: pd.DataFrame, times: np.ndarray
    ) -> np.ndarray:
        return np.full((len(X), len(times)), 0.8)


def make_cv_data() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Jeu synthétique garantissant un support temporel dans chaque fold."""
    n = 300
    X = pd.DataFrame({
        "charge": np.arange(n, dtype=float) ** 2,
        "flag": np.arange(n) % 2,
    })

    event = np.tile([1, 0, 1], 100)
    duration = np.empty(n)

    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for _, eval_idx in splitter.split(X, event):
        duration[eval_idx] = np.resize(
            np.arange(1.0, 11.0), len(eval_idx)
        )

    return X, duration, event


@pytest.mark.parametrize("validation_fraction", [0.0, 0.15])
def test_cross_validation_no_leakage(validation_fraction: float) -> None:
    X, duration, event = make_cv_data()
    models = []

    def factory() -> TrackingModel:
        model = TrackingModel()
        models.append(model)
        return model

    result = cross_validate_survival(
        factory,
        X,
        duration,
        event,
        validation_fraction=validation_fraction,
        calibration_horizon=4,
    )

    assert result["fold"].tolist() == [1, 2, 3, 4, 5]
    assert len(models) == 5
    assert len({id(model) for model in models}) == 5
    assert result["c_index"].tolist() == pytest.approx([0.5] * 5)

    evaluation_indices = []

    for model in models:
        fit_idx = set(model.X_fit.index)
        eval_idx = set(model.X_eval.index)

        assert fit_idx.isdisjoint(eval_idx)

        evaluation_indices.extend(model.X_eval.index.tolist())

        assert model.X_fit["charge"].mean() == pytest.approx(
            0.0, abs=1e-10
        )
        assert model.X_fit["charge"].std(ddof=0) == pytest.approx(1.0)

        raw_fit = X.loc[model.X_fit.index, "charge"]
        mean = raw_fit.mean()
        std = raw_fit.std(ddof=0)

        expected_eval = (
            X.loc[model.X_eval.index, "charge"] - mean
        ) / std

        np.testing.assert_allclose(
            model.X_eval["charge"],
            expected_eval,
        )

        assert np.array_equal(
            model.duration_fit, duration[model.X_fit.index]
        )
        assert np.array_equal(
            model.event_fit, event[model.X_fit.index]
        )

        if validation_fraction > 0:
            assert model.X_val is not None

            val_idx = set(model.X_val.index)

            assert fit_idx.isdisjoint(val_idx)
            assert eval_idx.isdisjoint(val_idx)
            assert len(fit_idx | val_idx | eval_idx) == len(X)

            expected_val = (
                X.loc[model.X_val.index, "charge"] - mean
            ) / std

            np.testing.assert_allclose(
                model.X_val["charge"],
                expected_val,
            )
        else:
            assert model.X_val is None
            assert len(fit_idx | eval_idx) == len(X)

    assert sorted(evaluation_indices) == sorted(X.index.tolist())


def test_cross_validation_reproducibility() -> None:
    X, duration, event = make_cv_data()

    first = cross_validate_survival(
        TrackingModel, X, duration, event, calibration_horizon=4
    )

    second = cross_validate_survival(
        TrackingModel, X, duration, event, calibration_horizon=4
    )

    pd.testing.assert_frame_equal(first, second)


@pytest.mark.parametrize("n_splits", [1, True, 2.5, 7])
def test_cross_validation_rejects_invalid_splits(n_splits: int) -> None:
    X = pd.DataFrame({"x": np.arange(8)})
    duration = np.arange(1.0, 9.0)
    event = np.array([0, 1] * 4)

    with pytest.raises(ValueError):
        cross_validate_survival(
            TrackingModel,
            X,
            duration,
            event,
            n_splits=n_splits,
            calibration_horizon=4,
        )


@pytest.mark.parametrize("fraction", [-0.1, 1.0, np.nan, True])
def test_fit_model_rejects_invalid_validation_fraction(fraction: float) -> None:
    X, duration, event = make_cv_data()

    with pytest.raises(ValueError):
        fit_model(
            TrackingModel(),
            X,
            duration,
            event,
            validation_fraction=fraction,
        )


@pytest.mark.parametrize(
    "column",
    ["tenure", "Churn", "TotalCharges", "customerID"],
)
def test_fit_model_rejects_leaky_features(column: str) -> None:
    X, duration, event = make_cv_data()
    X[column] = 1

    with pytest.raises(ValueError, match="variables interdites"):
        fit_model(
            TrackingModel(),
            X,
            duration,
            event,
        )
