"""Tests numériques des métriques de survie."""

from __future__ import annotations

import numpy as np
import pytest

from evaluation.metrics import (
    calibration_curve,
    concordance_index,
    integrated_brier_score,
    make_time_grid,
)


def test_time_grid_quantiles() -> None:
    duration = np.arange(101, dtype=float)

    grid = make_time_grid(duration)

    assert grid.shape == (20,)
    assert grid[0] == pytest.approx(10.0)
    assert grid[-1] == pytest.approx(75.0)
    assert np.all(np.diff(grid) > 0)


def test_time_grid_custom_size() -> None:
    duration = np.arange(1, 101, dtype=float)
    assert make_time_grid(duration, n_points=5).shape == (5,)


@pytest.mark.parametrize(
    "duration",
    [
        np.array([]),
        np.array([1.0, np.nan]),
        np.array([1.0, np.inf]),
        np.array([-1.0, 2.0]),
        np.array([5.0, 5.0, 5.0]),
        np.array([[1.0, 2.0]]),
    ],
)
def test_time_grid_rejects_invalid_duration(duration: np.ndarray) -> None:
    with pytest.raises(ValueError):
        make_time_grid(duration)


@pytest.mark.parametrize("n_points", [0, 1, 2.5, True])
def test_time_grid_rejects_invalid_size(n_points: int) -> None:
    with pytest.raises(ValueError):
        make_time_grid(np.arange(10, dtype=float), n_points)


@pytest.mark.parametrize(
    ("risk", "expected"),
    [
        ([4.0, 3.0, 2.0, 1.0], 1.0),
        ([1.0, 2.0, 3.0, 4.0], 0.0),
        ([1.0, 1.0, 1.0, 1.0], 0.5),
    ],
)
def test_concordance_reference(risk: list[float], expected: float) -> None:
    duration = np.array([1.0, 2.0, 3.0, 4.0])
    event = np.array([1, 0, 1, 1])

    assert concordance_index(
        np.asarray(risk), duration, event
    ) == pytest.approx(expected)


def test_concordance_rejects_invalid_event() -> None:
    with pytest.raises(ValueError):
        concordance_index(
            np.array([3.0, 2.0, 1.0]),
            np.array([1.0, 2.0, 3.0]),
            np.array([1, 2, 0]),
        )


def test_concordance_rejects_all_censored() -> None:
    with pytest.raises(ValueError):
        concordance_index(
            np.array([3.0, 2.0, 1.0]),
            np.array([1.0, 2.0, 3.0]),
            np.array([0, 0, 0]),
        )


def test_ibs_perfect_prediction() -> None:
    duration = np.array([1.0, 3.0, 5.0])
    event = np.ones(3, dtype=int)
    times = np.array([1.0, 2.0, 4.0])

    survival = (duration[:, None] > times).astype(float)

    result = integrated_brier_score(
        duration, event, duration, event, survival, times
    )

    assert result == pytest.approx(0.0)


def test_ibs_constant_prediction() -> None:
    duration = np.array([1.0, 3.0, 5.0])
    event = np.ones(3, dtype=int)
    times = np.array([1.0, 2.0, 4.0])

    result = integrated_brier_score(
        duration, event, duration, event,
        np.full((3, 3), 0.5), times,
    )

    assert result == pytest.approx(0.25)


def test_ibs_with_censoring_reference() -> None:
    duration = np.array([1.0, 2.0, 4.0, 6.0, 8.0])
    event = np.array([1, 0, 1, 1, 1])
    times = np.array([1.0, 3.0, 5.0])

    # G(t) = 0.75 après la censure au mois 2.
    # Brier aux trois instants : 0.16, 0.16, 0.32.
    # Intégration trapézoïdale normalisée : 0.20.
    result = integrated_brier_score(
        duration, event, duration, event,
        np.full((5, 3), 0.8), times,
    )

    assert result == pytest.approx(0.20)


def test_ibs_uses_training_censoring_distribution() -> None:
    duration = np.array([1.0, 2.0, 4.0, 6.0, 8.0])
    event_train = np.array([1, 0, 1, 1, 1])
    event_test = np.ones(5, dtype=int)
    times = np.array([1.0, 3.0, 5.0])

    result = integrated_brier_score(
        duration, event_train, duration, event_test,
        np.full((5, 3), 0.8), times,
    )

    assert result == pytest.approx(0.328)


@pytest.mark.parametrize(
    "times",
    [
        np.array([1.0, 1.0, 4.0]),
        np.array([0.0, 2.0, 4.0]),
        np.array([1.0, 2.0, 5.0]),
        np.array([1.0]),
    ],
)
def test_ibs_rejects_invalid_grid(times: np.ndarray) -> None:
    duration = np.array([1.0, 3.0, 5.0])
    event = np.ones(3, dtype=int)

    with pytest.raises(ValueError):
        integrated_brier_score(
            duration, event, duration, event,
            np.full((3, len(times)), 0.5), times,
        )


@pytest.mark.parametrize(
    "survival",
    [
        np.full((2, 3), 0.5),
        np.full((3, 3), 1.1),
        np.full((3, 3), -0.1),
        np.full((3, 3), np.nan),
        np.tile([0.2, 0.5, 0.8], (3, 1)),
    ],
)
def test_ibs_rejects_invalid_survival(survival: np.ndarray) -> None:
    duration = np.array([1.0, 3.0, 5.0])
    event = np.ones(3, dtype=int)

    with pytest.raises(ValueError):
        integrated_brier_score(
            duration, event, duration, event,
            survival, np.array([1.0, 2.0, 4.0]),
        )


def test_calibration_with_censoring() -> None:
    risk = np.array([0.2, 0.2, 0.2, 0.8, 0.8, 0.8])
    duration = np.array([2.0, 4.0, 5.0, 1.0, 3.0, 5.0])
    event = np.array([0, 1, 0, 1, 1, 0])

    result = calibration_curve(
        risk, duration, event, n_bins=2, horizon=4
    )

    assert result.columns.tolist() == ["risk_pred", "churn_obs", "n"]
    assert result["risk_pred"].tolist() == pytest.approx([0.2, 0.8])
    assert result["churn_obs"].tolist() == pytest.approx([0.5, 2 / 3])
    assert result["n"].tolist() == [3, 3]


def test_calibration_constant_risk() -> None:
    result = calibration_curve(
        np.full(4, 0.5),
        np.array([1.0, 2.0, 3.0, 4.0]),
        np.array([1, 0, 1, 0]),
        horizon=3,
    )

    assert len(result) == 1
    assert result.iloc[0]["risk_pred"] == pytest.approx(0.5)
    assert result.iloc[0]["churn_obs"] == pytest.approx(0.625)
    assert result.iloc[0]["n"] == 4


def test_calibration_preserves_all_samples() -> None:
    risk = np.array([0.1, 0.1, 0.2, 0.2, 0.8, 0.8])

    result = calibration_curve(
        risk,
        np.array([1.0, 5.0, 2.0, 5.0, 3.0, 5.0]),
        np.array([1, 0, 1, 0, 1, 0]),
        n_bins=10,
        horizon=4,
    )

    assert result["n"].sum() == len(risk)
    assert result["risk_pred"].is_monotonic_increasing


def test_calibration_insufficient_follow_up() -> None:
    with pytest.raises(ValueError, match="Suivi insuffisant"):
        calibration_curve(
            np.array([0.1, 0.1, 0.8, 0.8]),
            np.array([1.0, 2.0, 4.0, 5.0]),
            np.array([1, 0, 1, 0]),
            n_bins=2,
            horizon=3,
        )


def test_calibration_all_events_before_horizon() -> None:
    result = calibration_curve(
        np.array([0.1, 0.1, 0.8, 0.8]),
        np.array([1.0, 2.0, 4.0, 5.0]),
        np.array([1, 1, 1, 0]),
        n_bins=2,
        horizon=3,
    )

    assert result["churn_obs"].tolist() == pytest.approx([1.0, 0.0])


@pytest.mark.parametrize("horizon", [0, -1, np.nan, np.inf, 6])
def test_calibration_rejects_invalid_horizon(horizon: float) -> None:
    with pytest.raises(ValueError):
        calibration_curve(
            np.array([0.1, 0.2, 0.8]),
            np.array([1.0, 3.0, 5.0]),
            np.array([1, 0, 1]),
            horizon=horizon,
        )


@pytest.mark.parametrize("risk", [
    np.array([-0.1, 0.2, 0.3]),
    np.array([0.1, 0.2, 1.2]),
    np.array([0.1, np.nan, 0.3]),
    np.array([0.1, 0.2]),
])
def test_calibration_rejects_invalid_risk(risk: np.ndarray) -> None:
    with pytest.raises(ValueError):
        calibration_curve(
            risk,
            np.array([1.0, 3.0, 5.0]),
            np.array([1, 0, 1]),
            horizon=2,
        )


@pytest.mark.parametrize("n_bins", [0, -1, True, 2.5])
def test_calibration_rejects_invalid_bins(n_bins: int) -> None:
    with pytest.raises(ValueError):
        calibration_curve(
            np.array([0.1, 0.2, 0.8]),
            np.array([1.0, 3.0, 5.0]),
            np.array([1, 0, 1]),
            n_bins=n_bins,
            horizon=2,
        )
