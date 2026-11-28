"""Tests des modèles deep learning (Feature 3).

Couvre le contrat commun, la reproductibilité, l'early stopping, la validation
des entrées et la sauvegarde/chargement. Les tests restent volontairement
petits (peu d'époques, petits réseaux) pour rester rapides en CI.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torchtuples.practical import MLPVanilla

from models.deep_models import (
    DeepHitModel,
    DeepSurvModel,
    LogisticHazardModel,
    set_seed,
)

ALL_MODELS = [DeepSurvModel, LogisticHazardModel, DeepHitModel]
IMPLEMENTED_MODELS = [DeepSurvModel, LogisticHazardModel]


def make_deep_data(
    n: int = 180,
    seed: int = 0,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Jeu synthétique avec un effet fort de ``x1`` sur le risque."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        {
            "x1": rng.normal(size=n),
            "x2": rng.normal(size=n),
            "x3": rng.normal(size=n),
        }
    )
    linear = 1.2 * X["x1"].to_numpy() - 0.4 * X["x2"].to_numpy()
    event_time = rng.exponential(scale=30.0 / np.exp(linear))
    censor_time = rng.uniform(5.0, 45.0, n)
    duration = np.maximum(np.ceil(np.minimum(event_time, censor_time)), 1.0)
    event = (event_time <= censor_time).astype(int)
    return X, duration, event


@pytest.fixture(scope="module")
def data() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    return make_deep_data()


@pytest.fixture(scope="module", params=["deepsurv", "logistic"])
def fitted_model(
    request: pytest.FixtureRequest,
    data: tuple[pd.DataFrame, np.ndarray, np.ndarray],
) -> DeepSurvModel | LogisticHazardModel:
    X, duration, event = data
    if request.param == "deepsurv":
        model: DeepSurvModel | LogisticHazardModel = DeepSurvModel(
            hidden_layers=(16, 8),
            max_epochs=10,
            batch_size=64,
            seed=7,
        )
    else:
        model = LogisticHazardModel(
            hidden_layers=(16, 8),
            max_epochs=10,
            batch_size=64,
            seed=7,
            n_time_bins=10,
        )
    model.fit(X, duration, event)
    return model


# ---------------------------------------------------------------------------
# Contrat et reproductibilité
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model_cls", ALL_MODELS)
def test_common_interface(model_cls: type) -> None:
    """Chaque modèle expose fit / predict_survival / predict_risk / save / load."""
    model = model_cls()
    for name in ("fit", "predict_survival", "predict_risk", "save", "load"):
        assert callable(getattr(model, name))


def test_deephit_optional_stub() -> None:
    """DeepHit reste un bonus optionnel : toutes ses méthodes lèvent une erreur."""
    model = DeepHitModel()
    X = pd.DataFrame({"feature": [1.0, 2.0]})
    duration = np.array([5.0, 8.0])
    event = np.array([1, 0])

    with pytest.raises(NotImplementedError):
        model.fit(X, duration, event)
    with pytest.raises(NotImplementedError):
        model.predict_survival(X, np.array([1.0, 5.0]))
    with pytest.raises(NotImplementedError):
        model.predict_risk(X)
    with pytest.raises(NotImplementedError):
        model.save("models/model.pt")
    with pytest.raises(NotImplementedError):
        DeepHitModel.load("models/model.pt")


def test_set_seed_reproducible_initial_loss() -> None:
    """Deux exécutions avec la même graine donnent la même perte initiale."""
    torch.manual_seed(0)
    X = torch.randn(16, 3)
    y = torch.randn(16, 1)

    def initial_loss() -> float:
        set_seed(123)
        net = MLPVanilla(3, (8,), 1, batch_norm=False)
        return torch.nn.functional.mse_loss(net(X), y).item()

    assert initial_loss() == initial_loss()


@pytest.mark.parametrize("model_cls", IMPLEMENTED_MODELS)
def test_same_seed_same_predictions(model_cls: type) -> None:
    """Deux entraînements avec la même graine produisent les mêmes prédictions."""
    X, duration, event = make_deep_data(n=100, seed=4)
    kwargs: dict[str, object] = {
        "hidden_layers": (8,),
        "max_epochs": 3,
        "batch_size": 32,
        "seed": 11,
    }
    if model_cls is LogisticHazardModel:
        kwargs["n_time_bins"] = 8

    first = model_cls(**kwargs).fit(X, duration, event)
    second = model_cls(**kwargs).fit(X, duration, event)

    np.testing.assert_allclose(
        first.predict_risk(X),
        second.predict_risk(X),
        rtol=1e-6,
        atol=1e-6,
    )
    times = np.array([0.0, 5.0, 10.0])
    np.testing.assert_allclose(
        first.predict_survival(X, times),
        second.predict_survival(X, times),
        rtol=1e-6,
        atol=1e-6,
    )


# ---------------------------------------------------------------------------
# Entraînement et prédictions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model_cls", IMPLEMENTED_MODELS)
def test_fit_returns_self_and_accepts_val_data(model_cls: type) -> None:
    """``fit`` renvoie self et l'early stopping fonctionne avec ``val_data``."""
    X, duration, event = make_deep_data(n=120, seed=1)
    val_data = (X.iloc[:30], duration[:30], event[:30])
    kwargs: dict[str, object] = {
        "hidden_layers": (8,),
        "max_epochs": 2,
        "batch_size": 32,
        "seed": 3,
    }
    if model_cls is LogisticHazardModel:
        kwargs["n_time_bins"] = 6

    model = model_cls(**kwargs)
    assert model.fit(
        X.iloc[30:],
        duration[30:],
        event[30:],
        val_data=val_data,
    ) is model
    assert model.predict_risk(X.iloc[:5]).shape == (5,)


def test_predict_survival_shape_range_and_monotone(
    fitted_model: DeepSurvModel | LogisticHazardModel,
    data: tuple[pd.DataFrame, np.ndarray, np.ndarray],
) -> None:
    X, _, _ = data
    times = np.array([0.0, 1.0, 5.0, 10.0, 20.0, 50.0])
    survival = fitted_model.predict_survival(X.iloc[:20], times)

    assert survival.shape == (20, len(times))
    assert np.isfinite(survival).all()
    assert ((survival >= 0.0) & (survival <= 1.0)).all()
    np.testing.assert_allclose(survival[:, 0], 1.0)
    assert (np.diff(survival, axis=1) <= 1e-9).all()


def test_predict_survival_duplicate_times(
    fitted_model: DeepSurvModel | LogisticHazardModel,
    data: tuple[pd.DataFrame, np.ndarray, np.ndarray],
) -> None:
    X, _, _ = data
    times = np.array([0.0, 5.0, 5.0, 10.0])
    survival = fitted_model.predict_survival(X.iloc[:10], times)
    np.testing.assert_allclose(survival[:, 1], survival[:, 2])


def test_predict_risk_shape_and_consistency(
    fitted_model: DeepSurvModel | LogisticHazardModel,
    data: tuple[pd.DataFrame, np.ndarray, np.ndarray],
) -> None:
    X, duration, _ = data
    risk = fitted_model.predict_risk(X)

    assert risk.shape == (len(X),)
    assert np.isfinite(risk).all()
    assert (risk >= 0.0).all()

    if isinstance(fitted_model, LogisticHazardModel):
        assert fitted_model.risk_horizon_ is not None
        horizon = np.array([fitted_model.risk_horizon_])
        survival = fitted_model.predict_survival(X, horizon)[:, 0]
        np.testing.assert_allclose(risk, 1.0 - survival, rtol=1e-6, atol=1e-6)
    else:
        horizon = np.array([float(np.quantile(duration, 0.25))])
        survival = fitted_model.predict_survival(X, horizon)[:, 0]
        assert np.corrcoef(risk, survival)[0, 1] < -0.5


@pytest.mark.parametrize("model_cls", IMPLEMENTED_MODELS)
def test_predict_before_fit_raises(model_cls: type) -> None:
    model = model_cls()
    X = pd.DataFrame({"feature": [1.0, 2.0]})

    with pytest.raises(RuntimeError):
        model.predict_survival(X, np.array([1.0]))
    with pytest.raises(RuntimeError):
        model.predict_risk(X)


# ---------------------------------------------------------------------------
# Validation des entrées
# ---------------------------------------------------------------------------


def _valid_fit_inputs() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    X = pd.DataFrame(
        {
            "x1": [0.1, 0.2, 0.3, 0.4],
            "x2": [1.0, 2.0, 3.0, 4.0],
        }
    )
    duration = np.array([1.0, 2.0, 3.0, 4.0])
    event = np.array([1, 0, 1, 0])
    return X, duration, event


def test_fit_rejects_non_dataframe() -> None:
    model = DeepSurvModel(max_epochs=1, batch_size=32)
    with pytest.raises(TypeError):
        model.fit(
            [[1.0], [2.0]],  # type: ignore[arg-type]
            np.array([1.0, 2.0]),
            np.array([1, 0]),
        )


def test_fit_rejects_non_numeric_features() -> None:
    X, duration, event = _valid_fit_inputs()
    X["bad"] = ["a", "b", "c", "d"]
    with pytest.raises(TypeError):
        DeepSurvModel(max_epochs=1, batch_size=32).fit(X, duration, event)


def test_fit_rejects_non_finite_features() -> None:
    X, duration, event = _valid_fit_inputs()
    X.loc[0, "x1"] = np.nan
    with pytest.raises(ValueError, match="non finies"):
        DeepSurvModel(max_epochs=1, batch_size=32).fit(X, duration, event)


def test_fit_rejects_negative_duration() -> None:
    X, duration, event = _valid_fit_inputs()
    duration[0] = -1.0
    with pytest.raises(ValueError, match="positive"):
        DeepSurvModel(max_epochs=1, batch_size=32).fit(X, duration, event)


def test_fit_rejects_all_zero_duration() -> None:
    X, duration, event = _valid_fit_inputs()
    duration[:] = 0.0
    with pytest.raises(ValueError, match="> 0"):
        DeepSurvModel(max_epochs=1, batch_size=32).fit(X, duration, event)


def test_fit_rejects_bad_event() -> None:
    X, duration, event = _valid_fit_inputs()
    event[0] = 2
    with pytest.raises(ValueError, match="0/1"):
        DeepSurvModel(max_epochs=1, batch_size=32).fit(X, duration, event)


def test_fit_rejects_all_censored() -> None:
    X, duration, event = _valid_fit_inputs()
    event[:] = 0
    with pytest.raises(ValueError, match="au moins un événement"):
        DeepSurvModel(max_epochs=1, batch_size=32).fit(X, duration, event)


def test_fit_rejects_length_mismatch() -> None:
    X, duration, event = _valid_fit_inputs()
    with pytest.raises(ValueError, match="même nombre"):
        DeepSurvModel(max_epochs=1, batch_size=32).fit(X, duration[:-1], event)


def test_predict_survival_rejects_invalid_times(
    fitted_model: DeepSurvModel | LogisticHazardModel,
    data: tuple[pd.DataFrame, np.ndarray, np.ndarray],
) -> None:
    X, _, _ = data
    for times in (
        np.array([5.0, 1.0]),
        np.array([-1.0]),
        np.array([]),
        np.array([np.nan]),
        np.array([[1.0]]),
        np.array(["a"]),
    ):
        with pytest.raises((ValueError, TypeError)):
            fitted_model.predict_survival(X.iloc[:2], times)


def test_predict_rejects_missing_columns(
    fitted_model: DeepSurvModel | LogisticHazardModel,
    data: tuple[pd.DataFrame, np.ndarray, np.ndarray],
) -> None:
    X, _, _ = data
    with pytest.raises(ValueError, match="Colonnes manquantes"):
        fitted_model.predict_survival(
            X.drop(columns=["x2"]).iloc[:5],
            np.array([1.0]),
        )


def test_predict_accepts_extra_columns(
    fitted_model: DeepSurvModel | LogisticHazardModel,
    data: tuple[pd.DataFrame, np.ndarray, np.ndarray],
) -> None:
    X, _, _ = data
    X_extra = X.iloc[:5].assign(extra=0.0)
    survival = fitted_model.predict_survival(X_extra, np.array([1.0]))
    assert survival.shape == (5, 1)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"hidden_layers": ()},
        {"hidden_layers": (8, 0)},
        {"dropout": 1.0},
        {"max_epochs": 0},
        {"batch_size": 1},
        {"early_stopping_patience": 0},
        {"learning_rate": 0.0},
    ],
)
def test_constructor_validation(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        DeepSurvModel(**kwargs)


def test_logistic_n_time_bins_validation() -> None:
    with pytest.raises(ValueError):
        LogisticHazardModel(n_time_bins=1)


# ---------------------------------------------------------------------------
# Persistance
# ---------------------------------------------------------------------------


def test_save_load_roundtrip(
    fitted_model: DeepSurvModel | LogisticHazardModel,
    data: tuple[pd.DataFrame, np.ndarray, np.ndarray],
    tmp_path: Path,
) -> None:
    X, _, _ = data
    path = tmp_path / "nested" / "model.pt"
    fitted_model.save(path)
    assert path.is_file()

    loaded = type(fitted_model).load(path)
    times = np.array([0.0, 5.0, 10.0, 20.0])
    np.testing.assert_allclose(
        fitted_model.predict_survival(X.iloc[:10], times),
        loaded.predict_survival(X.iloc[:10], times),
        rtol=1e-5,
        atol=1e-7,
    )
    np.testing.assert_allclose(
        fitted_model.predict_risk(X.iloc[:10]),
        loaded.predict_risk(X.iloc[:10]),
        rtol=1e-5,
        atol=1e-7,
    )
    assert loaded.feature_names_ == fitted_model.feature_names_
    assert loaded.risk_horizon_ == pytest.approx(fitted_model.risk_horizon_)


@pytest.mark.parametrize("model_cls", IMPLEMENTED_MODELS)
def test_save_unfitted_raises(model_cls: type, tmp_path: Path) -> None:
    with pytest.raises(RuntimeError):
        model_cls().save(tmp_path / "model.pt")


@pytest.mark.parametrize("model_cls", IMPLEMENTED_MODELS)
def test_load_missing_file_raises(model_cls: type, tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        model_cls.load(tmp_path / "missing.pt")


def test_load_wrong_model_type_raises(tmp_path: Path) -> None:
    X, duration, event = make_deep_data(n=60, seed=2)
    model = DeepSurvModel(
        hidden_layers=(8,),
        max_epochs=1,
        batch_size=32,
        seed=1,
    ).fit(X, duration, event)
    path = tmp_path / "deepsurv.pt"
    model.save(path)

    with pytest.raises(ValueError, match="Type de modèle incompatible"):
        LogisticHazardModel.load(path)


# ---------------------------------------------------------------------------
# Intégration avec le pipeline de la Feature 1
# ---------------------------------------------------------------------------


def test_end_to_end_with_preprocessing() -> None:
    """Les modèles deep consomment directement la sortie de la Feature 1."""
    from tests.test_preprocessing import make_dataset

    from data.preprocessing import (
        clean_telco,
        encode_features,
        train_test_split_survival,
    )

    raw = make_dataset(n=200, seed=0)
    split = train_test_split_survival(encode_features(clean_telco(raw)))
    assert "TotalCharges" not in split.X_train.columns

    models = [
        DeepSurvModel(
            hidden_layers=(16, 8),
            max_epochs=2,
            batch_size=64,
            seed=7,
        ),
        LogisticHazardModel(
            hidden_layers=(16, 8),
            max_epochs=2,
            batch_size=64,
            seed=7,
            n_time_bins=8,
        ),
    ]
    for model in models:
        model.fit(split.X_train, split.duration_train, split.event_train)
        times = np.array([0.0, 5.0, 10.0])
        survival = model.predict_survival(split.X_test, times)
        risk = model.predict_risk(split.X_test)

        assert survival.shape == (len(split.X_test), len(times))
        assert risk.shape == (len(split.X_test),)
        assert np.isfinite(survival).all()
        assert np.isfinite(risk).all()
        np.testing.assert_allclose(survival[:, 0], 1.0)
