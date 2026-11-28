"""Tests des baselines de survie : Cox PH et Random Survival Forest (feature 2).

Uniquement des jeux synthétiques (aucune donnée brute), comme l'exige le template de PR.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from tests.test_preprocessing import make_dataset

from data.preprocessing import clean_telco, encode_features, train_test_split_survival
from models.baselines import (
    CoxPHModel,
    RandomForestSurvival,
    load_model,
    save_model,
)

MODEL_NAMES = ["cox", "rsf"]
TIMES = np.array([0.0, 3.0, 6.0, 12.0, 24.0, 36.0])


def make_model(name: str):
    """Construit une baseline ; la forêt est petite pour garder des tests rapides."""
    if name == "cox":
        return CoxPHModel()
    return RandomForestSurvival(n_estimators=30)


def make_survival_data(
    n: int = 400, seed: int = 0
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Jeu synthétique : ``x1`` et ``flag`` augmentent le risque, ``x2`` est du bruit.

    Les durées sont des mois entiers ≥ 1 avec censure à droite (comme ``tenure``).
    """
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        {
            "x1": rng.normal(size=n),
            "x2": rng.normal(size=n),
            "flag": rng.integers(0, 2, n).astype(float),
        }
    )
    hazard = np.exp(1.0 * X["x1"] + 0.5 * X["flag"])
    t_event = rng.exponential(scale=20.0 / hazard)
    t_censor = rng.uniform(5, 40, n)

    duration = np.maximum(np.ceil(np.minimum(t_event, t_censor)), 1.0)
    event = (t_event <= t_censor).astype(int)
    return X, duration, event


@pytest.fixture(scope="module", params=MODEL_NAMES)
def fitted(request):
    """Modèle ajusté une seule fois par baseline, avec ses données d'entraînement."""
    X, duration, event = make_survival_data()
    model = make_model(request.param).fit(X, duration, event)
    return model, X, duration, event


# ---------------------------------------------------------------------------
# Contrat commun
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_common_interface(name: str) -> None:
    """Chaque baseline expose fit / predict_survival / predict_risk (contrat commun)."""
    model = make_model(name)
    for method in ("fit", "predict_survival", "predict_risk"):
        assert callable(getattr(model, method))


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_fit_returns_self(name: str) -> None:
    X, duration, event = make_survival_data(200)
    model = make_model(name)

    assert model.fit(X, duration, event) is model
    assert model.model is not None


def test_default_parameters() -> None:
    assert CoxPHModel().penalizer == 0.1
    assert RandomForestSurvival().n_estimators == 100
    assert RandomForestSurvival().random_state == 42


def test_predict_survival_shape_range_and_monotone(fitted) -> None:
    model, X, _, _ = fitted

    survival = model.predict_survival(X, TIMES)

    assert survival.shape == (len(X), len(TIMES))
    assert np.isfinite(survival).all()
    assert (survival >= 0).all() and (survival <= 1).all()
    # Une courbe de survie ne remonte jamais.
    assert (np.diff(survival, axis=1) <= 1e-9).all()


def test_survival_is_one_at_time_zero(fitted) -> None:
    model, X, _, _ = fitted

    survival = model.predict_survival(X, np.array([0.0, 10.0]))

    np.testing.assert_allclose(survival[:, 0], 1.0)


def test_predict_survival_accepts_duplicate_times(fitted) -> None:
    model, X, _, _ = fitted

    survival = model.predict_survival(X, np.array([0.0, 5.0, 5.0, 10.0]))

    assert survival.shape == (len(X), 4)
    np.testing.assert_allclose(survival[:, 1], survival[:, 2])


def test_predict_risk_shape_and_direction(fitted) -> None:
    model, X, _, _ = fitted

    risk = model.predict_risk(X)

    assert risk.shape == (len(X),)
    assert np.isfinite(risk).all()
    # x1 augmente le risque : un x1 élevé doit recevoir un score plus élevé en moyenne.
    high = X["x1"] > X["x1"].median()
    assert risk[high.to_numpy()].mean() > risk[~high.to_numpy()].mean()


def test_higher_risk_means_lower_survival(fitted) -> None:
    model, X, _, _ = fitted

    risk = model.predict_risk(X)
    survival = model.predict_survival(X, TIMES)
    order = np.argsort(risk)
    k = len(X) // 5

    lowest_risk = survival[order[:k]].mean()
    highest_risk = survival[order[-k:]].mean()
    assert highest_risk < lowest_risk


def test_predict_ignores_column_order_and_index(fitted) -> None:
    model, X, _, _ = fitted

    shuffled = X[["flag", "x2", "x1"]].set_axis(range(100, 100 + len(X)))

    np.testing.assert_allclose(model.predict_risk(shuffled), model.predict_risk(X))


# ---------------------------------------------------------------------------
# Cas limites réalistes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_accepts_zero_duration_censored(name: str) -> None:
    """Le jeu Telco a 11 clients à ``tenure = 0`` (censurés) : ils ne doivent rien casser."""
    X, duration, event = make_survival_data(200)
    extra = X.iloc[:5].copy()
    X = pd.concat([X, extra], ignore_index=True)
    duration = np.concatenate([duration, np.zeros(5)])
    event = np.concatenate([event, np.zeros(5, dtype=int)])

    model = make_model(name).fit(X, duration, event)

    assert model.predict_survival(X, TIMES).shape == (len(X), len(TIMES))


def test_cox_ignores_constant_columns() -> None:
    """Une colonne constante (variance nulle) fait échouer lifelines : elle est ignorée."""
    X, duration, event = make_survival_data(200)
    with_constant = X.assign(constant=1.0)

    reference = CoxPHModel().fit(X, duration, event)
    model = CoxPHModel().fit(with_constant, duration, event)

    assert "constant" not in model.used_features_
    assert model.feature_names_ == list(with_constant.columns)
    np.testing.assert_allclose(model.predict_risk(with_constant), reference.predict_risk(X))
    np.testing.assert_allclose(
        model.predict_survival(with_constant, TIMES), reference.predict_survival(X, TIMES)
    )


def test_cox_rejects_all_constant_columns() -> None:
    X, duration, event = make_survival_data(50)

    with pytest.raises(ValueError, match="constantes"):
        CoxPHModel().fit(pd.DataFrame({"a": np.ones(len(X))}), duration, event)


def test_cox_survival_matches_lifelines_inside_event_range() -> None:
    """Notre S(t|x) en escalier doit coïncider avec lifelines après le premier événement."""
    X, duration, event = make_survival_data(300)
    model = CoxPHModel().fit(X, duration, event)
    times = np.array([10.0, 20.0, 30.0])

    expected = model.model.predict_survival_function(X, times=times).to_numpy().T

    np.testing.assert_allclose(model.predict_survival(X, times), expected, rtol=1e-6)


def test_rsf_is_reproducible() -> None:
    X, duration, event = make_survival_data(200)

    a = RandomForestSurvival(n_estimators=20, random_state=7).fit(X, duration, event)
    b = RandomForestSurvival(n_estimators=20, random_state=7).fit(X, duration, event)

    np.testing.assert_allclose(a.predict_risk(X), b.predict_risk(X))


def test_rsf_survival_is_one_before_first_event_time() -> None:
    X, duration, event = make_survival_data(200)
    model = RandomForestSurvival(n_estimators=20).fit(X, duration, event)

    survival = model.predict_survival(X, np.array([0.0, 0.5]))

    np.testing.assert_allclose(survival, 1.0)


# ---------------------------------------------------------------------------
# Validation des entrées
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_predict_before_fit_raises(name: str) -> None:
    model = make_model(name)
    X, _, _ = make_survival_data(20)

    with pytest.raises(RuntimeError, match="pas ajusté"):
        model.predict_survival(X, TIMES)
    with pytest.raises(RuntimeError, match="pas ajusté"):
        model.predict_risk(X)


def _bad_fit_cases():
    X, duration, event = make_survival_data(60)
    with_nan = X.copy()
    with_nan.loc[0, "x1"] = np.nan
    with_text = X.copy()
    with_text["x2"] = "a"
    return [
        pytest.param(X, duration[:-1], event, "longueur", id="longueurs-differentes"),
        pytest.param(X, duration, np.full(len(X), 2), "event", id="event-hors-0-1"),
        pytest.param(X, duration, np.zeros(len(X), dtype=int), "événement", id="aucun-event"),
        pytest.param(X, -duration, event, "duration", id="duree-negative"),
        pytest.param(with_nan, duration, event, "manquantes", id="X-avec-NaN"),
        pytest.param(with_text, duration, event, "numériques", id="X-non-numerique"),
    ]


@pytest.mark.parametrize("name", MODEL_NAMES)
@pytest.mark.parametrize(("X", "duration", "event", "message"), _bad_fit_cases())
def test_fit_rejects_invalid_inputs(name, X, duration, event, message) -> None:
    with pytest.raises(ValueError, match=message):
        make_model(name).fit(X, duration, event)


def test_fit_rejects_non_dataframe() -> None:
    X, duration, event = make_survival_data(30)

    with pytest.raises(TypeError):
        CoxPHModel().fit(X.to_numpy(), duration, event)


def test_predict_rejects_missing_column(fitted) -> None:
    model, X, _, _ = fitted

    with pytest.raises(ValueError, match="manquantes"):
        model.predict_risk(X.drop(columns=["x1"]))


@pytest.mark.parametrize(
    "times",
    [np.array([5.0, 1.0]), np.array([-1.0, 2.0]), np.array([]), np.array([1.0, np.nan])],
    ids=["decroissant", "negatif", "vide", "nan"],
)
def test_predict_survival_rejects_invalid_times(fitted, times) -> None:
    model, X, _, _ = fitted

    with pytest.raises(ValueError, match="times"):
        model.predict_survival(X, times)


# ---------------------------------------------------------------------------
# Sauvegarde / chargement
# ---------------------------------------------------------------------------


def test_save_and_load_roundtrip(fitted, tmp_path: Path) -> None:
    model, X, _, _ = fitted
    path = tmp_path / "sous-dossier" / "model.joblib"

    save_model(model, path)
    loaded = load_model(path)

    assert path.is_file()
    assert type(loaded) is type(model)
    np.testing.assert_allclose(loaded.predict_risk(X), model.predict_risk(X))
    np.testing.assert_allclose(
        loaded.predict_survival(X, TIMES), model.predict_survival(X, TIMES)
    )


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_save_unfitted_model_raises(name: str, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="pas ajusté"):
        save_model(make_model(name), tmp_path / "model.joblib")


def test_load_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="introuvable"):
        load_model(tmp_path / "absent.joblib")


# ---------------------------------------------------------------------------
# Bout en bout avec la Feature 1
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_end_to_end_with_data_pipeline(name: str) -> None:
    """La sortie de ``train_test_split_survival`` (Feature 1) est acceptée telle quelle."""
    split = train_test_split_survival(encode_features(clean_telco(make_dataset(500))))

    model = make_model(name).fit(split.X_train, split.duration_train, split.event_train)
    survival = model.predict_survival(split.X_test, TIMES)
    risk = model.predict_risk(split.X_test)

    assert survival.shape == (len(split.X_test), len(TIMES))
    assert risk.shape == (len(split.X_test),)
    assert np.isfinite(risk).all()
