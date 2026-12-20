"""Tests de la démo avec des modèles synthétiques, sans CSV ni artefacts réels."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from app import streamlit_app as demo
from streamlit.testing.v1 import AppTest

from data.preprocessing import CATEGORICAL_LEVELS, YES_NO_COLUMNS


def test_app_defines_expected_entry_points():
    """Vérifie les quatre fonctions du contrat de la Feature 4."""
    for name in ("main", "load_artifacts", "build_profile_input", "render_survival_curve"):
        assert callable(getattr(demo, name))


class Model:
    """Modèle synthétique dont la médiane est connue."""

    def __init__(self, crossing):
        self.crossing = crossing

    def predict_survival(self, X, times):
        return np.interp(
            times, [0, self.crossing, 100], [1, 0.5, 0]
        )[None, :]


@pytest.mark.parametrize("horizon", [2, 24, 36, 55])
def test_curve(horizon):
    """La médiane reste indépendante de l'horizon sélectionné."""
    times, survival, median = demo.predict_curve(
        Model(30), pd.DataFrame(), horizon, 55
    )

    np.testing.assert_array_equal(times, np.arange(56))

    assert survival[24] == pytest.approx(0.6)
    assert survival[30] == 0.5
    assert median == 30


def test_median_not_reached():
    """Aucune extrapolation lorsque la médiane dépasse le suivi."""
    assert demo.predict_curve(
        Model(80), pd.DataFrame(), 24, 55
    )[2] is None


@pytest.mark.parametrize("horizon", [0, -1, 56, np.nan])
def test_invalid_horizon(horizon):
    """Rejette les horizons temporels invalides."""
    with pytest.raises(ValueError, match="Horizon"):
        demo.predict_curve(Model(30), pd.DataFrame(), horizon, 55)


@pytest.mark.parametrize(
    "values",
    [
        [1, 0.8, 0.9],
        [1, np.nan, 0],
        [1, 0, -0.1],
        [1.1, 1, 0],
        [1],
    ],
)
def test_invalid_curve(values):
    """Rejette les courbes incohérentes et les dimensions incorrectes."""
    model = SimpleNamespace(
        predict_survival=lambda X, times: [values]
    )

    with pytest.raises(ValueError):
        demo.predict_curve(model, pd.DataFrame(), 2, 2)


def test_missing_manifest(tmp_path):
    """Vérifie la gestion d'un manifeste absent."""
    with pytest.raises(FileNotFoundError):
        demo.load_artifacts(tmp_path)


def test_interactive_demo(monkeypatch):
    """Teste l'interface Streamlit sans charger les modèles réels."""
    features = sorted([
        "MonthlyCharges",
        "SeniorCitizen",
        "gender_Male",
        *YES_NO_COLUMNS,
        *(
            f"{k}_{v}"
            for k, levels in CATEGORICAL_LEVELS.items()
            for v in levels[1:]
        ),
    ])

    labels = {
        "cox_ph": "Cox PH",
        "rsf": "Random Survival Forest",
        "deepsurv": "DeepSurv",
        "logistic_hazard": "Logistic-Hazard",
    }

    profiles = []

    def transform(frame):
        assert frame.shape == (1, 21)
        assert list(frame.columns) == features

        profiles.append(frame.iloc[0].copy())

        return frame

    scaler = SimpleNamespace(transform=transform)

    bundle = {
        "manifest": {
            "features": features,
            "calibration_horizon": 24,
            "validated_time_max": 55,
            "models": {
                k: {"label": v}
                for k, v in labels.items()
            },
            "winner": "deepsurv",
        },
        "cox_ph": (Model(40), scaler),
        "rsf": (Model(80), scaler),
        "deepsurv": (Model(30), scaler),
        "logistic_hazard": (Model(20), scaler),
    }

    monkeypatch.setattr(demo, "load_artifacts", lambda: bundle)

    page = AppTest.from_string(
        "from app.streamlit_app import main\nmain()",
        default_timeout=60,
    )

    page.run()

    assert not page.exception and not page.error

    assert [m.value for m in page.metric] == [
        "40,00 %",
        "60,00 %",
        "30 mois",
    ]

    assert len(page.dataframe[0].value) == 4
    assert profiles[-1]["Contract_One year"] == 0

    # Changement de l'horizon de prédiction.
    page.slider[0].set_value(36).run()

    assert not page.exception and not page.error

    assert [m.value for m in page.metric] == [
        "54,29 %",
        "45,71 %",
        "30 mois",
    ]

    # Changement du contrat client.
    contract = next(
        w for w in page.sidebar.selectbox
        if w.label == "Type de contrat"
    )

    contract.set_value("One year").run()

    assert not page.exception and not page.error
    assert profiles[-1]["Contract_One year"] == 1

    # Passage du mode comparatif au mode individuel.
    toggle = next(
        w for w in page.checkbox
        if w.label == "Comparer les quatre modèles"
    )

    toggle.uncheck().run()

    assert not page.exception and not page.error
    assert len(page.dataframe) == 0
    assert len(page.metric) == 3
