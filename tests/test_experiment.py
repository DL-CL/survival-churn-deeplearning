"""Tests d'orchestration du pipeline expérimental."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from data.preprocessing import SurvivalSplit
from evaluation import experiment


def make_split() -> SurvivalSplit:
    durations = np.array([2.0, 12.0, 24.0, 36.0, 48.0, 60.0, 72.0])
    events = np.array([1, 0, 1, 0, 1, 0, 0])

    return SurvivalSplit(
        X_train=pd.DataFrame({"charge": np.arange(70, dtype=float)}),
        X_test=pd.DataFrame(
            {"charge": np.arange(14, dtype=float)},
            index=np.arange(100, 114),
        ),
        duration_train=np.tile(durations, 10),
        duration_test=np.tile(durations, 2),
        event_train=np.tile(events, 10),
        event_test=np.tile(events, 2),
    )


def make_cv_table(name: str) -> pd.DataFrame:
    ibs_scores = {
        "cox_ph": 0.15,
        "rsf": 0.13,
        "deepsurv": 0.08,
        "logistic_hazard": 0.10,
    }

    return pd.DataFrame({
        "fold": range(1, 6),
        "c_index": [0.9 if name == "cox_ph" else 0.8] * 5,
        "ibs": [ibs_scores[name]] * 5,
        "calibration_mae": [0.05] * 5,
        "c_index_at_horizon": [0.75] * 5,
    })


def write_completed_cv(path: Path) -> None:
    tables = {}

    for name in experiment.MODEL_CONFIGS:
        table = make_cv_table(name)
        experiment.write_csv(path / "cv" / f"{name}.csv", table)
        tables[name] = table

    experiment.write_csv(
        path / "cv_summary.csv",
        experiment.summarize_cv(tables),
    )

    experiment.write_json(path / "selection.json", {
        "winner": "deepsurv",
        "criterion": "ibs_mean",
        "value": 0.08,
        "n_splits": 5,
    })


@pytest.mark.parametrize("name", list(experiment.MODEL_CONFIGS))
def test_model_factory_creates_new_instances(name: str) -> None:
    first = experiment.make_model(name)
    second = experiment.make_model(name)

    assert first is not second
    assert type(first) is type(second)


def test_output_metadata_compatibility(tmp_path: Path) -> None:
    experiment.prepare_output(tmp_path, {"seed": 42})
    experiment.prepare_output(tmp_path, {"seed": 42})

    with pytest.raises(ValueError, match="Configuration différente"):
        experiment.prepare_output(tmp_path, {"seed": 7})


def test_output_rejects_untracked_experiment(tmp_path: Path) -> None:
    (tmp_path / "old.txt").write_text("old", encoding="utf-8")

    with pytest.raises(ValueError, match="non vide"):
        experiment.prepare_output(tmp_path, {"seed": 42})


def test_cv_selection_uses_ibs() -> None:
    tables = {
        name: make_cv_table(name)
        for name in experiment.MODEL_CONFIGS
    }

    summary = experiment.summarize_cv(tables)

    assert summary.iloc[0]["model"] == "deepsurv"
    assert summary.iloc[0]["ibs_mean"] == pytest.approx(0.08)


def test_cv_requires_all_four_models() -> None:
    with pytest.raises(ValueError, match="quatre modèles"):
        experiment.summarize_cv({"cox_ph": make_cv_table("cox_ph")})


def test_cv_rejects_missing_fold() -> None:
    table = make_cv_table("cox_ph").iloc[:-1]

    with pytest.raises(ValueError, match="cinq folds"):
        experiment.validate_cv_table(table)


def test_cv_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    split = make_split()
    calls = []

    def fake_cv(factory, X, duration, event, **kwargs):
        name = factory()

        assert X is split.X_train
        assert np.array_equal(duration, split.duration_train)
        assert np.array_equal(event, split.event_train)
        assert kwargs["n_splits"] == 5
        assert kwargs["validation_fraction"] == (
            experiment.MODEL_CONFIGS[name]["validation_fraction"]
        )

        calls.append(name)
        return make_cv_table(name)

    monkeypatch.setattr(experiment, "make_model", lambda name: name)
    monkeypatch.setattr(experiment, "cross_validate_survival", fake_cv)

    first = experiment.run_cv(split, tmp_path)

    assert len(calls) == 4
    assert first.iloc[0]["model"] == "deepsurv"

    second = experiment.run_cv(split, tmp_path, resume=True)

    assert len(calls) == 4
    pd.testing.assert_frame_equal(first, second)

    with pytest.raises(FileExistsError):
        experiment.run_cv(split, tmp_path)


def test_holdout_requires_completed_cv(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Résultat CV manquant"):
        experiment.run_holdout(make_split(), tmp_path)

    assert not (tmp_path / "manifest.json").exists()


def test_holdout_rejects_inconsistent_winner(tmp_path: Path) -> None:
    write_completed_cv(tmp_path)

    experiment.write_json(tmp_path / "selection.json", {
        "winner": "cox_ph",
        "criterion": "ibs_mean",
        "value": 0.15,
        "n_splits": 5,
    })

    with pytest.raises(ValueError, match="sélection"):
        experiment.run_holdout(make_split(), tmp_path)


class DummySurvivalModel:
    """Modèle léger utilisé uniquement pour tester l'orchestration."""

    def fit(
        self,
        X: pd.DataFrame,
        duration: np.ndarray,
        event: np.ndarray,
        val_data=None,
    ) -> DummySurvivalModel:
        assert X.index.max() < 100

        if val_data is not None:
            assert val_data[0].index.max() < 100
            assert set(X.index).isdisjoint(val_data[0].index)

        self.model = True

        return self

    def predict_risk(self, X: pd.DataFrame) -> np.ndarray:
        return np.ones(len(X))

    def predict_survival(
        self, X: pd.DataFrame, times: np.ndarray
    ) -> np.ndarray:
        return np.full((len(X), len(times)), 0.8)

    def save(self, path: Path) -> None:
        path.write_bytes(b"synthetic-test-model")


def test_holdout_outputs_and_artifacts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_completed_cv(tmp_path)

    monkeypatch.setattr(
        experiment,
        "make_model",
        lambda name: DummySurvivalModel(),
    )

    result = experiment.run_holdout(make_split(), tmp_path)

    assert len(result) == 4
    assert result["c_index"].tolist() == pytest.approx([0.5] * 4)

    manifest = json.loads(
        (tmp_path / "manifest.json").read_text(encoding="utf-8")
    )

    assert manifest["winner"] == "deepsurv"
    assert set(manifest["models"]) == set(experiment.MODEL_CONFIGS)

    for entry in manifest["models"].values():
        assert (tmp_path / entry["model_file"]).is_file()
        scaler = joblib.load(tmp_path / entry["scaler_file"])

        assert scaler.feature_names == ("charge",)

    assert (tmp_path / "holdout_metrics.csv").is_file()

    calibration = pd.read_csv(tmp_path / "calibration.csv")
    assert calibration.groupby("model")["n"].sum().tolist() == [14] * 4

    curves = pd.read_csv(tmp_path / "survival_curves.csv")
    assert len(curves) == 20

    with pytest.raises(FileExistsError):
        experiment.run_holdout(make_split(), tmp_path)
