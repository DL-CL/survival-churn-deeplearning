"""Expériences reproductibles de survie sur Telco Customer Churn."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import platform
from importlib.metadata import version
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from lifelines import KaplanMeierFitter

from data.loader import RAW_CSV_PATH, load_telco
from data.preprocessing import (
    SurvivalSplit,
    clean_telco,
    encode_features,
    split_unscaled_survival,
)
from evaluation.compare import (
    compare_models,
    cross_validate_survival,
    evaluate_model,
    fit_model,
)
from evaluation.metrics import calibration_curve, make_time_grid
from models.baselines import CoxPHModel, RandomForestSurvival, save_model
from models.deep_models import DeepSurvModel, LogisticHazardModel

SEED = 42
N_SPLITS = 5
N_POINTS = 20
CALIBRATION_HORIZON = 24.0
TORCH_THREADS = 4

METRIC_COLUMNS = (
    "c_index",
    "ibs",
    "calibration_mae",
    "c_index_at_horizon",
)

DEEP_PARAMETERS = {
    "hidden_layers": [64, 32],
    "dropout": 0.1,
    "seed": SEED,
    "max_epochs": 100,
    "batch_size": 256,
    "early_stopping_patience": 10,
    "learning_rate": 1e-3,
    "verbose": False,
}

MODEL_CONFIGS = {
    "cox_ph": {
        "label": "Cox PH",
        "parameters": {"penalizer": 0.1},
        "validation_fraction": 0.0,
        "format": "joblib",
    },
    "rsf": {
        "label": "Random Survival Forest",
        "parameters": {"n_estimators": 100, "random_state": SEED},
        "validation_fraction": 0.0,
        "format": "joblib",
    },
    "deepsurv": {
        "label": "DeepSurv",
        "parameters": dict(DEEP_PARAMETERS),
        "validation_fraction": 0.15,
        "format": "pt",
    },
    "logistic_hazard": {
        "label": "Logistic-Hazard",
        "parameters": {**DEEP_PARAMETERS, "n_time_bins": 100},
        "validation_fraction": 0.15,
        "format": "pt",
    },
}

MODEL_CLASSES = {
    "cox_ph": CoxPHModel,
    "rsf": RandomForestSurvival,
    "deepsurv": DeepSurvModel,
    "logistic_hazard": LogisticHazardModel,
}

LOGGER = logging.getLogger(__name__)


def make_model(name: str) -> object:
    """Crée une nouvelle instance avec les hyperparamètres fixés."""
    return MODEL_CLASSES[name](**MODEL_CONFIGS[name]["parameters"])


def write_json(path: Path, content: dict[str, Any]) -> None:
    """Écrit un fichier JSON sans laisser de fichier partiellement écrit."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(
        json.dumps(
            content, ensure_ascii=False, indent=2, allow_nan=False
        ).encode("utf-8")
    )
    temporary.replace(path)


def write_csv(path: Path, table: pd.DataFrame) -> None:
    """Écrit un résultat expérimental de manière atomique."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    table.to_csv(temporary, index=False)
    temporary.replace(path)


def source_fingerprint() -> str:
    """Calcule une empreinte du code source utilisé pour l'expérience."""
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()

    for file in sorted(root.rglob("*.py")):
        digest.update(file.relative_to(root).as_posix().encode("utf-8"))
        digest.update(file.read_bytes())

    return digest.hexdigest()


def build_metadata(
    dataset: Path, split: SurvivalSplit
) -> dict[str, Any]:
    """Consigne les données, l'environnement et le protocole."""
    packages = [
        "numpy",
        "pandas",
        "scikit-learn",
        "scikit-survival",
        "lifelines",
        "pycox",
        "torch",
        "torchtuples",
        "joblib",
        "streamlit",
    ]

    return {
        "schema_version": 1,
        "source_sha256": source_fingerprint(),
        "dataset_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "torch_threads": torch.get_num_threads(),
        "versions": {package: version(package) for package in packages},
        "seed": SEED,
        "test_size": 0.2,
        "n_splits": N_SPLITS,
        "n_time_points": N_POINTS,
        "time_quantiles": [0.10, 0.75],
        "calibration_horizon": CALIBRATION_HORIZON,
        "n_train": len(split.X_train),
        "n_test": len(split.X_test),
        "features": list(split.X_train.columns),
        "models": MODEL_CONFIGS,
        "selection_metric": "ibs_mean",
    }


def prepare_output(
    output_dir: Path,
    metadata: dict[str, Any],
) -> None:
    """Empêche de mélanger deux expériences incompatibles."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "metadata.json"

    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))

        if previous != metadata:
            raise ValueError(
                "Configuration différente de l'expérience existante. "
                "Utilisez un autre dossier de sortie."
            )
    else:
        if any(output_dir.iterdir()):
            raise ValueError(
                "Le dossier est non vide mais ne contient pas de métadonnées."
            )

        write_json(path, metadata)


def validate_cv_table(table: pd.DataFrame) -> None:
    """Vérifie qu'un résultat de CV est complet et exploitable."""
    required = {"fold", *METRIC_COLUMNS}

    if not required.issubset(table.columns):
        raise ValueError("Résultat de validation croisée incomplet.")

    if table["fold"].tolist() != list(range(1, N_SPLITS + 1)):
        raise ValueError("Les cinq folds doivent être présents.")

    if not np.isfinite(table[list(METRIC_COLUMNS)].to_numpy()).all():
        raise ValueError("Les métriques de CV doivent être finies.")


def summarize_cv(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Compare les modèles selon la moyenne et l'écart-type des métriques."""
    if set(tables) != set(MODEL_CONFIGS):
        raise ValueError("La validation croisée des quatre modèles est requise.")

    rows = []

    for name, table in tables.items():
        validate_cv_table(table)
        row = {"model": name}

        for metric in METRIC_COLUMNS:
            row[f"{metric}_mean"] = float(table[metric].mean())
            row[f"{metric}_std"] = float(table[metric].std(ddof=1))

        rows.append(row)

    return pd.DataFrame(rows).sort_values(
        ["ibs_mean", "model"]
    ).reset_index(drop=True)


def run_cv(
    split: SurvivalSplit,
    output_dir: Path,
    *,
    resume: bool = False,
) -> pd.DataFrame:
    """Exécute les cinq folds pour chacun des quatre modèles."""
    tables = {}

    for name, config in MODEL_CONFIGS.items():
        path = output_dir / "cv" / f"{name}.csv"

        if path.exists():
            if not resume:
                raise FileExistsError(
                    f"Résultat existant : {path}. Utilisez --resume."
                )

            table = pd.read_csv(path)
            validate_cv_table(table)
            LOGGER.info("Résultat CV réutilisé : %s", name)

        else:
            LOGGER.info("Début CV : %s", config["label"])

            def factory(model_name: str = name) -> object:
                return make_model(model_name)

            table = cross_validate_survival(
                factory,
                split.X_train,
                split.duration_train,
                split.event_train,
                n_splits=N_SPLITS,
                seed=SEED,
                validation_fraction=config["validation_fraction"],
                calibration_horizon=CALIBRATION_HORIZON,
                n_points=N_POINTS,
            )

            validate_cv_table(table)
            write_csv(path, table)

            LOGGER.info(
                "CV terminée : %s | IBS moyen = %.6f",
                name,
                table["ibs"].mean(),
            )

        tables[name] = table

    summary = summarize_cv(tables)
    write_csv(output_dir / "cv_summary.csv", summary)

    write_json(
        output_dir / "selection.json",
        {
            "winner": str(summary.iloc[0]["model"]),
            "criterion": "ibs_mean",
            "value": float(summary.iloc[0]["ibs_mean"]),
            "n_splits": N_SPLITS,
        },
    )

    return summary


def load_cv_selection(output_dir: Path) -> str:
    """Vérifie la sélection issue des quatre validations croisées."""
    tables = {}

    for name in MODEL_CONFIGS:
        path = output_dir / "cv" / f"{name}.csv"

        if not path.is_file():
            raise FileNotFoundError(f"Résultat CV manquant : {path}")

        tables[name] = pd.read_csv(path)

    summary = summarize_cv(tables)
    winner = str(summary.iloc[0]["model"])

    selection = json.loads(
        (output_dir / "selection.json").read_text(encoding="utf-8")
    )

    if (
        selection["winner"] != winner
        or selection["criterion"] != "ibs_mean"
        or not np.isclose(
            selection["value"],
            summary.iloc[0]["ibs_mean"],
            rtol=0,
            atol=1e-12,
        )
    ):
        raise ValueError("La sélection ne correspond pas aux résultats de CV.")

    return winner


def save_artifacts(
    model: object,
    scaler: object,
    name: str,
    output_dir: Path,
) -> dict[str, Any]:
    """Sauvegarde le modèle et son normaliseur associé."""
    config = MODEL_CONFIGS[name]
    directory = output_dir / "artifacts"
    directory.mkdir(parents=True, exist_ok=True)

    model_path = directory / f"{name}.{config['format']}"
    scaler_path = directory / f"{name}.scaler.joblib"

    temp_model = model_path.with_suffix(model_path.suffix + ".tmp")
    temp_scaler = scaler_path.with_suffix(scaler_path.suffix + ".tmp")

    if config["format"] == "joblib":
        save_model(model, temp_model)
    else:
        model.save(temp_model)

    joblib.dump(scaler, temp_scaler)

    temp_model.replace(model_path)
    temp_scaler.replace(scaler_path)

    return {
        "label": config["label"],
        "format": config["format"],
        "model_file": model_path.relative_to(output_dir).as_posix(),
        "scaler_file": scaler_path.relative_to(output_dir).as_posix(),
    }


def run_holdout(
    split: SurvivalSplit,
    output_dir: Path,
) -> pd.DataFrame:
    """Évalue les quatre modèles sur le test final, après la sélection CV."""
    winner = load_cv_selection(output_dir)
    manifest_path = output_dir / "manifest.json"

    if manifest_path.exists():
        raise FileExistsError(
            "L'évaluation finale est déjà terminée dans ce dossier."
        )

    times = make_time_grid(split.duration_train, n_points=N_POINTS)

    km = KaplanMeierFitter().fit(
        split.duration_test,
        event_observed=split.event_test,
    )

    curves = pd.DataFrame({
        "time": times,
        "km_observed": np.asarray(km.predict(times), dtype=float),
    })

    results = {}
    calibrations = []
    artifacts = {}

    for name, config in MODEL_CONFIGS.items():
        LOGGER.info("Entraînement final : %s", config["label"])

        model = make_model(name)

        scaler = fit_model(
            model,
            split.X_train,
            split.duration_train,
            split.event_train,
            validation_fraction=config["validation_fraction"],
            seed=SEED,
        )

        X_test = scaler.transform(split.X_test)

        metrics = evaluate_model(
            model,
            X_test,
            split.duration_test,
            split.event_test,
            times,
            duration_train=split.duration_train,
            event_train=split.event_train,
            calibration_horizon=CALIBRATION_HORIZON,
        )

        results[name] = metrics

        survival = model.predict_survival(X_test, times)
        curves[name] = survival.mean(axis=0)

        horizon_survival = model.predict_survival(
            X_test, np.array([CALIBRATION_HORIZON])
        )[:, 0]

        calibration = calibration_curve(
            1.0 - horizon_survival,
            split.duration_test,
            split.event_test,
            horizon=CALIBRATION_HORIZON,
        )

        calibration.insert(0, "model", name)
        calibrations.append(calibration)

        artifacts[name] = save_artifacts(
            model, scaler, name, output_dir
        )

        LOGGER.info(
            "Holdout : %s | C-index = %.6f | IBS = %.6f",
            name,
            metrics["c_index"],
            metrics["ibs"],
        )

    table = compare_models(results).reset_index()

    write_csv(output_dir / "holdout_metrics.csv", table)

    write_csv(
        output_dir / "calibration.csv",
        pd.concat(calibrations, ignore_index=True),
    )

    write_csv(output_dir / "survival_curves.csv", curves)

    # Le manifeste n'est publié qu'après le succès des quatre modèles.
    write_json(
        manifest_path,
        {
            "schema_version": 1,
            "winner": winner,
            "calibration_horizon": CALIBRATION_HORIZON,
            "validated_time_max": float(times[-1]),
            "features": list(split.X_train.columns),
            "models": artifacts,
        },
    )

    return table


def main() -> None:
    """Point d'entrée du pipeline expérimental."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["cv", "holdout"], default="cv")
    parser.add_argument("--dataset", type=Path, default=RAW_CSV_PATH)
    parser.add_argument("--output-dir", type=Path, default=Path("models"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    torch.set_num_threads(TORCH_THREADS)

    encoded = encode_features(clean_telco(load_telco(args.dataset)))
    split = split_unscaled_survival(encoded, seed=SEED)

    metadata = build_metadata(args.dataset, split)
    prepare_output(args.output_dir, metadata)

    if args.stage == "cv":
        summary = run_cv(split, args.output_dir, resume=args.resume)
        print(summary.to_string(index=False))
        print("Meilleur modèle selon la CV :", summary.iloc[0]["model"])

    else:
        if args.resume:
            parser.error("--resume est réservé à la validation croisée.")

        table = run_holdout(split, args.output_dir)
        print(table.to_string(index=False))


if __name__ == "__main__":
    main()
