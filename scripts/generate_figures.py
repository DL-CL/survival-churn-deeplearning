"""Génération reproductible des figures scientifiques de la Feature 4."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from matplotlib.ticker import FuncFormatter, PercentFormatter

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "models"
OUT = ROOT / "docs" / "figures"
DATASET = ROOT / "data" / "raw" / "telco-customer-churn.csv"

COLORS = {
    "cox_ph": "#245CD1",
    "rsf": "#AB5100",
    "deepsurv": "#00786B",
    "logistic_hazard": "#8230C9",
}

INK = "#163146"


def check(condition, message):
    """Interrompt la génération si les données sont incohérentes."""
    if not condition:
        raise ValueError(message)


def save(fig, name):
    """Enregistre une figure haute résolution."""
    destination = OUT / name

    fig.savefig(
        destination,
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.24,
        facecolor="white",
    )

    plt.close(fig)

    print(f"Figure générée : {destination.name}")


def configure_style():
    """Définit une identité graphique commune."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#E4EBEF",
        "grid.linewidth": 0.8,
        "axes.titleweight": "bold",
        "axes.titlepad": 14,
        "axes.titlesize": 15,
        "axes.labelsize": 11,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "legend.fontsize": 10,
    })


def plot_contracts(raw):
    """Estime les courbes de Kaplan-Meier par type de contrat."""
    fig, ax = plt.subplots(figsize=(10, 5.6))

    groups = {
        "Month-to-month": "Mensuel",
        "One year": "Un an",
        "Two year": "Deux ans",
    }

    palette = ["#AB5100", "#245CD1", "#00786B"]

    check(
        set(raw["Contract"]) == set(groups),
        "Types de contrat inattendus.",
    )

    check(
        raw["Churn"].isin(["Yes", "No"]).all(),
        "Événement de résiliation invalide.",
    )

    print("\n===== CENSURE PAR CONTRAT =====")

    for (key, label), color in zip(
        groups.items(), palette, strict=True
    ):
        part = raw.loc[raw["Contract"] == key]
        events = part["Churn"].eq("Yes")

        km = KaplanMeierFitter()

        km.fit(
            durations=part["tenure"],
            event_observed=events,
            label=f"{label} (n = {len(part)})",
        )

        km.plot_survival_function(
            ax=ax,
            color=color,
            ci_alpha=0.13,
            linewidth=2.2,
        )

        print(
            f"{label} | n={len(part)}"
            f" | churn={int(events.sum())}"
            f" | censurés={int((~events).sum())}"
            f" | taux de censure={1 - events.mean():.2%}"
        )

    ax.set(
        title="Maintien de l'abonnement par type de contrat",
        xlabel="Mois depuis la souscription",
        ylabel="Survie estimée par Kaplan-Meier",
        xlim=(0, raw["tenure"].max()),
        ylim=(0, 1.025),
    )

    ax.set_xticks(
        np.arange(0, raw["tenure"].max() + 1, 6)
    )

    ax.yaxis.set_major_formatter(PercentFormatter(1, 0))

    ax.legend(
        loc="lower left",
        title="Bandes de confiance à 95 %",
        frameon=False,
    )

    save(fig, "01_kaplan_meier_contract.png")


def plot_survival(curves, labels):
    """Compare les survies moyennes prédites au Kaplan-Meier du test."""
    fig, ax = plt.subplots(figsize=(10, 5.6))

    for key, color in COLORS.items():
        ax.plot(
            curves["time"],
            curves[key],
            "o-",
            markersize=4,
            linewidth=1.8,
            color=color,
            label=labels[key],
        )

    ax.plot(
        curves["time"],
        curves["km_observed"],
        "s--",
        color=INK,
        markersize=4,
        linewidth=2,
        label="Kaplan-Meier sur le test",
    )

    ax.set(
        title="Survie moyenne prédite et survie observée sur le jeu de test",
        xlabel="Mois depuis la souscription",
        ylabel="Probabilité de maintien",
    )

    ax.yaxis.set_major_formatter(PercentFormatter(1, 0))

    ax.set_xticks(
        [2, 6, 12, 18, 24, 30, 36, 42, 48, 55]
    )

    ax.legend(frameon=False, loc="lower left")

    fig.text(
        0.125,
        -0.055,
        "Les segments relient les 20 instants évalués de 2 à 55 mois.",
        color=INK,
        fontsize=10,
    )

    save(fig, "02_survival_comparison.png")


def plot_calibration(data, labels, scores):
    """Trace la calibration à 24 mois pour les quatre modèles."""
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(9, 8),
        layout="constrained",
    )

    fig.suptitle(
        "Calibration du risque de résiliation à 24 mois",
        weight="bold",
        fontsize=16,
    )

    for ax, (key, color) in zip(
        axes.flat, COLORS.items(), strict=True
    ):
        part = data.loc[
            data["model"] == key
        ].sort_values("risk_pred")

        ax.plot(
            [0, 1],
            [0, 1],
            "--",
            color="#79909E",
            linewidth=1.5,
        )

        ax.plot(
            part["risk_pred"],
            part["churn_obs"],
            "o-",
            color=color,
            linewidth=1.6,
            markersize=6,
        )

        ax.set(
            xlim=(-0.035, 1.02),
            ylim=(-0.035, 1.02),
            aspect="equal",
        )

        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(
                PercentFormatter(1, 0)
            )

        mae = f"{100 * scores[key]:.2f}".replace(".", ",")

        ax.set_title(
            labels[key],
            color=color,
            fontsize=12,
        )

        ax.text(
            0.96,
            0.07,
            f"MAE pondérée {mae} pts",
            ha="right",
            transform=ax.transAxes,
            fontsize=10,
        )

    fig.supxlabel("Risque moyen prédit par groupe")

    fig.supylabel(
        "Risque observé par groupe (1 − Kaplan-Meier)"
    )

    save(fig, "03_calibration_24m.png")


def plot_validation(folds, labels):
    """Compare les moyennes et écarts-types des cinq plis."""
    order = sorted(
        folds,
        key=lambda key: folds[key]["ibs"].mean(),
    )

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(11, 4.8),
        layout="constrained",
    )

    fig.suptitle(
        "Validation croisée stratifiée sur cinq plis",
        fontsize=16,
        weight="bold",
    )

    for ax, metric, title in zip(
        axes,
        ["c_index", "ibs"],
        ["C-index de Harrell ↑", "Brier intégré ↓"],
        strict=True,
    ):
        for i, key in enumerate(order):
            values = folds[key][metric]

            ax.scatter(
                values,
                [i + 0.15] * len(values),
                color=COLORS[key],
                s=25,
                alpha=0.65,
            )

            ax.errorbar(
                values.mean(),
                i,
                xerr=values.std(ddof=1),
                color=COLORS[key],
                fmt="D",
                capsize=5,
                linewidth=2,
            )

        ax.set_yticks(
            range(4),
            [labels[key] for key in order]
            if ax is axes[0]
            else [""] * 4,
        )

        ax.set_ylim(3.55, -0.55)

        ax.set_title(title, fontsize=13)

        ax.xaxis.set_major_formatter(
            FuncFormatter(
                lambda value, _: f"{value:.3f}".replace(".", ",")
            )
        )

        ax.locator_params(axis="x", nbins=5)
        ax.margins(x=0.12)

    fig.supxlabel(
        "Losange et barre = moyenne ± écart-type"
        "     •     Points = scores par pli",
        fontsize=10,
    )

    save(fig, "04_cross_validation.png")


def validate_results(meta, curves, cal, test, cv):
    """Contrôle la cohérence des résultats expérimentaux."""
    check(
        meta["calibration_horizon"] == 24,
        "Horizon de calibration incompatible.",
    )

    check(
        meta["n_splits"] == 5,
        "La validation croisée doit comporter cinq plis.",
    )

    check(
        meta["n_time_points"] == 20,
        "La grille doit comporter vingt instants.",
    )

    check(
        set(cal["model"]) == set(COLORS),
        "Modèles de calibration inattendus.",
    )

    for table in (test, cv):
        check(
            table.index.is_unique and set(table.index) == set(COLORS),
            "Tableau comparatif incomplet ou dupliqué.",
        )

    np.testing.assert_allclose(
        curves["time"],
        np.linspace(2, 55, 20),
    )

    probabilities = curves[
        ["km_observed", *COLORS]
    ].to_numpy()

    check(
        np.isfinite(probabilities).all()
        and (probabilities >= 0).all()
        and (probabilities <= 1).all()
        and (np.diff(probabilities, axis=0) <= 1e-7).all(),
        "Courbes de survie invalides.",
    )

    folds = {}
    scores = {}

    print("===== VALIDATION DES RESULTATS =====")

    for key in COLORS:
        part = cal.loc[cal["model"] == key]

        check(
            part["n"].sum() == meta["n_test"]
            and (part["n"] > 0).all(),
            f"Effectifs de calibration invalides pour {key}.",
        )

        check(
            part["risk_pred"].between(0, 1).all()
            and part["churn_obs"].between(0, 1).all(),
            f"Calibration invalide pour {key}.",
        )

        scores[key] = float(
            np.average(
                np.abs(
                    part["risk_pred"] - part["churn_obs"]
                ),
                weights=part["n"],
            )
        )

        np.testing.assert_allclose(
            scores[key],
            test.loc[key, "calibration_mae"],
            atol=1e-10,
            rtol=1e-9,
        )

        frame = pd.read_csv(
            RESULTS / "cv" / f"{key}.csv"
        ).sort_values("fold")

        check(
            frame["fold"].tolist() == [1, 2, 3, 4, 5],
            f"Plis invalides pour {key}.",
        )

        check(
            frame["n_eval"].sum() == meta["n_train"],
            f"Effectifs de validation invalides pour {key}.",
        )

        check(
            (
                frame["n_reference_train"] + frame["n_eval"]
                == meta["n_train"]
            ).all(),
            f"Découpage incohérent pour {key}.",
        )

        for metric in (
            "c_index",
            "ibs",
            "calibration_mae",
            "c_index_at_horizon",
        ):
            check(
                frame[metric].between(0, 1).all(),
                f"Métrique invalide pour {key} : {metric}.",
            )

            np.testing.assert_allclose(
                [
                    frame[metric].mean(),
                    frame[metric].std(ddof=1),
                ],
                [
                    cv.loc[key, f"{metric}_mean"],
                    cv.loc[key, f"{metric}_std"],
                ],
                atol=1e-10,
                rtol=1e-9,
            )

        folds[key] = frame

        print(
            f"{key} | MAE={scores[key]:.6f}"
            f" | IBS moyen={frame['ibs'].mean():.6f}"
            " | OK"
        )

    return folds, scores


def main():
    """Génère les quatre figures à partir des résultats existants."""
    meta = json.loads(
        (RESULTS / "metadata.json").read_text(encoding="utf-8")
    )

    selection = json.loads(
        (RESULTS / "selection.json").read_text(encoding="utf-8")
    )

    labels = {
        key: meta["models"][key]["label"]
        for key in COLORS
    }

    check(
        hashlib.sha256(DATASET.read_bytes()).hexdigest()
        == meta["dataset_sha256"],
        "Le CSV diffère de celui de l'expérience.",
    )

    raw = pd.read_csv(DATASET)

    check(
        len(raw) == meta["n_train"] + meta["n_test"],
        "Effectif Telco incohérent.",
    )

    curves = pd.read_csv(RESULTS / "survival_curves.csv")

    cal = pd.read_csv(RESULTS / "calibration.csv")

    test = pd.read_csv(
        RESULTS / "holdout_metrics.csv"
    ).set_index("model")

    cv = pd.read_csv(
        RESULTS / "cv_summary.csv"
    ).set_index("model")

    folds, scores = validate_results(
        meta, curves, cal, test, cv
    )

    check(
        selection["criterion"] == "ibs_mean"
        and selection["winner"] == cv["ibs_mean"].idxmin(),
        "Sélection du meilleur modèle incohérente.",
    )

    np.testing.assert_allclose(
        selection["value"],
        cv["ibs_mean"].min(),
        atol=1e-10,
        rtol=1e-9,
    )

    print(f"Modèle sélectionné : {selection['winner']}")

    configure_style()

    OUT.mkdir(parents=True, exist_ok=True)

    plot_contracts(raw)
    plot_survival(curves, labels)
    plot_calibration(cal, labels, scores)
    plot_validation(folds, labels)

    print("\nLes quatre figures ont été générées avec succès.")


if __name__ == "__main__":
    main()
