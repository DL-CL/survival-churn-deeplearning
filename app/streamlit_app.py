"""Application Streamlit de prédiction du churn par analyse de survie."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = ROOT / "models"

APP_TITLE = "Prédiction de churn par analyse de survie"

if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


INTERNET_OPTIONS = {
    "OnlineSecurity": "Sécurité en ligne",
    "OnlineBackup": "Sauvegarde en ligne",
    "DeviceProtection": "Protection des appareils",
    "TechSupport": "Assistance technique",
    "StreamingTV": "Streaming TV",
    "StreamingMovies": "Streaming de films",
}


@st.cache_resource(show_spinner=False)
def _read_bundle(root: Path, revision: int) -> dict[str, object]:
    """Charge les modèles locaux et leurs normaliseurs associés."""
    from models.baselines import load_model
    from models.deep_models import DeepSurvModel, LogisticHazardModel

    manifest = json.loads(
        (root / "manifest.json").read_text(encoding="utf-8")
    )

    loaders = {
        "cox_ph": load_model,
        "rsf": load_model,
        "deepsurv": DeepSurvModel.load,
        "logistic_hazard": LogisticHazardModel.load,
    }

    if manifest["schema_version"] != 1:
        raise ValueError("Version du manifeste incompatible.")

    if set(manifest["models"]) != set(loaders):
        raise ValueError("Les quatre modèles sont nécessaires.")

    if manifest["winner"] not in loaders:
        raise ValueError("Modèle sélectionné inconnu.")

    bundle = {"manifest": manifest}

    for name, loader in loaders.items():
        entry = manifest["models"][name]

        model_path = (root / entry["model_file"]).resolve()
        scaler_path = (root / entry["scaler_file"]).resolve()

        if root not in model_path.parents or root not in scaler_path.parents:
            raise ValueError("Chemin d'artefact invalide.")

        model = loader(model_path)
        scaler = joblib.load(scaler_path)

        expected = manifest["features"]

        if list(scaler.feature_names) != expected:
            raise ValueError(f"Normaliseur incompatible pour {name}.")

        if list(model.feature_names_) != expected:
            raise ValueError(f"Variables incompatibles pour {name}.")

        bundle[name] = (model, scaler)

    return bundle


def load_artifacts(
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> dict[str, object]:
    """Charge les artefacts générés par le pipeline expérimental."""
    root = artifacts_dir.resolve()
    manifest_path = root / "manifest.json"

    return _read_bundle(root, manifest_path.stat().st_mtime_ns)


def build_profile_input() -> dict[str, object]:
    """Construit un profil client à partir de la barre latérale."""
    from data.preprocessing import CATEGORICAL_LEVELS

    def choice(key, label, labels):
        levels = CATEGORICAL_LEVELS[key]
        translations = dict(zip(levels, labels, strict=True))

        return st.selectbox(
            label,
            levels,
            format_func=translations.get,
        )

    def flag(label):
        return "Yes" if st.checkbox(label) else "No"

    with st.sidebar:
        st.header("Profil client")

        st.subheader("Abonnement")

        contract = choice(
            "Contract",
            "Type de contrat",
            ["Mensuel", "Un an", "Deux ans"],
        )

        charges = st.number_input(
            "Facture mensuelle ($)",
            min_value=0.0,
            value=65.0,
            step=1.0,
        )

        internet = choice(
            "InternetService",
            "Connexion internet",
            ["DSL", "Fibre optique", "Aucun"],
        )

        payment = choice(
            "PaymentMethod",
            "Mode de paiement",
            [
                "Virement automatique",
                "Carte bancaire automatique",
                "Chèque électronique",
                "Chèque postal",
            ],
        )

        paperless = flag("Facturation électronique")

        st.subheader("Téléphonie")

        phone = st.checkbox("Service téléphonique", value=True)

        lines = (
            flag("Plusieurs lignes")
            if phone
            else "No phone service"
        )

        with st.expander("Services internet", expanded=True):
            services = {
                key: flag(label) if internet != "No"
                else "No internet service"
                for key, label in INTERNET_OPTIONS.items()
            }

            if internet == "No":
                st.caption("Aucune option internet applicable.")

        with st.expander("Informations personnelles"):
            gender = st.selectbox(
                "Genre",
                ["Female", "Male"],
                format_func={"Female": "Femme", "Male": "Homme"}.get,
            )

            senior = int(st.checkbox("Senior"))
            partner = flag("En couple")
            dependents = flag("Personnes à charge")

    return {
        "Contract": contract,
        "MonthlyCharges": charges,
        "InternetService": internet,
        "PaymentMethod": payment,
        "PaperlessBilling": paperless,
        "gender": gender,
        "PhoneService": "Yes" if phone else "No",
        "MultipleLines": lines,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        **services,
    }


def encode_profile(
    profile: dict[str, object],
    features: list[str],
) -> pd.DataFrame:
    """Réutilise le prétraitement historique de la Feature 1."""
    from data.preprocessing import clean_telco, encode_features

    # Champs techniques requis pour la validation du schéma Telco.
    # Ils sont retirés avant toute prédiction.
    row = dict(
        profile,
        tenure=0,
        Churn="No",
        customerID="demo",
        TotalCharges=0.0,
    )

    cleaned = clean_telco(pd.DataFrame([row]))
    encoded = encode_features(cleaned)

    X = encoded.drop(columns=["tenure", "Churn"])

    if list(X.columns) != features:
        raise ValueError(
            "Les variables du profil ne correspondent pas au modèle."
        )

    return X


def predict_curve(
    model,
    X: pd.DataFrame,
    horizon: float,
    maximum: float,
):
    """Calcule la survie mensuelle et la médiane sans extrapolation."""
    if not 0 < horizon <= maximum or not np.isfinite(maximum):
        raise ValueError("Horizon temporel incorrect.")

    times = np.unique(
        np.r_[np.arange(0, maximum), horizon, maximum]
    )

    values = np.asarray(
        model.predict_survival(X, times),
        dtype=float,
    )

    if values.shape != (1, len(times)):
        raise ValueError("Dimensions de prédiction incorrectes.")

    if not np.isfinite(values).all():
        raise ValueError("Prédictions non finies.")

    survival = values[0]

    if (
        (survival < 0).any()
        or (survival > 1).any()
        or (np.diff(survival) > 1e-7).any()
    ):
        raise ValueError("Courbe de survie incohérente.")

    crossing = np.flatnonzero(survival <= 0.5)

    median = (
        float(times[crossing[0]])
        if crossing.size
        else None
    )

    return times, survival, median


def percent(value: float) -> str:
    """Formate une probabilité en pourcentage français."""
    return f"{100 * value:.2f} %".replace(".", ",")


def render_survival_curve(profile: dict[str, object]) -> None:
    """Affiche les indicateurs et la courbe personnalisée."""
    bundle = load_artifacts()
    manifest = bundle["manifest"]

    names = list(manifest["models"])

    name = st.selectbox(
        "Modèle de prédiction",
        names,
        index=names.index(manifest["winner"]),
        format_func=lambda key: manifest["models"][key]["label"],
    )

    st.caption(
        "Le modèle proposé par défaut possède le plus faible IBS "
        "moyen en validation croisée à cinq folds."
    )

    model, scaler = bundle[name]

    encoded = encode_profile(profile, manifest["features"])
    X = scaler.transform(encoded)

    horizon = manifest["calibration_horizon"]
    maximum = manifest["validated_time_max"]

    times, survival, median = predict_curve(
        model, X, horizon, maximum
    )

    retention = float(survival[np.searchsorted(times, horizon)])
    churn = 1.0 - retention

    st.divider()

    left, center, right = st.columns(3)

    left.metric(
        f"Risque de résiliation à {horizon:g} mois",
        percent(churn),
    )

    center.metric(
        f"Maintien à {horizon:g} mois",
        percent(retention),
    )

    right.metric(
        "Durée médiane estimée",
        "Non atteinte" if median is None else f"{median:g} mois",
    )

    st.subheader("Courbe de survie personnalisée")

    fig = Figure(figsize=(10, 4.8), layout="constrained")
    ax = fig.subplots()

    ax.step(
        times,
        100 * survival,
        where="post",
        color="#087970",
        linewidth=2.7,
        label="Probabilité de maintien",
    )

    ax.fill_between(
        times,
        100 * survival,
        step="post",
        color="#0C9288",
        alpha=0.10,
    )

    ax.axhline(
        50,
        color="#64748B",
        linestyle="--",
        linewidth=1.2,
        label="Seuil médian",
    )

    ax.axvline(
        horizon,
        color="#D97706",
        linestyle=":",
        linewidth=1.6,
        label=f"Horizon de {horizon:g} mois",
    )

    ax.scatter(
        [horizon],
        [100 * retention],
        color="#D97706",
        s=65,
        zorder=4,
    )

    ax.set(
        xlim=(0, maximum),
        ylim=(0, 103),
        xlabel="Mois depuis la souscription",
        ylabel="Probabilité de maintien (%)",
    )

    ax.set_xticks(
        np.unique(np.r_[np.arange(0, maximum - 2, 6), horizon, maximum])
    )

    ax.set_yticks(np.arange(0, 101, 20))
    ax.grid(axis="y", alpha=0.20)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower left", frameon=False)

    st.pyplot(fig)

    if median is None:
        st.info(
            f"La probabilité de maintien reste supérieure à 50 % "
            f"jusqu'à {maximum:g} mois. La médiane n'est pas atteinte."
        )
    else:
        st.info(
            f"Le premier mois où la probabilité de maintien atteint "
            f"50 % ou moins est le mois {median:g}."
        )

    with st.expander("Comprendre les résultats"):
        st.markdown(
            """
            **Risque de résiliation** — probabilité estimée de résilier
            avant ou à l'horizon indiqué.

            **Maintien** — probabilité estimée de conserver son abonnement
            au-delà de cet horizon.

            **Durée médiane** — premier mois de la grille où la fonction
            de survie atteint 50 % ou moins.
            """
        )

    st.caption(
        "Estimation exploratoire fondée sur le dataset Telco Customer Churn. "
        "Les durées sont mesurées depuis la souscription. "
        "Elles ne représentent pas la durée restante d'un abonnement en cours."
    )


def main() -> None:
    """Point d'entrée de la démonstration Streamlit."""
    st.set_page_config(
        page_title=APP_TITLE,
        page_icon="📈",
        layout="wide",
    )

    st.title("Analyse de survie client")

    st.write(
        "Estimez la probabilité de maintien d'un abonnement "
        "en fonction du profil client et du modèle sélectionné."
    )

    try:
        profile = build_profile_input()
        render_survival_curve(profile)

    except FileNotFoundError:
        st.error(
            "Artefacts manquants. Vérifiez le dossier models/ "
            "et l'exécution du pipeline expérimental."
        )

    except (ValueError, KeyError, OSError, RuntimeError, TypeError) as exc:
        st.error(f"Prédiction indisponible — {exc}")


if __name__ == "__main__":
    main()
