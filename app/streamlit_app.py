"""Application Streamlit de prédiction du churn par analyse de survie."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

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
    """Compare les prédictions des quatre modèles pour un même profil."""
    bundle = load_artifacts()
    manifest = bundle["manifest"]
    models = manifest["models"]
    names = list(models)

    maximum = int(manifest["validated_time_max"])
    default_horizon = int(manifest["calibration_horizon"])

    left, right = st.columns([2, 1])

    selected = left.selectbox(
        "Modèle principal",
        names,
        index=names.index(manifest["winner"]),
        format_func=lambda key: models[key]["label"],
    )

    horizon = right.slider(
        "Horizon de prédiction (mois)",
        min_value=2,
        max_value=maximum,
        value=default_horizon,
    )

    compare = st.checkbox(
        "Comparer les quatre modèles",
        value=True,
    )

    st.caption(
        "DeepSurv a été sélectionné selon le plus faible IBS moyen "
        "en validation croisée à cinq folds."
        if manifest["winner"] == "deepsurv"
        else "Modèle par défaut sélectionné par validation croisée."
    )

    encoded = encode_profile(profile, manifest["features"])

    curves = []
    rows = []

    for key in names:
        model, scaler = bundle[key]

        X = scaler.transform(encoded)

        times, survival, median = predict_curve(
            model,
            X,
            horizon,
            maximum,
        )

        label = models[key]["label"]

        retention = float(
            survival[np.searchsorted(times, horizon)]
        )

        rows.append({
            "Modèle": label,
            "Résiliation": percent(1.0 - retention),
            "Maintien": percent(retention),
            "Médiane": (
                "Non atteinte" if median is None
                else f"{median:g} mois"
            ),
        })

        curves.append(pd.DataFrame({
            "mois": times,
            "maintien": survival,
            "risque": 1.0 - survival,
            "modele": label,
        }))

    row = rows[names.index(selected)]

    st.divider()

    a, b, c = st.columns(3)

    a.metric(
        f"Résiliation à {horizon} mois",
        row["Résiliation"],
    )

    b.metric(
        f"Maintien à {horizon} mois",
        row["Maintien"],
    )

    c.metric(
        "Durée médiane estimée",
        row["Médiane"],
    )

    st.subheader(f"Courbe de survie — {row['Modèle']}")

    data = pd.concat(curves, ignore_index=True)

    visible = (
        data if compare
        else data[data.modele == row["Modèle"]]
    )

    labels = [item["Modèle"] for item in rows]
    colors = ["#2563EB", "#B45309", "#008270", "#9333EA"]

    if not compare:
        colors = [colors[names.index(selected)]]
        labels = [row["Modèle"]]

    base = alt.Chart(visible).encode(
        x=alt.X(
            "mois:Q",
            title="Mois depuis la souscription",
            scale=alt.Scale(domain=[0, maximum]),
        ),
        y=alt.Y(
            "maintien:Q",
            title="Probabilité de maintien",
            axis=alt.Axis(format=".0%"),
            scale=alt.Scale(domain=[0, 1]),
        ),
        color=alt.Color(
            "modele:N",
            legend=alt.Legend(
                title=None,
                orient="bottom",
            ),
            scale=alt.Scale(
                domain=labels,
                range=colors,
            ),
        ),
    )

    lines = base.mark_line(
        interpolate="step-after",
    ).encode(
        strokeWidth=alt.condition(
            alt.datum.modele == row["Modèle"],
            alt.value(4),
            alt.value(2),
        )
    )

    points = base.mark_circle(size=90).encode(
        opacity=alt.condition(
            alt.datum.mois == horizon,
            alt.value(1),
            alt.value(0.01),
        ),
        tooltip=[
            alt.Tooltip("modele:N", title="Modèle"),
            alt.Tooltip("mois:Q", title="Mois"),
            alt.Tooltip(
                "maintien:Q",
                title="Maintien",
                format=".2%",
            ),
            alt.Tooltip(
                "risque:Q",
                title="Résiliation",
                format=".2%",
            ),
        ],
    )

    rule = alt.Chart(
        pd.DataFrame({"x": [horizon], "y": [0.5]})
    ).mark_rule(
        color="#8291A5",
        strokeDash=[5, 4],
    )

    chart = (
        rule.encode(x="x:Q")
        + rule.encode(y="y:Q")
        + lines
        + points
    ).properties(
        height=350,
    ).configure_view(
        stroke=None,
    )

    st.altair_chart(chart, use_container_width=True)

    st.caption(
        "Survolez les courbes pour explorer les prédictions. "
        "La ligne horizontale représente le seuil médian de 50 %."
    )

    if row["Médiane"] == "Non atteinte":
        st.info(
            f"Pour {row['Modèle']}, la probabilité de maintien reste "
            f"supérieure à 50 % jusqu'à {maximum} mois."
        )
    else:
        st.info(
            f"Pour {row['Modèle']}, la durée médiane estimée "
            f"est de {row['Médiane']}."
        )

    if compare:
        st.subheader(
            f"Comparaison des modèles à {horizon} mois"
        )

        st.dataframe(
            pd.DataFrame(rows),
            hide_index=True,
            use_container_width=True,
        )

    st.download_button(
        label="Exporter les quatre courbes (CSV)",
        data=data.to_csv(index=False).encode("utf-8-sig"),
        file_name="survie_profil.csv",
        mime="text/csv",
    )

    with st.expander("Comprendre les résultats"):
        st.markdown(
            """
            **Maintien** — probabilité estimée de conserver son abonnement
            au-delà de l'horizon sélectionné.

            **Résiliation** — probabilité cumulée de résiliation
            avant ou à cet horizon.

            **Médiane** — premier mois où la probabilité de maintien
            atteint 50 % ou moins.

            **Comparaison** — les quatre modèles utilisent les mêmes
            caractéristiques client et leurs normaliseurs respectifs.

            **Limite** — les résultats illustrent des associations
            prédictives et ne démontrent pas de relation causale.
            """
        )

    st.caption(
        "Les durées sont mesurées depuis la souscription. "
        "Elles ne représentent pas la durée restante "
        "d'un abonnement déjà en cours."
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
