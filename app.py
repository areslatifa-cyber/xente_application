from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


st.set_page_config(
    page_title="Détection de fraude Xente",
    page_icon="🔎"
)


@st.cache_resource
def charger_modele():
    chemin = Path(__file__).parent / "modele_xente.joblib"
    return joblib.load(chemin)


modele = charger_modele()

st.title("Détection de fraude Xente")

with st.expander("Informations sur le modèle"):
    st.write("**Modèle utilisé :** Forêt aléatoire")
    st.write("**Bibliothèque :** scikit-learn")
    st.write("**Variables utilisées :** Amount et Value")

    st.write("**Paramètres du modèle chargé**")
    st.json({
        "Nombre d’arbres": modele.n_estimators,
        "Profondeur maximale": modele.max_depth,
        "Minimum d’observations par feuille": modele.min_samples_leaf
    })

    st.write("**Résultats sur la validation chronologique**")
    st.write("Précision : 100 %")
    st.write("Rappel : 81,8 %")
    st.write("F1-score : 0,900")

    st.caption(
        "Ces scores proviennent du modèle évalué sur les 20 % "
        "de transactions les plus récentes. Le modèle chargé "
        "a ensuite été réentraîné sur toutes les données étiquetées."
    )

st.write(
    "Saisissez les caractéristiques d'une transaction "
    "pour obtenir la prédiction du modèle."
)

with st.form("formulaire_transaction"):
    montant = st.number_input(
        "Montant de la transaction — Amount (UGX)",
        value=1000.0,
        step=100.0,
        help=(
            "Selon le dictionnaire, un montant positif correspond "
            "à un débit et un montant négatif à un crédit."
        )
    )

    valeur = st.number_input(
        "Valeur de la transaction — Value (UGX)",
        min_value=0.0,
        value=1000.0,
        step=100.0,
        help="Saisir la valeur fournie dans les données."
    )

    analyser = st.form_submit_button("Analyser la transaction")

if analyser:
    transaction = pd.DataFrame({
        "Amount": [montant],
        "Value": [valeur]
    })

    prediction = int(modele.predict(transaction)[0])

    if prediction == 1:
        st.warning("Transaction signalée comme potentiellement frauduleuse.")
    else:
        st.success("Transaction non signalée comme frauduleuse.")

    st.write("Données analysées")
    st.dataframe(transaction, hide_index=True)

st.caption(
    "Prototype pédagogique fondé sur Amount et Value. "
    "Les alertes nécessitent une vérification."
)