"""Page : Accueil (parcours guidé).

Présente la chaîne de calcul et un parcours en 6 étapes (Contexte, Données, Analyse, Modélisation,
Prédiction, Optimisation) avec l'état de chaque étape et un message d'aide.

Lit dans st.session_state : "visites" (rempli par app.py), "df", "metamodele", "opt_resultats".
"""
import os
import sys

import streamlit as st
from streamlit.errors import StreamlitAPIException

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import data_loader as DL   # noqa: E402
from core import surrogate as S      # noqa: E402

st.set_page_config(page_title="Semelle de running - GM5", layout="wide")
st.title("Optimisation d'une semelle de chaussure de running")
st.write("Application d'aide à la conception : modèle physique d'impact, métamodèle par réseau de "
         "neurones (modèle hybride) et optimisation multicritère, nominale ou robuste.")
st.markdown("**Chaîne de calcul** : modèle physique → jeu de données → métamodèle → optimisation "
            "SLSQP sous contraintes → vérification de l'optimum avec le modèle physique.")

visites = st.session_state.get("visites", set())
meta = st.session_state.get("metamodele")
res = st.session_state.get("opt_resultats")

# (page, fichier, état, terminé ?, aide)
etapes = [
    ("Contexte", "pages/01_Contexte.py",
     "consultée" if "Contexte" in visites else "à lire",
     "Contexte" in visites,
     "Le problème, les paramètres d'action (PA) et d'évaluation (PE), les matériaux."),
    ("Données", "pages/03_Donnees.py",
     (f"{len(st.session_state['df'])} lignes sélectionnées" if st.session_state.get("df")
      is not None else ("jeu par défaut disponible" if DL.CHEMIN_DEFAUT.exists()
                        else "jeu de données absent")),
     st.session_state.get("df") is not None,
     "Chargez le jeu de données par défaut ou importez un fichier Excel, puis choisissez les PA "
     "et les PE."),
    ("Analyse", "pages/04_Analyse.py",
     "consultée" if "Analyse" in visites else "à faire",
     "Analyse" in visites,
     "Statistiques, corrélations et effet de chaque PA sur chaque PE."),
    ("Modélisation", "pages/05_Modelisation.py",
     (f"métamodèle prêt ({meta['variante']['mode']}, R² min "
      f"{meta['metriques_mlp']['R2'].min():.3f})" if S.compatible(meta)
      else ("modèle sauvegardé disponible" if S.CHEMIN_DEFAUT.exists() else "à entraîner")),
     S.compatible(meta),
     "Entraînez le métamodèle et comparez-le au MLP complet et à la régression linéaire "
     "(validation croisée, résidus)."),
    ("Prédiction", "pages/06_Prediction.py",
     "consultée" if "Prédiction" in visites else "à faire",
     "Prédiction" in visites,
     "Évaluez une conception : verdict par contrainte, comparaison au modèle physique, fiche."),
    ("Optimisation", "pages/07_Optimisation.py",
     (f"optimum calculé : {res[0].iloc[0]['materiau']}" if res is not None and len(res[0])
      else "à lancer"),
     res is not None,
     "Choisissez une gamme, lancez l'optimisation (nominale ou robuste), explorez le front de "
     "Pareto et téléchargez la fiche de conception."),
]

st.header("Parcours guidé")
n_faits = sum(e[3] for e in etapes)
st.progress(n_faits / len(etapes), text=f"{n_faits} étape(s) sur {len(etapes)}")
for i, (nom, fichier, etat, fait, aide) in enumerate(etapes, start=1):
    c1, c2, c3 = st.columns([2, 2, 5])
    try:
        c1.page_link(fichier, label=f"{i}. {nom}", icon=":material/check_circle:" if fait
                     else ":material/radio_button_unchecked:")
    except StreamlitAPIException:        # page lancée seule, sans le menu de app.py
        c1.markdown(f"**{i}. {nom}**")
    c2.markdown(f"{'✅' if fait else '⏳'} {etat}")
    c3.caption(aide)

suivante = next((e for e in etapes if not e[3]), None)
if suivante:
    st.info(f"Étape suivante conseillée : **{suivante[0]}**. {suivante[4]}")
else:
    st.success("Parcours terminé : toutes les étapes ont été faites.")

st.markdown("""
| Page | Rôle |
|---|---|
| Contexte | problème, PA et PE, matériaux |
| Modèle physique | équations, constantes et sources, application numérique, validation, sensibilité |
| Données | jeu de données (ou import Excel), choix des PA / PE |
| Analyse | statistiques, corrélations, effet des PA sur les PE |
| Modélisation | métamodèle hybride, comparaison au MLP complet et à la régression linéaire, validation croisée |
| Prédiction | PE d'une conception, verdict par contrainte, comparaison au modèle physique, fiche |
| Optimisation | gammes, optimum nominal ou robuste, Pareto interactif, enrichissement, fiche |
| Conseil coureur | masse, envie et budget d'un coureur : matériau et semelle conseillés (indicatif) |
""")
st.caption("INSA Strasbourg, GM5 — Optimisation de la conception avec l'IA.")
