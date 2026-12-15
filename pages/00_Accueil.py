"""Page : Accueil « Trouve ta semelle ».

Parcours en trois étapes (profil, envie, budget) puis résultat, en langage simple. Le calcul est celui de
core/conseil.py, directement avec le modèle physique ; l'affichage du résultat est dans core/interface.py.
Les détails (pourquoi ce matériau, limites, méthode et hypothèses) sont dans des sections repliables.
La démarche technique en 6 étapes du projet est conservée en bas de page, dans une section repliable.

Lit et écrit dans st.session_state : "parcours" (réponses), "parcours_etape" (1 à 4).
Lit : "visites" (rempli par app.py), "df", "metamodele", "opt_resultats".
"""
import os
import sys

import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import constants as C      # noqa: E402
from core import conseil as K        # noqa: E402
from core import data_loader as DL   # noqa: E402
from core import interface as UI     # noqa: E402
from core import surrogate as S      # noqa: E402

st.set_page_config(page_title="Trouve ta semelle - Semelle de running", page_icon=UI.ICONE, layout="wide")

with st.container(key="hero"):
    st.title("Optimisation d'une semelle de running", anchor=False)
    st.header("Trouve ta semelle", anchor=False)
    st.write("Trois questions, et on te propose la mousse et l'épaisseur de semelle qui te correspondent.")

NOMS_ETAPES = ["Ton profil", "Ton envie", "Ton budget", "Ton conseil"]
TEXTES_ENVIES = {
    "Amorti et confort": "Le choc le plus doux possible sous le talon.",
    "Performance et retour d'énergie": "Une mousse qui te renvoie un maximum d'énergie.",
    "Légèreté": "Le moins de poids possible au pied.",
    "Polyvalent": "Un bon équilibre entre tout ça.",
}
# Réponses gardées dans un dictionnaire : les widgets d'une étape masquée sont oubliés par Streamlit.
rep = st.session_state.setdefault("parcours", {
    "masse": int(C.M_COUREUR_REF), "allure": None, "pointure": None, "envie": "Polyvalent",
    "budget": 130, "robuste": False})
etape = st.session_state.setdefault("parcours_etape", 1)


def _aller(n):
    st.session_state["parcours_etape"] = n


UI.etapes(NOMS_ETAPES, etape)

if etape < 4:
    with st.container(border=True):
        if etape == 1:
            st.subheader("Parle-nous de toi", anchor=False)
            rep["masse"] = st.slider("Ton poids (kg)", int(C.PLAGE_MASSE_COUREUR[0]),
                                     int(C.PLAGE_MASSE_COUREUR[1]), rep["masse"], key="p_masse")
            c1, c2 = st.columns(2)
            rep["allure"] = UI.choix_allure(c1, rep["allure"], key="p_allure")
            rep["pointure"] = UI.choix_pointure(c2, rep["pointure"], key="p_pointure")
            if K.avertissements_profil(rep["masse"], rep["allure"]):
                st.info("Ton profil sort un peu du domaine où notre modèle a été comparé à des mesures. Tu "
                        "auras un conseil, mais il sera à prendre avec plus de prudence.",
                        icon=":material/info:")
        elif etape == 2:
            st.subheader("Qu'est-ce que tu cherches en priorité ?", anchor=False)
            envies = list(C.ENVIES)
            rep["envie"] = st.radio("Ton envie", envies, index=envies.index(rep["envie"]),
                                    captions=[TEXTES_ENVIES[e] for e in envies], key="p_envie",
                                    label_visibility="collapsed")
        else:
            st.subheader("Combien veux-tu mettre dans ta paire ?", anchor=False)
            rep["budget"] = st.slider("Ton budget (€)", *C.PLAGE_BUDGET, rep["budget"], step=10,
                                      key="p_budget")
            gamme = C.gamme_du_budget(rep["budget"])
            st.caption(f"{gamme} ({C.BUDGETS[gamme]['texte']}) : mousses possibles, "
                       f"{', '.join(C.BUDGETS[gamme]['materiaux'])}.")
        with st.container(horizontal=True, horizontal_alignment="distribute"):
            st.button("Retour", on_click=_aller, args=(etape - 1,), disabled=etape == 1,
                      icon=":material/arrow_back:", key="p_retour")
            st.button("Continuer" if etape < 3 else "Voir mon conseil", on_click=_aller,
                      args=(etape + 1,), type="primary", key="p_suite")
else:
    with st.container(horizontal=True, vertical_alignment="center", horizontal_alignment="distribute"):
        rep["robuste"] = st.toggle(
            "Je veux que ça tienne même si la mousse est plus souple que prévu", rep["robuste"],
            key="p_robuste", help="La vraie mousse peut différer de notre estimation. Avec cette option, la "
            "semelle respecte les limites même si la mousse est 30 % plus souple ou plus ferme. Le calcul "
            "est un peu plus long.")
        st.button("Modifier mes réponses", on_click=_aller, args=(1,), icon=":material/edit:",
                  key="p_modifier")
    with st.spinner("On essaie des dizaines de semelles pour toi (quelques secondes)..."):
        r = UI.conseil(rep["masse"], rep["envie"], rep["budget"], rep["allure"], rep["pointure"],
                       rep["robuste"])
    UI.afficher_conseil(r, "accueil")
    st.subheader("Pour aller plus loin", anchor=False)
    UI.details_conseil(r)
    UI.methode_et_hypotheses(r)
    UI.liens_techniques()
st.caption(UI.AVIS)

# ---------------------------------------------------------------------------
# Démarche technique du projet (ancien parcours guidé de l'accueil)
# ---------------------------------------------------------------------------
visites = st.session_state.get("visites", set())
meta = st.session_state.get("metamodele")
res = st.session_state.get("opt_resultats")

# (page, fichier, état, terminé ?, aide)
demarche = [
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

with st.expander("Sous le capot : la démarche technique du projet", icon=":material/engineering:"):
    st.markdown("**Chaîne de calcul** : modèle physique → jeu de données → métamodèle → optimisation "
                "SLSQP sous contraintes → vérification de l'optimum avec le modèle physique.")
    n_faits = sum(e[3] for e in demarche)
    st.progress(n_faits / len(demarche), text=f"{n_faits} étape(s) sur {len(demarche)}")
    for i, (nom, fichier, etat, fait, aide) in enumerate(demarche, start=1):
        c1, c2, c3 = st.columns([2, 2, 5])
        with c1:
            UI.lien(fichier, f"{i}. {nom}", ":material/check_circle:" if fait
                    else ":material/radio_button_unchecked:")
        c2.markdown(etat)
        c3.caption(aide)
    suivante = next((e for e in demarche if not e[3]), None)
    if suivante:
        st.info(f"Étape suivante conseillée : **{suivante[0]}**. {suivante[4]}")
    else:
        st.success("Parcours terminé : toutes les étapes ont été faites.")
