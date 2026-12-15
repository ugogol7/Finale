"""Point d'entrée de l'application (streamlit run app.py) : menu de navigation.

st.navigation / st.Page donnent des libellés accentués dans le menu (Accueil, Données, Modèle
physique...) tout en gardant des noms de fichiers sans accents dans pages/. Le routeur :
    - régénère le jeu de données par défaut s'il manque (premier lancement en ligne) ;
    - note les pages visitées dans st.session_state["visites"] (parcours guidé de l'accueil) ;
    - exécute la page choisie.
"""
import os
import sys

import streamlit as st

RACINE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, RACINE)

from core import data_loader as DL   # noqa: E402
from core import surrogate as S      # noqa: E402

st.set_page_config(page_title="Semelle de running - GM5", layout="wide")

# (fichier, titre du menu, adresse, icône)
PAGES = [
    ("pages/00_Accueil.py", "Accueil", "accueil", ":material/home:"),
    ("pages/01_Contexte.py", "Contexte", "contexte", ":material/info:"),
    ("pages/02_Modele_physique.py", "Modèle physique", "modele_physique", ":material/functions:"),
    ("pages/03_Donnees.py", "Données", "donnees", ":material/table:"),
    ("pages/04_Analyse.py", "Analyse", "analyse", ":material/analytics:"),
    ("pages/05_Modelisation.py", "Modélisation", "modelisation", ":material/model_training:"),
    ("pages/06_Prediction.py", "Prédiction", "prediction", ":material/query_stats:"),
    ("pages/07_Optimisation.py", "Optimisation", "optimisation", ":material/tune:"),
    ("pages/08_Conseil_coureur.py", "Conseil coureur", "conseil_coureur",
     ":material/directions_run:"),
]

pages = [st.Page(os.path.join(RACINE, f), title=t, url_path=u, icon=i, default=(u == "accueil"))
         for f, t, u, i in PAGES]
page = st.navigation(pages)

if not DL.CHEMIN_DEFAUT.exists():
    with st.spinner("Premier lancement : génération du jeu de données par le modèle physique "
                    "(3000 simulations, environ 15 s)..."):
        try:
            S.assurer_dataset()
        except OSError as err:
            st.error(f"Impossible d'écrire le jeu de données : {err}")

st.session_state.setdefault("visites", set()).add(page.title)
page.run()
