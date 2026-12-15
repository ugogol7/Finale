"""Page : Données.

Chargement du jeu de données (fichier par défaut ou import Excel), aperçu, description,
filtre par matériau et choix des PA (entrées) et PE (sorties).

Partage avec les autres pages (st.session_state) :
    "df" : DataFrame filtré ; "PA" : liste des entrées ; "PE" : liste des sorties ;
    "source_donnees" : nom du fichier utilisé.
"""

import os
import sys

import streamlit as st

# Rend le dossier racine du projet importable (core/...)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import constants as C
from core import data_loader as DL

st.set_page_config(page_title="Données - Semelle de running", page_icon="👟", layout="wide")
st.title("Données")


@st.cache_data
def _charger_defaut(chemin):
    return DL.charger_excel(chemin)


# --- 1. Source des données -----------------------------------------------
st.header("1. Source des données")
fichier = st.file_uploader(
    "Importer un autre fichier Excel (.xlsx). Sans import, le jeu généré par le modèle physique est utilisé.",
    type=["xlsx"],
)

try:
    if fichier is not None:
        df_brut = DL.charger_excel(fichier)
        source = fichier.name
    else:
        df_brut = _charger_defaut(str(DL.CHEMIN_DEFAUT))
        source = DL.CHEMIN_DEFAUT.name
except FileNotFoundError:
    st.error(f"Fichier par défaut introuvable : {DL.CHEMIN_DEFAUT}. "
             "Générez-le avec `python -m core.dataset` ou importez un fichier Excel.")
    st.stop()
except Exception as err:   # fichier illisible ou mal formé
    st.error(f"Impossible de lire le fichier : {err}")
    st.stop()

st.success(f"Fichier chargé : **{source}**")

# --- 2. Filtre par matériau ----------------------------------------------
st.header("2. Filtre par matériau")
liste_mat = DL.materiaux(df_brut)
if liste_mat:
    choix_mat = st.multiselect("Matériaux conservés", liste_mat, default=liste_mat)
    if not choix_mat:
        st.warning("Aucun matériau sélectionné.")
        st.stop()
    df = DL.filtrer_materiau(df_brut, choix_mat)
else:
    st.info(f"Pas de colonne « {DL.COL_MATERIAU} » : aucun filtre possible.")
    df = df_brut

# --- 3. Aperçu et description --------------------------------------------
st.header("3. Aperçu et description")
c1, c2, c3 = st.columns(3)
c1.metric("Lignes", len(df))
c2.metric("Colonnes", df.shape[1])
c3.metric("Valeurs manquantes", int(df.isna().sum().sum()))

st.dataframe(C.renommer_colonnes(df.head(100)), width="stretch")
st.caption("Aperçu des 100 premières lignes. Les colonnes sont affichées avec leur libellé et leur "
           "unité ; le fichier Excel garde les noms techniques (tableau ci-dessous).")

with st.expander("Colonnes, types et valeurs manquantes", expanded=True):
    res = DL.resume(df).rename(columns={"colonne": "nom technique (fichier Excel)"})
    res.insert(0, "colonne", res["nom technique (fichier Excel)"].map(C.libelle))
    st.dataframe(res, width="stretch", hide_index=True)

if liste_mat and DL.COL_MATERIAU in df.columns:
    st.write("Nombre de lignes par matériau :")
    st.dataframe(df[DL.COL_MATERIAU].value_counts().rename("lignes")
                 .rename_axis(C.libelle(DL.COL_MATERIAU)), width="content")

# --- 4. Choix des PA et des PE --------------------------------------------
st.header("4. Choix des paramètres d'action (PA) et d'évaluation (PE)")
num = DL.colonnes_numeriques(df)
st.caption("Seules les colonnes numériques sont proposées. Une variable ne peut pas être à la fois PA et PE.")

# Valeurs initiales : dernière sélection enregistrée, sinon sélection par défaut.
# Les clés des widgets sont nettoyées avant affichage (colonnes absentes, variables déjà en PA).
if "_w_pa" not in st.session_state:
    st.session_state["_w_pa"] = st.session_state.get("PA", DL.PA_DEFAUT)
st.session_state["_w_pa"] = [c for c in st.session_state["_w_pa"] if c in num]

pa = st.multiselect("PA (entrées du modèle)", num, key="_w_pa", format_func=C.libelle)
options_pe = [c for c in num if c not in pa]

if "_w_pe" not in st.session_state:
    st.session_state["_w_pe"] = st.session_state.get("PE", DL.PE_DEFAUT)
st.session_state["_w_pe"] = [c for c in st.session_state["_w_pe"] if c in options_pe]

pe = st.multiselect("PE (sorties du modèle)", options_pe, key="_w_pe", format_func=C.libelle)

problemes = DL.verifier_selection(pa, pe, df)
for p in problemes:
    st.warning(p)


def _liste(cols):
    return ", ".join(C.libelle(c, False) for c in cols)

# --- 5. Partage avec les autres pages -------------------------------------
st.session_state["df"] = df
st.session_state["source_donnees"] = source
if not problemes:
    st.session_state["PA"] = list(pa)
    st.session_state["PE"] = list(pe)
    st.success(f"Enregistré pour les autres pages : {len(df)} lignes, "
               f"{len(pa)} PA ({_liste(pa)}), {len(pe)} PE ({_liste(pe)}).")
