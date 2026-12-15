"""Page : Analyse.

Statistiques descriptives, matrice de corrélation (carte de chaleur) et tracé d'un PE
en fonction d'un PA, avec courbe de tendance et aide à l'interprétation.
Données lues dans st.session_state ("df", "PA", "PE"), enregistrées par la page Données.
"""

import os
import sys

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import analysis as AN
from core import constants as C
from core import fiche as F

st.set_page_config(page_title="Analyse - Semelle de running", page_icon="👟", layout="wide")
st.title("Analyse")

# --- Données de la page Données ------------------------------------------
df = st.session_state.get("df")
PA = st.session_state.get("PA")
PE = st.session_state.get("PE")
if df is None or not PA or not PE:
    st.warning("Aucune donnée chargée. Revenez à la page **Données** pour charger le jeu de données "
               "et choisir les PA et les PE.")
    st.stop()

col_mat = "materiau" if "materiau" in df.columns else None
st.caption(f"Source : {st.session_state.get('source_donnees', '?')} — {len(df)} lignes, "
           f"{len(PA)} PA, {len(PE)} PE.")

# --- 1. Statistiques descriptives ----------------------------------------
st.header("1. Statistiques descriptives")
st.dataframe(C.renommer_colonnes(AN.statistiques(df, PA + PE), index=True).style.format("{:.4g}"),
             width="stretch")
if col_mat:
    with st.expander("Médianes par matériau"):
        st.dataframe(C.renommer_colonnes(df.groupby(col_mat, sort=False)[PA + PE].median())
                     .style.format("{:.4g}"), width="stretch")

# --- 2. Corrélations ------------------------------------------------------
st.header("2. Matrice de corrélation")
methode = st.radio(
    "Coefficient", ["pearson", "spearman"], horizontal=True,
    format_func=lambda m: {"pearson": "Pearson (liaison linéaire)",
                           "spearman": "Spearman (liaison monotone, même courbe)"}[m],
)
corr = C.renommer_colonnes(AN.matrice_correlation(df, PA + PE, methode), index=True)
fig_corr = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                     aspect="auto")
fig_corr.update_layout(height=700, coloraxis_colorbar_title="r",
                       title=f"Coefficients de corrélation de {methode.capitalize()}")
st.plotly_chart(fig_corr, width="stretch")
st.caption("Proche de +1 : les deux variables augmentent ensemble ; proche de -1 : l'une augmente "
           "quand l'autre diminue ; proche de 0 : pas de liaison (linéaire pour Pearson, monotone "
           "pour Spearman). Une corrélation entre deux PE signale des objectifs liés ou contradictoires.")
with st.expander("Tableau des corrélations"):
    st.dataframe(corr.style.format("{:.3f}"), width="stretch")

# --- 3. PE en fonction d'un PA --------------------------------------------
st.header("3. Effet d'un PA sur un PE")
c1, c2, c3 = st.columns(3)
pa = c1.selectbox("PA (axe horizontal)", PA, format_func=C.libelle)
pe = c2.selectbox("PE (axe vertical)", PE, format_func=C.libelle)
degre = c3.radio("Courbe de tendance", [1, 2], horizontal=True,
                 format_func=lambda d: "linéaire (degré 1)" if d == 1 else "degré 2")
par_materiau = bool(col_mat) and st.checkbox("Une courbe de tendance par matériau", value=False)

fig = px.scatter(df, x=pa, y=pe, color=col_mat, opacity=0.5,
                 color_discrete_map=F.COULEURS,
                 labels={c: C.libelle(c) for c in (pa, pe, "materiau")},
                 title=f"{C.libelle(pe, False)} en fonction de : {C.libelle(pa, False).lower()}")
fig.update_traces(marker_size=5)
groupes = df.groupby(col_mat, sort=False) if par_materiau else [("tous matériaux", df)]
for nom, sous_df in groupes:
    coefs, r2 = AN.ajuster_tendance(sous_df[pa], sous_df[pe], degre)
    xs, ys = AN.courbe_tendance(sous_df[pa], coefs)
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line_width=3,
                             line_color=F.COULEURS.get(nom, "#1B2430"),
                             name=f"tendance {nom} (R² = {r2:.2f})"))
fig.update_layout(height=550)
st.plotly_chart(fig, width="stretch")

# Aide à l'interprétation
st.subheader("Interprétation")
effet = AN.interpreter_effet(df[pa], df[pe])
nom_pa, nom_pe = f"« {C.libelle(pa, False).lower()} »", f"« {C.libelle(pe, False).lower()} »"
st.info(AN.texte_interpretation(nom_pa, nom_pe, effet))
if col_mat:
    with st.expander("Interprétation par matériau"):
        for nom, sous_df in df.groupby(col_mat, sort=False):
            st.markdown(f"**{nom}** : " + AN.texte_interpretation(
                nom_pa, nom_pe, AN.interpreter_effet(sous_df[pa], sous_df[pe])))
st.caption("Comment lire : le sens vient de la corrélation de Spearman ; la forme compare le R² "
           "des tendances de degré 1 et 2 ; la dispersion vient du R² (≥ 0,8 faible, ≥ 0,5 moyenne, "
           "sinon forte). Les autres PA varient en même temps : une forte dispersion ne veut pas dire "
           "absence d'effet, mais effet masqué par les autres variables. Si les matériaux forment des "
           "nuages séparés, préférer les tendances par matériau.")
