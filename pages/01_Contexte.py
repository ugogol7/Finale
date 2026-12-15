"""Page : Contexte.

Problème mécanique, paramètres d'action (PA) et d'évaluation (PE), matériaux, conditions de
référence, objectifs et plan de l'application. Les valeurs sont lues dans core/constants.py.
"""

import os
import sys

import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import constants as C

st.set_page_config(page_title="Contexte - Semelle de running", page_icon="👟", layout="wide")
st.title("Contexte")

# --- 1. Problème -----------------------------------------------------------------
st.header("1. Problème mécanique")
st.markdown(
    "À chaque foulée d'un coureur qui attaque par le talon, la semelle intermédiaire de la "
    "chaussure encaisse un choc : elle s'écrase, freine la masse qui arrive sur le sol, puis "
    "restitue une partie de l'énergie stockée. La conception de ce bloc de mousse au talon est un "
    "**compromis** : une semelle souple réduit le pic d'effort mais risque de s'écraser "
    "jusqu'au bout (talonnage) ; une semelle épaisse et dense protège mieux mais pèse et coûte plus.")
st.info("**Question technique** : quelle épaisseur, quelle densité de mousse, quelle surface d'appui "
        "et quel matériau choisir pour réduire le pic d'effort à l'impact du talon, sans talonnage, "
        "avec un bon retour d'énergie et un coût maîtrisé ?")

# --- 2. Paramètres d'action ----------------------------------------------------------
st.header("2. Paramètres d'action (PA)")
rho_txt = " ; ".join(f"{m} {d['rho_min']:.0f} à {d['rho_max']:.0f}" for m, d in C.MATERIAUX.items())
plages_pa = {"e_mm": f"{C.BORNES_PA['e_mm'][0]:.0f} à {C.BORNES_PA['e_mm'][1]:.0f}",
             "rho": f"selon le matériau : {rho_txt}",
             "A_cm2": f"{C.BORNES_PA['A_cm2'][0]:.0f} à {C.BORNES_PA['A_cm2'][1]:.0f}",
             "materiau": ", ".join(C.MATERIAUX) + " (variable discrète)"}
st.dataframe(pd.DataFrame([(C.libelle(p, False), C.unite(p) or "-", plage, p)
                           for p, plage in plages_pa.items()],
                          columns=["PA", "unité", "plage", "nom technique (fichier Excel)"]),
             hide_index=True, width="stretch")

# --- 3. Paramètres d'évaluation ----------------------------------------------------------
st.header("3. Paramètres d'évaluation (PE) et objectifs")
objectifs_pe = {
    "F_max_PC": "minimiser (amorti)", "taux_charge_PC_s": "minimiser",
    "eps_max": f"≤ {C.EPS_LIM} (pas de talonnage)", "eta_E": "maximiser (entre 0 et 1)",
    "masse_g": "limiter", "raideur_N_mm": "indicateur souple (< 60) / intermédiaire / ferme (≥ 120)",
    "cout_rel": "minimiser"}
st.dataframe(pd.DataFrame([(C.libelle(p, False), C.unite(p) or "sans unité", obj, p)
                           for p, obj in objectifs_pe.items()],
                          columns=["PE", "unité", "objectif", "nom technique (fichier Excel)"]),
             hide_index=True, width="stretch")
st.caption("Poids du corps : celui du coureur de référence. Raideur k = E·A/e. Le coût est la masse multipliée par un "
           "indice de prix relatif du matériau (EVA = 1). Seuils de raideur : choix de présentation "
           "proches des terciles du jeu de données.")

# --- 4. Matériaux ----------------------------------------------------------------------
st.header("4. Matériaux de mousse étudiés")
st.dataframe(pd.DataFrame([
    {"matériau": nom, "densité de la mousse (kg/m³)": f"{d['rho_min']:.0f} à {d['rho_max']:.0f}",
     "densité de référence (kg/m³)": d["rho_ref"],
     "retour d'énergie visé": f"{100 * d['eta_cible']:.0f} %",
     "indice de prix par kg (EVA = 1)": d["prix_rel"]}
    for nom, d in C.MATERIAUX.items()]), hide_index=True, width="stretch")
st.markdown(
    "- **EVA** (éthylène-acétate de vinyle) : mousse classique, bon marché ; retour d'énergie "
    "mesuré 65,5 % sur une chaussure à mousse EVA.\n"
    "- **TPU expansé** (billes de polyuréthane thermoplastique) : plus résilient (75,9 %), "
    "plus dense.\n"
    "- **PEBA** (polyéther-bloc-amide) : léger et très résilient (87,0 %), le plus cher "
    "(environ 12 fois le prix de l'EVA au kilogramme).")
st.caption("Retours d'énergie : Hoogkamer et al. 2018 (mesures sur chaussures entières). Indices de "
           "prix : prix des granulés publiés par FX Footwear (2026, source industrielle). Plages de "
           "densité du TPU et du PEBA : à sourcer. Détail des sources : page Modèle physique.")

# --- 5. Conditions de référence -------------------------------------------------------
st.header("5. Conditions de référence")
m_eff = C.FRAC_MASSE_EFF * C.M_COUREUR_REF
Ec = 0.5 * m_eff * C.V0_REF ** 2
c1, c2, c3, c4 = st.columns(4)
c1.metric("Masse du coureur", f"{C.M_COUREUR_REF:.0f} kg")
c2.metric("Masse effective de l'impact", f"{m_eff:.1f} kg",
          f"{100 * C.FRAC_MASSE_EFF:.0f} % de la masse", delta_color="off")
c3.metric("Vitesse d'impact v0", f"{C.V0_REF} m/s")
c4.metric("Énergie cinétique avant impact", f"{Ec:.2f} J")
st.markdown(
    f"- Pas de profil de coureur variable : toutes les conceptions sont comparées dans les mêmes "
    f"conditions. Seule la page Trouve ta semelle fait varier la masse du coureur.\n"
    f"- Masse effective : 5,3 % (Chi & Schmitt 2005) à 6,9-12 % (Sinclair 2018) de la masse du "
    f"corps ; on retient {100 * C.FRAC_MASSE_EFF:.0f} %.\n"
    f"- v0 = {C.V0_REF} m/s est une hypothèse : l'énergie cinétique ({Ec:.1f} J) reste dans la "
    f"plage 0,24 à 3,99 J mesurée par Chi & Schmitt 2005.\n"
    f"- Plage de contrôle du pic de choc : 1,5 à 3 fois le poids du corps (Lieberman 2010). "
    f"Limite : les forces médianes de l'EVA et du TPU expansé sont légèrement en dessous ; le "
    f"talonnage ne concerne que le PEBA.")

# --- 6. Démarche et plan ---------------------------------------------------------------
st.header("6. Démarche et plan de l'application")
st.markdown("""
Chaîne de calcul : **modèle physique → jeu de données → métamodèle MLP → optimisation SLSQP sous
contraintes → vérification de l'optimum avec le modèle physique**.

| Page | Contenu |
|---|---|
| Contexte | problème, PA, PE, matériaux, conditions de référence |
| Modèle physique | équations, hypothèses, constantes et sources, application numérique, cas de validation |
| Données | jeu de 3000 simulations (1000 par matériau, hypercube latin) ou import Excel ; choix des PA / PE |
| Analyse | statistiques, corrélations, effet de chaque PA sur chaque PE |
| Modélisation | apprentissage du réseau de neurones (80 / 20), comparaison à la régression linéaire |
| Prédiction | PE d'une nouvelle conception, comparaison au modèle physique |
| Optimisation | préréglages de gamme, optimum par matériau, front de Pareto, vérification physique |
| Trouve ta semelle | matériau et semelle conseillés selon le profil, l'envie et le budget d'un coureur |

L'ingénieur choisit le compromis final parmi les solutions proposées.
""")
