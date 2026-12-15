"""Page : Conseil coureur.

L'utilisateur donne sa masse, son envie et son budget ; l'application conseille un matériau et une
conception de semelle (épaisseur, densité, surface d'appui). Calcul : core/conseil.py, directement
avec le modèle physique (le métamodèle ne vaut que pour le coureur de référence de 70 kg).

Écrit dans st.session_state : "conseil" (dernier résultat).
"""

import os
import sys

import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import conseil as K
from core import constants as C
from core import fiche as F
from core import optimizer as O

st.set_page_config(page_title="Conseil coureur - Semelle de running", layout="wide")
st.title("Conseil coureur")
st.write("Donnez votre masse, votre envie et votre budget : l'application propose un matériau de "
         "semelle et ses dimensions au talon.")
st.warning("**Conseil indicatif**, issu d'un modèle mécanique simplifié du talon. Ce n'est ni un avis "
           "médical ni un conseil d'achat : il ne tient pas compte de votre foulée, de votre "
           "morphologie, de vos blessures ou de votre allure. En cas de douleur, consultez un "
           "professionnel de santé.")


@st.cache_data(show_spinner=False, max_entries=200)
def _conseil(masse_kg, envie, budget_eur):
    return K.recommander(masse_kg, envie, budget_eur)


# --- 1. Profil -------------------------------------------------------------------
st.header("1. Votre profil")
c1, c2, c3 = st.columns(3)
masse = c1.slider(C.libelle("masse_coureur_kg"), int(C.PLAGE_MASSE_COUREUR[0]),
                  int(C.PLAGE_MASSE_COUREUR[1]), int(C.M_COUREUR_REF), key="conseil_masse")
envie = c2.radio(C.libelle("envie"), list(C.ENVIES), index=list(C.ENVIES).index("Polyvalent"),
                 key="conseil_envie")
budget = c3.slider(C.libelle("budget_eur"), *C.PLAGE_BUDGET, 130, step=10, key="conseil_budget",
                   help="Prix d'une paire de chaussures. Il détermine la gamme et les matériaux "
                        "autorisés (hypothèse de l'équipe).")
gamme = C.gamme_du_budget(budget)
c3.caption(f"{gamme} : {', '.join(C.BUDGETS[gamme]['materiaux'])}.")
alerte = K.avertissement_masse(masse)
if alerte:
    st.warning(alerte)

if st.button("Obtenir le conseil", type="primary"):
    with st.spinner("Optimisation de chaque matériau avec le modèle physique (quelques secondes)..."):
        st.session_state["conseil"] = _conseil(masse, envie, budget)

# --- 2. Résultat -------------------------------------------------------------------
r = st.session_state.get("conseil")
if r is None:
    st.info("Cliquez sur **Obtenir le conseil**.")
else:
    st.header("2. Semelle conseillée")
    profil = f"{r['masse_kg']:.0f} kg, {r['envie'].lower()}, {r['budget_eur']:.0f} €"
    if (r["masse_kg"], r["envie"], r["budget_eur"]) != (masse, envie, budget):
        st.info(f"Le profil a changé : le résultat ci-dessous est celui de « {profil} ». Cliquez sur "
                "**Obtenir le conseil** pour le mettre à jour.")
    d, pe = r["conception"], r["pe"]
    g1, g2 = st.columns([3, 2])
    with g1:
        titre = "Matériau conseillé" if r["conforme"] else "Matériau le mieux classé (non admissible)"
        st.markdown(f"<div style='padding:0.8em 1em;border-radius:0.5em;"
                    f"background:{F.COULEURS[r['materiau']]};color:white;text-align:center'>"
                    f"<div>{titre} pour {profil}</div>"
                    f"<div style='font-size:2em;font-weight:700'>{r['materiau']}</div></div>",
                    unsafe_allow_html=True)
        st.write("")
        m = st.columns(3)
        for c, p, f in zip(m, ["e_mm", "rho", "A_cm2"], ["{:.1f}", "{:.0f}", "{:.1f}"]):
            c.metric(C.libelle(p), f.format(d[p]))
        m = st.columns(3)
        for c, p, f in zip(m, ["F_max_PC", "eta_E", "masse_g"], ["{:.2f}", "{:.2f}", "{:.1f}"]):
            c.metric(C.libelle(p, C.unite(p) != ""), f.format(pe[p]))
        (st.success if r["conforme"] else st.error)(
            f"**{'Conforme' if r['conforme'] else 'Non conforme'}** au cahier des charges "
            f"« {r['gamme']} » (vérifié avec le modèle physique).")
        st.caption(f"Raideur {O.classe_raideur(pe['raideur_N_mm'])} ({pe['raideur_N_mm']:.0f} N/mm). "
                   "La masse et le coût sont ceux du bloc talon, pas de la chaussure entière.")
    with g2:
        st.plotly_chart(F.schema_semelle(d["e_mm"], d["A_cm2"], r["materiau"]), width="stretch",
                        key="schema_conseil")
    for a in r["avertissements"]:
        st.warning(a)

    st.header("3. Pourquoi ce matériau")
    st.markdown("\n".join(f"- {t}" for t in r["explication"]))

    st.header("4. Comparaison des matériaux autorisés")

    def _couleur(v):
        return {"Conforme": "background-color: #d4edda; color: #155724",
                "Non conforme": "background-color: #f8d7da; color: #721c24"}.get(v, "")

    def _marge(v):
        return "0.0" if abs(v) < 0.05 else f"{v:+.1f}"

    cols = ["materiau", "verdict", "J", "F_max_PC", "eta_E", "masse_g", "cout_rel", "e_mm", "rho",
            "A_cm2"]
    fmt = {"e_mm": "{:.1f}", "rho": "{:.0f}", "A_cm2": "{:.1f}", "J": "{:.3f}", "F_max_PC": "{:.2f}",
           "eta_E": "{:.3f}", "masse_g": "{:.1f}", "cout_rel": "{:.1f}"}
    # st.table : en-têtes sur plusieurs lignes, toutes les colonnes visibles sans défilement
    tab = C.renommer_colonnes(r["tableau"][cols]).set_index(C.libelle("materiau"))
    st.table(tab.style.format(C.libelles_dict(fmt))
             .map(_couleur, subset=[C.libelle("verdict")]))
    st.caption("Meilleure conception de chaque matériau pour ce profil, conformes d'abord puis par "
               "objectif pondéré croissant (le plus petit est le meilleur)."
               + (f" Écarté par le budget : {', '.join(r['ecartes'])}." if r["ecartes"] else ""))

    st.subheader(f"Verdict par contrainte : {r['materiau']}")
    st.dataframe(r["verdicts"].drop(columns=["PE", "proche"])
                 .style.map(_couleur, subset=["verdict"])
                 .format({"valeur": "{:.4g}", "limite": "{:.4g}", "marge (%)": _marge}),
                 hide_index=True, width="stretch")
    st.caption("Marge = distance à la limite rapportée à la limite. Les dimensions conseillées sont "
               "souvent exactement sur une limite (marge nulle) : avec une mousse 30 % plus souple que "
               "prévu, le verdict peut changer (voir le mode robuste de la page Optimisation).")

# --- 5. Méthode et hypothèses -----------------------------------------------------------
st.header("5. Méthode et hypothèses")
st.markdown(
    "Pour chaque matériau autorisé par le budget, l'application cherche l'épaisseur, la densité et la "
    "surface d'appui qui minimisent l'objectif pondéré J de la page Optimisation, sous les limites de "
    "la gamme (talonnage, pic de force, retour d'énergie, raideur, masse, coût). La masse du coureur "
    "M change deux termes du modèle physique :")
st.latex(r"m_{eff} = 0{,}07\,M \qquad\qquad F_{\max}\ [\times\ \text{poids du corps}] = "
         r"\frac{F_{\max}\ [N]}{M\,g}")
st.caption(f"M en kg, g = {C.G} m/s², vitesse d'impact {C.V0_REF} m/s. Exemple : pour {masse} kg, "
           f"masse effective {C.FRAC_MASSE_EFF * masse:.2f} kg et énergie d'impact "
           f"{K.energie_impact(masse):.2f} J.")
h1, h2 = st.columns([2, 3])
with h1:
    st.markdown("**Budget → gamme → matériaux autorisés**")
    st.dataframe(pd.DataFrame([{C.libelle("budget_eur"): b["texte"], "Gamme": g,
                                "Matériaux autorisés": ", ".join(b["materiaux"])}
                               for g, b in C.BUDGETS.items()]), hide_index=True, width="stretch")
with h2:
    st.markdown("**Envie → poids de chaque objectif (0 à 2)**")
    st.table(pd.DataFrame(C.ENVIES).T.rename(columns=lambda p: C.libelle(p, False))
             .rename_axis(C.libelle("envie")).style.format("{:.1f}"))
st.markdown("**Hypothèses à connaître avant d'utiliser ce conseil**")
st.table(pd.DataFrame(C.HYPOTHESES_CONSEIL, columns=["hypothèse", "statut", "justification"])
         .set_index("hypothèse"))
st.caption("À matériau et gamme identiques, les envies Performance, Légèreté et Polyvalent donnent "
           "souvent les mêmes dimensions, fixées par les limites de pic de force et de raideur : "
           "l'envie change alors surtout le choix du matériau.")
