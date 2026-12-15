"""Page : Prédiction.

L'utilisateur choisit une conception (matériau, épaisseur, densité, surface) ; l'application affiche
les PE prédits par le métamodèle (MLP) et les compare au calcul du modèle physique.

Lit dans st.session_state : "metamodele" (page Modélisation). S'il est absent ou ne contient pas
les PA / PE du projet, le métamodèle est relu dans models/ ou entraîné automatiquement.
"""

import os
import sys

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import constants as C
from core import fiche as F
from core import optimizer as O
from core import physics as P
from core import surrogate as S

st.set_page_config(page_title="Prédiction - Semelle de running", page_icon="👟", layout="wide")
st.title("Prédiction")


# --- 1. Métamodèle -----------------------------------------------------------
st.header("1. Métamodèle utilisé")
meta = st.session_state.get("metamodele")
if not S.compatible(meta):
    with st.spinner("Chargement (models/) ou apprentissage du métamodèle par défaut..."):
        meta = S.charger_ou_entrainer()
    st.session_state["metamodele"] = meta
    st.info("Le métamodèle de la session ne couvrait pas les PA / PE du projet : métamodèle par "
            "défaut chargé depuis models/ (ou entraîné sur le jeu de données par défaut).")
r2 = meta["metriques_mlp"]["R2"]
st.caption(f"MLP {meta['parametres']['couches']} appris sur {len(meta['idx_train'])} lignes, "
           f"matériaux : {', '.join(meta['materiaux']) or '—'} ; R² test de "
           f"{r2.min():.3f} à {r2.max():.3f} selon le PE.")

# --- 2. Conception -----------------------------------------------------------
st.header("2. Conception à évaluer")
mats = meta["materiaux"] or [None]
materiau = st.selectbox("Matériau", mats, format_func=lambda m: m or "(unique)")
dom = meta["domaine"][materiau]
# Curseurs : bornés par l'enveloppe du domaine (tous matériaux), pour pouvoir signaler une
# densité hors de la plage propre au matériau choisi.
env = {p: (min(d[p][0] for d in meta["domaine"].values()),
           max(d[p][1] for d in meta["domaine"].values())) for p in meta["PA"]}
defaut = {"e_mm": C.CONFIG_REF["e_mm"], "A_cm2": C.CONFIG_REF["A_cm2"],
          "rho": C.MATERIAUX.get(materiau, {}).get("rho_ref", sum(dom["rho"]) / 2)}
cols = st.columns(len(meta["PA"]))
conception = {"materiau": materiau}
for c, p in zip(cols, meta["PA"]):
    lo, hi = env[p]
    v0 = min(max(float(defaut.get(p, (lo + hi) / 2)), lo), hi)
    conception[p] = c.slider(C.libelle(p), float(lo), float(hi), v0,
                             key=f"pred_{p}_{materiau}" if p == "rho" else f"pred_{p}",
                             help=f"Domaine d'apprentissage pour {materiau} : "
                                  f"{dom[p][0]:.4g} à {dom[p][1]:.4g} {C.unite(p)}")
alertes = S.hors_domaine(meta, conception)
if alertes:
    st.warning("Conception **hors du domaine d'apprentissage** : " + " ; ".join(alertes) +
               ". Le métamodèle extrapole : prédiction non fiable, se fier au modèle physique.")
else:
    st.success("Conception dans le domaine d'apprentissage du matériau.")

# --- 3. PE prédits -------------------------------------------------------------
st.header("3. PE prédits par le métamodèle")
pred = S.predire(meta, [conception]).iloc[0]
cols = st.columns(4)
for i, p in enumerate(meta["PE"]):
    cols[i % 4].metric(C.libelle(p), f"{pred[p]:.4g}")
if "raideur_N_mm" in pred:
    st.caption(f"Classe de raideur : **{O.classe_raideur(pred['raideur_N_mm'])}** "
               f"(souple < 60 N/mm ≤ intermédiaire < 120 N/mm ≤ ferme).")
if meta.get("PE_analytiques"):
    st.caption("Masse, raideur et coût : formule exacte (modèle hybride) ; autres PE : réseau.")

if materiau not in C.MATERIAUX:
    st.info("Matériau inconnu du modèle physique : verdict et comparaison impossibles.")
    st.stop()
phys = P.simuler(conception["e_mm"], conception["rho"], conception["A_cm2"], materiau,
                 details=True)

# --- 4. Verdict ---------------------------------------------------------------------
st.header("4. Verdict par rapport au cahier des charges")
SANS = "Contraintes de base (pas de talonnage, pic de force ≤ 3 × poids du corps)"
choix_cdc = st.selectbox("Cahier des charges", [SANS] + list(O.GAMMES), index=0,
                         help="Préréglages de gamme de la page Optimisation.")
cdc = {} if choix_cdc == SANS else O.GAMMES[choix_cdc]
liste = O.liste_contraintes(cdc)
v_pred = F.verdicts(pred, liste)
v_phys = F.verdicts(phys, liste)
admissible = (v_pred["verdict"] == "Conforme").all()
couleur, texte = ("#1a7f37", "Conception admissible") if admissible else \
    ("#c62828", "Conception non admissible")
st.markdown(f"<div style='padding:0.8em 1em;border-radius:0.5em;background:{couleur};"
            f"color:white;font-size:1.6em;font-weight:700;text-align:center'>{texte}</div>",
            unsafe_allow_html=True)
st.caption("Verdict établi sur les PE prédits par le métamodèle ; la colonne « verdict physique » "
           "donne la vérification par le modèle physique.")
if mats and materiau in C.MATERIAUX and materiau not in cdc.get("materiaux", [materiau]):
    st.warning(f"Le matériau {materiau} n'est pas autorisé dans ce cahier des charges "
               f"({', '.join(cdc['materiaux'])}).")
tab_v = v_pred.drop(columns=["PE"]).assign(**{"verdict physique": v_phys["verdict"]})


def _couleur(v):
    return {"Conforme": "background-color: #d4edda; color: #155724",
            "Non conforme": "background-color: #f8d7da; color: #721c24"}.get(v, "")


st.dataframe(tab_v.style.map(_couleur, subset=["verdict", "verdict physique"])
             .format({"valeur": "{:.4g}", "limite": "{:.4g}", "marge (%)": "{:+.1f}"}),
             hide_index=True, width="stretch")
st.caption("Marge = distance à la limite rapportée à la limite (positive : contrainte respectée). "
           f"Alerte si la marge est inférieure à {100 * F.SEUIL_PROCHE:.0f} %.")
proches = v_pred[v_pred["proche"]]
for _, r in proches.iterrows():
    st.warning(f"À moins de {100 * F.SEUIL_PROCHE:.0f} % de la limite : **{r['contrainte']}** "
               f"(marge {r['marge (%)']:+.1f} %). L'erreur du métamodèle ou l'incertitude sur le "
               "module de la mousse peut faire basculer le verdict.")
desaccord = v_pred["verdict"] != v_phys["verdict"]
if desaccord.any():
    st.error("Le modèle physique ne donne pas le même verdict pour : "
             + ", ".join(v_pred.loc[desaccord, "contrainte"]) + ".")
if alertes:
    st.warning("Conception hors du domaine d'apprentissage : verdict du métamodèle non fiable.")

# --- 5. Comparaison avec le modèle physique ------------------------------------
st.header("5. Comparaison avec le modèle physique")
lignes = []
for p in meta["PE"]:
    if p in phys:
        ecart = pred[p] - phys[p]
        lignes.append({"PE": C.libelle(p, False), "unité": C.unite(p) or "sans unité",
                       "MLP": pred[p], "physique": phys[p],
                       "écart absolu": ecart,
                       "écart relatif %": 100 * ecart / abs(phys[p]) if phys[p] else float("nan")})
tab = pd.DataFrame(lignes).set_index("PE")
st.dataframe(tab.style.format({"MLP": "{:.4g}", "physique": "{:.4g}", "écart absolu": "{:+.3g}",
                               "écart relatif %": "{:+.2f}"}), width="stretch")
pire = tab["écart relatif %"].abs().idxmax()
st.caption(f"Écart relatif le plus grand : {pire} ({tab.loc[pire, 'écart relatif %']:+.1f} %). "
           "Le modèle physique est la référence ; le métamodèle sert à explorer vite le domaine "
           "(optimisation), il doit rester proche du modèle physique dans le domaine d'apprentissage.")

with st.expander("Courbes de l'impact calculées par le modèle physique"):
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Force au cours du temps",
                                                        "Force en fonction de l'écrasement"))
    poids = C.M_COUREUR_REF * C.G
    fig.add_trace(go.Scatter(x=phys["t"] * 1000, y=phys["F"] / poids, name="F(t)"), 1, 1)
    fig.add_trace(go.Scatter(x=phys["x"] * 1000, y=phys["F"] / poids, name="F(x)"), 1, 2)
    fig.update_xaxes(title_text="temps [ms]", row=1, col=1)
    fig.update_xaxes(title_text="écrasement x [mm]", row=1, col=2)
    fig.update_yaxes(title_text="F / poids du corps")
    fig.update_layout(height=380, showlegend=False)
    st.plotly_chart(fig, width="stretch")
    st.caption("Boucle F(x) : l'aire entre la montée et la descente est l'énergie dissipée par "
               "l'amortissement ; le retour d'énergie est le rapport énergie restituée / absorbée.")

# --- 6. Schéma et fiche ------------------------------------------------------------
st.header("6. Schéma à l'échelle et fiche de conception")
c1, c2 = st.columns([2, 1])
c1.plotly_chart(F.schema_semelle(conception["e_mm"], conception["A_cm2"], materiau),
                width="stretch")
with c2:
    st.markdown("La fiche reprend les paramètres, les PE prédits et recalculés, le verdict de "
                "chaque contrainte et les hypothèses du modèle.")
    titre = f"Fiche de conception - {materiau}"
    st.download_button("Télécharger la fiche (PDF)",
                       F.fiche_pdf(conception, pred, phys, liste, titre),
                       file_name="fiche_conception.pdf", mime="application/pdf")
    st.download_button("Télécharger la fiche (Excel)",
                       F.fiche_excel(conception, pred, phys, liste, titre),
                       file_name="fiche_conception.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
