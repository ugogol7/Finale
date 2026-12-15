"""Page : Modèle physique.

Équations du modèle d'impact (core/physics.py), hypothèses, constantes et leur statut
(core/constants.py), application numérique sur une conception de référence calculée en direct,
et cas de validation (ceux de tests/test_physics.py) recalculés en direct.
"""

import math
import os
import sys

import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import constants as C
from core import physics as P

st.set_page_config(page_title="Modèle physique - Semelle de running", page_icon="👟", layout="wide")
st.title("Modèle physique")

# --- 1. Équations -------------------------------------------------------------
st.header("1. Équations du modèle d'impact")
st.markdown("Modèle à **un degré de liberté** : la masse effective du coureur arrive sur la semelle "
            "à la vitesse v0 et l'écrase d'une hauteur x(t).")
st.latex(r"m_{\text{eff}}\,\ddot{x} = m_{\text{eff}}\,g - F(x, \dot x)")
st.latex(r"F(x, \dot x) = A\,\sigma(\varepsilon) + c\,\dot x \qquad \varepsilon = \frac{x}{e}")
st.markdown("Loi de comportement simplifiée de la mousse, avec densification :")
st.latex(r"\sigma(\varepsilon) = E\,\varepsilon\left(1 + "
         r"\frac{(\varepsilon/\varepsilon_d)^q}{1 - \varepsilon/\varepsilon_d}\right)")
st.markdown("Module de la mousse (loi de Gibson-Ashby, cellules fermées) :")
st.latex(r"E = E_s \left(\frac{\rho}{\rho_s}\right)^n")
st.markdown("Raideur apparente et amortissement visqueux :")
st.latex(r"k = \frac{E\,A}{e} \qquad c = 2\,\zeta\,\sqrt{k\,m_{\text{eff}}}")
st.markdown("Conditions initiales : x(0) = 0, x'(0) = v0. Arrêt du calcul quand la force s'annule "
            "(décollage) ou quand la semelle retrouve son épaisseur. Intégration numérique : "
            "Runge-Kutta 4(5) (`scipy.integrate.solve_ivp`, tolérance relative 1e-8).")
st.markdown("**Grandeurs calculées (PE)**")
st.latex(r"F_{\max}/PC = \frac{\max F}{M\,g} \qquad "
         r"\text{taux de chargement} = \frac{F_{\max}/PC}{t_{\text{pic}}} \qquad "
         r"\varepsilon_{\max} = \frac{x_{\max}}{e}")
st.latex(r"\eta_E = \frac{E_{\text{restituée}}}{E_{\text{absorbée}}} = "
         r"\frac{-\int_{x_{\max}}^{\text{fin}} F\,dx}{\int_0^{x_{\max}} F\,dx} \qquad "
         r"m = \rho\,e\,A \qquad \text{coût} = m \times \text{indice de prix}")

st.dataframe(pd.DataFrame([
    ("x", "écrasement de la semelle", "m"), ("e", "épaisseur au talon (PA)", "mm"),
    ("A", "surface d'appui du talon (PA)", "cm2"), ("rho", "densité de la mousse (PA)", "kg/m3"),
    ("E_s, rho_s", "module et densité du polymère plein", "Pa, kg/m3"),
    ("n", "exposant de Gibson-Ashby", "-"), ("eps_d", "déformation de début de densification", "-"),
    ("q", "raideur de la transition vers la densification", "-"),
    ("zeta", "taux d'amortissement", "-"), ("m_eff", "masse effective de l'impact", "kg"),
    ("v0", "vitesse d'impact", "m/s"), ("M g = PC", "poids du corps", "N"),
], columns=["symbole", "signification", "unité"]), hide_index=True, width="stretch")

# --- 2. Hypothèses --------------------------------------------------------------
st.header("2. Hypothèses")
st.markdown(f"""
- Un seul degré de liberté vertical : seule la masse effective ({100 * C.FRAC_MASSE_EFF:.0f} % de la
  masse du corps) participe au choc ; la jambe et le reste du corps ne sont pas modélisés.
- Coureur de référence de {C.M_COUREUR_REF:.0f} kg, vitesse d'impact fixe v0 = {C.V0_REF} m/s
  (pas de profil de coureur variable).
- Compression uniforme du bloc talon (déformation identique dans toute l'épaisseur, surface d'appui
  constante).
- Loi de mousse élastique non linéaire : linéaire aux petites déformations, raidissement à
  l'approche de la densification (eps_d = {C.EPS_D}). Au-delà de 98 % de eps_d, un « mur » très raide
  représente le talonnage. Limite de conception : déformation maximale ε_max ≤ {C.EPS_LIM}.
- Amortissement visqueux linéaire ; zeta calibré par matériau pour retrouver le retour d'énergie
  publié sur la configuration de référence (e = {C.CONFIG_REF['e_mm']:.0f} mm,
  A = {C.CONFIG_REF['A_cm2']:.0f} cm2, densité de référence du matériau).
- Coût matière = masse × indice de prix relatif par kg (EVA = 1, TPU expansé = 2, PEBA = 12), d'après
  les prix de granulés publiés par un fabricant de semelles (FX Footwear 2026, source industrielle).
""")

# --- 3. Constantes et sources ---------------------------------------------------------
st.header("3. Constantes et sources")
st.caption("Statuts : « sourcée » (lue dans une source consultée), « partielle » (source proche mais "
           "pas exactement ce cas), « industrielle » (fabricant ou distributeur), « calibrée » (calculée "
           "par le code), « à sourcer » (hypothèse de l'équipe, à valider). Lu dans core/constants.py.")
tab_src = pd.DataFrame(C.tableau_sources())
filtre = st.multiselect("Filtrer par statut", sorted(tab_src["statut"].unique()), default=[])
if filtre:
    tab_src = tab_src[tab_src["statut"].isin(filtre)]


def _couleur_statut(v):
    return {"à sourcer": "background-color: #fde2e1", "partielle": "background-color: #fff3cd",
            "industrielle": "background-color: #fff3cd"}.get(v, "")


st.dataframe(tab_src.style.map(_couleur_statut, subset=["statut"]), hide_index=True,
             width="stretch")
st.warning("**À sourcer** : " + " ; ".join(C.a_sourcer()))
st.markdown("""
**Remarque sur le module de l'EVA.** Chen et al. (2024) mesurent sur des mousses EVA commerciales un
module initial de 2,8 à 7,0 MPa entre 80 et 180 kg/m3 (E_s fournisseur : 112 MPa). Introduit dans ce
modèle (élastique jusqu'à la densification, sans plateau de flambement des cellules), ce module donne
un pic de force médian de 3,6 fois le poids du corps, hors de la plage mesurée par Lieberman (2010,
1,74 ± 0,45 fois le poids du corps, chaussé). La valeur E_s = 15 MPa, qui reproduit les forces mesurées, est donc conservée
comme hypothèse « à sourcer » : elle représente un module apparent, pas le module initial du matériau.
""")
with st.expander("Références consultées"):
    for cle, ref in C.REFERENCES.items():
        st.markdown(f"- **{cle}** : {ref}")

st.dataframe(pd.DataFrame([
    {"matériau": nom, "densité du polymère plein rho_s (kg/m³)": d["rho_s"],
     "module du polymère plein E_s (MPa)": round(d["E_s"] / 1e6, 3),
     "densité min de la mousse (kg/m³)": d["rho_min"],
     "densité max de la mousse (kg/m³)": d["rho_max"],
     "densité de référence (kg/m³)": d["rho_ref"],
     "retour d'énergie visé (sans unité)": d["eta_cible"],
     "taux d'amortissement zeta (sans unité)": d["zeta"],
     "indice de prix par kg (EVA = 1)": d["prix_rel"]}
    for nom, d in C.MATERIAUX.items()]), hide_index=True, width="stretch")

# --- 4. Application numérique -------------------------------------------------------
st.header("4. Application numérique sur la conception de référence")
mat = st.selectbox("Matériau", list(C.MATERIAUX))
d = C.MATERIAUX[mat]
e_mm, A_cm2, rho = C.CONFIG_REF["e_mm"], C.CONFIG_REF["A_cm2"], d["rho_ref"]
m_eff = C.FRAC_MASSE_EFF * C.M_COUREUR_REF
E = P.module_young(mat, rho)
k = E * (A_cm2 * 1e-4) / (e_mm * 1e-3)
c = 2 * d["zeta"] * math.sqrt(k * m_eff)
Ec = 0.5 * m_eff * C.V0_REF ** 2
poids = C.M_COUREUR_REF * C.G
F_lin = C.V0_REF * math.sqrt(k * m_eff)
masse = rho * (e_mm * 1e-3) * (A_cm2 * 1e-4) * 1000
st.markdown(f"Conception : e = {e_mm:.0f} mm, A = {A_cm2:.0f} cm2, rho = {rho:.0f} kg/m3 ({mat}).")
st.latex(rf"m_{{\text{{eff}}}} = {C.FRAC_MASSE_EFF} \times {C.M_COUREUR_REF:.0f} = {m_eff:.2f}\ \text{{kg}}")
st.latex(rf"E = {d['E_s'] / 1e6:g}\ \text{{MPa}} \times \left(\frac{{{rho:.0f}}}{{{d['rho_s']:.0f}}}"
         rf"\right)^{{{C.N_GA}}} = {E / 1e6:.3f}\ \text{{MPa}}")
st.latex(rf"k = \frac{{{E / 1e6:.3f}\times 10^6 \times {A_cm2 * 1e-4:.4f}}}{{{e_mm * 1e-3:.3f}}}"
         rf" = {k / 1000:.1f}\ \text{{N/mm}}")
st.latex(rf"c = 2 \times {d['zeta']} \times \sqrt{{{k:.0f} \times {m_eff:.2f}}} = {c:.1f}\ \text{{N·s/m}}"
         rf"\qquad E_c = \tfrac12 \times {m_eff:.2f} \times {C.V0_REF}^2 = {Ec:.2f}\ \text{{J}}")
st.latex(rf"\text{{Estimation linéaire sans amortissement : }} F \approx v_0\sqrt{{k\,m_{{\text{{eff}}}}}}"
         rf" = {F_lin:.0f}\ \text{{N}} = {F_lin / poids:.2f}\ PC \qquad "
         rf"m = \rho\,e\,A = {masse:.2f}\ \text{{g}}")

pe = P.simuler(e_mm, rho, A_cm2, mat)
c1, c2, c3, c4 = st.columns(4)
c1.metric(C.libelle("F_max_PC"), f"{pe['F_max_PC']:.3f}",
          f"{C.libelle('F_max_N', False)} : {pe['F_max_N']:.0f} N", delta_color="off")
c2.metric(C.libelle("eps_max"), f"{pe['eps_max']:.3f}")
c3.metric(C.libelle("eta_E"), f"{pe['eta_E']:.3f}")
c4.metric(C.libelle("taux_charge_PC_s"), f"{pe['taux_charge_PC_s']:.0f}")
c1.metric(C.libelle("masse_g"), f"{pe['masse_g']:.2f}")
c2.metric(C.libelle("raideur_N_mm"), f"{pe['raideur_N_mm']:.1f}")
c3.metric(C.libelle("cout_rel"), f"{pe['cout_rel']:.2f}")
c4.metric(C.libelle("t_contact_ms"), f"{pe['t_contact_ms']:.1f}")
st.caption("La simulation donne une force différente de l'estimation linéaire : la pesanteur, "
           "l'amortissement et le raidissement de la mousse (densification) s'y ajoutent. "
           f"Plage de contrôle : 1,5 à 3 fois le poids du corps (Lieberman 2010) ; limite connue : avec v0 = {C.V0_REF} m/s, "
           "les forces médianes de l'EVA et du TPU sont légèrement sous cette plage.")

# --- 5. Cas de validation -------------------------------------------------------------
st.header("5. Cas de validation à valeurs connues")
st.caption("Mêmes cas que tests/test_physics.py, recalculés ici en direct. Cas analytiques : "
           "EVA, e = 30 mm, rho = 150 kg/m3, A = 30 cm2, m = 5 kg, v0 = 1 m/s, densification rejetée "
           "à l'infini (loi linéaire).")
E0 = P.module_young("EVA", 150.0)
k0 = E0 * 30e-4 / 30e-3
lin = P.simuler(30.0, 150.0, 30.0, "EVA", v0=1.0, m_eff=5.0, zeta=0.0, g=0.0, eps_d=1e6)
stat = P.simuler(30.0, 150.0, 30.0, "EVA", v0=0.0, m_eff=5.0, zeta=0.0, eps_d=1e6)
cas = [
    ("Ressort linéaire non amorti : force maximale = v0·√(k·m)", math.sqrt(k0 * 5.0), lin["F_max_N"], "N"),
    ("Ressort linéaire non amorti : déformation maximale = v0·√(m/k)/e", math.sqrt(5.0 / k0) / 30e-3,
     lin["eps_max"], "-"),
    ("Pose brutale sans vitesse : force maximale = 2·m·g", 2 * 5.0 * C.G, stat["F_max_N"], "N"),
]
for nom, dm in C.MATERIAUX.items():
    cas.append((f"Sans amortissement, {nom} : retour d'énergie = 1", 1.0,
                P.simuler(30.0, dm["rho_ref"], 30.0, nom, zeta=0.0)["eta_E"], "-"))
for nom, dm in C.MATERIAUX.items():
    cas.append((f"zeta calibré, {nom} : retour d'énergie = cible", dm["eta_cible"],
                P.simuler(C.CONFIG_REF["e_mm"], dm["rho_ref"], C.CONFIG_REF["A_cm2"], nom)["eta_E"],
                "-"))
cas.append(("Masse PEBA 30 mm, 150 kg/m3, 30 cm2 : rho·e·A", 150 * 0.030 * 30e-4 * 1000,
            P.simuler(30.0, 150.0, 30.0, "PEBA")["masse_g"], "g"))
tab = pd.DataFrame(cas, columns=["cas", "valeur attendue", "valeur calculée", "unité"])
tab["écart relatif %"] = 100 * (tab["valeur calculée"] - tab["valeur attendue"]) / tab["valeur attendue"]
st.dataframe(tab.style.format({"valeur attendue": "{:.4g}", "valeur calculée": "{:.4g}",
                               "écart relatif %": "{:+.3f}"}), hide_index=True, width="stretch")
st.caption("Tolérances des tests : 0,5 % pour les cas analytiques, 0,005 sur le retour "
           "d'énergie sans amortissement, 0,01 sur le retour d'énergie calibré. Les tests vérifient aussi les tendances : une "
           "semelle plus épaisse ou plus dense écrase moins, une semelle fine et molle talonne.")

# --- 6. Sensibilité -------------------------------------------------------------------
st.header("6. Sensibilité des optimums aux hypothèses du modèle")
st.markdown(
    "Le module E_s de l'EVA et du PEBA et l'exposant n de Gibson-Ashby sont des hypothèses. On "
    "reprend l'**optimum de chaque gamme** (page Optimisation, réglages par défaut) et on le "
    "recalcule avec le modèle physique en faisant varier :\n"
    "- le module E de **-30 %** et **+30 %** ;\n"
    "- l'exposant n à **1** et **2** (nominal 1,5), le module restant ancré à la densité de "
    "référence du matériau : seule la forme de la loi E(rho) change.\n\n"
    "Les conceptions ne sont **pas réoptimisées** : on teste la robustesse du choix fait en "
    "conditions nominales, avec les vraies limites du cahier des charges (sans marge).")
st.latex(r"E_{\text{scénario}}(\rho) = f_E \; E_{\text{nominal}}(\rho_{\text{ref}})"
         r"\left(\frac{\rho}{\rho_{\text{ref}}}\right)^{n}")

from core import robust as R         # noqa: E402
from core import sensitivity as SE   # noqa: E402
from core import surrogate as S      # noqa: E402
import plotly.express as px          # noqa: E402


@st.cache_resource(show_spinner=False)
def _meta_defaut():
    return S.charger_ou_entrainer()


@st.cache_data(show_spinner=False)
def _sensibilite(_meta, sig):
    return SE.analyser(_meta)


@st.cache_data(show_spinner=False)
def _robustesse(_meta, sig):
    return R.cout_robustesse(_meta, scenarios=R.SCENARIOS_TOUS)[0]


meta = st.session_state.get("metamodele")
if not S.compatible(meta):
    with st.spinner("Chargement du métamodèle..."):
        meta = _meta_defaut()
    st.session_state["metamodele"] = meta
sig = (meta["n_lignes"], round(meta["perte_finale"], 12), str(meta.get("variante")))
with st.spinner("Optimisation des gammes et recalcul physique des scénarios..."):
    sens = _sensibilite(meta, sig)

cols_aff = ["gamme", "scénario", "materiau", "F_max_PC", "eps_max", "eta_E", "raideur_N_mm",
            "var_F_max_PC_%", "var_taux_charge_PC_s_%", "var_eps_max_%", "var_eta_E_%",
            "var_raideur_N_mm_%", "respecte", "materiau_retenu"]
st.dataframe(C.renommer_colonnes(sens[cols_aff]).style.format(C.libelles_dict(
    {c: "{:+.1f}" for c in cols_aff if c.startswith("var_")} |
    {"F_max_PC": "{:.3f}", "eps_max": "{:.3f}", "eta_E": "{:.3f}", "raideur_N_mm": "{:.1f}"})),
    hide_index=True, width="stretch")
st.caption("Variation : écart relatif par rapport au scénario nominal. Contraintes respectées : "
           "toutes les contraintes de la gamme sont respectées selon le modèle physique. Matériau "
           "retenu : "
           "meilleur matériau admissible parmi les optimums de la gamme (« aucun » si aucun ne "
           "respecte les contraintes). La masse et le coût ne dépendent ni de E ni de n.")

st.subheader("Paramètres les plus influents (diagramme tornado)")
c1, c2 = st.columns(2)
g_sel = c1.selectbox("Gamme", list(dict.fromkeys(sens["gamme"])))
pe_sel = c2.selectbox("PE", [p for p in SE.PE_SUIVIS if p not in ("masse_g", "cout_rel")],
                      format_func=C.libelle)
tor = SE.donnees_tornado(sens, g_sel, pe_sel)
fig = px.bar(tor, x="variation_%", y="scénario", color="paramètre", orientation="h",
             text=tor["variation_%"].map(lambda v: f"{v:+.1f} %"),
             labels={"variation_%": f"variation : {C.libelle(pe_sel, False).lower()} (%)",
                     "scénario": "", "paramètre": "Paramètre"},
             title=f"{g_sel} : {C.libelle(pe_sel, False).lower()}")
fig.add_vline(x=0, line_color="black")
fig.update_layout(height=320)
st.plotly_chart(fig, width="stretch")
with st.expander("Influence maximale de chaque paramètre, toutes gammes confondues"):
    st.dataframe(C.renommer_colonnes(SE.classement_influence(sens), index=True)
                 .style.format("{:.1f} %"), width="stretch")

st.subheader("Commentaire")
for ok, txt in SE.commentaire(sens):
    (st.success if ok else st.warning)(txt)
st.info(
    "Lecture : le module E est le paramètre le plus influent. Une mousse 30 % plus souple écrase "
    "davantage, se rapproche de la densification et le pic de force **augmente** ; la raideur "
    "minimale du cahier des charges n'est alors plus respectée. Une mousse plus raide reste "
    "admissible. Conséquence : la mesure de E_s (EVA, PEBA) est la donnée à fiabiliser en "
    "priorité ; si E est plus faible que prévu, il faut réoptimiser (semelle plus épaisse ou plus "
    "dense) plutôt que garder la même conception : c'est le mode robuste ci-dessous.")

st.subheader("Optimisation robuste : contraintes garanties dans les 5 scénarios")
st.markdown(
    "Le mode robuste (page Optimisation) réoptimise chaque gamme jusqu'à ce que les contraintes "
    "soient respectées, selon le modèle physique, dans les 5 scénarios (nominal, E ± 30 %, "
    "n = 1 et 2). À chaque tour, la limite de chaque contrainte dépassée est resserrée côté "
    "métamodèle du dépassement observé. Le tableau compare l'optimum nominal et l'optimum robuste "
    "(J, masse et coût recalculés par le modèle physique en conditions nominales).")
with st.spinner("Optimisation robuste des trois gammes..."):
    rob = _robustesse(meta, sig)
st.dataframe(rob[["matériau nominal", "matériau robuste", "scénarios respectés (nominal)",
                  "scénarios respectés (robuste)", "J nominal", "J robuste", "ΔJ",
                  "masse nominal (g)", "masse robuste (g)", "coût nominal", "coût robuste"]]
             .style.format({"J nominal": "{:.3f}", "J robuste": "{:.3f}", "ΔJ": "{:+.3f}",
                            "masse nominal (g)": "{:.2f}", "masse robuste (g)": "{:.2f}",
                            "coût nominal": "{:.1f}", "coût robuste": "{:.1f}"}), width="stretch")
st.caption("Coût de la robustesse = ΔJ (dégradation de l'objectif), et variation de masse et de "
           "coût. Une gamme dont le matériau change en mode robuste n'a pas de conception robuste "
           "avec son matériau nominal dans les limites du cahier des charges.")
