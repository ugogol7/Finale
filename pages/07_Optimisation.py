"""Page : Optimisation.

Optimisation SLSQP sous contraintes sur le métamodèle, un calcul par matériau, préréglages de gamme,
mode nominal ou robuste (contraintes tenues pour E ± 30 % et n = 1, 2), vérification avec le modèle
physique, fiche de conception exportable, front de Pareto interactif, comparaison des trois gammes
et enrichissement du métamodèle autour des optimums.

Lit dans st.session_state : "metamodele" (page Modélisation), relu dans models/ ou entraîné
automatiquement s'il manque. Écrit : "opt_resultats", "opt_pareto", "enrichissement".
"""

import os
import sys

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import constants as C
from core import data_loader as DL
from core import enrichment as EN
from core import fiche as F
from core import optimizer as O
from core import robust as R
from core import surrogate as S

st.set_page_config(page_title="Optimisation - Semelle de running", page_icon="👟", layout="wide")
st.title("Optimisation")

COLS_PE = ["F_max_PC", "taux_charge_PC_s", "eps_max", "eta_E", "masse_g", "raideur_N_mm",
           "cout_rel"]
FMT = {"e_mm": "{:.1f}", "rho": "{:.0f}", "A_cm2": "{:.1f}", "F_max_PC": "{:.3f}",
       "taux_charge_PC_s": "{:.0f}", "eps_max": "{:.3f}", "eta_E": "{:.3f}", "masse_g": "{:.2f}",
       "raideur_N_mm": "{:.0f}", "cout_rel": "{:.2f}", "J": "{:.3f}", "violation": "{:.2g}"}
SCENARIOS = {"E ± 30 % et n = 1, 2": R.SCENARIOS_TOUS, "E ± 30 % seulement": R.SCENARIOS_E}


@st.cache_resource(show_spinner=False)
def _meta_defaut():
    return S.charger_ou_entrainer()


def _sig(meta):
    """Signature du métamodèle, pour le cache des calculs longs."""
    return (meta["n_lignes"], round(meta["perte_finale"], 12), str(meta.get("variante")))


# --- Métamodèle ------------------------------------------------------------------
meta = st.session_state.get("metamodele")
if not S.compatible(meta):
    with st.spinner("Chargement (models/) ou apprentissage du métamodèle par défaut..."):
        meta = _meta_defaut()
    st.session_state["metamodele"] = meta
enr = st.session_state.get("enrichissement")
if enr is not None and st.session_state.get("opt_utiliser_enrichi"):
    meta = enr["meta"]
st.caption(f"Métamodèle : MLP {meta['parametres']['couches']}, variante "
           f"{meta['variante']['mode']}, {meta['n_lignes']} points d'apprentissage"
           f"{' (enrichi, section 8)' if meta is not st.session_state['metamodele'] else ''}. "
           "Les variables restent dans le domaine d'apprentissage de chaque matériau.")

st.header("1. Méthode")
st.markdown(
    "SLSQP ne traite que des variables continues : pour **chaque matériau**, on cherche "
    "(e, rho, A) qui minimisent une somme pondérée d'objectifs normalisés, sous contraintes sur "
    "les PE prédits par le métamodèle. Chaque calcul part de plusieurs points (centre du domaine + "
    "hypercube latin) et garde le meilleur point qui respecte les contraintes. Les matériaux sont "
    "ensuite comparés, puis l'optimum retenu est **recalculé avec le modèle physique**.")
st.latex(r"\min_{e,\ \rho,\ A}\ J = \sum_i w_i\, z_i \quad\text{avec}\quad "
         r"z_i = \frac{y_i - y_{i,\min}}{y_{i,\max} - y_{i,\min}}\ \text{(à minimiser)},\quad "
         r"z_i = 1 - \frac{y_i - y_{i,\min}}{y_{i,\max} - y_{i,\min}}\ \text{(à maximiser)}")
st.caption("y_min et y_max : valeurs extrêmes du PE dans le jeu de données (tous matériaux), pour "
           "que des PE d'unités différentes soient comparables.")

# --- 2. Cahier des charges -------------------------------------------------------
st.header("2. Cahier des charges")
PERSO = "Personnalisé"


def _appliquer_gamme():
    nom = st.session_state["opt_gamme"]
    if nom == PERSO:
        return
    g = O.GAMMES[nom]
    st.session_state["opt_mats"] = [m for m in g["materiaux"] if m in meta["materiaux"]]
    for cle in ["F_max_PC_max", "eta_E_min", "masse_g_max", "cout_rel_max", "raideur_min",
                "raideur_max"]:
        st.session_state[f"opt_{cle}"] = g[cle]
    for p, w in g["poids"].items():
        st.session_state[f"opt_w_{p}"] = float(w)


if "opt_gamme" not in st.session_state:
    st.session_state["opt_gamme"] = "Milieu de gamme"
    st.session_state["opt_marge_eps"] = O.CONTRAINTES_DEFAUT["marge_eps"]
    st.session_state["opt_marge_rmse"] = O.CONTRAINTES_DEFAUT["marge_rmse"]
    _appliquer_gamme()

st.selectbox("Préréglage de gamme", [PERSO] + list(O.GAMMES), key="opt_gamme",
             on_change=_appliquer_gamme,
             help="Remplit les matériaux autorisés, les contraintes et les pondérations ; "
                  "chaque valeur reste modifiable.")
with st.expander("Contenu des préréglages (hypothèses de l'équipe)"):
    def _txt(v):
        return "—" if v is None else f"{v:g}"
    st.dataframe({nom: {"matériaux": ", ".join(g["materiaux"]),
                        "pic de force max (× poids du corps)": _txt(g["F_max_PC_max"]),
                        "retour d'énergie min": _txt(g["eta_E_min"]),
                        "masse max (g)": _txt(g["masse_g_max"]),
                        "coût relatif max (g équivalent EVA)": _txt(g["cout_rel_max"]),
                        "raideur [N/mm]": f"{g['raideur_min']:g} à {g['raideur_max']:g}"}
                  for nom, g in O.GAMMES.items()}, width="stretch")
    st.caption("Entrée : EVA seule, coût bas, semelle intermédiaire à ferme. Milieu : EVA ou TPU "
               "expansé, compromis. Haut : tous matériaux, masse faible, retour d'énergie élevé, "
               "semelle souple à intermédiaire ; plafond de coût 100 (5 fois l'entrée de gamme) "
               "pour admettre le PEBA, environ 12 fois plus cher que l'EVA au kilogramme. Aucun "
               "cahier des charges industriel n'a été trouvé : ces valeurs sont des choix de "
               "l'équipe.")

mats = st.multiselect("Matériaux autorisés", meta["materiaux"], key="opt_mats")
st.markdown("**Contraintes** (laisser un champ vide pour ne pas imposer la contrainte)")
c1, c2, c3, c4 = st.columns(4)
c1.number_input("Déformation maximale [sans unité] (talonnage)", value=C.EPS_LIM, disabled=True,
                help="Toujours imposée : déformation maximale ≤ 0,50, avant la densification de "
                     "la mousse.")
marge = c1.number_input("Marge de sécurité sur la déformation maximale", 0.0, 0.2, step=0.01, key="opt_marge_eps",
                        help="Couvre l'erreur du métamodèle sur la déformation maximale.")
f_max = c2.number_input("Pic de force max [× poids du corps]", 0.5, 12.0, step=0.1, value=None,
                        key="opt_F_max_PC_max")
eta_min = c2.number_input("Retour d'énergie min [sans unité, entre 0 et 1]", 0.0, 1.0, step=0.01, value=None,
                          key="opt_eta_E_min")
masse_max = c3.number_input("Masse max de la semelle [g]", 0.0, 100.0, step=1.0, value=None,
                            key="opt_masse_g_max")
cout_max = c3.number_input("Coût relatif max [g équivalent EVA]", 0.0, 300.0, step=1.0,
                           value=None, key="opt_cout_rel_max")
k_min = c4.number_input("Raideur min [N/mm]", 0.0, 600.0, step=5.0, value=None,
                        key="opt_raideur_min")
k_max = c4.number_input("Raideur max [N/mm]", 0.0, 600.0, step=5.0, value=None,
                        key="opt_raideur_max")
marge_rmse = c1.number_input("Marge sur les autres contraintes [× RMSE]", 0.0, 5.0, step=0.5,
                             key="opt_marge_rmse",
                             help="Chaque limite est resserrée de ce facteur × RMSE du "
                                  "métamodèle sur le PE concerné (jeu de test). Nulle pour les "
                                  "PE calculés par formule exacte (modèle hybride).")
st.caption("Classes de raideur k = E·A/e : souple < 60 N/mm ≤ intermédiaire < 120 N/mm ≤ ferme "
           "(seuils proches des terciles du jeu de données). Les marges ne s'appliquent qu'au "
           "métamodèle ; la vérification physique utilise les limites réelles.")
contraintes = {"eps_lim": C.EPS_LIM, "marge_eps": marge, "marge_rmse": marge_rmse,
               "F_max_PC_max": f_max,
               "eta_E_min": eta_min, "masse_g_max": masse_max, "cout_rel_max": cout_max,
               "raideur_min": k_min, "raideur_max": k_max}

# --- 3. Objectifs ------------------------------------------------------------------
st.header("3. Objectifs et pondérations")
cols = st.columns(len(O.OBJECTIFS))
poids = {}
for c, (p, (sens, lib)) in zip(cols, O.OBJECTIFS.items()):
    if f"opt_w_{p}" not in st.session_state:
        st.session_state[f"opt_w_{p}"] = float(O.POIDS_DEFAUT[p])
    poids[p] = c.slider(f"{lib} ({'min' if sens == 'min' else 'max'})", 0.0, 2.0, step=0.1,
                        key=f"opt_w_{p}", help=C.libelle(p))
if sum(poids.values()) == 0:
    st.warning("Toutes les pondérations sont nulles : donnez du poids à au moins un objectif.")
    st.stop()
st.caption("Objectifs tirés du sujet : minimiser le pic de force et le taux de chargement (amorti), "
           "maximiser le retour d'énergie, limiter la masse et le coût matière. Un poids de 0 "
           "retire l'objectif ; le résultat dépend des pondérations, d'où le front de Pareto "
           "(section 6) pour voir tous les compromis.")


def _tableau(df, extra=()):
    cols = ["materiau", "e_mm", "rho", "A_cm2"] + [p for p in COLS_PE if p in df] + list(extra)
    return C.renommer_colonnes(df[cols]).style.format(
        C.libelles_dict({k: v for k, v in FMT.items() if k in cols}))


def _style_verdict(v):
    return {"Conforme": "background-color: #d4edda", "Non conforme": "background-color: #f8d7da"
            }.get(v, "")


def _verification(ligne, contraintes, cle, scenarios=None, titre="Fiche de conception"):
    """Comparaison métamodèle / modèle physique, verdicts, scénarios, schéma et fiche."""
    tab, viol, pe_phys = O.verifier_physique(meta, ligne, contraintes)
    st.markdown(f"Conception : **{ligne['materiau']}**, épaisseur {ligne['e_mm']:.1f} mm, "
                f"densité {ligne['rho']:.0f} kg/m³, surface d'appui {ligne['A_cm2']:.1f} cm² "
                f"(raideur {O.classe_raideur(pe_phys['raideur_N_mm'])}).")
    g1, g2 = st.columns([3, 2])
    with g1:
        tab_aff = C.renommer_colonnes(tab, index=True).rename(
            columns={"écart_rel_%": "écart relatif (%)"}).rename_axis("PE")
        st.dataframe(tab_aff.style.format({"MLP": "{:.4g}", "physique": "{:.4g}",
                                           "écart": "{:+.3g}", "écart relatif (%)": "{:+.2f}"}),
                     width="stretch")
        pire = tab["écart_rel_%"].abs().idxmax()
        st.caption(f"Colonne MLP : métamodèle (masse, raideur et coût exacts en mode hybride). "
                   f"Écart relatif maximal : {C.libelle(pire, False).lower()} "
                   f"({tab.loc[pire, 'écart_rel_%']:+.1f} %).")
        liste = O.liste_contraintes(contraintes)
        v = F.verdicts(pe_phys, liste)
        st.dataframe(v.drop(columns=["PE"]).style.map(_style_verdict, subset=["verdict"])
                     .format({"valeur": "{:.4g}", "limite": "{:.4g}", "marge (%)": "{:+.1f}"}),
                     hide_index=True, width="stretch")
        if pe_phys["talonnage"]:
            st.error("Le modèle physique prévoit un talonnage : optimum à rejeter.")
        if viol:
            st.warning("Selon le modèle physique, contraintes dépassées :\n\n- " + "\n- ".join(viol)
                       + "\n\nL'optimum est en limite de contrainte et l'erreur du métamodèle le "
                         "fait passer de l'autre côté : augmenter la marge (section 2) ou "
                         "resserrer la contrainte concernée, puis relancer.")
        else:
            st.success("Le modèle physique confirme que toutes les contraintes sont respectées.")
        if scenarios:
            vs = R.verifier_scenarios(ligne, contraintes, scenarios).drop(columns="_deficits")
            st.markdown("**Contraintes dans les scénarios d'incertitude (modèle physique)**")
            st.dataframe(C.renommer_colonnes(vs[["scénario", "F_max_PC", "eps_max", "eta_E",
                                                 "raideur_N_mm", "respecte", "violations"]])
                         .style.format(C.libelles_dict({"F_max_PC": "{:.3f}", "eps_max": "{:.3f}",
                                                        "eta_E": "{:.3f}",
                                                        "raideur_N_mm": "{:.1f}"})),
                         hide_index=True, width="stretch")
    with g2:
        st.plotly_chart(F.schema_semelle(ligne["e_mm"], ligne["A_cm2"], ligne["materiau"]),
                        width="stretch", key=f"schema_{cle}")
    d1, d2 = st.columns(2)
    d1.download_button("Fiche de conception (PDF)",
                       F.fiche_pdf(ligne, ligne, pe_phys, O.liste_contraintes(contraintes), titre),
                       file_name="fiche_conception.pdf", mime="application/pdf", key=f"pdf_{cle}")
    d2.download_button("Fiche de conception (Excel)",
                       F.fiche_excel(ligne, ligne, pe_phys, O.liste_contraintes(contraintes),
                                     titre),
                       file_name="fiche_conception.xlsx", key=f"xlsx_{cle}",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


# --- 4. Optimisation par matériau -------------------------------------------------
st.header("4. Optimum de chaque matériau")
c1, c2, c3 = st.columns(3)
n_departs = c1.slider("Points de départ par matériau", 1, 15, 5)
mode = c2.radio("Mode", ["Nominal", "Robuste"], horizontal=True, key="opt_mode",
                help="Robuste : les contraintes doivent tenir, selon le modèle physique, dans "
                     "tous les scénarios d'incertitude (module E ± 30 %, exposant n = 1 et 2).")
nom_scen = c3.selectbox("Scénarios du mode robuste", list(SCENARIOS), disabled=mode == "Nominal")
scen = SCENARIOS[nom_scen]
if mode == "Robuste":
    st.markdown("Mode robuste : après chaque optimisation, l'optimum est recalculé par le modèle "
                "physique dans chaque scénario ; chaque contrainte dépassée est resserrée côté "
                "métamodèle du dépassement observé (ramené à la valeur nominale, × 1,05), puis on "
                "réoptimise, jusqu'à ce que tous les scénarios soient respectés (10 tours au plus).")
if not mats:
    st.warning("Choisissez au moins un matériau.")
    st.stop()
if st.button("Lancer l'optimisation", type="primary"):
    with st.spinner("SLSQP en cours..."):
        if mode == "Nominal":
            res = O.optimiser(meta, mats, poids, contraintes, n_departs=n_departs)
        else:
            res, _ = R.optimiser_robuste(meta, {**contraintes, "materiaux": mats, "poids": poids},
                                         scen, n_departs=n_departs)
        st.session_state["opt_resultats"] = (res, dict(contraintes), mode, nom_scen)
res_c = st.session_state.get("opt_resultats")
if res_c is None:
    st.info("Cliquez sur **Lancer l'optimisation**.")
else:
    res, contraintes_res, mode_res, scen_res = (tuple(res_c) + ("Nominal", None))[:4]
    extra = ["classe_raideur", "J", "faisable", "n_faisables"]
    if mode_res == "Robuste":
        extra += ["robuste", "iterations"]
    st.dataframe(_tableau(res, extra), width="stretch", hide_index=True)
    st.caption(f"Mode {mode_res.lower()}. PE prédits par le métamodèle à l'optimum de chaque "
               "matériau, triés par J croissant (solutions admissibles d'abord). Départs "
               "admissibles : nombre de points de départ ayant abouti à un point admissible.")
    ok = res["faisable"] & (res["robuste"] if "robuste" in res else True)
    faisables = res[ok]
    if faisables.empty:
        st.error("Aucun matériau ne respecte toutes les contraintes"
                 + (" dans tous les scénarios" if mode_res == "Robuste" else "")
                 + " : relâchez le cahier des charges (masse, coût, raideur ou retour d'énergie).")
    else:
        best = faisables.iloc[0]
        st.success(f"Meilleur compromis pour ces pondérations : **{best['materiau']}** "
                   f"(J = {best['J']:.3f}).")
        for _, r in res[~ok].iterrows():
            st.info(f"{r['materiau']} : aucune solution admissible"
                    + (" robuste" if mode_res == "Robuste" else "")
                    + f" (violation résiduelle {r['violation']:.2g}).")

        # --- 5. Vérification -----------------------------------------------------
        st.header("5. Vérification, schéma et fiche de conception")
        choix = st.selectbox("Optimum à vérifier", list(faisables["materiau"]))
        _verification(faisables[faisables["materiau"] == choix].iloc[0], contraintes_res,
                      "opt", SCENARIOS.get(scen_res) if mode_res == "Robuste" else None,
                      f"Optimum {mode_res.lower()} - {choix}")

# --- 6. Front de Pareto -------------------------------------------------------------
st.header("6. Front de Pareto entre deux objectifs")
noms = list(O.OBJECTIFS)
c1, c2, c3 = st.columns(3)
obj1 = c1.selectbox("Objectif 1 (axe horizontal)", noms, index=noms.index("F_max_PC"),
                    format_func=lambda p: O.OBJECTIFS[p][1])
obj2 = c2.selectbox("Objectif 2 (axe vertical)", [p for p in noms if p != obj1],
                    index=[p for p in noms if p != obj1].index("cout_rel")
                    if obj1 != "cout_rel" else 0,
                    format_func=lambda p: O.OBJECTIFS[p][1])
n_pts = c3.slider("Points par matériau", 4, 20, 10)
st.markdown(
    "Méthode **epsilon-contrainte** : pour chaque matériau, on calcule l'optimum de chaque objectif "
    "seul, puis on minimise l'objectif 1 en imposant à l'objectif 2 d'être meilleur qu'un seuil "
    "epsilon, pour des seuils répartis entre les deux optimums. Les contraintes du cahier des "
    "charges (section 2) restent imposées. Un point est **non dominé** si aucun autre n'est "
    "meilleur sur les deux objectifs à la fois.")
if st.button("Calculer le front de Pareto"):
    with st.spinner("Calcul du front..."):
        st.session_state["opt_pareto"] = (O.front_pareto(meta, mats, obj1, obj2, contraintes,
                                                         n_points=n_pts), obj1, obj2,
                                          dict(contraintes))
fp_c = st.session_state.get("opt_pareto")
if fp_c is not None:
    fp, o1, o2, contraintes_fp = fp_c
    if fp.empty:
        st.error("Aucun point admissible : relâchez les contraintes.")
    else:
        fp = fp.assign(idx=fp.index, statut=fp["pareto"].map({True: "non dominé",
                                                              False: "dominé"}))
        fig = px.scatter(fp, x=o1, y=o2, color="materiau", symbol="statut",
                         symbol_map={"non dominé": "circle", "dominé": "x"},
                         custom_data=["idx"], color_discrete_map=F.COULEURS,
                         hover_data={"e_mm": ":.1f", "rho": ":.0f", "A_cm2": ":.1f",
                                     "eps_max": ":.3f", "eta_E": ":.3f", "masse_g": ":.2f",
                                     "raideur_N_mm": ":.0f", "idx": False},
                         labels={c: C.libelle(c) for c in
                                 ["materiau", o1, o2, "e_mm", "rho", "A_cm2", "eps_max", "eta_E",
                                  "masse_g", "raideur_N_mm", "cout_rel", "F_max_PC",
                                  "taux_charge_PC_s"]} | {"statut": "Statut"},
                         title=f"Front de Pareto : {O.OBJECTIFS[o1][1].lower()} / "
                               f"{O.OBJECTIFS[o2][1].lower()}")
        fig.update_traces(marker_size=10)
        front = fp[fp["pareto"]].sort_values(o1)
        fig.add_trace(go.Scatter(x=front[o1], y=front[o2], mode="lines", hoverinfo="skip",
                                 line=dict(color="black", dash="dot"), name="front de Pareto"))
        fig.update_layout(height=550, clickmode="event+select")
        ev = st.plotly_chart(fig, width="stretch", on_select="rerun", selection_mode="points",
                             key="pareto_graphe")
        st.caption("Survolez un point pour voir la conception ; **cliquez** sur un point pour "
                   "l'afficher et le vérifier ci-dessous. Ronds : non dominés tous matériaux "
                   "confondus ; croix : dominés (optimaux pour leur matériau mais battus par un "
                   f"autre). Sens : {O.OBJECTIFS[o1][1]} à "
                   f"{'minimiser' if O.OBJECTIFS[o1][0] == 'min' else 'maximiser'}, "
                   f"{O.OBJECTIFS[o2][1]} à "
                   f"{'minimiser' if O.OBJECTIFS[o2][0] == 'min' else 'maximiser'}.")
        st.subheader("Points non dominés")
        st.dataframe(_tableau(front, ["classe_raideur"]), width="stretch", hide_index=True)
        st.info(f"Matériau(x) présents sur le front global : "
                f"{', '.join(sorted(set(front['materiau'])))}. {len(front)} compromis non "
                f"dominés sur {len(fp)} points calculés.")

        st.subheader("Choix du compromis par l'ingénieur et vérification")
        pts = [p for p in (ev.selection.points if ev and ev.selection else [])
               if p.get("customdata")]
        if pts:
            i_sel = int(pts[0]["customdata"][0])
            st.markdown(f"Point sélectionné sur le graphique : n° {i_sel}.")
        else:
            etiquettes = [f"{i} : {r['materiau']}, {O.OBJECTIFS[o1][1].lower()} = {r[o1]:.3g}, "
                          f"{O.OBJECTIFS[o2][1].lower()} = {r[o2]:.3g}"
                          for i, r in front.iterrows()]
            sel = st.selectbox("Compromis retenu (ou cliquez sur un point du graphique)",
                               etiquettes, index=len(etiquettes) // 2)
            i_sel = int(sel.split(" : ")[0])
        _verification(fp.loc[i_sel], contraintes_fp, "pareto", titre="Compromis du front de Pareto")


# --- 7. Les trois gammes côte à côte ----------------------------------------------------
@st.cache_data(show_spinner=False)
def _gammes(_meta, sig, nom_scen):
    tab, det = R.cout_robustesse(_meta, O.GAMMES, SCENARIOS[nom_scen])
    return tab, {g: {"nominal": d["nominal"], "robuste": d["robuste"],
                     "verif_nominal": d["verif_nominal"], "verif_robuste": d["verif_robuste"]}
                 for g, d in det.items()}


st.header("7. Les trois gammes côte à côte et coût de la robustesse")
st.markdown("Optimum de chaque préréglage de gamme (pondérations et contraintes du préréglage), en "
            "mode nominal et en mode robuste. J, masse et coût sont recalculés par le modèle "
            "physique en conditions nominales pour les deux conceptions.")
c1, c2 = st.columns(2)
vue = c1.radio("Conceptions affichées", ["Nominal", "Robuste"], horizontal=True, key="opt_vue")
nom_scen7 = c2.selectbox("Scénarios", list(SCENARIOS), key="opt_scen7")
with st.spinner("Optimisation des trois gammes (nominal et robuste)..."):
    tab_rob, det_rob = _gammes(meta, _sig(meta), nom_scen7)
cols = st.columns(3)
for col, (g, d) in zip(cols, det_rob.items()):
    l = d["robuste" if vue == "Robuste" else "nominal"]
    v = d["verif_robuste" if vue == "Robuste" else "verif_nominal"]
    nom = v.iloc[0]
    with col:
        st.subheader(g)
        st.plotly_chart(F.schema_semelle(l["e_mm"], l["A_cm2"], l["materiau"], titre=" ",
                                         echelle_max=80), width="stretch", key=f"schema_g_{g}")
        st.markdown(f"**{l['materiau']}** : épaisseur {l['e_mm']:.1f} mm, densité "
                    f"{l['rho']:.0f} kg/m³, surface d'appui {l['A_cm2']:.1f} cm²")
        st.markdown(f"Pic de force {nom['F_max_PC']:.2f} × poids du corps · retour d'énergie "
                    f"{nom['eta_E']:.3f} · masse {nom['masse_g']:.1f} g · coût relatif "
                    f"{nom['cout_rel']:.1f} g éq. EVA · raideur {nom['raideur_N_mm']:.0f} N/mm")
        n_ok = int(v["respecte"].sum())
        (st.success if n_ok == len(v) else st.warning)(
            f"Contraintes respectées dans {n_ok} scénario(s) sur {len(v)}.")
st.caption("Schémas à la même échelle (mm). Ellipse de surface A, rapport longueur / largeur "
           f"{F.RAPPORT_TALON} [H].")
st.subheader("Coût de la robustesse")
NOMS_ROB = {"F nominal (PC)": "pic de force nominal (× poids du corps)",
            "F robuste (PC)": "pic de force robuste (× poids du corps)",
            "coût nominal": "coût nominal (g équivalent EVA)",
            "coût robuste": "coût robuste (g équivalent EVA)"}
st.dataframe(tab_rob.rename(columns=NOMS_ROB).rename_axis("gamme").style.format(
    {c: "{:.3f}" for c in ["J nominal", "J robuste", "ΔJ", NOMS_ROB["F nominal (PC)"],
                           NOMS_ROB["F robuste (PC)"]]}
    | {c: "{:.2f}" for c in ["masse nominal (g)", "masse robuste (g)", NOMS_ROB["coût nominal"],
                             NOMS_ROB["coût robuste"]]}),
    width="stretch")
st.caption("ΔJ > 0 : l'objectif se dégrade pour garantir les contraintes malgré l'incertitude sur "
           "le module de la mousse. La conception robuste est plus raide en nominal (pour rester "
           "au-dessus de la raideur minimale quand E baisse de 30 %) et amortit plus (pour que le "
           "pic de force reste sous la limite).")

# --- 8. Enrichissement ------------------------------------------------------------------
st.header("8. Enrichissement du métamodèle autour des optimums")
st.markdown(f"""
Boucle : optimiser les trois gammes, recalculer chaque optimum avec le modèle physique, puis, si
l'écart relatif maximal métamodèle / physique dépasse **{EN.SEUIL_PCT:g} %**, ajouter
{EN.N_POINTS} points simulés autour de chaque optimum (± {100 * EN.RAYON:.0f} % du domaine de chaque
PA), réentraîner avec la même variante et recommencer ({EN.MAX_ITER} tours au plus). On garde le tour
dont l'écart maximal est le plus petit.""")
if st.button("Lancer l'enrichissement"):
    with st.spinner("Enrichissement (simulations et réentraînements)..."):
        base = st.session_state["metamodele"]
        try:
            df0 = DL.charger_excel(DL.CHEMIN_DEFAUT)
        except FileNotFoundError:
            df0 = DL.charger_excel(S.assurer_dataset())
        m_enr, d_enr, h = EN.enrichir(df0, S.entrainer(df0, base["PA"], base["PE"],
                                                       **EN._options(base)))
        st.session_state["enrichissement"] = {"meta": m_enr, "historique": h,
                                              "n_ajouts": len(d_enr) - len(df0)}
    st.rerun()
enr = st.session_state.get("enrichissement")
if enr is not None:
    h = enr["historique"]
    r = EN.resume(h)
    r = r.assign(**{c: r[c].map(lambda v: C.libelle(v, False)) for c in ("PE avant", "PE après")
                    if c in r})
    st.dataframe(r.style.format({"écart max avant (%)": "{:.2f}", "écart max après (%)": "{:.2f}",
                                 "J avant": "{:.3f}", "J après": "{:.3f}"}), width="stretch")
    fig = px.line(h, x="tour", y="ecart_max_%", color="gamme", markers=True,
                  labels={"ecart_max_%": "écart relatif max métamodèle / physique (%)",
                          "tour": "tour d'enrichissement", "gamme": "Gamme"})
    fig.add_hline(y=EN.SEUIL_PCT, line_dash="dash", annotation_text="seuil")
    fig.update_layout(height=350, xaxis_dtick=1)
    st.plotly_chart(fig, width="stretch")
    st.caption(f"{enr['n_ajouts']} points ajoutés au total ; tour retenu : "
               f"{int(h.loc[h['retenu'], 'tour'].iloc[0])}. Tour 0 = métamodèle initial.")
    st.checkbox("Utiliser le métamodèle enrichi dans cette page", key="opt_utiliser_enrichi")

st.caption("Rappel : l'optimisation porte sur le métamodèle, valable seulement dans le domaine "
           "d'apprentissage ; le modèle physique reste la référence. Le choix final entre les "
           "compromis appartient à l'ingénieur.")
