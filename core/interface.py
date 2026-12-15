"""core/interface.py : éléments d'interface communs (seul module de core/ qui dépend de Streamlit).

    style(), pied_de_page()     appelés une fois par app.py, donc sur toutes les pages
    etapes(), badge()           parcours de l'accueil et niveaux de confiance
    conseil(), fiche()          calculs mis en cache
    choix_allure(), choix_pointure(), afficher_conseil(), details_conseil(),
    methode_et_hypotheses()     affichage du profil et du résultat
"""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from streamlit.errors import StreamlitAPIException

from core import conseil as K
from core import constants as C
from core import fiche as F
from core import optimizer as O

ICONE = "👟"
AVIS = ("**Conseil indicatif**, issu d'un modèle simplifié du talon. Ce n'est pas un avis médical : il ne "
        "connaît ni ta foulée, ni ta morphologie, ni tes blessures. En cas de douleur, consulte un "
        "professionnel de santé.")

CSS = """
<style>
.block-container {padding-top: 4.5rem; max-width: 1200px;}
.st-key-hero {background: linear-gradient(120deg, #1F3A5F 0%, #2F6690 100%); border-radius: 1rem;
  padding: 1.6rem 2rem 1.4rem; margin-bottom: .6rem;}
.st-key-hero h1 {font-size: .95rem !important; font-weight: 500 !important; color: #D6E4F2 !important;
  padding: 0 !important; letter-spacing: .02em;}
.st-key-hero h2 {font-size: 2.5rem !important; font-weight: 750 !important; color: #FFFFFF !important;
  padding: .1rem 0 .2rem !important; line-height: 1.15;}
.st-key-hero p {color: #EAF1F8; font-size: 1.05rem;}
.st-key-hero a[href^="#"] {display: none;}
.etapes {display: flex; gap: .6rem; flex-wrap: wrap; margin: .2rem 0 .6rem;}
.etapes div {flex: 1 1 8rem; padding: .5rem .9rem; border-radius: .6rem; background: #F3F6FA;
  color: #566274; border-bottom: 3px solid #DCE3EC; font-size: .95rem;}
.etapes .faite {color: #1B2430; border-bottom-color: #8FA9C4;}
.etapes .active {background: #E6EEF7; color: #1B2430; font-weight: 650; border-bottom-color: #1F3A5F;}
.resultat {border: 1px solid #DCE3EC; border-left: .55rem solid var(--mat); border-radius: .8rem;
  padding: 1.1rem 1.4rem; background: #FFFFFF;}
.resultat .sur {color: #566274; font-size: .95rem;}
.resultat .nom {font-size: 2.1rem; font-weight: 750; line-height: 1.25; color: #1B2430;}
.resultat .phrase {font-size: 1.05rem; color: #1B2430; margin-top: .2rem;}
[data-testid="stMetric"] {background: #FFFFFF;}
.pied {margin-top: 2.5rem; padding-top: .8rem; border-top: 1px solid #DCE3EC; color: #566274;
  font-size: .82rem; text-align: center;}
</style>
"""


def style():
    """Feuille de style commune (compléments de .streamlit/config.toml)."""
    st.html(CSS)


def pied_de_page():
    st.html("<div class='pied'>INSA Strasbourg, GM5 · Optimisation de la conception avec l'IA · "
            "Résultats indicatifs issus d'un modèle simplifié</div>")


def etapes(noms, active):
    """Bandeau du parcours : étape active (numérotée à partir de 1) et étapes déjà faites."""
    blocs = "".join(
        f"<div class='{'active' if i == active else 'faite' if i < active else ''}'>"
        f"{'✓' if i < active else i} · {n}</div>" for i, n in enumerate(noms, start=1))
    st.html(f"<div class='etapes'>{blocs}</div>")


# niveau de confiance -> (couleur, icône) : jamais la couleur seule
BADGES = {K.NIVEAUX[0]: ("green", ":material/check_circle:"),
          K.NIVEAUX[1]: ("orange", ":material/adjust:"),
          K.NIVEAUX[2]: ("orange", ":material/warning:"),
          K.NIVEAUX[3]: ("red", ":material/cancel:")}


def badge(niveau):
    coul, icone = BADGES[niveau]
    st.badge(niveau, color=coul, icon=icone)


def lien(page, texte, icone=None, **options):
    """st.page_link, ou texte simple si la page est lancée seule, sans le menu de app.py."""
    try:
        st.page_link(page, label=texte, icon=icone, **options)
    except (StreamlitAPIException, KeyError):
        st.caption(texte)


# ---------------------------------------------------------------------------
# Profil
# ---------------------------------------------------------------------------
def choix_allure(zone, defaut=None, key=None):
    """Liste des allures (toutes les 15 s) ; None = « Je ne sais pas »."""
    bas, haut = C.PLAGE_ALLURE
    options = [None] + [bas + i / 4 for i in range(int((haut - bas) * 4) + 1)]
    return zone.selectbox(
        "Ton allure habituelle (facultatif)", options, index=options.index(defaut),
        format_func=C.texte_allure, key=key,
        help="Plus tu cours vite, plus le talon arrive vite au sol. Sans réponse, on suppose un impact "
             "assez fort, celui d'une allure d'environ 3:41 min/km.")


def choix_pointure(zone, defaut=None, key=None):
    """Liste des pointures européennes ; None = « Je ne sais pas »."""
    bas, haut = C.PLAGE_POINTURE
    options = [None] + list(range(bas, haut + 1))
    return zone.selectbox(
        "Ta pointure (facultatif)", options, index=options.index(defaut),
        format_func=lambda p: "Je ne sais pas" if p is None else str(p), key=key,
        help="Elle fixe la surface d'appui sous le talon. Sans réponse, l'application choisit "
             "elle-même la surface la plus adaptée.")


def texte_profil(r):
    """« 70 kg, 5:30 min/km, pointure 42, polyvalent, 130 € »."""
    morceaux = [f"{r['masse_kg']:.0f} kg"]
    if r["allure"] is not None:
        morceaux.append(C.texte_allure(r["allure"]))
    if r["pointure"] is not None:
        morceaux.append(f"pointure {r['pointure']:g}")
    return ", ".join(morceaux + [r["envie"].lower(), f"{r['budget_eur']:.0f} €"])


# ---------------------------------------------------------------------------
# Calculs en cache
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False, max_entries=200)
def conseil(masse_kg, envie, budget_eur, allure=None, pointure=None, robuste=False):
    """Conseil complet (trois matériaux comparés) ; quelques secondes au premier calcul."""
    return K.recommander(masse_kg, envie, budget_eur, allure=allure, pointure=pointure,
                         robuste=robuste, comparer=True)


def arguments(r):
    """Arguments de conseil() qui redonnent le résultat r."""
    return (int(r["masse_kg"]), r["envie"], int(r["budget_eur"]), r["allure"], r["pointure"], r["robuste_demande"])


@st.cache_data(show_spinner=False, max_entries=100)
def fiche(args, format_):
    return K.fiche(conseil(*args), format_)


# ---------------------------------------------------------------------------
# Résultat
# ---------------------------------------------------------------------------
def figure_comparatif(comp):
    """Trois petits graphiques à barres (choc, énergie rendue, masse), une barre par matériau."""
    criteres = [("F_max_PC", 1, "Choc au talon<br>(× ton poids)", "{:.1f}"),
                ("eta_E", 100, "Énergie rendue<br>(%)", "{:.0f}"),
                ("masse_g", 1, "Masse du bloc<br>(g)", "{:.1f}")]
    mats = [m for m in C.MATERIAUX if m in set(comp["materiau"])][::-1]      # ordre fixe, EVA en haut
    d = comp.set_index("materiau")
    fig = make_subplots(rows=1, cols=3, shared_yaxes=True, horizontal_spacing=0.06,
                        subplot_titles=[c[2] for c in criteres])
    for j, (p, k, _, fmt) in enumerate(criteres, start=1):
        v = [k * d.loc[m, p] for m in mats]
        fig.add_trace(go.Bar(
            x=v, y=mats, orientation="h", width=0.5, marker=dict(
                color=[F.COULEURS[m] for m in mats], cornerradius=4),
            text=[fmt.format(x).replace(".", ",") for x in v], textposition="outside",
            cliponaxis=False, hovertemplate="%{y} : %{text}<extra></extra>"), 1, j)
        fig.update_xaxes(range=[0, 1.25 * max(v)], visible=False, row=1, col=j)
    fig.update_layout(height=230, showlegend=False, margin=dict(l=10, r=10, t=55, b=5))
    return fig


def _couleur_statut(v):
    if v in ("Conseillé", "Conforme", "Possible"):
        return "background-color: #E3F4E8; color: #14532D"
    if v in ("Non conforme",):
        return "background-color: #FBE4E4; color: #7F1D1D"
    return "background-color: #FDF0DC; color: #6B3F06"


def afficher_conseil(r, cle):
    """Carte du matériau, explication simple, comparatif, fiche et liens. cle : préfixe des widgets."""
    d, pe = r["conception"], r["pe"]
    mm = f"{d['e_mm']:.0f}"
    intro = "Notre conseil" if r["conforme"] else "Le moins éloigné de tes critères (non conforme)"
    st.html(f"<div class='resultat' style='--mat:{F.COULEURS[r['materiau']]}'>"
            f"<div class='sur'>{intro} pour {texte_profil(r)}</div>"
            f"<div class='nom'>{r['materiau']}</div>"
            f"<div class='phrase'>{K.DESCRIPTIONS[r['materiau']]} À prévoir : environ {mm} mm "
            "d'épaisseur sous le talon.</div></div>")

    with st.container(horizontal=True, vertical_alignment="center"):
        badge(r["confiance"][0])
        if r["tient_souple"]:
            st.badge("Tient même avec une mousse plus souple", color="green",
                     icon=":material/shield:")
        else:
            st.badge("Sensible à la souplesse de la mousse", color="orange",
                     icon=":material/shield_question:")
    st.caption(r["confiance"][1] + ("" if r["tient_souple"] else
               " Avec une mousse 30 % plus souple que prévu, au moins une limite serait dépassée."))
    if r["note_allure"]:
        st.caption(f":material/info: {r['note_allure']}")
    for a in r["avertissements"]:
        st.warning(a)

    m = st.columns(4)
    for c, nom, val in zip(m, ["Épaisseur au talon", "Choc au talon", "Énergie rendue", "Masse du bloc talon"],
                           [f"{mm} mm", f"{pe['F_max_PC']:.1f} × ton poids".replace(".", ","),
                            f"{100 * pe['eta_E']:.0f} %", f"{pe['masse_g']:.0f} g"]):
        c.metric(nom, val, border=True)

    g1, g2 = st.columns([1, 1], gap="large")
    with g1:
        st.subheader("Ce que tu vas ressentir")
        st.markdown("\n".join(f"- **{t}** : {p}" for t, p in r["resume"]))
        st.subheader("Garder ce conseil")
        args = arguments(r)
        b1, b2 = st.columns(2)
        b1.download_button("Ma fiche (PDF)", fiche(args, "pdf"), "fiche_conseil.pdf", "application/pdf",
                           icon=":material/download:", key=f"{cle}_pdf", width="stretch")
        b2.download_button("Ma fiche (Excel)", fiche(args, "excel"), "fiche_conseil.xlsx",
                           icon=":material/table_view:", key=f"{cle}_xlsx", width="stretch")
    with g2:
        st.subheader("Les trois matériaux comparés")
        comp = r["comparatif"]
        st.plotly_chart(figure_comparatif(comp), width="stretch", key=f"{cle}_comparatif",
                        config={"displayModeBar": False})
        st.table(comp[["materiau", "statut_conseil", "e_mm"]].rename(columns={
            "materiau": "Matériau", "statut_conseil": "Statut", "e_mm": "Épaisseur (mm)"})
            .set_index("Matériau").style.format({"Épaisseur (mm)": "{:.0f}"})
            .map(_couleur_statut, subset=["Statut"]))
        st.caption("Chaque matériau est montré avec ses meilleures dimensions pour toi. « Hors budget » : "
                   "calculé avec les limites de la gamme qui l'autorise.")


def liens_techniques():
    """« Comment ce conseil est calculé » : liens discrets vers les pages techniques."""
    with st.expander("Comment ce conseil est calculé", icon=":material/settings:"):
        st.write("Un petit modèle mécanique simule l'écrasement de la mousse quand le talon touche le sol. "
                 "L'application essaie ensuite beaucoup de semelles et garde la meilleure pour ton envie, "
                 "parmi celles qui respectent les limites de ton budget.")
        with st.container(horizontal=True):
            lien("pages/02_Modele_physique.py", "Le modèle de l'impact", ":material/functions:")
            lien("pages/07_Optimisation.py", "La recherche de la meilleure semelle", ":material/tune:")
            lien("pages/01_Contexte.py", "Le projet", ":material/info:")


def details_conseil(r):
    """Détails repliés sous le résultat : pourquoi, dimensions, limites vérifiées."""
    d, pe = r["conception"], r["pe"]
    with st.expander("Pourquoi ce matériau", icon=":material/help:"):
        st.markdown("\n".join(f"- {t}" for t in r["explication"]))

    with st.expander("Dimensions et schéma à l'échelle", icon=":material/straighten:"):
        g1, g2 = st.columns([2, 3])
        for p, f in zip(["e_mm", "rho", "A_cm2"], ["{:.1f}", "{:.0f}", "{:.1f}"]):
            g1.metric(C.libelle(p), f.format(d[p]), border=True)
        g1.caption("Surface fixée par ta pointure." if r["pointure"] is not None
                   else "Surface choisie par l'application (pointure non renseignée).")
        g2.plotly_chart(F.schema_semelle(d["e_mm"], d["A_cm2"], r["materiau"]), width="stretch",
                        key="schema_conseil")

    with st.expander("Les limites vérifiées, une par une", icon=":material/fact_check:"):
        (st.success if r["conforme"] else st.error)(
            f"**{'Conforme' if r['conforme'] else 'Non conforme'}** aux limites de la catégorie "
            f"« {r['gamme']} » (vérifié avec le modèle physique).")

        def _marge(v):
            return "0.0" if abs(v) < 0.05 else f"{v:+.1f}"

        st.table(r["verdicts"].drop(columns=["PE", "proche"]).set_index("contrainte")
                 .style.map(_couleur_statut, subset=["verdict"])
                 .format({"valeur": "{:.4g}", "limite": "{:.4g}", "marge (%)": _marge}))
        st.caption(f"Marge = distance à la limite, en % de la limite. Raideur "
                   f"{O.classe_raideur(pe['raideur_N_mm'])} ({pe['raideur_N_mm']:.0f} N/mm). La masse et le "
                   "coût sont ceux du bloc talon, pas de la chaussure entière.")
        cols = ["materiau", "verdict", "J", "F_max_PC", "eta_E", "masse_g", "cout_rel", "e_mm", "rho",
                "A_cm2"]
        fmt = {"e_mm": "{:.1f}", "rho": "{:.0f}", "A_cm2": "{:.1f}", "J": "{:.3f}", "F_max_PC": "{:.2f}",
               "eta_E": "{:.3f}", "masse_g": "{:.1f}", "cout_rel": "{:.1f}"}
        # st.table : en-têtes sur plusieurs lignes, toutes les colonnes visibles sans défilement
        tab = C.renommer_colonnes(r["tableau"][cols]).set_index(C.libelle("materiau"))
        st.markdown("**Matériaux autorisés par le budget**")
        st.table(tab.style.format(C.libelles_dict(fmt))
                 .map(_couleur_statut, subset=[C.libelle("verdict")]))


def methode_et_hypotheses(r):
    """Équations du profil, tables budget / envie et hypothèses (section repliée)."""
    with st.expander("Méthode et hypothèses", icon=":material/science:"):
        st.markdown(
            "Pour chaque matériau autorisé par le budget, l'application cherche l'épaisseur, la densité et la "
            "surface d'appui (sauf si la pointure la fixe) qui minimisent l'objectif pondéré J de la page "
            "Optimisation, sous les limites de la gamme (talonnage, pic de force, retour d'énergie, raideur, "
            "masse, coût). Le profil intervient par la masse M, la vitesse de course x et la pointure P :")
        st.latex(r"m_{eff} = 0{,}07\,M \qquad F_{\max}\ [\times\ \text{poids du corps}] = "
                 r"\frac{F_{\max}\ [N]}{M\,g}")
        st.latex(r"v_0 = 0{,}27\,x - 0{,}02 \qquad A = 35 \left(\frac{P - 2}{43 - 2}\right)^2")
        v0, A = C.v0_depuis_allure(r["allure"]), C.surface_depuis_pointure(r["pointure"])
        st.caption(f"M en kg, g = {C.G} m/s², x et v0 en m/s, A en cm². Pour ton profil : masse effective "
                   f"{C.FRAC_MASSE_EFF * r['masse_kg']:.2f} kg, vitesse d'impact {v0:.2f} m/s, énergie d'impact "
                   f"{K.energie_impact(r['masse_kg'], v0):.2f} J, surface d'appui "
                   + (f"{A:.1f} cm²." if A else "optimisée."))
        h1, h2 = st.columns([2, 3])
        with h1:
            st.markdown("**Budget → gamme → matériaux autorisés**")
            st.table(pd.DataFrame([{C.libelle("budget_eur"): b["texte"], "Gamme": g,
                                    "Matériaux autorisés": ", ".join(b["materiaux"])}
                                   for g, b in C.BUDGETS.items()]).set_index(C.libelle("budget_eur")))
        with h2:
            st.markdown("**Envie → poids de chaque objectif (0 à 2)**")
            st.table(pd.DataFrame(C.ENVIES).T.rename(columns=lambda p: C.libelle(p, False))
                     .rename_axis(C.libelle("envie")).style.format("{:.1f}"))
        st.markdown("**Hypothèses à connaître avant d'utiliser ce conseil**")
        st.table(pd.DataFrame(C.HYPOTHESES_PROFIL + C.HYPOTHESES_CONSEIL,
                              columns=["hypothèse", "statut", "justification"]).set_index("hypothèse"))
        for nom in ["Clark 2020", "Brevet US 11378477", "Pointure (Wikipédia)"]:
            st.caption(f"{nom} : {C.REFERENCES[nom]}")
        st.caption("Limites : à matériau et gamme identiques, les envies Performance, Légèreté et Polyvalent "
                   "donnent souvent les mêmes dimensions, fixées par les limites. Aux allures lentes, les "
                   "limites jouent moins : la semelle conseillée devient fine et peu dense, et un coureur plus "
                   "lourd ne reçoit pas toujours une semelle plus épaisse.")
