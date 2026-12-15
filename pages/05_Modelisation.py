"""Page : Modélisation.

Apprentissage du métamodèle (réseau de neurones MLP) sur les données de la page Données,
comparaison avec une régression linéaire, graphiques réel / prédit et commentaire automatique.

Lit dans st.session_state : "df", "PA", "PE" (page Données).
Écrit dans st.session_state : "metamodele" (réseau, scalers, métriques, domaine), aussi sauvegardé
dans models/metamodele_mlp.joblib.
"""

import os
import sys

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import constants as C
from core import data_loader as DL
from core import fiche as F
from core import surrogate as S

st.set_page_config(page_title="Modélisation - Semelle de running", page_icon="👟", layout="wide")


def _noms(cols):
    """Libellés sans unité, pour les phrases."""
    return ", ".join(C.libelle(c, False) for c in cols)


def _entree(n):
    """Libellé d'une entrée du réseau (PA ou colonne 0/1 du matériau)."""
    return n.replace("materiau_", "matériau = ") if n.startswith("materiau_") else C.libelle(n)

st.title("Modélisation")

# --- Données de la page Données ------------------------------------------
df = st.session_state.get("df")
PA = st.session_state.get("PA")
PE = st.session_state.get("PE")
if df is None or not PA or not PE:
    try:
        df = DL.charger_excel(DL.CHEMIN_DEFAUT)
    except FileNotFoundError:
        st.error("Aucune donnée : passez par la page **Données**.")
        st.stop()
    PA, PE = list(S.PA_DEFAUT), list(S.PE_DEFAUT)
    st.info("Aucune sélection de la page **Données** : jeu par défaut, PA et PE du projet.")
st.caption(f"Source : {st.session_state.get('source_donnees', DL.CHEMIN_DEFAUT.name)} — "
           f"{len(df)} lignes, PA : {_noms(PA)} ; PE : {_noms(PE)}.")

materiaux = S.liste_materiaux(df)


def _meme_donnees(meta):
    """Le métamodèle correspond-il aux données et aux PA / PE actuels ?"""
    return (meta is not None and list(meta["PA"]) == list(PA) and list(meta["PE"]) == list(PE)
            and meta["n_lignes"] == len(df.dropna(subset=PA + PE))
            and meta["materiaux"] == materiaux)


# Métamodèle déjà disponible : session, sinon fichier sauvegardé s'il correspond aux données
meta = st.session_state.get("metamodele")
if not _meme_donnees(meta) and S.CHEMIN_DEFAUT.exists():
    try:
        meta_disque = S.charger()
        if _meme_donnees(meta_disque):
            meta = meta_disque
            st.session_state["metamodele"] = meta
    except Exception:
        pass

# --- 1. Séparation des données ---------------------------------------------
st.header("1. Séparation apprentissage / test")
n = len(df.dropna(subset=PA + PE))
n_test = int(np.ceil(0.2 * n))
c1, c2, c3 = st.columns(3)
c1.metric("Lignes", n)
c2.metric("Apprentissage (80 %)", n - n_test)
c3.metric("Test (20 %)", n_test)
st.markdown(
    "Tirage aléatoire reproductible (`random_state = 42`). Le jeu de test n'est jamais vu pendant "
    "l'apprentissage. Les entrées X (PA, plus le matériau codé par une colonne 0/1 par matériau) "
    "et les sorties Y (PE) sont centrées réduites par un `StandardScaler` **ajusté sur "
    "l'apprentissage seulement**, puis appliqué au test : aucune information du test ne fuit.")
st.latex(r"x_s = \frac{x - \bar{x}_{\text{app}}}{s_{\text{app}}}")
if len(materiaux) > 1:
    st.caption("Entrées du réseau : " + ", ".join(_entree(n) for n in S.noms_entrees(PA, materiaux)))

# --- 2. Paramètres du réseau -------------------------------------------------
st.header("2. Paramètres du réseau de neurones")
c1, c2, c3, c4 = st.columns(4)
txt_couches = c1.text_input("Neurones par couche cachée", "64, 64",
                            help="Liste séparée par des virgules, une valeur par couche.")
activation = c2.selectbox("Fonction d'activation", ["relu", "tanh"])
max_iter = c3.number_input("Itérations maximales", 100, 10000, 2000, step=100)
alpha = c4.select_slider("Régularisation L2 (alpha)", [1e-5, 1e-4, 1e-3, 1e-2], value=1e-4)
try:
    couches = tuple(int(v) for v in txt_couches.replace(";", ",").split(",") if v.strip())
    if not couches or min(couches) < 1:
        raise ValueError
except ValueError:
    st.error("Couches invalides : entrez des entiers positifs séparés par des virgules (ex. 64, 64).")
    st.stop()
st.caption("Optimiseur Adam, taux d'apprentissage 0,001, arrêt quand la perte ne baisse plus de "
           "1e-4 pendant 10 itérations (ou au nombre maximal d'itérations), `random_state = 42`. "
           "Référence : régression linéaire multiple sur les mêmes données normalisées.")

st.subheader("Variante du métamodèle")
VD = S.VARIANTE_DEFAUT
c1, c2, c3 = st.columns(3)
hybride_ok = S.hybride_possible(PA, PE, materiaux)
mode = c1.radio("Calcul de masse, raideur et coût",
                ["hybride", "mlp"], index=0 if hybride_ok else 1, disabled=not hybride_ok,
                format_func={"hybride": "Formule exacte (hybride)",
                             "mlp": "Réseau de neurones (MLP complet)"}.get,
                help="Hybride : masse = rho·e·A, raideur = E·A/e et coût = masse × prix sont "
                     "calculés par leur formule ; le réseau n'apprend que les PE non linéaires.")
log_pe = c2.multiselect("PE appris en logarithme", [p for p in PE if p not in S.P.PE_ANALYTIQUES
                                                     or mode == "mlp"],
                        default=[p for p in VD["log_pe"] if p in PE], format_func=C.libelle,
                        help="Le réseau apprend log(y) : l'erreur devient relative, ce qui "
                             "améliore les petites valeurs.")
norm_Y = c3.radio("Normalisation des sorties", ["par_materiau", "globale"],
                  index=0 if VD["normalisation_Y"] == "par_materiau" else 1,
                  format_func={"par_materiau": "Par matériau", "globale": "Globale"}.get,
                  help="Par matériau : chaque PE est centré-réduit avec la moyenne et l'écart-type "
                       "de son matériau (apprentissage seulement).")
if not hybride_ok:
    st.caption("Mode hybride indisponible : PA différents de ceux du projet ou matériaux inconnus.")

if st.button("Entraîner", type="primary"):
    with st.spinner("Apprentissage en cours..."):
        meta = S.entrainer(df, PA, PE, couches=couches, max_iter=int(max_iter),
                           activation=activation, alpha=float(alpha), mode=mode,
                           log_pe=tuple(log_pe), normalisation_Y=norm_Y)
        st.session_state["metamodele"] = meta
        chemin = S.sauvegarder(meta)
    st.success(f"Métamodèle entraîné et sauvegardé : models/{chemin.name}")

if meta is None or not _meme_donnees(meta):
    st.info("Cliquez sur **Entraîner** pour construire le métamodèle sur ces données.")
    st.stop()

p = meta["parametres"]
var = meta["variante"]
st.caption(f"Métamodèle affiché : couches {p['couches']}, activation {p['activation']}, "
           f"alpha {p['alpha']}, max_iter {p['max_iter']} ; variante {var['mode']}, log : "
           f"{_noms(var['log_pe']) or 'aucun'}, normalisation {var['normalisation_Y']}.")
if meta["PE_analytiques"]:
    st.info("PE calculés par formule exacte (erreur nulle) : " + _noms(meta["PE_analytiques"])
            + ". Le réseau prédit : " + _noms(meta["PE_mlp"]) + ".")

# --- 3. Apprentissage --------------------------------------------------------
st.header("3. Apprentissage")
c1, c2, c3 = st.columns(3)
c1.metric("Itérations", meta["n_iter"])
c2.metric("Perte finale (apprentissage)", f"{meta['perte_finale']:.2e}")
c3.metric("Durée", f"{meta['duree_s']:.1f} s")
if not meta["converge"]:
    st.warning("Nombre maximal d'itérations atteint : l'apprentissage n'a pas convergé. "
               "Augmentez les itérations ou changez l'architecture.")
fig = px.line(x=np.arange(1, len(meta["courbe_perte"]) + 1), y=meta["courbe_perte"], log_y=True,
              labels={"x": "itération", "y": "perte (erreur quadratique / 2, données normalisées)"})
fig.update_layout(height=350)
st.plotly_chart(fig, width="stretch")
st.caption("La perte est calculée sur les données normalisées d'apprentissage. Une courbe qui "
           "descend puis se stabilise indique une convergence.")

# --- 4. Comparaison MLP / régression linéaire ------------------------------
st.header("4. Performances sur le jeu de test : MLP et régression linéaire")
m_mlp, m_lin = meta["metriques_mlp"], meta["metriques_lin"]
tableau = pd.concat({"MLP": m_mlp[["R2", "MAE", "RMSE", "erreur_max"]],
                     "Régression linéaire": m_lin[["R2", "MAE", "RMSE", "erreur_max"]]}, axis=1)
st.dataframe(C.renommer_colonnes(tableau, index=True).style.format("{:.4g}"), width="stretch")
st.latex(r"R^2 = 1 - \frac{\sum (y_i - \hat y_i)^2}{\sum (y_i - \bar y)^2} \qquad "
         r"\mathrm{MAE} = \frac{1}{n}\sum |y_i - \hat y_i| \qquad "
         r"\mathrm{RMSE} = \sqrt{\frac{1}{n}\sum (y_i - \hat y_i)^2}")
st.caption("MAE, RMSE et erreur maximale sont dans l'unité de chaque PE, indiquée entre "
           "parenthèses dans la première colonne.")

r2_mat = S.evaluer_par_materiau(meta)
if len(r2_mat.columns):
    with st.expander("R² du MLP calculé à matériau fixé", expanded=False):
        st.dataframe(C.renommer_colonnes(r2_mat, index=True).style.format("{:.3f}"),
                     width="stretch")
        st.caption("Le matériau explique à lui seul une grande part de certains PE (eta_E par "
                   "exemple, le retour d'énergie) : le R² global peut alors être élevé alors que les variations à "
                   "matériau fixé sont moins bien suivies.")

# --- 5. Réel / prédit --------------------------------------------------------
st.header("5. Valeurs réelles et prédites (jeu de test)")
avec_lin = st.checkbox("Afficher aussi la régression linéaire", value=False)
cols = st.columns(2)
for j, pe in enumerate(meta["PE"]):
    y = meta["Y_test"][:, j]
    x_lib, y_lib = "valeur réelle (modèle physique)", "valeur prédite (métamodèle)"
    d = pd.DataFrame({x_lib: y, y_lib: meta["Y_pred_mlp"][:, j]})
    if meta["materiau_test"] is not None:
        d[C.libelle("materiau")] = meta["materiau_test"]
    fig = px.scatter(d, x=x_lib, y=y_lib, color=C.libelle("materiau") if len(d.columns) > 2
                     else None, opacity=0.6, color_discrete_map=F.COULEURS)
    fig.update_traces(marker_size=5)
    if avec_lin:
        fig.add_trace(go.Scatter(x=y, y=meta["Y_pred_lin"][:, j], mode="markers",
                                 marker=dict(size=4, color="grey", symbol="x"),
                                 name="régression linéaire", opacity=0.5))
    lo, hi = float(np.min(y)), float(np.max(y))
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines",
                             line=dict(color="black", dash="dash"), name="y = x"))
    fig.update_layout(height=380, title=f"{C.libelle(pe)} — R² = {m_mlp.loc[pe, 'R2']:.3f}, "
                                        f"MAE = {m_mlp.loc[pe, 'MAE']:.3g}")
    cols[j % 2].plotly_chart(fig, width="stretch")
st.caption("Un point sur la droite y = x est parfaitement prédit. Les écarts à la droite montrent "
           "où le métamodèle se trompe (souvent aux bords du domaine ou dans les cas extrêmes).")

# --- 6. Commentaire automatique ---------------------------------------------
st.header("6. Commentaire et choix du modèle")
messages = S.pe_mal_predits(m_mlp, m_lin, r2_mat if len(r2_mat.columns) else None)
alertes = [t for niveau, t in messages if niveau == "alerte"]
infos = [t for niveau, t in messages if niveau == "info"]
if alertes:
    st.warning("PE à surveiller (prédiction moins fiable) :\n\n- " + "\n- ".join(alertes))
else:
    st.success(f"Tous les PE sont bien prédits (R² ≥ {S.SEUIL_R2}, MAE ≤ "
               f"{100 * S.SEUIL_MAE_REL:.0f} % et erreur max ≤ {100 * S.SEUIL_ERR_MAX_REL:.0f} % "
               "de l'étendue).")
if infos:
    st.info("\n\n".join(infos))
gain = (m_mlp["R2"] - m_lin["R2"])
if (gain < S.SEUIL_R2_PROCHE).all():
    st.info("La régression linéaire est aussi bonne que le MLP sur tous les PE : selon la règle du "
            "cours, on garderait le modèle le plus simple.")
else:
    st.markdown(f"Le MLP améliore nettement le R² sur : "
                f"{', '.join(f'{C.libelle(k, False)} (+{v:.2f})' for k, v in gain.items() if v >= S.SEUIL_R2_PROCHE)}. "
                "Les PE ne dépendent pas linéairement des PA (densification de la mousse, loi "
                "puissance de Gibson-Ashby, masse = produit des PA) : le **MLP est retenu** comme "
                "métamodèle pour la prédiction et l'optimisation.")
st.caption(f"Règles : R² < {S.SEUIL_R2}, MAE > {100 * S.SEUIL_MAE_REL:.0f} % de l'étendue du PE, "
           f"erreur max > {100 * S.SEUIL_ERR_MAX_REL:.0f} % de l'étendue, ou R² faible à matériau "
           "fixé. Le R² seul ne suffit pas : une erreur maximale élevée signale des zones mal "
           "apprises même quand le R² est bon. Les prédictions ne sont valables que dans le domaine "
           "des données d'apprentissage.")


# --- 7. Comparaison des variantes ----------------------------------------------
@st.cache_data(show_spinner=False)
def _comparer(df, PA, PE, couches, activation, alpha, max_iter):
    return S.comparer_variantes(df, PA=PA, PE=PE, couches=couches, activation=activation,
                                alpha=alpha, max_iter=max_iter)


@st.cache_data(show_spinner=False)
def _kfold(df, PA, PE, variante, couches, activation, alpha, max_iter):
    return S.validation_croisee(df, k=5, PA=PA, PE=PE, couches=couches, activation=activation,
                                alpha=alpha, max_iter=max_iter, **variante)


reglages = dict(couches=p["couches"], activation=p["activation"], alpha=p["alpha"],
                max_iter=p["max_iter"])
st.header("7. Comparaison : MLP complet, hybride, régression linéaire")
if hybride_ok:
    with st.spinner("Apprentissage des variantes (quelques secondes)..."):
        comp = _comparer(df, list(PA), list(PE), **reglages)
    piv = comp.pivot(index="PE", columns="variante", values="R2").reindex(PE)
    piv_rel = comp.pivot(index="PE", columns="variante", values="err_rel_moy_%").reindex(PE)
    ordre = list(S.VARIANTES) + ["Régression linéaire"]
    st.markdown("**R² sur le jeu de test**")
    st.dataframe(C.renommer_colonnes(piv[ordre], index=True).style.format("{:.4f}"),
                 width="stretch")
    st.markdown("**Erreur relative moyenne |prédit - réel| / |réel| (%)**")
    st.dataframe(C.renommer_colonnes(piv_rel[ordre], index=True).style.format("{:.2f}"),
                 width="stretch")
    st.caption("Même séparation 80 / 20 et mêmes réglages du réseau pour toutes les variantes. "
               "L'erreur relative met en évidence les petites valeurs (masse et coût des semelles "
               "légères, taux de chargement faibles), où le MLP complet se trompait le plus. "
               "Hybride : masse, raideur et coût sont exacts par construction.")
else:
    st.info("Comparaison disponible seulement avec les PA et matériaux du projet.")

# --- 8. Validation croisée -----------------------------------------------------
st.header("8. Validation croisée à 5 blocs")
st.markdown("Le jeu est découpé en 5 blocs ; le modèle est réentraîné 5 fois, chaque bloc servant "
            "une fois de test. La moyenne et l'écart-type des métriques montrent si le résultat "
            "dépend du découpage choisi.")
with st.spinner("Validation croisée (5 apprentissages)..."):
    kf, kf_detail = _kfold(df, list(PA), list(PE), var, **reglages)
st.dataframe(C.renommer_colonnes(kf, index=True).rename(columns={"R2_moyen": "R² moyen", "R2_ecart_type": "R² écart-type",
                                "MAE_moyenne": "MAE moyenne", "MAE_ecart_type": "MAE écart-type",
                                "err_rel_moy_pct": "erreur relative moyenne (%)"})
             .style.format("{:.4g}"), width="stretch")
st.caption("Variante de la validation croisée : celle du métamodèle affiché.")

# --- 9. Métriques par matériau et résidus ----------------------------------------
st.header("9. Métriques par matériau et résidus")
mpm = S.metriques_par_materiau(meta)
if len(mpm):
    choix = st.selectbox("Métrique", ["R2", "MAE", "err_rel_moy_%", "erreur_max"])
    st.dataframe(C.renommer_colonnes(mpm[choix].unstack(0).reindex(PE), index=True)
                 .style.format("{:.4g}"), width="stretch")
res = S.residus(meta)
pe_res = st.selectbox("PE pour le graphique des résidus", PE,
                      index=PE.index("eta_E") if "eta_E" in PE else 0, format_func=C.libelle)
d = res[res["PE"] == pe_res]
fig = px.scatter(d, x="mesuré", y="résidu", color="materiau" if len(mpm) else None, opacity=0.6,
                 color_discrete_map=F.COULEURS,
                 labels={"mesuré": f"{C.libelle(pe_res)}, valeur réelle (modèle physique)",
                         "résidu": f"résidu = prédit - réel ({C.unite(pe_res) or 'sans unité'})",
                         "materiau": C.libelle("materiau")},
                 title=f"Résidus : {C.libelle(pe_res, False).lower()}")
fig.add_hline(y=0, line_dash="dash", line_color="black")
fig.update_traces(marker_size=5)
fig.update_layout(height=380)
st.plotly_chart(fig, width="stretch")
st.caption("Des résidus centrés sur 0, sans tendance avec la valeur réelle, indiquent un modèle "
           "sans biais. Un nuage incliné ou plus large pour un matériau signale une zone mal "
           "apprise.")

# --- 10. Retour d'énergie à matériau fixé ----------------------------------------
st.header("10. Pourquoi le retour d'énergie était moins bien prédit à matériau fixé")
st.markdown("""
Le retour d'énergie dépend surtout du matériau (amortissement calibré : 65,5 % pour l'EVA, 75,9 %
pour le TPU expansé, 87 % pour le PEBA) et varie peu à l'intérieur d'un matériau (environ ±1 point).
Avec une normalisation **globale**, ces petites variations ne représentent qu'une faible part de
l'écart-type de la sortie : le réseau les apprend mal, alors que le R² global reste excellent parce
qu'il est dominé par l'écart entre matériaux. Avec la normalisation **par matériau**, chaque PE est
centré-réduit avec la moyenne et l'écart-type de son matériau : les variations internes deviennent
la cible principale. Mesuré sur le même découpage : R² du retour d'énergie à matériau fixé de 0,93 à 0,96
avant, 0,99 à 1,00 après (tableaux des sections 7 et 9).
""")
