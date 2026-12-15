"""core/surrogate.py : métamodèle (MLP) des PE en fonction des PA et du matériau (sans Streamlit).

Chaîne :
    1. entrées X = PA (e_mm, rho, A_cm2) + matériau codé en « one-hot » (une colonne 0/1 par matériau) ;
       sorties Y = PE (F_max_PC, taux_charge_PC_s, eps_max, eta_E, masse_g, raideur_N_mm, cout_rel) ;
    2. séparation 80 % apprentissage / 20 % test (random_state = 42) ;
    3. StandardScaler sur X et sur Y, ajustés sur l'apprentissage seulement (pas de fuite du test) ;
    4. MLPRegressor (défaut : 2 couches de 64 neurones) et, en référence, une régression linéaire ;
    5. évaluation sur le test en unités physiques : R², MAE, RMSE, erreur maximale par PE.

Le matériau est traité comme dans le reste du projet : colonne « materiau » ; un seul métamodèle
pour tous les matériaux, le matériau étant une entrée catégorielle (one-hot).
"""

import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from core import constants as C
from core import physics as P

COL_MATERIAU = "materiau"
VERSION_FORMAT = 2           # format du dict sauvegardé (2 : variantes hybride / log / par matériau)
# Variante retenue (voir CLAUDE.md, séance 3 v2) ; modifiable dans la page Modélisation.
# Hybride (masse, raideur, coût par formule exacte), F_max et taux de chargement appris en log,
# sorties centrées-réduites par matériau : meilleure variante en validation croisée à 5 blocs.
VARIANTE_DEFAUT = {"mode": "hybride", "log_pe": ("F_max_PC", "taux_charge_PC_s"),
                   "normalisation_Y": "par_materiau"}
PA_DEFAUT = ["e_mm", "rho", "A_cm2"]
PE_DEFAUT = ["F_max_PC", "taux_charge_PC_s", "eps_max", "eta_E", "masse_g", "raideur_N_mm", "cout_rel"]

DOSSIER_MODELES = Path(__file__).resolve().parent.parent / "models"
CHEMIN_DEFAUT = DOSSIER_MODELES / "metamodele_mlp.joblib"

# Seuils du commentaire automatique (choix de présentation, à citer dans le manuel)
SEUIL_R2 = 0.95              # R² test en dessous : PE mal prédit
SEUIL_MAE_REL = 0.02         # MAE > 2 % de l'étendue du PE : erreur moyenne notable
SEUIL_ERR_MAX_REL = 0.15     # erreur max > 15 % de l'étendue : erreurs locales importantes
SEUIL_R2_PROCHE = 0.01       # écart de R² MLP / linéaire en dessous : le modèle simple suffit


# ---------------------------------------------------------------------------
# Préparation des données
# ---------------------------------------------------------------------------
def liste_materiaux(df):
    """Matériaux présents dans l'ordre d'apparition (vide si pas de colonne 'materiau')."""
    if COL_MATERIAU not in df.columns:
        return []
    return list(pd.unique(df[COL_MATERIAU].dropna()))


def noms_entrees(PA, materiaux):
    """Noms des colonnes d'entrée du réseau : PA puis une colonne 0/1 par matériau."""
    return list(PA) + [f"mat_{m}" for m in materiaux]


def matrice_X(df, PA, materiaux):
    """Matrice d'entrée : PA puis codage one-hot du matériau (rien si un seul matériau ou aucun)."""
    X = df[list(PA)].to_numpy(dtype=float)
    if len(materiaux) > 1:
        oh = np.column_stack([(df[COL_MATERIAU] == m).to_numpy(dtype=float) for m in materiaux])
        X = np.hstack([X, oh])
    return X


def domaine(df, PA, materiaux):
    """Domaine d'apprentissage : {matériau : {PA : (min, max)}} (clé None si pas de matériau)."""
    if not materiaux:
        return {None: {p: (float(df[p].min()), float(df[p].max())) for p in PA}}
    dom = {}
    for m in materiaux:
        sous = df[df[COL_MATERIAU] == m]
        dom[m] = {p: (float(sous[p].min()), float(sous[p].max())) for p in PA}
    return dom


def separer(n, test_size=0.2, random_state=42):
    """Indices (apprentissage, test) d'une séparation aléatoire reproductible."""
    idx = np.arange(n)
    return train_test_split(idx, test_size=test_size, random_state=random_state)


# ---------------------------------------------------------------------------
# Évaluation
# ---------------------------------------------------------------------------
def evaluer(y_vrai, y_pred, PE):
    """Métriques par PE en unités physiques : R², MAE, RMSE, erreur max, MAE / étendue."""
    y_vrai = np.asarray(y_vrai, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    lignes = []
    for j, pe in enumerate(PE):
        v, p = y_vrai[:, j], y_pred[:, j]
        etendue = float(v.max() - v.min()) or 1.0
        mae = mean_absolute_error(v, p)
        err_max = float(np.max(np.abs(v - p)))
        nz = np.abs(v) > 1e-12
        rel = np.abs(v - p)[nz] / np.abs(v)[nz] if nz.any() else np.array([np.nan])
        lignes.append({"PE": pe, "R2": r2_score(v, p), "MAE": mae,
                       "RMSE": float(np.sqrt(mean_squared_error(v, p))),
                       "erreur_max": err_max,
                       "MAE_rel_%": 100.0 * mae / etendue,
                       "err_max_rel_%": 100.0 * err_max / etendue,
                       # erreur rapportée à la valeur elle-même (sensible aux petites valeurs)
                       "err_rel_moy_%": 100.0 * float(np.mean(rel)),
                       "err_rel_max_%": 100.0 * float(np.max(rel))})
    return pd.DataFrame(lignes).set_index("PE")


def evaluer_par_materiau(meta, modele="mlp"):
    """R² du test calculé séparément pour chaque matériau ({matériau : Series R² par PE})."""
    mats_test = meta["materiau_test"]
    if mats_test is None:
        return {}
    y_vrai = meta["Y_test"]
    y_pred = meta["Y_pred_mlp"] if modele == "mlp" else meta["Y_pred_lin"]
    res = {}
    for m in meta["materiaux"]:
        masque = mats_test == m
        if masque.sum() > 2:
            res[m] = evaluer(y_vrai[masque], y_pred[masque], meta["PE"])["R2"]
    return pd.DataFrame(res)


def metriques_par_materiau(meta, modele="mlp"):
    """Métriques complètes du test pour chaque matériau : DataFrame (matériau, PE) -> métriques."""
    mats_test = meta["materiau_test"]
    if mats_test is None:
        return pd.DataFrame()
    y_pred = meta["Y_pred_mlp"] if modele == "mlp" else meta["Y_pred_lin"]
    blocs = []
    for m in meta["materiaux"]:
        masque = mats_test == m
        if masque.sum() > 2:
            t = evaluer(meta["Y_test"][masque], y_pred[masque], meta["PE"]).reset_index()
            t.insert(0, "materiau", m)
            blocs.append(t)
    return pd.concat(blocs).set_index(["materiau", "PE"])


def residus(meta):
    """Résidus du test (prédit - mesuré) en format long : PE, matériau, mesuré, prédit, résidu."""
    Y, Yp = meta["Y_test"], meta["Y_pred_mlp"]
    mats = meta["materiau_test"] if meta["materiau_test"] is not None else np.full(len(Y), "-")
    return pd.concat([pd.DataFrame({"PE": p, "materiau": mats, "mesuré": Y[:, j], "prédit": Yp[:, j],
                                    "résidu": Yp[:, j] - Y[:, j]})
                      for j, p in enumerate(meta["PE"])], ignore_index=True)


def validation_croisee(df, k=5, seed=42, PA=None, PE=None, **options):
    """Validation croisée à k blocs : le modèle est réentraîné k fois, chaque bloc servant une fois
    de test. Renvoie (résumé par PE : moyenne et écart-type de R² et MAE, détail par bloc)."""
    from sklearn.model_selection import KFold
    PA = list(PA or PA_DEFAUT)
    PE = list(PE or PE_DEFAUT)
    df = df.dropna(subset=PA + PE).reset_index(drop=True)
    lignes = []
    for i, (tr, te) in enumerate(KFold(k, shuffle=True, random_state=seed).split(df)):
        m = entrainer(df, PA, PE, indices=(tr, te), **options)
        for pe, r in m["metriques_mlp"].iterrows():
            lignes.append({"bloc": i + 1, "PE": pe, "R2": r["R2"], "MAE": r["MAE"],
                           "err_rel_moy_%": r["err_rel_moy_%"]})
    detail = pd.DataFrame(lignes)
    resume = detail.groupby("PE", sort=False).agg(
        R2_moyen=("R2", "mean"), R2_ecart_type=("R2", "std"),
        MAE_moyenne=("MAE", "mean"), MAE_ecart_type=("MAE", "std"),
        err_rel_moy_pct=("err_rel_moy_%", "mean"))
    return resume, detail


# Variantes comparées dans la page Modélisation (même séparation 80 / 20)
LOG_PE_FORCES = ("F_max_PC", "taux_charge_PC_s")
VARIANTES = {
    "MLP complet": {"mode": "mlp", "log_pe": (), "normalisation_Y": "globale"},
    "Hybride": {"mode": "hybride", "log_pe": (), "normalisation_Y": "globale"},
    "Hybride + log + par matériau": {"mode": "hybride", "log_pe": LOG_PE_FORCES,
                                     "normalisation_Y": "par_materiau"},
}


def comparer_variantes(df, variantes=None, PA=None, PE=None, **kw):
    """Tableau long (variante, PE) -> R², MAE, erreur max, erreur relative moyenne, pour chaque
    variante du métamodèle et pour la régression linéaire de référence."""
    variantes = variantes or VARIANTES
    blocs, lin = [], None
    for nom, v in variantes.items():
        m = entrainer(df, PA, PE, **v, **kw)
        t = m["metriques_mlp"].reset_index()
        t.insert(0, "variante", nom)
        blocs.append(t)
        if lin is None:
            lin = m["metriques_lin"].reset_index()
            lin.insert(0, "variante", "Régression linéaire")
    blocs.append(lin)
    cols = ["variante", "PE", "R2", "MAE", "erreur_max", "err_rel_moy_%", "err_rel_max_%"]
    return pd.concat(blocs, ignore_index=True)[cols]


def pe_mal_predits(metriques_mlp, metriques_lin=None, r2_par_mat=None):
    """Liste de phrases signalant les PE mal prédits et les PE où le modèle linéaire suffit."""
    messages = []
    for pe, ligne in metriques_mlp.iterrows():
        raisons = []
        if ligne["R2"] < SEUIL_R2:
            raisons.append(f"R² = {ligne['R2']:.3f} < {SEUIL_R2}")
        if ligne["MAE_rel_%"] > 100 * SEUIL_MAE_REL:
            raisons.append(f"MAE = {ligne['MAE_rel_%']:.1f} % de l'étendue")
        if ligne["err_max_rel_%"] > 100 * SEUIL_ERR_MAX_REL:
            raisons.append(f"erreur max = {ligne['erreur_max']:.4g} "
                           f"({ligne['err_max_rel_%']:.0f} % de l'étendue)")
        if r2_par_mat is not None and pe in r2_par_mat.index:
            faibles = [f"{m} (R² = {r:.2f})" for m, r in r2_par_mat.loc[pe].items() if r < SEUIL_R2]
            if faibles:
                raisons.append("R² faible à matériau fixé : " + ", ".join(faibles))
        nom = C.libelle(pe, False)
        if raisons:
            messages.append(("alerte", f"**{nom}** : " + " ; ".join(raisons) + "."))
        if metriques_lin is not None and pe in metriques_lin.index:
            ecart = ligne["R2"] - metriques_lin.loc[pe, "R2"]
            if ecart < SEUIL_R2_PROCHE:
                messages.append(("info", f"**{nom}** : la régression linéaire fait presque aussi bien "
                                         f"(R² {metriques_lin.loc[pe, 'R2']:.3f} contre "
                                         f"{ligne['R2']:.3f}) : un modèle simple suffirait pour ce PE."))
    return messages


# ---------------------------------------------------------------------------
# Apprentissage
# ---------------------------------------------------------------------------
def hybride_possible(PA, PE, materiaux):
    """Vrai si les PE analytiques peuvent être calculés par formule : PA du projet, matériaux
    connus de core/constants.py et au moins un PE analytique demandé."""
    return (list(PA) == PA_DEFAUT and bool(materiaux)
            and all(m in C.MATERIAUX for m in materiaux)
            and any(p in P.PE_ANALYTIQUES for p in PE))


def _groupe(X, meta):
    """Indice du matériau de chaque ligne de X (0 si un seul matériau)."""
    k = len(meta["materiaux_onehot"])
    if k == 0:
        return np.zeros(len(X), dtype=int)
    return np.argmax(X[:, -k:], axis=1)


def _vers_cible(Y, grp, tr):
    """Unités physiques -> cible du réseau : log éventuel puis centrage-réduction (global ou par
    matériau)."""
    Z = np.array(Y, dtype=float)
    Z[:, tr["log"]] = np.log(np.maximum(Z[:, tr["log"]], 1e-12))
    g = grp if len(tr["mu"]) > 1 else np.zeros_like(grp)
    return (Z - tr["mu"][g]) / tr["sd"][g]


def _depuis_cible(Z, grp, tr):
    """Sortie du réseau -> unités physiques (inverse de _vers_cible)."""
    g = grp if len(tr["mu"]) > 1 else np.zeros_like(grp)
    Y = Z * tr["sd"][g] + tr["mu"][g]
    if tr["log"].any():
        Y[:, tr["log"]] = np.exp(Y[:, tr["log"]])
    return Y


def _ajuster_cible(Y, grp, n_groupes, log, par_materiau):
    """Moyennes et écarts-types de la cible, calculés sur l'apprentissage seulement."""
    log = np.asarray(log, dtype=bool)
    Z = np.array(Y, dtype=float)
    Z[:, log] = np.log(np.maximum(Z[:, log], 1e-12))
    if par_materiau:
        mu = np.vstack([Z[grp == g].mean(axis=0) for g in range(n_groupes)])
        sd = np.vstack([Z[grp == g].std(axis=0) for g in range(n_groupes)])
    else:
        mu, sd = Z.mean(axis=0, keepdims=True), Z.std(axis=0, keepdims=True)
    sd = np.where(sd > 0, sd, 1.0)
    return {"log": np.asarray(log, dtype=bool), "mu": mu, "sd": sd,
            "par_materiau": bool(par_materiau)}


def _analytiques(meta, X):
    """PE analytiques (colonnes de meta['PE_analytiques']) pour la matrice d'entrée brute X."""
    X = np.atleast_2d(np.asarray(X, dtype=float))
    grp = _groupe(X, meta)
    mats = meta["materiaux_onehot"] or meta["materiaux"][:1]
    out = np.empty((len(X), len(meta["PE_analytiques"])))
    for g, m in enumerate(mats):
        sel = grp == g
        if sel.any():
            d = P.pe_analytiques(X[sel, 0], X[sel, 1], X[sel, 2], m)
            out[sel] = np.column_stack([d[p] for p in meta["PE_analytiques"]])
    return out


def entrainer(df, PA=None, PE=None, couches=(64, 64), max_iter=2000, random_state=42,
              test_size=0.2, activation="relu", alpha=1e-4, learning_rate_init=1e-3,
              mode=None, log_pe=None, normalisation_Y=None, indices=None):
    """Entraîne le métamodèle et la régression linéaire de référence ; renvoie un dict.

    mode : « mlp » (le réseau prédit tous les PE) ou « hybride » (masse, raideur et coût sont
        calculés par leur formule exacte, le réseau ne prédit que les PE non linéaires).
    log_pe : PE appris en log (utile pour une erreur relative homogène sur les petites valeurs).
    normalisation_Y : « globale » (StandardScaler sur tout l'apprentissage) ou « par_materiau »
        (moyenne et écart-type de chaque PE calculés pour chaque matériau).
    Valeurs par défaut : VARIANTE_DEFAUT. La régression linéaire de référence prédit toujours
    tous les PE, avec une normalisation globale.
    indices : (idx_train, idx_test) imposés (validation croisée) ; sinon séparation aléatoire.
    """
    v = {**VARIANTE_DEFAUT, **{k: val for k, val in
                               {"mode": mode, "log_pe": log_pe,
                                "normalisation_Y": normalisation_Y}.items() if val is not None}}
    PA = list(PA or PA_DEFAUT)
    PE = list(PE or PE_DEFAUT)
    df = df.dropna(subset=PA + PE).reset_index(drop=True)
    materiaux = liste_materiaux(df)
    mats_onehot = materiaux if len(materiaux) > 1 else []
    if v["mode"] == "hybride" and not hybride_possible(PA, PE, materiaux):
        v["mode"] = "mlp"          # données importées sans matériau connu : tout par le réseau
    PE_an = [p for p in PE if p in P.PE_ANALYTIQUES] if v["mode"] == "hybride" else []
    PE_mlp = [p for p in PE if p not in PE_an]
    log = [p in (v["log_pe"] or ()) and (df[p] > 0).all() for p in PE_mlp]

    X = matrice_X(df, PA, mats_onehot)
    Y = df[PE].to_numpy(dtype=float)
    j_mlp = [PE.index(p) for p in PE_mlp]
    idx_train, idx_test = indices if indices is not None else separer(len(df), test_size,
                                                                       random_state)

    # Normalisation : ajustée sur l'apprentissage seulement
    scaler_X = StandardScaler().fit(X[idx_train])
    scaler_Y = StandardScaler().fit(Y[idx_train])          # régression linéaire de référence
    Xs_train, Xs_test = scaler_X.transform(X[idx_train]), scaler_X.transform(X[idx_test])
    pseudo = {"materiaux_onehot": mats_onehot}
    g_train, g_test = _groupe(X[idx_train], pseudo), _groupe(X[idx_test], pseudo)
    par_mat = v["normalisation_Y"] == "par_materiau" and len(mats_onehot) > 1
    transf = _ajuster_cible(Y[idx_train][:, j_mlp], g_train, max(1, len(mats_onehot)), log, par_mat)
    Zs_train = _vers_cible(Y[idx_train][:, j_mlp], g_train, transf)

    t0 = time.perf_counter()
    mlp = MLPRegressor(hidden_layer_sizes=tuple(couches), activation=activation, solver="adam",
                       alpha=alpha, learning_rate_init=learning_rate_init, max_iter=max_iter,
                       random_state=random_state)
    mlp.fit(Xs_train, Zs_train)
    duree = time.perf_counter() - t0

    lin = LinearRegression().fit(Xs_train, scaler_Y.transform(Y[idx_train]))

    meta = {
        "version_sklearn": sklearn.__version__, "version_format": VERSION_FORMAT,
        "PA": PA, "PE": PE, "PE_mlp": PE_mlp, "PE_analytiques": PE_an,
        "variante": {"mode": v["mode"], "log_pe": [p for p, l in zip(PE_mlp, log) if l],
                     "normalisation_Y": "par_materiau" if par_mat else "globale"},
        "materiaux": materiaux, "materiaux_onehot": mats_onehot,
        "entrees": noms_entrees(PA, mats_onehot),
        "mlp": mlp, "lineaire": lin, "scaler_X": scaler_X, "scaler_Y": scaler_Y,
        "transf_Y": transf,
        "parametres": {"couches": tuple(couches), "activation": activation, "alpha": alpha,
                       "learning_rate_init": learning_rate_init, "max_iter": max_iter,
                       "random_state": random_state, "test_size": test_size},
        "idx_train": idx_train, "idx_test": idx_test, "n_lignes": len(df),
        "domaine": domaine(df, PA, materiaux),
        "stats_PE": {p: (float(df[p].min()), float(df[p].max())) for p in PE},
        "n_iter": int(mlp.n_iter_), "perte_finale": float(mlp.loss_),
        "courbe_perte": list(mlp.loss_curve_), "duree_s": duree,
        "converge": int(mlp.n_iter_) < max_iter,
    }
    Y_test = Y[idx_test]
    meta.update({
        "Y_test": Y_test, "X_test": X[idx_test],
        "Y_pred_mlp": predire_matrice(meta, X[idx_test]),
        "Y_pred_lin": predire_matrice(meta, X[idx_test], "lineaire"),
        "materiau_test": (df[COL_MATERIAU].to_numpy()[idx_test] if materiaux else None),
    })
    meta["metriques_mlp"] = evaluer(Y_test, meta["Y_pred_mlp"], PE)
    meta["metriques_lin"] = evaluer(Y_test, meta["Y_pred_lin"], PE)
    return meta


# ---------------------------------------------------------------------------
# Prédiction en unités physiques
# ---------------------------------------------------------------------------
def predire(meta, conceptions, modele="mlp"):
    """PE prédits pour un DataFrame (ou une liste de dict) de conceptions : PA (+ 'materiau')."""
    df = pd.DataFrame(conceptions) if not isinstance(conceptions, pd.DataFrame) else conceptions
    X = matrice_X(df, meta["PA"], meta["materiaux_onehot"])
    return pd.DataFrame(predire_matrice(meta, X, modele), columns=meta["PE"], index=df.index)


def predire_matrice(meta, X, modele="mlp"):
    """Prédiction à partir de la matrice d'entrée brute (PA + one-hot), unités physiques.
    modele = « mlp » : métamodèle retenu (réseau + formules exactes en mode hybride) ;
    « lineaire » : régression linéaire de référence."""
    X = np.atleast_2d(np.asarray(X, dtype=float))
    Xs = meta["scaler_X"].transform(X)
    if modele != "mlp":
        return meta["scaler_Y"].inverse_transform(meta["lineaire"].predict(Xs).reshape(len(X), -1))
    Z = meta["mlp"].predict(Xs).reshape(len(X), -1)
    return _assembler(meta, X, _depuis_cible(Z, _groupe(X, meta), meta["transf_Y"]))


def _assembler(meta, X, Y_mlp):
    """Remet les PE dans l'ordre de meta['PE'] : sorties du réseau + PE analytiques."""
    if not meta["PE_analytiques"]:
        return Y_mlp
    Y = np.empty((len(X), len(meta["PE"])))
    Y[:, [meta["PE"].index(p) for p in meta["PE_mlp"]]] = Y_mlp
    Y[:, [meta["PE"].index(p) for p in meta["PE_analytiques"]]] = _analytiques(meta, X)
    return Y


def fonction_rapide(meta):
    """Fonction x -> PE (unités physiques) qui refait à la main le calcul du MLP avec numpy.

    Même résultat que predire_matrice(), mais sans les contrôles de scikit-learn : utile pour
    l'optimiseur, qui appelle le réseau des milliers de fois. Calcul couche par couche :
        a_0 = (x - moyenne_X) / écart-type_X ;  a_k = f(a_{k-1} W_k + b_k) ;  sortie linéaire ;
        y = sortie * écart-type_Y + moyenne_Y (par matériau si besoin), puis exp() pour un PE
        appris en log ; en mode hybride, masse, raideur et coût par leur formule exacte.
    """
    mlp, sx, tr = meta["mlp"], meta["scaler_X"], meta["transf_Y"]
    W, B = [w.copy() for w in mlp.coefs_], [b.copy() for b in mlp.intercepts_]
    act = {"relu": lambda z: np.maximum(z, 0.0), "tanh": np.tanh,
           "logistic": lambda z: 1.0 / (1.0 + np.exp(-z)), "identity": lambda z: z}[mlp.activation]
    mx, ex = sx.mean_, sx.scale_

    def f(X):
        X = np.atleast_2d(np.asarray(X, dtype=float))
        a = (X - mx) / ex
        for w, b in zip(W[:-1], B[:-1]):
            a = act(a @ w + b)
        return _assembler(meta, X, _depuis_cible(a @ W[-1] + B[-1], _groupe(X, meta), tr))

    return f


def vecteur_entree(meta, valeurs_pa, materiau=None):
    """Ligne d'entrée brute (PA dans l'ordre de meta['PA'] + one-hot du matériau)."""
    x = [float(v) for v in valeurs_pa]
    x += [1.0 if materiau == m else 0.0 for m in meta["materiaux_onehot"]]
    return np.array(x)


def hors_domaine(meta, conception):
    """Liste des PA de la conception (dict) hors du domaine d'apprentissage du matériau choisi."""
    mat = conception.get(COL_MATERIAU)
    dom = meta["domaine"].get(mat) if meta["materiaux"] else meta["domaine"][None]
    if dom is None:
        return [f"matériau « {mat} » absent des données d'apprentissage"]
    alertes = []
    for p, (lo, hi) in dom.items():
        v = conception[p]
        if v < lo or v > hi:
            u = f" {C.unite(p)}" if C.unite(p) else ""
            alertes.append(f"{C.libelle(p, False)} = {v:.4g}{u} hors de [{lo:.4g} ; {hi:.4g}]{u}")
    return alertes


# ---------------------------------------------------------------------------
# Sauvegarde et chargement
# ---------------------------------------------------------------------------
def sauvegarder(meta, chemin=CHEMIN_DEFAUT):
    """Écrit le métamodèle (réseau, scalers, métriques, domaine) dans un fichier joblib."""
    chemin = Path(chemin)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(meta, chemin)
    return chemin


def charger(chemin=CHEMIN_DEFAUT):
    """Relit un métamodèle sauvegardé par sauvegarder()."""
    return joblib.load(Path(chemin))


def compatible(meta, PA=None, PE=None):
    """Vrai si le métamodèle a les PA attendus et contient tous les PE demandés."""
    if meta is None:
        return False
    PA = list(PA or PA_DEFAUT)
    PE = list(PE or PE_DEFAUT)
    return (meta.get("version_format") == VERSION_FORMAT and list(meta["PA"]) == PA
            and set(PE) <= set(meta["PE"]))


def charger_ou_entrainer(df=None, chemin=CHEMIN_DEFAUT, chemin_donnees=None):
    """Métamodèle par défaut (PA et PE du projet) : relu sur disque s'il existe et a été créé avec
    la même version de scikit-learn, sinon entraîné sur le jeu de données par défaut (lui-même
    régénéré par le modèle physique s'il manque) puis sauvegardé."""
    chemin = Path(chemin)
    if chemin.exists():
        try:
            meta = charger(chemin)
            if compatible(meta) and meta.get("version_sklearn") == sklearn.__version__:
                return meta
        except Exception:   # fichier abîmé ou version de bibliothèque différente : on réentraîne
            pass
    if df is None:
        from core import data_loader as DL
        df = DL.charger_excel(assurer_dataset(chemin_donnees or DL.CHEMIN_DEFAUT))
    meta = entrainer(df, PA_DEFAUT, PE_DEFAUT)
    try:
        sauvegarder(meta, chemin)
    except OSError:          # dossier en lecture seule (hébergement) : modèle gardé en mémoire
        pass
    return meta


def assurer_dataset(chemin_xlsx=None):
    """Renvoie le chemin du jeu de données par défaut ; le génère (seed 42, 1000 points par
    matériau, ~15 s) s'il est absent, par exemple au premier lancement en ligne."""
    from core import data_loader as DL
    from core import dataset as D
    chemin_xlsx = Path(chemin_xlsx or DL.CHEMIN_DEFAUT)
    if not chemin_xlsx.exists():
        D.sauvegarder(D.generer_dataset(), chemin_xlsx.parent)
    return chemin_xlsx


if __name__ == "__main__":
    from core import data_loader as DL
    m = entrainer(DL.charger_excel())
    print(f"{m['n_iter']} itérations, perte {m['perte_finale']:.2e}, {m['duree_s']:.1f} s")
    print(m["metriques_mlp"].round(4).to_string())
    print(m["metriques_lin"].round(4).to_string())
    print(evaluer_par_materiau(m).round(3).to_string())
    print(sauvegarder(m))
