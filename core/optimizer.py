"""core/optimizer.py : optimisation SLSQP sur le métamodèle, front de Pareto, préréglages de gamme.

Principe (méthode du cours) :
    - variables : PA continus (e_mm, rho, A_cm2), bornés par le domaine d'apprentissage du matériau ;
      SLSQP ne gère pas de variable discrète : on optimise séparément pour chaque matériau,
      puis on compare les optimums ;
    - objectif : somme pondérée des objectifs normalisés (0 = meilleure valeur du jeu de données,
      1 = pire), J = somme_i w_i * (y_i - y_i,min) / (y_i,max - y_i,min), signe inversé pour un PE à
      maximiser (retour d'énergie) ;
    - contraintes sur les PE prédits par le MLP : pas de talonnage (eps_max <= 0,50 - marge),
      pic de force maximal, retour d'énergie minimal, masse et coût maximaux, plage de raideur ;
    - plusieurs points de départ par matériau (centre du domaine + hypercube latin), on garde le
      meilleur point qui respecte les contraintes ;
    - vérification : l'optimum est recalculé avec le modèle physique (core/physics.py).

Le front de Pareto entre deux objectifs est obtenu par la méthode epsilon-contrainte :
on minimise l'objectif 1 en imposant à l'objectif 2 d'être meilleur qu'un seuil epsilon,
pour une série de seuils entre les deux optimums individuels.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import qmc

from core import constants as C
from core import physics as P
from core import surrogate as S

# --- Objectifs ------------------------------------------------------------
# PE : (sens, libellé sans unité, tiré de C.LIBELLES). Choix d'après CLAUDE.md (objectifs du sujet).
OBJECTIFS = {p: (s, C.libelle(p, False)) for p, s in [
    ("F_max_PC", "min"), ("taux_charge_PC_s", "min"), ("eta_E", "max"), ("masse_g", "min"),
    ("cout_rel", "min")]}
POIDS_DEFAUT = {"F_max_PC": 1.0, "taux_charge_PC_s": 0.0, "eta_E": 1.0, "masse_g": 0.5,
                "cout_rel": 0.5}

# --- Classes de raideur k = E*A/e [N/mm] -----------------------------------
# [H] seuils arrondis proches des terciles du jeu de données (57 et 103 N/mm), choix de présentation.
CLASSES_RAIDEUR = {"souple": (0.0, 60.0), "intermédiaire": (60.0, 120.0), "ferme": (120.0, np.inf)}

# --- Contraintes ------------------------------------------------------------
# marge_eps : marge de sécurité sous la limite de talonnage pour couvrir l'erreur du MLP sur eps_max
# (erreur max observée sur le test ~ 0,01).  marge_rmse : les autres limites sont resserrées de
# marge_rmse × RMSE du test du PE concerné (côté métamodèle seulement ; la vérification physique
# utilise les limites réelles).  F_max_PC_max = 3 : haut de la plage de Lieberman 2010.
CONTRAINTES_DEFAUT = {
    "eps_lim": C.EPS_LIM, "marge_eps": 0.02, "marge_rmse": 1.0, "F_max_PC_max": 3.0,
    "eta_E_min": None,
    "masse_g_max": None, "cout_rel_max": None, "raideur_min": None, "raideur_max": None,
}

# --- Préréglages de gamme -----------------------------------------------------
# [H] choix de cahier des charges de l'équipe (aucun cahier des charges industriel sourcé) :
#   entrée : EVA seule, coût bas, semelle intermédiaire à ferme (durable, moins chère) ;
#   milieu : EVA ou TPU expansé, compromis amorti / coût ;
#   haut   : tous matériaux, masse faible, retour d'énergie élevé, semelle souple à intermédiaire.
GAMMES = {
    "Entrée de gamme": {
        "materiaux": ["EVA"], "masse_g_max": 25.0, "cout_rel_max": 20.0, "eta_E_min": None,
        "F_max_PC_max": 2.0, "raideur_min": 60.0, "raideur_max": 250.0,
        "poids": {"F_max_PC": 1.0, "taux_charge_PC_s": 0.0, "eta_E": 0.5, "masse_g": 0.5,
                  "cout_rel": 1.5},
    },
    "Milieu de gamme": {
        "materiaux": ["EVA", "TPU expansé"], "masse_g_max": 20.0, "cout_rel_max": 40.0,
        "eta_E_min": 0.58, "F_max_PC_max": 1.8, "raideur_min": 40.0, "raideur_max": 150.0,
        "poids": {"F_max_PC": 1.0, "taux_charge_PC_s": 0.0, "eta_E": 1.0, "masse_g": 0.5,
                  "cout_rel": 0.7},
    },
    "Haut de gamme": {
        # coût max 100 (v2) : 5 fois le plafond de l'entrée de gamme ; avec l'indice de prix PEBA
        # sourcé (12 au lieu de 3), l'ancien plafond de 60 excluait le PEBA (coût minimal ~69).
        "materiaux": ["EVA", "TPU expansé", "PEBA"], "masse_g_max": 15.0, "cout_rel_max": 100.0,
        "eta_E_min": 0.70, "F_max_PC_max": 1.8, "raideur_min": 20.0, "raideur_max": 120.0,
        "poids": {"F_max_PC": 1.0, "taux_charge_PC_s": 0.0, "eta_E": 1.5, "masse_g": 1.0,
                  "cout_rel": 0.2},
    },
}

TOL_CONTRAINTE = 1e-4      # violation tolérée (contraintes normalisées par l'étendue du PE)
TOL_VERIF_PHYSIQUE = 1e-3  # dépassement relatif toléré lors de la vérification physique (0,1 %)


def classe_raideur(k_N_mm):
    """Classe souple / intermédiaire / ferme d'une raideur en N/mm."""
    for nom, (lo, hi) in CLASSES_RAIDEUR.items():
        if lo <= k_N_mm < hi:
            return nom
    return "ferme"


def liste_contraintes(contraintes, epsilon=(), rmse=None):
    """Contraintes sous forme (PE, 'max' ou 'min', limite, libellé).

    epsilon : contraintes supplémentaires (PE, sens, limite) de la méthode epsilon-contrainte.
    rmse : {PE : RMSE du MLP sur le test}. Donné (optimisation sur le métamodèle), chaque limite
    est resserrée de marge_rmse × RMSE, et eps_max de marge_eps, pour couvrir l'erreur du MLP.
    Absent (vérification avec le modèle physique) : limites réelles, sans marge.
    """
    c = {**CONTRAINTES_DEFAUT, **(contraintes or {})}
    avec_marges = rmse is not None
    f_rmse = c.get("marge_rmse") or 0.0
    # marges supplémentaires {(PE, sens) : valeur} du mode robuste (core/robust.py)
    sup = c.get("marges_sup") or {}

    def lim(pe, sens, valeur):
        if not avec_marges:
            return valeur
        m = f_rmse * rmse.get(pe, 0.0) + sup.get((pe, sens), 0.0)
        return valeur - m if sens == "max" else valeur + m

    marge_eps = ((c["marge_eps"] or 0.0) + sup.get(("eps_max", "max"), 0.0)) if avec_marges else 0.0
    L = [("eps_max", "max", c["eps_lim"] - marge_eps,
          f"{C.libelle('eps_max', False)} ≤ {c['eps_lim']:.2f}"
          + (f" - marge {marge_eps:.2f}" if marge_eps else "") + " (pas de talonnage)")]
    for pe, sens, cle in [("F_max_PC", "max", "F_max_PC_max"), ("eta_E", "min", "eta_E_min"),
                          ("masse_g", "max", "masse_g_max"), ("cout_rel", "max", "cout_rel_max"),
                          ("raideur_N_mm", "min", "raideur_min"),
                          ("raideur_N_mm", "max", "raideur_max")]:
        if c[cle] is not None:
            L.append((pe, sens, lim(pe, sens, c[cle]), libelle_contrainte(pe, sens, c[cle])))
    for pe, sens, lim in epsilon:
        L.append((pe, sens, lim, "epsilon : " + libelle_contrainte(pe, sens, lim)))
    return L


def libelle_contrainte(pe, sens, limite):
    """Texte lisible d'une contrainte, ex. « Pic de force ≤ 1.8 × poids du corps »."""
    u = C.unite(pe)
    return (f"{C.libelle(pe, False)} {'≤' if sens == 'max' else '≥'} {limite:.4g}"
            + (f" {u}" if u else ""))


def violations(pe, liste, tol_rel=1e-6):
    """Contraintes non respectées par un dict de PE : liste de libellés avec la valeur obtenue et
    le dépassement en % de la limite (tolérance relative tol_rel)."""
    out = []
    for nom, sens, lim, lib in liste:
        v = pe[nom]
        tol = tol_rel * max(1.0, abs(lim))
        if (sens == "max" and v > lim + tol) or (sens == "min" and v < lim - tol):
            depasse = 100.0 * abs(v - lim) / abs(lim) if lim else float("inf")
            out.append(f"{lib} : valeur {v:.4g}, dépassement {depasse:.1f} %")
    return out


def score(pe, poids, stats_PE):
    """Objectif J : somme pondérée des PE normalisés par (min, max) du jeu de données ;
    z = (y - min) / (max - min) pour un PE à minimiser, 1 - z pour un PE à maximiser."""
    J = 0.0
    for p, w in poids.items():
        if not w:
            continue
        lo, hi = stats_PE[p]
        z = (pe[p] - lo) / ((hi - lo) or 1.0)
        J += w * (z if OBJECTIFS.get(p, ("min",))[0] == "min" else (1.0 - z))
    return float(J)


# ---------------------------------------------------------------------------
# Problème d'optimisation pour un matériau
# ---------------------------------------------------------------------------
class Probleme:
    """Optimisation des PA d'un matériau sur le métamodèle (variables réduites u dans [0, 1]^3)."""

    def __init__(self, meta, materiau, poids, contraintes=None, epsilon=(), f_rapide=None):
        self.meta = meta
        self.materiau = materiau
        self.PA, self.PE = list(meta["PA"]), list(meta["PE"])
        dom = meta["domaine"][materiau if meta["materiaux"] else None]
        self.lo = np.array([dom[p][0] for p in self.PA])
        self.hi = np.array([dom[p][1] for p in self.PA])
        self.onehot = [1.0 if materiau == m else 0.0 for m in meta["materiaux_onehot"]]
        self.f = f_rapide or S.fonction_rapide(meta)
        self.j = {p: i for i, p in enumerate(self.PE)}
        self.etendue = {p: (meta["stats_PE"][p][1] - meta["stats_PE"][p][0]) or 1.0 for p in self.PE}
        self.poids = {p: float(w) for p, w in (poids or {}).items() if w and p in self.j}
        rmse = meta["metriques_mlp"]["RMSE"].to_dict()
        self.contraintes = liste_contraintes(contraintes, epsilon, rmse)
        manquants = [c[0] for c in self.contraintes if c[0] not in self.j]
        if manquants:
            raise ValueError(f"PE absents du métamodèle : {manquants}")
        self._cache = {}

    def pa(self, u):
        return self.lo + np.clip(u, 0.0, 1.0) * (self.hi - self.lo)

    def y(self, u):
        cle = np.asarray(u, dtype=float).tobytes()
        if cle not in self._cache:
            x = np.concatenate([self.pa(u), self.onehot])
            self._cache[cle] = self.f(x)[0]
        return self._cache[cle]

    def objectif(self, u):
        y = self.y(u)
        return score({p: y[self.j[p]] for p in self.poids}, self.poids, self.meta["stats_PE"])

    def g(self, u):
        """Contraintes g(u) >= 0, normalisées par l'étendue de chaque PE."""
        y = self.y(u)
        return np.array([(lim - y[self.j[p]]) / self.etendue[p] if sens == "max"
                         else (y[self.j[p]] - lim) / self.etendue[p]
                         for p, sens, lim, _ in self.contraintes])

    def resoudre(self, n_departs=5, seed=42):
        """SLSQP depuis plusieurs points de départ ; renvoie le meilleur résultat (dict)."""
        departs = [np.full(len(self.PA), 0.5)]
        if n_departs > 1:
            departs += list(qmc.LatinHypercube(d=len(self.PA), rng=seed).random(n_departs - 1))
        essais = []
        for u0 in departs:
            r = minimize(self.objectif, u0, method="SLSQP", bounds=[(0.0, 1.0)] * len(self.PA),
                         constraints=[{"type": "ineq", "fun": self.g}],
                         options={"maxiter": 300, "ftol": 1e-9, "eps": 1e-6})
            u = np.clip(r.x, 0.0, 1.0)
            viol = float(max(0.0, -self.g(u).min())) if self.contraintes else 0.0
            essais.append((viol > TOL_CONTRAINTE, self.objectif(u), viol, u, r))
        n_faisables = sum(not e[0] for e in essais)
        infaisable, J, viol, u, r = min(essais, key=lambda e: (e[0], e[1] if not e[0] else e[2]))
        y = self.y(u)
        return {
            "materiau": self.materiau,
            **{p: float(v) for p, v in zip(self.PA, self.pa(u))},
            **{p: float(y[self.j[p]]) for p in self.PE},
            "J": float(J), "faisable": not infaisable, "violation": viol,
            "n_departs": len(departs), "n_faisables": n_faisables,
            "message": str(r.message),
        }


def optimiser(meta, materiaux, poids, contraintes=None, n_departs=5, seed=42, epsilon=()):
    """Optimum de chaque matériau ; DataFrame trié (faisables d'abord, puis J croissant)."""
    f = S.fonction_rapide(meta)
    res = [Probleme(meta, m, poids, contraintes, epsilon, f).resoudre(n_departs, seed)
           for m in materiaux]
    df = pd.DataFrame(res)
    df["classe_raideur"] = [classe_raideur(k) for k in df["raideur_N_mm"]] \
        if "raideur_N_mm" in df else None
    return df.sort_values(["faisable", "J"], ascending=[False, True]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Vérification avec le modèle physique
# ---------------------------------------------------------------------------
def verifier_physique(meta, ligne, contraintes=None):
    """Recalcule les PE de la conception 'ligne' avec physics.simuler.

    Renvoie (tableau PE : MLP, physique, écart absolu, écart relatif %, liste des contraintes
    violées selon le modèle physique).
    """
    pe_phys = P.simuler(ligne["e_mm"], ligne["rho"], ligne["A_cm2"], ligne["materiau"])
    lignes = []
    for p in meta["PE"]:
        if p not in pe_phys:
            continue
        m, ph = float(ligne[p]), float(pe_phys[p])
        lignes.append({"PE": p, "MLP": m, "physique": ph, "écart": m - ph,
                       "écart_rel_%": 100.0 * (m - ph) / abs(ph) if ph else np.nan})
    tab = pd.DataFrame(lignes).set_index("PE")
    # tolérance 0,1 % : un dépassement plus petit est négligeable devant l'incertitude du modèle
    viol = violations(pe_phys, liste_contraintes(contraintes), tol_rel=TOL_VERIF_PHYSIQUE)
    return tab, viol, pe_phys


# ---------------------------------------------------------------------------
# Front de Pareto (epsilon-contrainte)
# ---------------------------------------------------------------------------
def non_domines(df, obj1, obj2):
    """Masque booléen des points non dominés pour (obj1, obj2) selon leur sens (min / max)."""
    s1, s2 = OBJECTIFS[obj1][0], OBJECTIFS[obj2][0]
    v1 = df[obj1].to_numpy() * (1 if s1 == "min" else -1)
    v2 = df[obj2].to_numpy() * (1 if s2 == "min" else -1)
    masque = np.ones(len(df), dtype=bool)
    for i in range(len(df)):
        domine = (v1 <= v1[i]) & (v2 <= v2[i]) & ((v1 < v1[i]) | (v2 < v2[i]))
        masque[i] = not domine.any()
    return masque


def front_pareto(meta, materiaux, obj1, obj2, contraintes=None, n_points=10, n_departs=3, seed=42):
    """Front de Pareto obj1 / obj2 par epsilon-contrainte, pour chaque matériau.

    Pour chaque matériau : optimum de obj1 seul (A) et de obj2 seul (B) ; puis, pour n_points
    seuils epsilon répartis entre obj2(B) et obj2(A), on optimise obj1 sous la contrainte
    « obj2 meilleur que epsilon ». Renvoie un DataFrame de tous les points faisables avec la
    colonne 'pareto' (non dominé tous matériaux confondus).
    """
    f = S.fonction_rapide(meta)
    # obj2 à minimiser -> contrainte obj2 <= epsilon (type 'max') ; à maximiser -> obj2 >= epsilon
    type_eps = "max" if OBJECTIFS[obj2][0] == "min" else "min"
    points = []
    for m in materiaux:
        A = Probleme(meta, m, {obj1: 1.0}, contraintes, (), f).resoudre(n_departs, seed)
        B = Probleme(meta, m, {obj2: 1.0}, contraintes, (), f).resoudre(n_departs, seed)
        if not (A["faisable"] and B["faisable"]):
            continue
        points += [A, B]
        for eps in np.linspace(B[obj2], A[obj2], n_points + 2)[1:-1]:
            r = Probleme(meta, m, {obj1: 1.0}, contraintes, [(obj2, type_eps, float(eps))], f) \
                .resoudre(n_departs, seed)
            if r["faisable"]:
                points.append(r)
    if not points:
        return pd.DataFrame()
    df = pd.DataFrame(points)
    cle = df[[obj1, obj2]].round(4).astype(str).agg("|".join, axis=1) + df["materiau"]
    df = df[~cle.duplicated()].reset_index(drop=True)
    df["pareto"] = non_domines(df, obj1, obj2)
    df["pareto_materiau"] = False
    for _, idx in df.groupby("materiau").groups.items():
        df.loc[idx, "pareto_materiau"] = non_domines(df.loc[idx], obj1, obj2)
    df["classe_raideur"] = [classe_raideur(k) for k in df["raideur_N_mm"]]
    return df.sort_values(["materiau", obj1]).reset_index(drop=True)


if __name__ == "__main__":
    import time
    meta = S.charger_ou_entrainer()
    for nom, g in GAMMES.items():
        t = time.perf_counter()
        res = optimiser(meta, g["materiaux"], g["poids"], g)
        print(f"--- {nom} ({time.perf_counter() - t:.1f} s)")
        print(res.round(3).to_string())
        tab, viol, _ = verifier_physique(meta, res.iloc[0], g)
        print(tab.round(4).to_string(), "\nviolations physique :", viol)
    t = time.perf_counter()
    fp = front_pareto(meta, list(C.MATERIAUX), "F_max_PC", "cout_rel")
    print(f"Pareto : {len(fp)} points, {fp['pareto'].sum()} non dominés, "
          f"{time.perf_counter() - t:.1f} s")
