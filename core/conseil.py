"""core/conseil.py : conseil de semelle pour un coureur (masse, envie, budget), sans Streamlit.

Démarche de recommander(masse_kg, envie, budget_eur) :
    1. budget -> gamme -> matériaux autorisés et limites (C.BUDGETS, optimizer.GAMMES) ;
    2. envie -> pondérations de l'objectif J (C.ENVIES, même fonction optimizer.score que la page
       Optimisation, normalisée par le min / max du jeu de données) ;
    3. pour chaque matériau autorisé : SLSQP multi-départs sur (e, rho, A), bornés par le domaine du
       jeu de données, sous les contraintes de la gamme ;
    4. matériau conseillé : plus petit J parmi les conceptions conformes.

Différence avec core/optimizer.py : le métamodèle a été appris pour un coureur de 70 kg, il ne peut
donc pas servir ici. Chaque évaluation est une simulation du modèle physique avec la masse du coureur
(environ 5 ms). Aucune marge d'erreur de métamodèle n'est nécessaire ; les limites réelles de la gamme
sont utilisées directement.
"""

import math
import time
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import qmc

from core import constants as C
from core import data_loader as DL
from core import fiche as F
from core import optimizer as O
from core import physics as P
from core import surrogate as S

PA = S.PA_DEFAUT                  # e_mm, rho, A_cm2
PE_TABLEAU = ["F_max_PC", "taux_charge_PC_s", "eps_max", "eta_E", "masse_g", "raideur_N_mm",
              "cout_rel"]
N_DEPARTS = 3                     # centre du domaine + 2 points d'hypercube latin
MAX_ITER = 25                     # itérations SLSQP par départ (convergence en 5 à 15 en pratique)
PAS = 1e-4                        # pas des dérivées numériques, en variables réduites [0, 1]
SEUIL_ACTIVE = 0.005              # contrainte « atteinte » : marge inférieure à 0,5 %


# ---------------------------------------------------------------------------
# Domaine et validité
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def reference_donnees():
    """(domaine {matériau : {PA : (min, max)}}, {PE : (min, max)}) du jeu de données par défaut :
    mêmes bornes et même normalisation de J que l'optimisation sur le métamodèle."""
    df = DL.charger_excel(S.assurer_dataset())
    return (S.domaine(df, PA, list(C.MATERIAUX)),
            {p: (float(df[p].min()), float(df[p].max())) for p in S.PE_DEFAUT})


def energie_impact(masse_kg):
    """Énergie cinétique avant impact [J] : 1/2 * (fraction effective * masse) * v0^2."""
    return 0.5 * C.FRAC_MASSE_EFF * masse_kg * C.V0_REF ** 2


def domaine_masse():
    """(min, max) [kg] : masses dont l'énergie d'impact reste dans C.PLAGE_ENERGIE_J."""
    return tuple(E / energie_impact(1.0) for E in C.PLAGE_ENERGIE_J)


def avertissement_masse(masse_kg):
    """Message si la masse sort du domaine de validité du modèle, sinon None."""
    lo, hi = domaine_masse()
    if lo <= masse_kg <= hi:
        return None
    return (f"Masse hors du domaine de validité du modèle : pour {masse_kg:.0f} kg, l'énergie "
            f"d'impact vaut {energie_impact(masse_kg):.2f} J, hors de la plage mesurée "
            f"({C.PLAGE_ENERGIE_J[0]} à {C.PLAGE_ENERGIE_J[1]} J, Chi & Schmitt 2005), qui "
            f"correspond à {hi:.0f} kg au plus. Le conseil est extrapolé.")


# ---------------------------------------------------------------------------
# Optimisation d'un matériau avec le modèle physique
# ---------------------------------------------------------------------------
def optimiser_materiau(materiau, masse_kg, poids, gamme, n_departs=N_DEPARTS, seed=42):
    """Meilleure conception (e, rho, A) d'un matériau ; dict PA + PE + J + conforme + violations.

    Si aucun départ n'aboutit à une conception conforme, renvoie la moins éloignée des limites
    (conforme = False).
    """
    domaine, stats = reference_donnees()
    lo = np.array([domaine[materiau][p][0] for p in PA])
    hi = np.array([domaine[materiau][p][1] for p in PA])
    contraintes = O.liste_contraintes(gamme)          # limites réelles, sans marge
    cache = {}

    def pe(u):
        cle = np.asarray(u, dtype=float).tobytes()
        if cle not in cache:
            e, rho, A = (float(v) for v in lo + np.clip(u, 0.0, 1.0) * (hi - lo))
            cache[cle] = P.simuler(e, rho, A, materiau, m_coureur=masse_kg)
        return cache[cle]

    def objectif(u):
        return O.score(pe(u), poids, stats)

    def g(u):                                         # g >= 0, rapportée à la limite
        y = pe(u)
        return np.array([((lim - y[p]) if sens == "max" else (y[p] - lim)) / abs(lim)
                         for p, sens, lim, _ in contraintes])

    departs = [np.full(3, 0.5)]
    if n_departs > 1:
        departs += list(qmc.LatinHypercube(d=3, rng=seed).random(n_departs - 1))
    essais = []
    for u0 in departs:
        r = minimize(objectif, u0, method="SLSQP", bounds=[(0.0, 1.0)] * 3,
                     constraints=[{"type": "ineq", "fun": g}],
                     options={"maxiter": MAX_ITER, "ftol": 1e-7, "eps": PAS})
        u = np.clip(r.x, 0.0, 1.0)
        viol = max(0.0, -float(g(u).min()))
        hors = viol > O.TOL_VERIF_PHYSIQUE            # même tolérance que la vérification physique
        essais.append((hors, viol if hors else objectif(u), u))
    _, _, u = min(essais, key=lambda t: t[:2])
    y = pe(u)
    violations = O.violations(y, contraintes, tol_rel=O.TOL_VERIF_PHYSIQUE)
    return {"materiau": materiau, **{p: float(v) for p, v in zip(PA, lo + u * (hi - lo))},
            **y, "J": objectif(u), "conforme": not violations, "violations": violations,
            "n_simulations": len(cache)}


# ---------------------------------------------------------------------------
# Recommandation
# ---------------------------------------------------------------------------
def recommander(masse_kg, envie, budget_eur, n_departs=N_DEPARTS):
    """Conseil pour un coureur : matériau et conception de la semelle.

    Entrées : masse_kg [kg], envie (clé de C.ENVIES), budget_eur [euros].
    Renvoie un dict : materiau, conception (PA), pe (modèle physique), conforme, verdicts (une ligne
    par contrainte), tableau (une ligne par matériau, conseillé en premier), explication (phrases),
    avertissements, gamme, ecartes (matériaux exclus par le budget), duree_s et les entrées.
    """
    if not (math.isfinite(masse_kg) and masse_kg > 0):
        raise ValueError("La masse du coureur doit être strictement positive.")
    if envie not in C.ENVIES:
        raise ValueError(f"Envie inconnue : {envie!r} (choix : {', '.join(C.ENVIES)}).")
    if not (math.isfinite(budget_eur) and budget_eur >= 0):
        raise ValueError("Le budget doit être positif.")
    t0 = time.perf_counter()
    nom_gamme = C.gamme_du_budget(budget_eur)
    gamme, poids = O.GAMMES[nom_gamme], C.ENVIES[envie]
    autorises = C.BUDGETS[nom_gamme]["materiaux"]

    res = [optimiser_materiau(m, masse_kg, poids, gamme, n_departs) for m in autorises]
    # conformes d'abord, puis J croissant
    res.sort(key=lambda r: (not r["conforme"], r["J"]))
    best = res[0]
    tableau = pd.DataFrame([{
        "materiau": r["materiau"], **{p: r[p] for p in PA + ["J"] + PE_TABLEAU},
        "verdict": "Conforme" if r["conforme"] else "Non conforme"} for r in res])

    avert = [m for m in [avertissement_masse(masse_kg)] if m]
    if not best["conforme"]:
        avert.append("Aucun matériau autorisé ne respecte toutes les limites pour ce profil : la "
                     "conception affichée est la mieux classée, mais elle n'est pas admissible.")
    ecartes = [m for m in C.MATERIAUX if m not in autorises]
    return {
        "masse_kg": float(masse_kg), "envie": envie, "budget_eur": float(budget_eur),
        "gamme": nom_gamme, "materiau": best["materiau"],
        "conception": {"materiau": best["materiau"], **{p: best[p] for p in PA}},
        "pe": {p: best[p] for p in PE_TABLEAU + ["talonnage"]}, "conforme": best["conforme"],
        "verdicts": F.verdicts(best, O.liste_contraintes(gamme), O.TOL_VERIF_PHYSIQUE),
        "tableau": tableau, "ecartes": ecartes, "avertissements": avert,
        "explication": expliquer(res, envie, budget_eur, nom_gamme, ecartes),
        "duree_s": time.perf_counter() - t0,
    }


def _valeur(p, v):
    """Valeur lisible d'un PE avec son unité."""
    fmt = {"F_max_PC": "{:.2f}", "taux_charge_PC_s": "{:.0f}", "eta_E": "{:.2f}",
           "masse_g": "{:.1f}", "cout_rel": "{:.0f}"}.get(p, "{:.3g}")
    u = C.unite(p)
    return fmt.format(v) + (f" {u}" if u else "")


def _contributions(r, poids):
    """{PE : w * z} : part de chaque objectif dans J."""
    _, stats = reference_donnees()
    return {p: O.score(r, {p: w}, stats) for p, w in poids.items() if w}


def expliquer(res, envie, budget_eur, nom_gamme, ecartes):
    """« Pourquoi ce matériau » : phrases construites à partir des résultats (res trié, le premier
    est le matériau conseillé)."""
    best, poids = res[0], C.ENVIES[envie]
    vise = [C.libelle(p, False).lower() for p, w in poids.items() if w == max(poids.values())]
    noms = [r["materiau"] for r in res]
    txt = [f"Un budget de {budget_eur:.0f} € correspond à la gamme « {nom_gamme} » "
           f"({C.BUDGETS[nom_gamme]['texte']}), qui autorise : {', '.join(noms)}."
           + (f" Écarté par le budget : {', '.join(ecartes)}." if ecartes else "")]
    txt.append(f"L'envie « {envie} » donne le plus de poids à : {', '.join(vise)}.")

    conformes = [r for r in res if r["conforme"]]
    if not conformes:
        txt.append(f"Aucun matériau autorisé ne respecte toutes les limites ; {best['materiau']} est "
                   "le mieux classé, mais la conception n'est pas admissible.")
    elif len(res) == 1:
        txt.append(f"{best['materiau']} est le seul matériau autorisé par ce budget, et sa conception "
                   "respecte toutes les limites.")
    elif len(conformes) == 1:
        txt.append(f"{best['materiau']} est le seul matériau autorisé qui respecte toutes les limites.")
    else:
        second = conformes[1]
        txt.append(f"{best['materiau']} obtient le meilleur objectif pondéré : J = {best['J']:.3f}, "
                   f"contre {second['J']:.3f} pour {second['materiau']} (plus petit = meilleur).")
        a, b = _contributions(best, poids), _contributions(second, poids)
        ecarts = {p: b[p] - a[p] for p in a}          # > 0 : avantage du matériau conseillé
        seuil = 0.1 * max(abs(v) for v in ecarts.values())
        for titre, signe in [("Ce qui fait la différence", 1), ("En contrepartie", -1)]:
            ps = sorted((p for p in ecarts if signe * ecarts[p] > seuil),
                        key=lambda p: -abs(ecarts[p]))
            if ps:
                txt.append(f"{titre} face à {second['materiau']} : " + " ; ".join(
                    f"{C.libelle(p, False).lower()} {_valeur(p, best[p])} contre "
                    f"{_valeur(p, second[p])}" for p in ps) + ".")
    for r in res:
        if not r["conforme"]:
            txt.append(f"{r['materiau']} n'est pas conforme : {' ; '.join(r['violations'])}.")
    v = F.verdicts(best, O.liste_contraintes(O.GAMMES[nom_gamme]), O.TOL_VERIF_PHYSIQUE)
    actives = v.loc[v["marge (%)"].abs() < 100 * SEUIL_ACTIVE, "contrainte"]
    if len(actives):
        txt.append("Les dimensions sont fixées par les limites atteintes : " + " ; ".join(actives)
                   + ".")
    domaine, _ = reference_donnees()
    bornes = []
    for p in PA:
        lo, hi = domaine[best["materiau"]][p]
        for borne, nom in [(lo, "minimum"), (hi, "maximum")]:
            if abs(best[p] - borne) < SEUIL_ACTIVE * (hi - lo):
                bornes.append(f"{C.libelle(p, False).lower()} au {nom} ({borne:.0f} {C.unite(p)})")
    if bornes:
        txt.append("Bornes du domaine étudié atteintes : " + " ; ".join(bornes)
                   + ". Le modèle irait plus loin si le domaine était plus large.")
    return txt


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    for profil in [(55, "Amorti et confort", 80), (70, "Performance et retour d'énergie", 200),
                   (90, "Polyvalent", 130)]:
        r = recommander(*profil)
        print(f"=== {profil} : {r['materiau']} ({r['duree_s']:.1f} s)")
        print(r["tableau"].round(3).to_string())
        print("\n".join("- " + t for t in r["explication"] + r["avertissements"]))
