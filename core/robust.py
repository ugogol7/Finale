"""core/robust.py : optimisation robuste aux incertitudes du modèle de mousse (sans Streamlit).

Objectif : les contraintes de la gamme doivent rester respectées, selon le modèle physique, dans
tous les scénarios d'incertitude de core/sensitivity.py (E -30 %, nominal, E +30 %, n = 1, n = 2).

Méthode retenue : boucle de vérification avec resserrement des marges (la plus simple) :
    1. optimisation SLSQP nominale sur le métamodèle (marges habituelles) ;
    2. recalcul de l'optimum par le modèle physique dans chaque scénario ;
    3. pour chaque contrainte non respectée, on mesure le pire dépassement (unités du PE), on le
       ramène à la valeur nominale (× valeur nominale / valeur du scénario, les effets de E étant
       à peu près proportionnels) et on resserre d'autant la limite côté métamodèle (× 1,05) ;
    4. on recommence jusqu'à ce que tous les scénarios respectent les contraintes (ou max_iter).
Cette boucle est faite pour chaque matériau autorisé ; le matériau retenu est celui de plus petit J
parmi les conceptions robustes. L'alternative (ajouter facteur_E comme entrée du métamodèle) demandait
de régénérer un jeu de données 5 fois plus grand et un nouveau réseau : écartée (voir CLAUDE.md).
"""

import pandas as pd

from core import optimizer as O
from core import sensitivity as SE

SCENARIOS_E = [s for s in SE.SCENARIOS if s[1] in ("-", "E")]
SCENARIOS_TOUS = list(SE.SCENARIOS)
MAX_ITER = 10
FACTEUR_RESSERREMENT = 1.05


def deficits(pe, contraintes):
    """{(PE, sens) : dépassement > 0 en unités du PE} pour les contraintes non respectées."""
    out = {}
    for nom, sens, lim, _ in contraintes:
        d = (pe[nom] - lim) if sens == "max" else (lim - pe[nom])
        if d > O.TOL_VERIF_PHYSIQUE * max(1.0, abs(lim)):
            out[(nom, sens)] = d
    return out


def verifier_scenarios(ligne, gamme, scenarios=None, **profil):
    """PE physiques de la conception dans chaque scénario : DataFrame (une ligne par scénario)
    avec les contraintes violées (limites réelles de la gamme). profil : v0 et m_coureur du coureur."""
    scenarios = scenarios or SCENARIOS_TOUS
    contraintes = O.liste_contraintes(gamme)
    lignes = []
    for scen, param, fE, n in scenarios:
        pe = SE.simuler_scenario(ligne, fE, n, **profil)
        viol = O.violations(pe, contraintes, tol_rel=O.TOL_VERIF_PHYSIQUE)
        lignes.append({"scénario": scen, **{p: pe[p] for p in SE.PE_SUIVIS},
                       "respecte": not viol, "violations": "; ".join(viol),
                       "_deficits": deficits(pe, contraintes)})
    return pd.DataFrame(lignes)


def optimiser_materiau(meta, materiau, gamme, scenarios=None, max_iter=MAX_ITER, n_departs=5):
    """Boucle de resserrement pour un matériau. Renvoie (résultat dict, historique DataFrame)."""
    marges, hist = {}, []
    f = None
    for it in range(max_iter + 1):
        c = {**gamme, "marges_sup": dict(marges)}
        prob = O.Probleme(meta, materiau, gamme["poids"], c, f_rapide=f)
        f = prob.f
        r = prob.resoudre(n_departs)
        if not r["faisable"]:
            hist.append({"iteration": it, "faisable": False, "robuste": False, "marges": dict(marges)})
            return {**r, "robuste": False, "iterations": it, "marges": dict(marges)}, pd.DataFrame(hist)
        tab = verifier_scenarios(r, gamme, scenarios)
        # Resserrement à appliquer à la valeur nominale : les effets de E et n sont à peu près
        # proportionnels (raideur ∝ E), donc dépassement × valeur nominale / valeur du scénario.
        pire = {}
        for _, ligne in tab.iterrows():
            for k, v in ligne["_deficits"].items():
                v_scen, v_nom = ligne[k[0]], r[k[0]]
                ratio = abs(v_nom / v_scen) if v_scen else 1.0
                pire[k] = max(pire.get(k, 0.0), v * ratio)
        hist.append({"iteration": it, "faisable": True, "robuste": not pire, "J": r["J"],
                     "e_mm": r["e_mm"], "rho": r["rho"], "A_cm2": r["A_cm2"],
                     "marges": dict(marges),
                     "pire_depassement": "; ".join(f"{k[0]} {v:.3g}" for k, v in pire.items())})
        if not pire:
            return {**r, "robuste": True, "iterations": it, "marges": dict(marges)}, pd.DataFrame(hist)
        for k, v in pire.items():
            marges[k] = marges.get(k, 0.0) + FACTEUR_RESSERREMENT * v
    return {**r, "robuste": False, "iterations": max_iter, "marges": dict(marges)}, pd.DataFrame(hist)


def optimiser_robuste(meta, gamme, scenarios=None, max_iter=MAX_ITER, n_departs=5):
    """Optimum robuste de chaque matériau autorisé de la gamme ; DataFrame trié (robustes d'abord,
    puis J croissant), et {matériau : historique}."""
    res, hists = [], {}
    for m in gamme["materiaux"]:
        if m not in meta["materiaux"]:
            continue
        r, h = optimiser_materiau(meta, m, gamme, scenarios, max_iter, n_departs)
        res.append(r)
        hists[m] = h
    df = pd.DataFrame(res)
    df["classe_raideur"] = [O.classe_raideur(k) for k in df["raideur_N_mm"]]
    return df.sort_values(["robuste", "faisable", "J"], ascending=[False, False, True]) \
        .reset_index(drop=True), hists


def cout_robustesse(meta, gammes=None, scenarios=None, n_departs=5):
    """Comparaison optimum nominal / optimum robuste pour chaque gamme.

    J, masse et coût sont recalculés par le modèle physique en conditions nominales pour les deux
    conceptions (comparaison à armes égales). Renvoie (tableau de synthèse, {gamme : détails}).
    """
    gammes = gammes or O.GAMMES
    lignes, details = [], {}
    for nom, g in gammes.items():
        nom_res = O.optimiser(meta, g["materiaux"], g["poids"], g, n_departs).iloc[0]
        rob_res, hists = optimiser_robuste(meta, g, scenarios, n_departs=n_departs)
        rob = rob_res.iloc[0]
        v_nom = verifier_scenarios(nom_res, g, scenarios)
        v_rob = verifier_scenarios(rob, g, scenarios)
        pn = v_nom.iloc[0]          # scénario nominal (premier de la liste)
        pr = v_rob.iloc[0]
        Jn = O.score(pn, g["poids"], meta["stats_PE"])
        Jr = O.score(pr, g["poids"], meta["stats_PE"])
        lignes.append({
            "gamme": nom,
            "matériau nominal": nom_res["materiau"], "matériau robuste": rob["materiau"],
            "robuste trouvé": bool(rob["robuste"]),
            "scénarios respectés (nominal)": f"{int(v_nom['respecte'].sum())}/{len(v_nom)}",
            "scénarios respectés (robuste)": f"{int(v_rob['respecte'].sum())}/{len(v_rob)}",
            "J nominal": Jn, "J robuste": Jr, "ΔJ": Jr - Jn,
            "masse nominal (g)": pn["masse_g"], "masse robuste (g)": pr["masse_g"],
            "coût nominal": pn["cout_rel"], "coût robuste": pr["cout_rel"],
            "F nominal (PC)": pn["F_max_PC"], "F robuste (PC)": pr["F_max_PC"],
            "itérations": int(rob["iterations"]),
        })
        details[nom] = {"nominal": nom_res, "robuste": rob, "candidats": rob_res,
                        "historiques": hists, "verif_nominal": v_nom.drop(columns="_deficits"),
                        "verif_robuste": v_rob.drop(columns="_deficits")}
    return pd.DataFrame(lignes).set_index("gamme"), details


if __name__ == "__main__":
    import time
    from core import surrogate as S
    pd.set_option("display.width", 250)
    meta = S.charger_ou_entrainer()
    for nom_s, sc in [("E ±30 %", SCENARIOS_E), ("E ±30 % et n = 1, 2", SCENARIOS_TOUS)]:
        t = time.perf_counter()
        tab, det = cout_robustesse(meta, scenarios=sc)
        print(f"=== {nom_s} ({time.perf_counter() - t:.1f} s)")
        print(tab.round(3).T.to_string())
        for g, d in det.items():
            r = d["robuste"]
            print(g, r["materiau"], round(r["e_mm"], 2), round(r["rho"], 1), round(r["A_cm2"], 2),
                  r["marges"])
