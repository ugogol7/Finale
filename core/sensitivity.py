"""core/sensitivity.py : sensibilité des optimums de gamme aux hypothèses du modèle de mousse.

Paramètres incertains testés (points ouverts de CLAUDE.md) :
    - module E de chaque matériau : -30 % et +30 % ;
    - exposant de Gibson-Ashby n : 1 et 2 (valeur nominale 1,5).

Pour l'exposant n, le module est ancré à la densité de référence du matériau (rho_ref), là où le
TPU expansé a été calibré : E(rho) = E_nominal(rho_ref) * (rho / rho_ref)^n. On teste ainsi la
forme de la loi E(rho) sans changer le niveau de raideur à la densité de référence.
Avec E_s fixe, passer de n = 1,5 à n = 1 ou 2 multiplierait ou diviserait E par ~3, ce qui
mélangerait deux effets.

Démarche : optimum de chaque matériau autorisé pour chaque gamme (SLSQP sur le MLP, conditions
nominales), puis, pour chaque scénario, recalcul des PE avec le modèle physique, vérification des
contraintes réelles de la gamme et nouveau classement des matériaux par l'objectif J.
Les conceptions ne sont pas réoptimisées : on mesure la robustesse du choix fait en nominal.
"""

import pandas as pd

from core import constants as C
from core import optimizer as O
from core import physics as P

PE_SUIVIS = ["F_max_PC", "taux_charge_PC_s", "eps_max", "eta_E", "masse_g", "raideur_N_mm",
             "cout_rel"]

# (nom, paramètre, facteur sur E, exposant n)
SCENARIOS = [
    ("nominal", "-", 1.0, C.N_GA),
    ("E -30 %", "E", 0.7, C.N_GA),
    ("E +30 %", "E", 1.3, C.N_GA),
    ("n = 1", "n", 1.0, 1.0),
    ("n = 2", "n", 1.0, 2.0),
]


def facteur_ancrage(materiau, rho, n):
    """Facteur sur E pour que E(rho_ref) reste la valeur nominale quand n change.

    E_s (rho/rho_s)^n * f = E_s (rho_ref/rho_s)^n0 (rho/rho_ref)^n  =>  f = (rho_ref/rho_s)^(n0-n)
    (indépendant de rho).
    """
    m = C.MATERIAUX[materiau]
    return (m["rho_ref"] / m["rho_s"]) ** (C.N_GA - n)


def simuler_scenario(ligne, facteur_E=1.0, n=C.N_GA, **profil):
    """PE du modèle physique pour la conception 'ligne' (e_mm, rho, A_cm2, materiau).

    profil : v0 et m_coureur de physics.simuler (par défaut, le coureur de référence)."""
    mat = ligne["materiau"]
    f = facteur_E * facteur_ancrage(mat, ligne["rho"], n)
    return P.simuler(float(ligne["e_mm"]), float(ligne["rho"]), float(ligne["A_cm2"]), mat,
                     n=n, facteur_E=f, **profil)


def optimums_gammes(meta, gammes=None, n_departs=5):
    """{gamme : DataFrame des optimums par matériau (MLP, conditions nominales)}."""
    gammes = gammes or O.GAMMES
    out = {}
    for nom, g in gammes.items():
        mats = [m for m in g["materiaux"] if m in meta["materiaux"]]
        out[nom] = O.optimiser(meta, mats, g["poids"], g, n_departs=n_departs)
    return out


def analyser(meta, optimums=None, gammes=None):
    """Tableau de sensibilité : une ligne par (gamme, scénario).

    Colonnes : gamme, scénario, paramètre, matériau de l'optimum nominal, ses PE (modèle
    physique), leur variation relative en % par rapport au nominal, respect des contraintes,
    contraintes violées, matériau retenu dans ce scénario et changement de choix.
    """
    gammes = gammes or O.GAMMES
    optimums = optimums or optimums_gammes(meta, gammes)
    lignes = []
    for nom, res in optimums.items():
        g = gammes[nom]
        candidats = res[res["faisable"]]
        if candidats.empty:
            continue
        contraintes = O.liste_contraintes(g)           # limites réelles, sans marge
        nominal_pe, choix_nominal = None, None
        for scen, param, fE, n in SCENARIOS:
            # recalcul physique de chaque matériau candidat et nouveau classement
            evals = []
            for _, r in candidats.iterrows():
                pe = simuler_scenario(r, fE, n)
                viol = O.violations(pe, contraintes, tol_rel=O.TOL_VERIF_PHYSIQUE)
                evals.append((r, pe, viol, O.score(pe, g["poids"], meta["stats_PE"])))
            admissibles = [e for e in evals if not e[2]]
            retenu = min(admissibles, key=lambda e: e[3])[0]["materiau"] if admissibles else "aucun"
            meilleur_J = min(evals, key=lambda e: e[3])[0]["materiau"]
            r0, pe0, viol0, J0 = evals[0]                 # matériau retenu en nominal
            if scen == "nominal":
                nominal_pe, choix_nominal, meilleur_nominal = pe0, retenu, meilleur_J
            ligne = {"gamme": nom, "scénario": scen, "paramètre": param,
                     "materiau": r0["materiau"], "e_mm": r0["e_mm"], "rho": r0["rho"],
                     "A_cm2": r0["A_cm2"]}
            for p in PE_SUIVIS:
                ligne[p] = pe0[p]
            for p in PE_SUIVIS:
                ligne[f"var_{p}_%"] = 100.0 * (pe0[p] - nominal_pe[p]) / abs(nominal_pe[p])
            ligne.update({"J": J0, "respecte": not viol0, "violations": "; ".join(viol0),
                          "talonnage": pe0["talonnage"], "materiau_retenu": retenu,
                          "choix_change": retenu != choix_nominal,
                          "materiau_meilleur_J": meilleur_J,
                          "classement_change": meilleur_J != meilleur_nominal,
                          "n_candidats": len(evals)})
            lignes.append(ligne)
    return pd.DataFrame(lignes)


def donnees_tornado(tab, gamme, pe):
    """Barres du diagramme tornado : pour chaque scénario non nominal de la gamme, variation
    relative du PE (%), triées de la plus faible à la plus forte influence."""
    d = tab[(tab["gamme"] == gamme) & (tab["scénario"] != "nominal")]
    d = d[["scénario", "paramètre", f"var_{pe}_%"]].rename(columns={f"var_{pe}_%": "variation_%"})
    d = d.assign(influence=d["variation_%"].abs()).sort_values("influence")
    return d.reset_index(drop=True)


def classement_influence(tab):
    """Influence de chaque paramètre (E, n) : plus grande |variation| sur chaque PE, toutes
    gammes confondues (tableau PE x paramètre, en %)."""
    d = tab[tab["scénario"] != "nominal"]
    cols = [f"var_{p}_%" for p in PE_SUIVIS]
    t = d.groupby("paramètre")[cols].apply(lambda x: x.abs().max()).T
    t.index = PE_SUIVIS
    return t


def commentaire(tab):
    """Phrases de synthèse : contraintes respectées ? matériau retenu modifié ?"""
    msgs = []
    for nom, d in tab.groupby("gamme", sort=False):
        nominal = d[d["scénario"] == "nominal"].iloc[0]
        pertes = d[(d["scénario"] != "nominal") & ~d["respecte"]]
        changes = d[d["choix_change"]]
        if pertes.empty:
            txt = (f"**{nom}** ({nominal['materiau']}) : les contraintes restent respectées dans "
                   "tous les scénarios")
        else:
            txt = (f"**{nom}** ({nominal['materiau']}) : contraintes dépassées pour "
                   + ", ".join(f"{r['scénario']} ({r['violations']})" for _, r in pertes.iterrows()))
        sans_solution = d[d["materiau_retenu"] == "aucun"]
        autre = d[(d["materiau_retenu"] != "aucun") & d["choix_change"]]
        reclasse = d[d["classement_change"]]
        if changes.empty:
            txt += f" ; le matériau retenu reste {nominal['materiau_retenu']}."
        else:
            if not sans_solution.empty:
                txt += (" ; sans réoptimisation, aucun matériau candidat n'est admissible pour "
                        + ", ".join(sans_solution["scénario"]))
            if not autre.empty:
                txt += " ; le matériau retenu devient " + ", ".join(
                    f"{r['materiau_retenu']} ({r['scénario']})" for _, r in autre.iterrows())
            txt += "."
        if nominal["n_candidats"] > 1:
            if reclasse.empty:
                txt += (f" Au sens de l'objectif J, {nominal['materiau_meilleur_J']} reste le "
                        "meilleur matériau dans tous les scénarios.")
            else:
                txt += " Le classement par J change : " + ", ".join(
                    f"{r['scénario']} → {r['materiau_meilleur_J']}" for _, r in reclasse.iterrows()) + "."
        msgs.append((pertes.empty and changes.empty, txt))
    return msgs


if __name__ == "__main__":
    from core import surrogate as S
    pd.set_option("display.width", 250)
    tab = analyser(S.charger_ou_entrainer())
    cols = ["gamme", "scénario", "materiau", "F_max_PC", "eps_max", "eta_E", "raideur_N_mm",
            "var_F_max_PC_%", "var_eps_max_%", "var_raideur_N_mm_%", "respecte", "materiau_retenu"]
    print(tab[cols].round(3).to_string())
    print(classement_influence(tab).round(1).to_string())
    for ok, t in commentaire(tab):
        print(ok, t)
