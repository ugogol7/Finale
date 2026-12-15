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

Profil facultatif (C.HYPOTHESES_PROFIL) :
    - allure (min/km) -> vitesse d'impact v0 ; None : C.V0_REF ;
    - pointure -> surface d'appui A fixée, seules e et rho sont optimisées ; None : A optimisée.
Sans allure ni pointure, les résultats sont ceux de la première version du conseil.

Mode robuste (robuste=True) : mêmes scénarios que core/robust.py. Comme on travaille ici directement sur
le modèle physique, les limites sont imposées dans chaque scénario E - 30 %, nominal, E + 30 % pendant
l'optimisation (pas besoin de la boucle de resserrement des marges du métamodèle), puis la conception est
vérifiée dans tous les scénarios (n = 1 et n = 2 compris) par robust.verifier_scenarios.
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
from core import robust as R
from core import sensitivity as SE
from core import surrogate as S

PA = S.PA_DEFAUT                  # e_mm, rho, A_cm2
PE_TABLEAU = ["F_max_PC", "taux_charge_PC_s", "eps_max", "eta_E", "masse_g", "raideur_N_mm",
              "cout_rel"]
N_DEPARTS = 3                     # centre du domaine + 2 points d'hypercube latin
MAX_ITER = 25                     # itérations SLSQP par départ (convergence en 5 à 15 en pratique)
PAS = 1e-4                        # pas des dérivées numériques, en variables réduites [0, 1]
DESCRIPTIONS = {                  # en langage courant, d'après les résultats du modèle et les prix relatifs
    "EVA": "La mousse classique des chaussures de running : légère et la moins chère des trois.",
    "TPU expansé": "Une mousse faite de petites billes soudées : elle rend plus d'énergie que l'EVA, mais "
                   "pèse plus lourd.",
    "PEBA": "La mousse qui rend le plus d'énergie des trois, et de loin la plus chère.",
}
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


def energie_impact(masse_kg, v0=C.V0_REF):
    """Énergie cinétique avant impact [J] : 1/2 * (fraction effective * masse) * v0^2."""
    return 0.5 * C.FRAC_MASSE_EFF * masse_kg * v0 ** 2


def domaine_masse(v0=C.V0_REF):
    """(min, max) [kg] : masses dont l'énergie d'impact reste dans C.PLAGE_ENERGIE_J."""
    return tuple(E / energie_impact(1.0, v0) for E in C.PLAGE_ENERGIE_J)


def avertissement_masse(masse_kg, v0=C.V0_REF):
    """Message si la masse sort du domaine de validité du modèle, sinon None."""
    lo, hi = domaine_masse(v0)
    if lo <= masse_kg <= hi:
        return None
    return (f"Masse hors du domaine de validité du modèle : pour {masse_kg:.0f} kg, l'énergie "
            f"d'impact vaut {energie_impact(masse_kg, v0):.2f} J, hors de la plage mesurée "
            f"({C.PLAGE_ENERGIE_J[0]} à {C.PLAGE_ENERGIE_J[1]} J, Chi & Schmitt 2005), qui "
            f"correspond à {hi:.0f} kg au plus. Le conseil est extrapolé.")


def _allure_limite():
    """Allure la plus lente mesurée par Clark 2020 [min/km] (3,1 m/s, soit 5:23)."""
    return 1000.0 / (60.0 * C.PLAGE_VITESSE_MESUREE[0])


def note_allure(allure_min_km):
    """Simple note si l'allure est un peu plus lente que les mesures (jusqu'à C.ALLURE_EXTRAPOLEE)."""
    if allure_min_km is None or not _allure_limite() < allure_min_km <= C.ALLURE_EXTRAPOLEE:
        return None
    return (f"Ton allure est légèrement hors des mesures utilisées pour estimer l'impact (plus rapides que "
            f"{C.texte_allure(_allure_limite())}) : l'estimation est un peu moins sûre.")


def avertissement_allure(allure_min_km):
    """Message si l'allure est nettement plus lente que les mesures de Clark 2020, sinon None."""
    if allure_min_km is None or allure_min_km <= C.ALLURE_EXTRAPOLEE:
        return None
    return (f"Allure hors du domaine mesuré : le lien entre allure et force de l'impact vient d'essais "
            f"à des allures plus rapides que {C.texte_allure(_allure_limite())}. "
            f"À {C.texte_allure(allure_min_km)}, il est prolongé : le conseil est extrapolé.")


def avertissements_profil(masse_kg, allure=None):
    """Avertissements de domaine (énergie d'impact, allure) pour un profil."""
    return [m for m in (avertissement_masse(masse_kg, C.v0_depuis_allure(allure)),
                        avertissement_allure(allure)) if m]


# ---------------------------------------------------------------------------
# Optimisation d'un matériau avec le modèle physique
# ---------------------------------------------------------------------------
def optimiser_materiau(materiau, masse_kg, poids, gamme, n_departs=N_DEPARTS, seed=42,
                       v0=C.V0_REF, A_cm2=None, scenarios=None):
    """Meilleure conception (e, rho, A) d'un matériau ; dict PA + PE + J + conforme + violations.

    A_cm2 : surface d'appui imposée (pointure) ; seules e et rho sont alors optimisées.
    scenarios : scénarios supplémentaires (nom, paramètre, facteur sur E, n) dans lesquels les limites
    doivent aussi être respectées (mode robuste).
    Si aucun départ n'aboutit à une conception conforme, renvoie la moins éloignée des limites
    (conforme = False).
    """
    domaine, stats = reference_donnees()
    bornes = [domaine[materiau][p] for p in PA]
    if A_cm2 is not None:
        bornes[2] = (A_cm2, A_cm2)
    n_var = 3 if A_cm2 is None else 2                 # variables optimisées : les n_var premières de PA
    lo = np.array([b[0] for b in bornes])
    hi = np.array([b[1] for b in bornes])
    contraintes = O.liste_contraintes(gamme)          # limites réelles, sans marge
    # masse et coût ne dépendent pas de la mousse réelle : inutile de les répéter par scénario
    variables = [c for c in contraintes if c[0] not in ("masse_g", "cout_rel")]
    profil = {"v0": v0, "m_coureur": masse_kg}
    cache = {}

    def dims(u):
        x = lo.copy()
        x[:n_var] += np.clip(u, 0.0, 1.0) * (hi - lo)[:n_var]
        return x

    def simuler(u, fE=1.0, n=C.N_GA):
        cle = (np.asarray(u, dtype=float).tobytes(), fE, n)
        if cle not in cache:
            ligne = {"materiau": materiau, **{p: float(v) for p, v in zip(PA, dims(u))}}
            cache[cle] = SE.simuler_scenario(ligne, fE, n, **profil)
        return cache[cle]

    def marges(y, liste):                             # >= 0 si respectée, rapportée à la limite
        return [((lim - y[p]) if sens == "max" else (y[p] - lim)) / abs(lim)
                for p, sens, lim, _ in liste]

    def objectif(u):
        return O.score(simuler(u), poids, stats)

    def g(u):
        out = marges(simuler(u), contraintes)
        for _, _, fE, n in scenarios or []:
            out += marges(simuler(u, fE, n), variables)
        return np.array(out)

    departs = [np.full(n_var, 0.5)]
    if n_departs > 1:
        departs += list(qmc.LatinHypercube(d=n_var, rng=seed).random(n_departs - 1))
    essais = []
    for u0 in departs:
        r = minimize(objectif, u0, method="SLSQP", bounds=[(0.0, 1.0)] * n_var,
                     constraints=[{"type": "ineq", "fun": g}],
                     options={"maxiter": MAX_ITER, "ftol": 1e-7, "eps": PAS})
        u = np.clip(r.x, 0.0, 1.0)
        viol = max(0.0, -float(g(u).min()))
        hors = viol > O.TOL_VERIF_PHYSIQUE            # même tolérance que la vérification physique
        essais.append((hors, viol if hors else objectif(u), u))
    _, _, u = min(essais, key=lambda t: t[:2])
    y = simuler(u)
    violations = O.violations(y, contraintes, tol_rel=O.TOL_VERIF_PHYSIQUE)
    return {"materiau": materiau, **{p: float(v) for p, v in zip(PA, dims(u))},
            **y, "J": objectif(u), "conforme": not violations, "violations": violations,
            "n_simulations": len(cache)}


SCENARIOS_LIMITES = [s for s in R.SCENARIOS_E if s[1] != "-"]        # E - 30 % et E + 30 %
SCENARIO_SOUPLE = [s for s in R.SCENARIOS_E if s[2] < 1.0]           # E - 30 % : mousse plus souple


def optimiser_profil(materiau, masse_kg, poids, gamme, n_departs=N_DEPARTS, v0=C.V0_REF, A_cm2=None,
                     robuste=False):
    """optimiser_materiau + vérification des scénarios de mousse.

    Ajoute « tient_souple » (limites respectées avec E - 30 %), « robuste » (dans tous les scénarios) et
    « retenable ». En mode robuste, un matériau sans conception robuste est remplacé par sa conception
    nominale, non retenable.
    """
    profil = {"v0": v0, "m_coureur": masse_kg}

    def verifier(r):
        ok = {s["scénario"]: s["respecte"]
              for _, s in R.verifier_scenarios(r, gamme, **profil).iterrows()}
        r["tient_souple"] = bool(ok[SCENARIO_SOUPLE[0][0]])
        r["robuste"] = all(ok.values())
        r["retenable"] = r["conforme"] and (r["robuste"] or not robuste)
        return r

    if robuste:
        r = verifier(optimiser_materiau(materiau, masse_kg, poids, gamme, n_departs, v0=v0,
                                        A_cm2=A_cm2, scenarios=SCENARIOS_LIMITES))
        if r["retenable"]:
            return r
    return verifier(optimiser_materiau(materiau, masse_kg, poids, gamme, n_departs, v0=v0, A_cm2=A_cm2))


# ---------------------------------------------------------------------------
# Recommandation
# ---------------------------------------------------------------------------
def recommander(masse_kg, envie, budget_eur, n_departs=N_DEPARTS, allure=None, pointure=None,
                robuste=False, comparer=False):
    """Conseil pour un coureur : matériau et conception de la semelle.

    Entrées : masse_kg [kg], envie (clé de C.ENVIES), budget_eur [euros] ; facultatives : allure
    [min/km], pointure (européenne), robuste (limites tenues avec une mousse à E ± 30 %), comparer
    (calcule aussi les matériaux écartés par le budget).
    Renvoie un dict : materiau, conception (PA), pe (modèle physique), conforme, verdicts (une ligne
    par contrainte), tableau (une ligne par matériau autorisé, conseillé en premier), comparatif (les
    trois matériaux si comparer), explication et resume (phrases), confiance, avertissements, gamme,
    ecartes (matériaux exclus par le budget), duree_s et les entrées.
    """
    if not (math.isfinite(masse_kg) and masse_kg > 0):
        raise ValueError("La masse du coureur doit être strictement positive.")
    if envie not in C.ENVIES:
        raise ValueError(f"Envie inconnue : {envie!r} (choix : {', '.join(C.ENVIES)}).")
    if not (math.isfinite(budget_eur) and budget_eur >= 0):
        raise ValueError("Le budget doit être positif.")
    for nom, v, (bas, haut) in [("L'allure", allure, C.PLAGE_ALLURE),
                                ("La pointure", pointure, C.PLAGE_POINTURE)]:
        if v is not None and not bas <= v <= haut:
            raise ValueError(f"{nom} doit être comprise entre {bas:g} et {haut:g}.")
    t0 = time.perf_counter()
    nom_gamme = C.gamme_du_budget(budget_eur)
    gamme, poids = O.GAMMES[nom_gamme], C.ENVIES[envie]
    autorises = C.BUDGETS[nom_gamme]["materiaux"]
    v0, A = C.v0_depuis_allure(allure), C.surface_depuis_pointure(pointure)

    def calculer(m, g):
        return optimiser_profil(m, masse_kg, poids, g, n_departs, v0, A, robuste)

    res = [calculer(m, gamme) for m in autorises]
    # retenables (conformes, et robustes si demandé) d'abord, puis conformes, puis J croissant
    res.sort(key=lambda r: (not r["retenable"], not r["conforme"], r["J"]))
    best = res[0]
    tableau = pd.DataFrame([{
        "materiau": r["materiau"], **{p: r[p] for p in PA + ["J"] + PE_TABLEAU},
        "verdict": "Conforme" if r["conforme"] else "Non conforme"} for r in res])

    avert = avertissements_profil(masse_kg, allure)
    extrapole = bool(avert)
    if not best["conforme"]:
        avert.append("Aucun matériau autorisé ne respecte toutes les limites pour ce profil : la "
                     "conception affichée est la mieux classée, mais elle n'est pas admissible.")
    elif robuste and not best["robuste"]:
        avert.append("Aucune semelle de ce budget ne respecte toutes les limites si la mousse est plus "
                     "souple ou plus ferme de 30 % : le conseil affiché suppose une mousse conforme aux "
                     "prévisions.")
    ecartes = [m for m in C.MATERIAUX if m not in autorises]
    verdicts = F.verdicts(best, O.liste_contraintes(gamme), O.TOL_VERIF_PHYSIQUE)

    # matériaux écartés par le budget : jugés dans la première gamme qui les autorise
    autres = [calculer(m, O.GAMMES[next(g for g, b in C.BUDGETS.items() if m in b["materiaux"])])
              for m in ecartes] if comparer else []
    comparatif = pd.DataFrame([{
        "materiau": r["materiau"], "statut_conseil": _statut(r, r is best, r in autres),
        **{p: r[p] for p in PA + PE_TABLEAU}} for r in res + autres])
    return {
        "masse_kg": float(masse_kg), "envie": envie, "budget_eur": float(budget_eur),
        "allure": allure, "pointure": pointure, "v0": v0, "robuste_demande": bool(robuste),
        "robuste": best["robuste"], "tient_souple": best["tient_souple"],
        "gamme": nom_gamme, "materiau": best["materiau"],
        "conception": {"materiau": best["materiau"], **{p: best[p] for p in PA}},
        "pe": {p: best[p] for p in PE_TABLEAU + ["talonnage"]}, "conforme": best["conforme"],
        "verdicts": verdicts, "tableau": tableau, "comparatif": comparatif, "ecartes": ecartes,
        "avertissements": avert, "note_allure": note_allure(allure),
        "confiance": confiance(best["conforme"], extrapole, verdicts),
        "resume": resumer(best, envie), "explication":
            expliquer(res, envie, budget_eur, nom_gamme, ecartes, A_fixee=A is not None),
        "duree_s": time.perf_counter() - t0,
    }


def _statut(r, conseille, hors_budget):
    """Statut d'un matériau dans le comparatif."""
    if hors_budget:
        return "Hors budget"
    if not r["conforme"]:
        return "Non conforme"
    if conseille:
        return "Conseillé"
    return "Possible" if r["retenable"] else "Sensible à la mousse"


NIVEAUX = ("Conforme", "Proche d'une limite", "Extrapolé", "Non conforme")


def confiance(conforme, extrapole, verdicts):
    """(niveau, explication) : le niveau le plus défavorable parmi NIVEAUX."""
    if not conforme:
        return NIVEAUX[3], "Au moins une limite n'est pas respectée pour ce profil."
    if extrapole:
        return NIVEAUX[2], ("Les limites sont respectées, mais ton profil sort du domaine où le modèle a été "
                            "comparé à des mesures.")
    if verdicts["proche"].any():
        n = int(verdicts["proche"].sum())
        return NIVEAUX[1], (f"Toutes les limites sont respectées, mais {n} "
                            + ("est atteinte" if n == 1 else "sont atteintes") + " à moins de 5 %.")
    return NIVEAUX[0], "Toutes les limites sont respectées avec au moins 5 % de marge."


def resumer(r, envie):
    """Le conseil en langage courant : liste de (thème, phrase), avec les valeurs du modèle."""
    classe = O.classe_raideur(r["raideur_N_mm"])
    toucher = {"souple": "Plutôt souple : la mousse s'enfonce facilement sous le talon.",
               "intermédiaire": "Ni molle ni dure : un toucher intermédiaire.",
               "ferme": "Plutôt ferme : la semelle s'enfonce peu et reste stable."}[classe]
    f, ref = r["F_max_PC"], C.F_TALON_CHAUSSE_PC
    if f < 0.9 * ref:
        amorti = "moins que"
    elif f <= 1.1 * ref:
        amorti = "à peu près"
    else:
        amorti = "plus que"
    return [
        ("Toucher", toucher),
        ("Amorti", f"Quand le talon touche le sol, le choc calculé vaut {_fr(f, 1)} fois ton poids : "
                   f"{amorti} la moyenne mesurée chez des coureurs chaussés ({_fr(ref, 1)} fois)."),
        ("Retour d'énergie", f"La mousse rend environ {100 * r['eta_E']:.0f} % de l'énergie qu'elle reçoit."),
        ("Masse", f"Le bloc sous le talon pèse environ {r['masse_g']:.0f} g (pas la chaussure entière)."),
    ]


def _fr(v, n):
    return f"{v:.{n}f}".replace(".", ",")


def hypotheses_profil(r):
    """Hypothèses à imprimer sur la fiche d'un conseil."""
    allure = C.texte_allure(r["allure"]) if r["allure"] is not None else "allure non renseignée"
    surface = (f"fixée par la pointure {r['pointure']:g}" if r["pointure"] is not None
               else "choisie par l'optimisation (pointure non renseignée)")
    return [
        "Conseil indicatif issu d'un modèle simplifié, pas un avis médical.",
        f"Coureur de {r['masse_kg']:.0f} kg, masse effective {100 * C.FRAC_MASSE_EFF:.0f} % du corps, "
        f"vitesse d'impact {r['v0']:.2f} m/s ({allure} ; relation à justifier, Clark 2020).",
        f"Surface d'appui du talon {surface} ; relation à justifier.",
        f"Cahier des charges « {r['gamme']} » ; envie « {r['envie']} ».",
        *F.hypotheses()[1:4],
        f"Niveau de confiance : {r['confiance'][0]}. {r['confiance'][1]}",
        "Avec une mousse 30 % plus souple que prévu, les limites "
        + ("restent respectées." if r["tient_souple"] else "ne sont plus toutes respectées."),
        *([r["note_allure"]] if r["note_allure"] else []), *r["avertissements"],
    ]


def fiche(r, format_="pdf"):
    """Fiche de conception du conseil (bytes), « pdf » ou « excel »."""
    profil = [("Masse du coureur", f"{r['masse_kg']:.0f}", "kg"),
              ("Allure", C.texte_allure(r["allure"]).replace(" min/km", "")
               if r["allure"] is not None else "non renseignée", "min/km" if r["allure"] else ""),
              ("Pointure", f"{r['pointure']:g}" if r["pointure"] is not None else "non renseignée", "")]
    f = F.fiche_pdf if format_ == "pdf" else F.fiche_excel
    return f(r["conception"], None, r["pe"], O.liste_contraintes(O.GAMMES[r["gamme"]]),
             titre="Fiche de conseil", hypotheses_liste=hypotheses_profil(r), profil=profil)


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


def expliquer(res, envie, budget_eur, nom_gamme, ecartes, A_fixee=False):
    """« Pourquoi ce matériau » : phrases construites à partir des résultats (res trié, le premier
    est le matériau conseillé). A_fixee : surface imposée par la pointure, donc pas une borne."""
    best, poids = res[0], C.ENVIES[envie]
    vise = [C.libelle(p, False).lower() for p, w in poids.items() if w == max(poids.values())]
    noms = [r["materiau"] for r in res]
    txt = [f"Un budget de {budget_eur:.0f} € correspond à la gamme « {nom_gamme} » "
           f"({C.BUDGETS[nom_gamme]['texte']}), qui autorise : {', '.join(noms)}."
           + (f" Écarté par le budget : {', '.join(ecartes)}." if ecartes else "")]
    txt.append(f"L'envie « {envie} » donne le plus de poids à : {', '.join(vise)}.")

    conformes = [r for r in res if r["retenable"]] or [r for r in res if r["conforme"]]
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
        elif not r["retenable"]:
            txt.append(f"{r['materiau']} n'a pas de conception qui respecte toutes les limites avec une "
                       "mousse plus souple ou plus ferme de 30 %.")
    v = F.verdicts(best, O.liste_contraintes(O.GAMMES[nom_gamme]), O.TOL_VERIF_PHYSIQUE)
    actives = v.loc[v["marge (%)"].abs() < 100 * SEUIL_ACTIVE, "contrainte"]
    if len(actives):
        txt.append("Les dimensions sont fixées par les limites atteintes : " + " ; ".join(actives)
                   + ".")
    domaine, _ = reference_donnees()
    bornes = []
    for p in PA[:2] if A_fixee else PA:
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
