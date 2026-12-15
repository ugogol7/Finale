"""core/enrichment.py : enrichissement du jeu d'apprentissage autour des optimums (sans Streamlit).

Principe (boucle « optimiser, vérifier, enrichir ») :
    1. optimiser chaque gamme sur le métamodèle ;
    2. recalculer l'optimum retenu avec le modèle physique et mesurer l'écart relatif maximal
       |MLP - physique| / |physique| sur les PE ;
    3. si cet écart dépasse le seuil : ajouter n_points simulés par le modèle physique dans un petit
       voisinage de chaque optimum (hypercube latin de demi-largeur « rayon », en fraction du domaine
       du matériau), réentraîner le métamodèle avec la même variante et les mêmes réglages, recommencer ;
    4. arrêt quand l'écart maximal de toutes les gammes est sous le seuil, ou après max_iter tours.

Les points ajoutés sont marqués dans la colonne « origine » (« enrichissement i »).
"""

import numpy as np
import pandas as pd
from scipy.stats import qmc

from core import optimizer as O
from core import physics as P
from core import surrogate as S

SEUIL_PCT = 2.0      # [H] écart relatif maximal visé (le modèle hybride est déjà sous 5 % : voir CLAUDE.md)
MAX_ITER = 3
N_POINTS = 30        # points ajoutés par gamme et par tour
RAYON = 0.10         # demi-largeur du voisinage, en fraction du domaine de chaque PA


def points_autour(meta, ligne, n=N_POINTS, rayon=RAYON, seed=42):
    """n points (PA) tirés par hypercube latin autour de la conception 'ligne', dans le domaine
    d'apprentissage de son matériau."""
    dom = meta["domaine"][ligne["materiau"]]
    lo = np.array([dom[p][0] for p in meta["PA"]])
    hi = np.array([dom[p][1] for p in meta["PA"]])
    centre = (np.array([ligne[p] for p in meta["PA"]]) - lo) / (hi - lo)
    a, b = np.clip(centre - rayon, 0, 1), np.clip(centre + rayon, 0, 1)
    u = qmc.LatinHypercube(d=len(lo), rng=seed).random(n)
    return lo + (a + u * (b - a)) * (hi - lo)


def simuler_points(materiau, points, PA=None, origine="enrichissement"):
    """Lignes du jeu de données (mêmes colonnes que core/dataset.py) calculées par le modèle physique."""
    PA = list(PA or S.PA_DEFAUT)
    lignes = []
    for x in points:
        pa = dict(zip(PA, map(float, x)))
        lignes.append({"materiau": materiau, **pa,
                       **P.simuler(pa["e_mm"], pa["rho"], pa["A_cm2"], materiau),
                       "origine": origine})
    return pd.DataFrame(lignes)


def ecart_optimum(meta, ligne, contraintes=None):
    """(écart relatif maximal en %, PE concerné, violations physiques, tableau MLP / physique)."""
    tab, viol, _ = O.verifier_physique(meta, ligne, contraintes)
    a = tab["écart_rel_%"].abs()
    return float(a.max()), str(a.idxmax()), viol, tab


def _options(meta):
    p = meta["parametres"]
    return {**{k: p[k] for k in ("couches", "activation", "alpha", "learning_rate_init",
                                 "max_iter", "random_state", "test_size")},
            "mode": meta["variante"]["mode"], "log_pe": tuple(meta["variante"]["log_pe"]),
            "normalisation_Y": meta["variante"]["normalisation_Y"]}


def optimums(meta, gammes, n_departs=5):
    """Optimum retenu de chaque gamme : {gamme : ligne (Series)}."""
    return {nom: O.optimiser(meta, g["materiaux"], g["poids"], g, n_departs).iloc[0]
            for nom, g in gammes.items()}


def enrichir(df, meta, gammes=None, seuil_pct=SEUIL_PCT, max_iter=MAX_ITER, n_points=N_POINTS,
             rayon=RAYON, n_departs=5, seed=42):
    """Boucle d'enrichissement. Renvoie (métamodèle final, jeu de données enrichi, historique).

    historique : une ligne par (tour, gamme) avec la conception optimale, J, l'écart relatif maximal
    MLP / physique, le PE concerné, le nombre de contraintes violées selon la physique et la taille
    du jeu d'apprentissage. Tour 0 = avant enrichissement.

    Chaque réentraînement modifie tout le réseau : l'écart peut remonter pour une gamme. On ajoute
    donc des points autour de toutes les gammes à chaque tour, et on renvoie le tour dont l'écart
    maximal (toutes gammes) est le plus petit (colonne « retenu » de l'historique).
    """
    gammes = gammes or O.GAMMES
    df = df.copy()
    if "origine" not in df:
        df["origine"] = "initial"
    options = _options(meta)
    hist, meilleur = [], None
    for tour in range(max_iter + 1):
        opts = optimums(meta, gammes, n_departs)
        ecarts = {}
        for nom, ligne in opts.items():
            e, pe, viol, _ = ecart_optimum(meta, ligne, gammes[nom])
            ecarts[nom] = e
            hist.append({"tour": tour, "gamme": nom, "materiau": ligne["materiau"],
                         **{p: float(ligne[p]) for p in meta["PA"]}, "J": float(ligne["J"]),
                         "faisable": bool(ligne["faisable"]), "ecart_max_%": e, "PE_ecart_max": pe,
                         "n_violations_physique": len(viol), "n_lignes": len(df)})
        e_tour = max(ecarts.values())
        if meilleur is None or e_tour < meilleur[0]:
            meilleur = (e_tour, tour, meta, df)
        if e_tour < seuil_pct or tour == max_iter:
            break
        ajouts = [simuler_points(l["materiau"],
                                 points_autour(meta, l, n_points, rayon, seed + 97 * tour + i),
                                 meta["PA"], f"enrichissement {tour + 1}")
                  for i, (nom, l) in enumerate(opts.items())]
        df = pd.concat([df, *ajouts], ignore_index=True)
        meta = S.entrainer(df, meta["PA"], meta["PE"], **options)
    h = pd.DataFrame(hist)
    h["retenu"] = h["tour"] == meilleur[1]
    return meilleur[2], meilleur[3], h


def resume(historique):
    """Écart maximal et J avant (tour 0) / après (tour retenu) pour chaque gamme."""
    t0 = historique["tour"].min()
    tn = historique.loc[historique["retenu"], "tour"].iloc[0] if "retenu" in historique \
        else historique["tour"].max()
    av = historique[historique["tour"] == t0].set_index("gamme")
    ap = historique[historique["tour"] == tn].set_index("gamme")
    return pd.DataFrame({
        "matériau avant": av["materiau"], "écart max avant (%)": av["ecart_max_%"],
        "PE avant": av["PE_ecart_max"], "matériau après": ap["materiau"],
        "écart max après (%)": ap["ecart_max_%"], "PE après": ap["PE_ecart_max"],
        "J avant": av["J"], "J après": ap["J"],
        "violations physiques après": ap["n_violations_physique"],
    })


if __name__ == "__main__":
    import time
    from core import data_loader as DL
    df0 = DL.charger_excel()
    t = time.perf_counter()
    m, d, h = enrichir(df0, S.entrainer(df0))
    print(f"{time.perf_counter() - t:.1f} s ; {len(d)} lignes")
    pd.set_option("display.width", 250)
    print(h.round(3).to_string())
    print(resume(h).round(3).to_string())
