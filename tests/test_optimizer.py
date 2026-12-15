"""Tests de l'optimisation sur le métamodèle (core/optimizer.py).

Lancer depuis la racine du projet :   python -m pytest tests -v
"""

import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import constants as C
from core import optimizer as O
from core import surrogate as S

CHEMIN_CSV = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "data", "dataset_semelle.csv")
MATS = list(C.MATERIAUX)


@pytest.fixture(scope="module")
def meta():
    return S.entrainer(pd.read_csv(CHEMIN_CSV))


@pytest.fixture(scope="module")
def resultats(meta):
    """Optimum de chaque gamme : {nom de gamme : DataFrame}."""
    return {nom: O.optimiser(meta, g["materiaux"], g["poids"], g) for nom, g in O.GAMMES.items()}


def test_optimum_dans_les_bornes(meta, resultats):
    for res in resultats.values():
        for _, r in res.iterrows():
            for p in meta["PA"]:
                lo, hi = meta["domaine"][r["materiau"]][p]
                assert lo - 1e-9 <= r[p] <= hi + 1e-9


def test_contraintes_respectees_sur_le_metamodele(resultats):
    for nom, res in resultats.items():
        g = O.GAMMES[nom]
        best = res.iloc[0]
        assert best["faisable"], nom
        assert O.violations(best, O.liste_contraintes(g)) == []
        assert best["eps_max"] <= C.EPS_LIM - O.CONTRAINTES_DEFAUT["marge_eps"] + 1e-6


def test_ecart_mlp_physique_borne(meta, resultats):
    """À l'optimum, le MLP reste proche du modèle physique (écart relatif < 15 %, pas de talonnage)."""
    for nom, res in resultats.items():
        tab, _, pe_phys = O.verifier_physique(meta, res.iloc[0], O.GAMMES[nom])
        assert (tab["écart_rel_%"].abs() < 15.0).all(), (nom, tab["écart_rel_%"].to_dict())
        assert not pe_phys["talonnage"]


def test_optimum_confirme_par_le_modele_physique(meta, resultats):
    """Avec les marges par défaut, l'optimum de chaque gamme respecte les vraies limites selon le
    modèle physique."""
    for nom, res in resultats.items():
        _, viol, _ = O.verifier_physique(meta, res.iloc[0], O.GAMMES[nom])
        assert viol == [], (nom, viol)


def test_marges_resserrent_les_limites():
    rmse = {"raideur_N_mm": 2.0, "F_max_PC": 0.1}
    c = {"raideur_min": 60.0, "F_max_PC_max": 2.0, "marge_rmse": 1.0, "marge_eps": 0.02}
    reel = {(p, s): v for p, s, v, _ in O.liste_contraintes(c)}
    serre = {(p, s): v for p, s, v, _ in O.liste_contraintes(c, rmse=rmse)}
    assert serre[("raideur_N_mm", "min")] == pytest.approx(62.0) and reel[("raideur_N_mm", "min")] == 60.0
    assert serre[("F_max_PC", "max")] == pytest.approx(1.9)
    assert serre[("eps_max", "max")] == pytest.approx(C.EPS_LIM - 0.02)
    assert reel[("eps_max", "max")] == C.EPS_LIM


def test_multistart_au_moins_aussi_bon(meta):
    """Plusieurs départs ne donnent jamais un moins bon optimum qu'un seul départ."""
    poids = O.POIDS_DEFAUT
    un = O.Probleme(meta, "EVA", poids).resoudre(n_departs=1)
    plusieurs = O.Probleme(meta, "EVA", poids).resoudre(n_departs=5)
    assert plusieurs["J"] <= un["J"] + 1e-9


def test_contrainte_infaisable_signalee(meta):
    """Exiger un retour d'énergie de 0,95 est impossible : le résultat est marqué non faisable."""
    r = O.Probleme(meta, "EVA", O.POIDS_DEFAUT, {"eta_E_min": 0.95}).resoudre(n_departs=2)
    assert not r["faisable"]


def test_classe_raideur():
    assert O.classe_raideur(30) == "souple"
    assert O.classe_raideur(90) == "intermédiaire"
    assert O.classe_raideur(300) == "ferme"


def test_non_domines():
    df = pd.DataFrame({"F_max_PC": [1.0, 2.0, 1.5, 3.0], "cout_rel": [5.0, 1.0, 6.0, 2.0]})
    # (1.5, 6) est dominé par (1, 5) ; (3, 2) est dominé par (2, 1)
    assert list(O.non_domines(df, "F_max_PC", "cout_rel")) == [True, True, False, False]
    # objectif à maximiser : le sens est inversé
    df2 = pd.DataFrame({"F_max_PC": [1.0, 2.0], "eta_E": [0.6, 0.8]})
    assert list(O.non_domines(df2, "F_max_PC", "eta_E")) == [True, True]


def test_front_pareto_compromis(meta):
    """Sur le front F_max / coût, quand le coût baisse, le pic de force augmente."""
    fp = O.front_pareto(meta, ["EVA"], "F_max_PC", "cout_rel", n_points=6, n_departs=2)
    front = fp[fp["pareto"]].sort_values("cout_rel")
    assert len(front) >= 4
    assert front["F_max_PC"].is_monotonic_decreasing
    assert (fp["eps_max"] <= C.EPS_LIM).all()
