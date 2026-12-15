"""Tests de l'optimisation robuste (core/robust.py).

Lancer depuis la racine du projet :   python -m pytest tests -v
"""

import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import optimizer as O
from core import physics as P
from core import robust as R
from core import surrogate as S

CHEMIN_CSV = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "data", "dataset_semelle.csv")


@pytest.fixture(scope="module")
def meta():
    return S.entrainer(pd.read_csv(CHEMIN_CSV))


def test_marges_supplementaires():
    """marges_sup resserre la limite côté métamodèle seulement."""
    c = {"raideur_min": 60.0, "F_max_PC_max": 2.0, "marge_rmse": 0.0, "marge_eps": 0.0,
         "marges_sup": {("raideur_N_mm", "min"): 10.0, ("F_max_PC", "max"): 0.3}}
    serre = {(p, s): v for p, s, v, _ in O.liste_contraintes(c, rmse={})}
    reel = {(p, s): v for p, s, v, _ in O.liste_contraintes(c)}
    assert serre[("raideur_N_mm", "min")] == pytest.approx(70.0)
    assert serre[("F_max_PC", "max")] == pytest.approx(1.7)
    assert reel[("raideur_N_mm", "min")] == 60.0 and reel[("F_max_PC", "max")] == 2.0


def test_deficits():
    L = [("F_max_PC", "max", 2.0, ""), ("raideur_N_mm", "min", 60.0, "")]
    assert R.deficits({"F_max_PC": 2.5, "raideur_N_mm": 70.0}, L) == {("F_max_PC", "max"):
                                                                       pytest.approx(0.5)}
    d = R.deficits({"F_max_PC": 1.0, "raideur_N_mm": 50.0}, L)
    assert d == {("raideur_N_mm", "min"): pytest.approx(10.0)}


def test_verifier_scenarios_nominal_egal_physique():
    ligne = {"materiau": "EVA", "e_mm": 25.0, "rho": 140.0, "A_cm2": 25.0}
    tab = R.verifier_scenarios(ligne, O.GAMMES["Entrée de gamme"])
    pe = P.simuler(25.0, 140.0, 25.0, "EVA")
    assert tab.iloc[0]["scénario"] == "nominal"
    assert tab.iloc[0]["F_max_PC"] == pytest.approx(pe["F_max_PC"])
    assert len(tab) == len(R.SCENARIOS_TOUS)
    # E -30 % : raideur multipliée par 0,7
    e30 = tab[tab["scénario"] == "E -30 %"].iloc[0]
    assert e30["raideur_N_mm"] == pytest.approx(0.7 * pe["raideur_N_mm"])


def test_optimum_robuste_respecte_tous_les_scenarios(meta):
    """Entrée de gamme : l'optimum robuste respecte les contraintes dans les 5 scénarios, alors
    que l'optimum nominal en viole au moins une (E -30 %)."""
    g = O.GAMMES["Entrée de gamme"]
    r, h = R.optimiser_materiau(meta, "EVA", g)
    assert r["robuste"] and h["robuste"].iloc[-1]
    assert R.verifier_scenarios(r, g)["respecte"].all()
    nominal = O.optimiser(meta, ["EVA"], g["poids"], g).iloc[0]
    assert not R.verifier_scenarios(nominal, g)["respecte"].all()


def test_cout_de_la_robustesse_positif(meta):
    """La robustesse se paie : J robuste >= J nominal (à 0,01 près), scénarios tous respectés."""
    g = {"Milieu de gamme": O.GAMMES["Milieu de gamme"]}
    tab, det = R.cout_robustesse(meta, g, R.SCENARIOS_E, n_departs=3)
    l = tab.loc["Milieu de gamme"]
    assert l["robuste trouvé"]
    assert l["ΔJ"] >= -0.01
    assert l["scénarios respectés (robuste)"] == "3/3"
