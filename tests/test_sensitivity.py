"""Tests de l'analyse de sensibilité (core/sensitivity.py).

Lancer depuis la racine du projet :   python -m pytest tests -v
"""

import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import constants as C
from core import optimizer as O
from core import physics as P
from core import sensitivity as SE
from core import surrogate as S

CHEMIN_CSV = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "data", "dataset_semelle.csv")


@pytest.fixture(scope="module")
def tab():
    return SE.analyser(S.entrainer(pd.read_csv(CHEMIN_CSV)))


def test_facteur_E_multiplie_la_raideur():
    """facteur_E = 1,3 multiplie la raideur par 1,3 ; facteur_E = 1 ne change rien."""
    ref = P.simuler(30.0, 150.0, 30.0, "EVA")
    assert P.simuler(30.0, 150.0, 30.0, "EVA", facteur_E=1.0) == pytest.approx(ref)
    assert P.simuler(30.0, 150.0, 30.0, "EVA", facteur_E=1.3)["raideur_N_mm"] == \
        pytest.approx(1.3 * ref["raideur_N_mm"])


@pytest.mark.parametrize("mat", list(C.MATERIAUX))
@pytest.mark.parametrize("n", [1.0, 2.0])
def test_ancrage_a_la_densite_de_reference(mat, n):
    """Quand n change, E à rho_ref est inchangé (raideur identique au nominal)."""
    rho_ref = C.MATERIAUX[mat]["rho_ref"]
    ligne = {"e_mm": 30.0, "rho": rho_ref, "A_cm2": 30.0, "materiau": mat}
    assert SE.simuler_scenario(ligne, 1.0, n)["raideur_N_mm"] == \
        pytest.approx(P.simuler(30.0, rho_ref, 30.0, mat)["raideur_N_mm"])


def test_structure_du_tableau(tab):
    assert set(tab["gamme"]) == set(O.GAMMES)
    assert len(tab) == len(O.GAMMES) * len(SE.SCENARIOS)
    nominal = tab[tab["scénario"] == "nominal"]
    for p in SE.PE_SUIVIS:
        assert nominal[f"var_{p}_%"].abs().max() == pytest.approx(0.0)


def test_nominal_respecte_les_contraintes(tab):
    """En nominal, les optimums de gamme sont admissibles (cohérent avec test_optimizer)."""
    assert tab[tab["scénario"] == "nominal"]["respecte"].all()


def test_variations_physiquement_coherentes(tab):
    """La raideur suit E (±30 %) ; la masse et le coût ne dépendent pas de E ni de n ;
    une mousse plus raide (E +30 %) écrase moins."""
    for _, r in tab.iterrows():
        if r["scénario"] == "E -30 %":
            assert r["var_raideur_N_mm_%"] == pytest.approx(-30.0)
        if r["scénario"] == "E +30 %":
            assert r["var_raideur_N_mm_%"] == pytest.approx(30.0)
            assert r["var_eps_max_%"] < 0
        assert r["var_masse_g_%"] == pytest.approx(0.0)
        assert r["var_cout_rel_%"] == pytest.approx(0.0)


def test_tornado_et_classement(tab):
    t = SE.donnees_tornado(tab, "Haut de gamme", "F_max_PC")
    assert len(t) == len(SE.SCENARIOS) - 1
    assert t["influence"].is_monotonic_increasing
    cl = SE.classement_influence(tab)
    assert set(cl.columns) == {"E", "n"} and list(cl.index) == SE.PE_SUIVIS


def test_commentaire(tab):
    msgs = SE.commentaire(tab)
    assert len(msgs) == len(O.GAMMES)
    assert all(isinstance(t, str) and t for _, t in msgs)
