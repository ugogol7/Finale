"""Tests de la génération du jeu de données (core/dataset.py).

Lancer depuis la racine du projet :   python -m pytest tests -v
"""

import os
import sys

import pandas as pd
import pytest

# Rend le dossier racine du projet importable (core/...)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import constants as C
from core import dataset as D

N = 20
PA = ["materiau", "e_mm", "rho", "A_cm2"]


@pytest.fixture(scope="module")
def df():
    return D.generer_dataset(n_par_materiau=N, seed=42)


def test_forme(df):
    """n lignes par matériau, colonnes = PA + PE de physics.simuler."""
    pe = list(D.P.simuler(30.0, 150.0, 30.0, "EVA").keys())
    assert df.shape == (N * len(C.MATERIAUX), len(PA) + len(pe))
    assert list(df.columns) == PA + pe
    assert (df["materiau"].value_counts() == N).all()
    assert set(df["materiau"]) == set(C.MATERIAUX)


def test_pas_de_valeurs_manquantes(df):
    assert not df.isna().any().any()


def test_bornes_respectees(df):
    """Les PA tirés restent dans le domaine de conception."""
    e_min, e_max = C.BORNES_PA["e_mm"]
    A_min, A_max = C.BORNES_PA["A_cm2"]
    assert df["e_mm"].between(e_min, e_max).all()
    assert df["A_cm2"].between(A_min, A_max).all()
    for nom, mat in C.MATERIAUX.items():
        rho = df.loc[df["materiau"] == nom, "rho"]
        assert rho.between(mat["rho_min"], mat["rho_max"]).all()


def test_reproductibilite(df):
    """Même seed : même tableau ; seed différente : tirages différents."""
    pd.testing.assert_frame_equal(df, D.generer_dataset(n_par_materiau=N, seed=42))
    autre = D.generer_dataset(n_par_materiau=N, seed=7)
    assert not df["e_mm"].equals(autre["e_mm"])
