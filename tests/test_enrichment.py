"""Tests de la boucle d'enrichissement (core/enrichment.py).

Lancer depuis la racine du projet :   python -m pytest tests -v
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import enrichment as EN
from core import optimizer as O
from core import physics as P
from core import surrogate as S

CHEMIN_CSV = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "data", "dataset_semelle.csv")


@pytest.fixture(scope="module")
def df():
    return pd.read_csv(CHEMIN_CSV)


@pytest.fixture(scope="module")
def meta(df):
    return S.entrainer(df)


def test_points_autour_dans_le_voisinage_et_le_domaine(meta):
    ligne = pd.Series({"materiau": "EVA", "e_mm": 15.5, "rho": 120.0, "A_cm2": 30.0})
    pts = EN.points_autour(meta, ligne, n=20, rayon=0.1)
    dom = meta["domaine"]["EVA"]
    for j, p in enumerate(meta["PA"]):
        lo, hi = dom[p]
        assert (pts[:, j] >= lo - 1e-9).all() and (pts[:, j] <= hi + 1e-9).all()
        assert np.abs(pts[:, j] - ligne[p]).max() <= 0.1 * (hi - lo) + 1e-9
    assert pts.shape == (20, 3)


def test_simuler_points_identique_au_modele_physique():
    d = EN.simuler_points("PEBA", [[30.0, 90.0, 30.0]])
    pe = P.simuler(30.0, 90.0, 30.0, "PEBA")
    assert d.loc[0, "F_max_PC"] == pytest.approx(pe["F_max_PC"])
    assert d.loc[0, "origine"] == "enrichissement" and d.loc[0, "materiau"] == "PEBA"


def test_boucle_enrichissement(df, meta):
    """Un tour forcé (seuil 0) : des points sont ajoutés, le modèle retenu est le meilleur tour."""
    g = {"Milieu de gamme": O.GAMMES["Milieu de gamme"]}
    m, d, h = EN.enrichir(df, meta, g, seuil_pct=0.0, max_iter=1, n_points=10, n_departs=2)
    assert list(h["tour"]) == [0, 1]
    assert len(d) == len(df) + 10
    assert (d["origine"] == "enrichissement 1").sum() == 10
    retenu = h[h["retenu"]]
    assert len(retenu) == 1 and retenu["ecart_max_%"].iloc[0] == h["ecart_max_%"].min()
    r = EN.resume(h)
    assert r.loc["Milieu de gamme", "écart max après (%)"] <= r.loc["Milieu de gamme",
                                                                   "écart max avant (%)"]


def test_arret_si_seuil_atteint(df, meta):
    """Seuil très large : aucun point ajouté, un seul tour."""
    g = {"Entrée de gamme": O.GAMMES["Entrée de gamme"]}
    m, d, h = EN.enrichir(df, meta, g, seuil_pct=1e6, n_departs=2)
    assert len(d) == len(df) and list(h["tour"]) == [0] and m is meta
