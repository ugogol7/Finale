"""Tests des fonctions d'analyse (core/analysis.py) sur des données à réponse connue.

Lancer depuis la racine du projet :   python -m pytest tests -v
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import analysis as AN

X = np.linspace(0.0, 10.0, 51)


def test_statistiques():
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [10.0, 10.0, 10.0, 10.0]})
    s = AN.statistiques(df, ["a", "b"])
    assert s.loc["a", "moyenne"] == pytest.approx(2.5)
    assert s.loc["a", "médiane"] == pytest.approx(2.5)
    assert s.loc["a", "min"] == 1.0 and s.loc["a", "max"] == 4.0
    assert s.loc["b", "écart-type"] == pytest.approx(0.0)
    assert s.loc["a", "effectif"] == 4


def test_matrice_correlation():
    df = pd.DataFrame({"x": X, "y": 2 * X + 1, "z": -X**3})
    c = AN.matrice_correlation(df, ["x", "y", "z"])
    assert c.shape == (3, 3)
    assert c.loc["x", "y"] == pytest.approx(1.0)
    assert np.allclose(np.diag(c), 1.0)
    # Spearman : liaison monotone décroissante parfaite, même si elle n'est pas linéaire
    s = AN.matrice_correlation(df, ["x", "z"], "spearman")
    assert s.loc["x", "z"] == pytest.approx(-1.0)
    assert c.loc["x", "z"] > -1.0 + 1e-3


def test_ajuster_tendance_retrouve_les_coefficients():
    coefs, r2 = AN.ajuster_tendance(X, 3 * X - 2, 1)
    assert coefs == pytest.approx([3.0, -2.0])
    assert r2 == pytest.approx(1.0)
    coefs, r2 = AN.ajuster_tendance(X, 0.5 * X**2 - X + 4, 2)
    assert coefs == pytest.approx([0.5, -1.0, 4.0])
    assert r2 == pytest.approx(1.0)


def test_ajuster_tendance_ignore_les_valeurs_manquantes():
    y = 3 * X - 2
    y[5] = np.nan
    coefs, _ = AN.ajuster_tendance(X, y, 1)
    assert coefs == pytest.approx([3.0, -2.0])


def test_courbe_tendance():
    xs, ys = AN.courbe_tendance(X, [2.0, 1.0], n_points=11)
    assert xs[0] == 0.0 and xs[-1] == 10.0 and len(xs) == 11
    assert ys == pytest.approx(2 * xs + 1)


def test_interpreter_lineaire_positif():
    e = AN.interpreter_effet(X, 2 * X + 1)
    assert (e["sens"], e["forme"], e["dispersion"]) == ("positif", "linéaire", "faible")


def test_interpreter_courbe_negatif():
    e = AN.interpreter_effet(X, 1.0 / (1.0 + X))
    assert (e["sens"], e["forme"]) == ("négatif", "courbe")


def test_interpreter_bruit():
    rng = np.random.default_rng(0)
    x = rng.uniform(0.0, 10.0, 2000)
    e = AN.interpreter_effet(x, rng.normal(size=x.size))
    assert e["sens"] == "nul" and e["dispersion"] == "forte"


def test_interpreter_effet_en_u():
    """Effet non monotone : Spearman ~ 0 mais relation courbe nette."""
    e = AN.interpreter_effet(X, (X - 5.0) ** 2)
    assert (e["sens"], e["forme"], e["dispersion"]) == ("nul", "courbe", "faible")
    t = AN.texte_interpretation("A_cm2", "F_max_PC", e)
    assert "non monotone" in t


def test_texte_interpretation():
    t = AN.texte_interpretation("e_mm", "eps_max", AN.interpreter_effet(X, -X))
    assert "diminue" in t and "e_mm" in t and "eps_max" in t
