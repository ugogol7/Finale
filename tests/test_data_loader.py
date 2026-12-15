"""Tests du chargement des données (core/data_loader.py).

Lancer depuis la racine du projet :   python -m pytest tests -v
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import data_loader as DL


def _df():
    return pd.DataFrame({
        "materiau": ["EVA", "PEBA", "EVA"],
        "e_mm": [20.0, 30.0, np.nan],
        "F_max_PC": [1.5, 1.8, 1.6],
        "talonnage": [False, True, False],
    })


def test_aller_retour_excel(tmp_path):
    chemin = tmp_path / "essai.xlsx"
    _df().to_excel(chemin, index=False)
    lu = DL.charger_excel(chemin)
    assert lu.shape == (3, 4)
    assert list(lu.columns) == ["materiau", "e_mm", "F_max_PC", "talonnage"]


def test_resume_valeurs_manquantes():
    r = DL.resume(_df()).set_index("colonne")
    assert r.loc["e_mm", "valeurs manquantes"] == 1
    assert r.loc["F_max_PC", "valeurs manquantes"] == 0


def test_colonnes_numeriques_sans_booleens():
    assert DL.colonnes_numeriques(_df()) == ["e_mm", "F_max_PC"]


def test_filtre_materiau():
    df = _df()
    assert DL.materiaux(df) == ["EVA", "PEBA"]
    assert len(DL.filtrer_materiau(df, ["EVA"])) == 2


def test_selection_pa_pe():
    df = _df()
    assert DL.verifier_selection(["e_mm"], ["F_max_PC"], df) == []
    assert DL.verifier_selection(["e_mm"], ["e_mm"], df)          # variable à la fois PA et PE
    assert DL.verifier_selection([], ["F_max_PC"], df)            # pas de PA
    assert DL.verifier_selection(["materiau"], ["F_max_PC"], df)  # colonne non numérique
