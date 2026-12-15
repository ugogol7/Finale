"""Tests du schéma et de la fiche de conception (core/fiche.py).

Lancer depuis la racine du projet :   python -m pytest tests -v
"""

import io
import math
import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import fiche as F
from core import optimizer as O
from core import physics as P

CONCEPTION = {"materiau": "EVA", "e_mm": 25.0, "rho": 140.0, "A_cm2": 25.0}


@pytest.fixture(scope="module")
def pe_phys():
    return P.simuler(25.0, 140.0, 25.0, "EVA")


def test_dimensions_talon_surface_conservee():
    L, l = F.dimensions_talon(30.0)
    assert math.pi * (L / 2) * (l / 2) == pytest.approx(3000.0)     # mm2
    assert L / l == pytest.approx(F.RAPPORT_TALON)


def test_schema_a_l_echelle():
    fig = F.schema_semelle(30.0, 25.0, "PEBA")
    cote = fig.data[1]
    assert max(cote.y) - min(cote.y) == pytest.approx(30.0)          # épaisseur e en mm
    assert fig.layout.yaxis.scaleanchor == "x"                       # même échelle x / y


def test_verdicts_et_marges():
    L = [("F_max_PC", "max", 2.0, "F ≤ 2"), ("raideur_N_mm", "min", 60.0, "k ≥ 60"),
         ("eta_E", "min", 0.6, "eta ≥ 0,6")]
    v = F.verdicts({"F_max_PC": 1.95, "raideur_N_mm": 50.0, "eta_E": 0.7}, L).set_index("PE")
    assert v.loc["F_max_PC", "verdict"] == "Conforme" and v.loc["F_max_PC", "proche"]
    assert v.loc["F_max_PC", "marge (%)"] == pytest.approx(2.5)
    assert v.loc["raideur_N_mm", "verdict"] == "Non conforme"
    assert v.loc["raideur_N_mm", "marge (%)"] == pytest.approx(-100 * 10 / 60)
    assert not v.loc["eta_E", "proche"]


def test_fiche_excel(pe_phys):
    L = O.liste_contraintes(O.GAMMES["Entrée de gamme"])
    data = F.fiche_excel(CONCEPTION, pe_phys, pe_phys, L)
    x = pd.read_excel(io.BytesIO(data), sheet_name=None)
    assert set(x) == {"Conception", "PE", "Contraintes", "Hypothèses"}
    pe = x["PE"].set_index("nom technique")
    assert pe.loc["masse_g", "modèle physique"] == pytest.approx(pe_phys["masse_g"])
    assert pe.loc["masse_g", F.COL_PE] == "Masse de la semelle"     # libellé lisible
    assert pe.loc["masse_g", "unité"] == "g"
    assert len(x["Contraintes"]) == len(L)
    assert "PE" not in x["Contraintes"].columns                     # pas de nom technique
    assert x["Conception"]["paramètre"].iloc[3] == "Épaisseur de la semelle"


def test_fiche_pdf(pe_phys):
    L = O.liste_contraintes(O.GAMMES["Entrée de gamme"])
    data = F.fiche_pdf(CONCEPTION, pe_phys, pe_phys, L)
    assert data[:4] == b"%PDF" and len(data) > 2000
