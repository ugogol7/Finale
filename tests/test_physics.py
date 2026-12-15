"""Tests de validation du modèle physique (core/physics.py).

Lancer depuis la racine du projet :   python -m pytest tests -v
"""

import math
import os
import sys

import pytest

# Rend le dossier racine du projet importable (core/...)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import constants as C
from core import physics as P

# Cas de référence pour les tests analytiques
E_MM, RHO, A_CM2, MAT = 30.0, 150.0, 30.0, "EVA"
M_EFF, V0 = 5.0, 1.0
EPS_D_LIN = 1.0e6      # densification rejetée à l'infini : la loi devient linéaire


def _k_lin():
    E = P.module_young(MAT, RHO)
    return E * (A_CM2 * 1e-4) / (E_MM * 1e-3)


def test_cas_lineaire_non_amorti_force_max():
    """Ressort linéaire sans amortissement ni pesanteur : F_max = v0 * sqrt(k * m)."""
    k = _k_lin()
    pe = P.simuler(E_MM, RHO, A_CM2, MAT, v0=V0, m_eff=M_EFF, zeta=0.0, g=0.0, eps_d=EPS_D_LIN)
    attendu = V0 * math.sqrt(k * M_EFF)
    assert pe["F_max_N"] == pytest.approx(attendu, rel=5e-3)


def test_cas_lineaire_non_amorti_ecrasement():
    """x_max = v0 * sqrt(m / k)  donc  eps_max = x_max / e."""
    k = _k_lin()
    pe = P.simuler(E_MM, RHO, A_CM2, MAT, v0=V0, m_eff=M_EFF, zeta=0.0, g=0.0, eps_d=EPS_D_LIN)
    attendu = V0 * math.sqrt(M_EFF / k) / (E_MM * 1e-3)
    assert pe["eps_max"] == pytest.approx(attendu, rel=5e-3)


def test_cas_statique_pose_brutale():
    """Masse lâchée sans vitesse sur un ressort linéaire : F_max = 2 * m * g."""
    pe = P.simuler(E_MM, RHO, A_CM2, MAT, v0=0.0, m_eff=M_EFF, zeta=0.0, eps_d=EPS_D_LIN)
    assert pe["F_max_N"] == pytest.approx(2 * M_EFF * C.G, rel=5e-3)


def test_conservation_energie_sans_amortissement():
    """Sans amortissement, tout le travail est restitué (même avec la densification)."""
    for mat, d in C.MATERIAUX.items():
        pe = P.simuler(30.0, d["rho_ref"], 30.0, mat, zeta=0.0)
        assert pe["eta_E"] == pytest.approx(1.0, abs=5e-3)


@pytest.mark.parametrize("mat", list(C.MATERIAUX))
def test_calibration_retour_energie(mat):
    """Avec le zeta calibré, le retour d'énergie de la config de référence vaut la cible."""
    d = C.MATERIAUX[mat]
    pe = P.simuler(C.CONFIG_REF["e_mm"], d["rho_ref"], C.CONFIG_REF["A_cm2"], mat)
    assert pe["eta_E"] == pytest.approx(d["eta_cible"], abs=0.01)


def test_tendance_epaisseur():
    """Une semelle plus épaisse écrase moins (déformation plus faible)."""
    mince = P.simuler(15.0, 150.0, 30.0, "EVA")
    epaisse = P.simuler(40.0, 150.0, 30.0, "EVA")
    assert epaisse["eps_max"] < mince["eps_max"]


def test_tendance_densite():
    """Une mousse plus dense est plus raide, plus lourde et écrase moins."""
    legere = P.simuler(30.0, 100.0, 30.0, "EVA")
    dense = P.simuler(30.0, 220.0, 30.0, "EVA")
    assert dense["raideur_N_mm"] > legere["raideur_N_mm"]
    assert dense["masse_g"] > legere["masse_g"]
    assert dense["eps_max"] < legere["eps_max"]


def test_talonnage_detecte():
    """Une semelle fine et molle talonne (eps_max au-dessus de la limite)."""
    pe = P.simuler(15.0, 80.0, 20.0, "EVA")
    assert pe["talonnage"] is True


def test_masse_et_cout():
    """masse = rho * e * A ; coût = masse * indice de prix du matériau."""
    pe = P.simuler(30.0, 150.0, 30.0, "PEBA")
    assert pe["masse_g"] == pytest.approx(150.0 * 0.030 * 30e-4 * 1000.0)
    assert pe["cout_rel"] == pytest.approx(pe["masse_g"] * C.MATERIAUX["PEBA"]["prix_rel"])
