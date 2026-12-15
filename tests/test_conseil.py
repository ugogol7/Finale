"""Tests du conseil coureur (core/conseil.py, page 08) et du paramètre m_coureur de physics.simuler.

Lancer depuis la racine du projet :   python -m pytest tests -v
"""

import math
import os
import sys
from functools import lru_cache

import pytest
from streamlit.testing.v1 import AppTest

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)

from core import conseil as K
from core import constants as C
from core import fiche as F
from core import optimizer as O
from core import physics as P

MASSES = [50, 60, 70, 80, 90, 100]
PERF = "Performance et retour d'énergie"
conseil = lru_cache(maxsize=None)(K.recommander)      # évite de recalculer un même profil


# --- physics.simuler : masse du coureur -------------------------------------------
@pytest.mark.parametrize("mat", list(C.MATERIAUX))
def test_defaut_inchange(mat):
    """Sans m_coureur : mêmes résultats qu'avec 70 kg."""
    rho = C.MATERIAUX[mat]["rho_ref"]
    defaut = P.simuler(30.0, rho, 30.0, mat)
    assert defaut == P.simuler(30.0, rho, 30.0, mat, m_coureur=70.0)
    assert defaut == P.simuler(30.0, rho, 30.0, mat, m_eff=C.FRAC_MASSE_EFF * 70.0)
    assert defaut["F_max_PC"] == defaut["F_max_N"] / (70.0 * C.G)


def test_defaut_identique_au_jeu_de_donnees():
    """Le jeu de données (généré en version 2) est retrouvé avec les réglages par défaut."""
    import pandas as pd
    df = pd.read_csv(os.path.join(RACINE, "data", "dataset_semelle.csv"))
    for _, r in df.iloc[::300].iterrows():
        pe = P.simuler(r["e_mm"], r["rho"], r["A_cm2"], r["materiau"])
        for p in ["F_max_N", "F_max_PC", "taux_charge_PC_s", "eps_max", "eta_E", "masse_g",
                  "raideur_N_mm", "cout_rel", "t_contact_ms"]:
            assert pe[p] == pytest.approx(r[p], rel=1e-9)


def test_masse_coureur_cas_analytique():
    """Ressort linéaire sans amortissement ni pesanteur : F_max = v0·√(k·0,07·M), rapportée à M·g."""
    M = 90.0
    k = P.module_young("EVA", 150.0) * 30e-4 / 30e-3
    pe = P.simuler(30.0, 150.0, 30.0, "EVA", zeta=0.0, g=0.0, eps_d=1e6, m_coureur=M)
    F_N = C.V0_REF * math.sqrt(k * 0.07 * M)
    assert pe["F_max_N"] == pytest.approx(F_N, rel=5e-3)
    assert pe["F_max_PC"] == pytest.approx(F_N / (M * C.G), rel=5e-3)


def test_coureur_plus_lourd_ecrase_plus():
    eps = [P.simuler(30.0, 150.0, 30.0, "EVA", m_coureur=m)["eps_max"] for m in MASSES]
    assert eps == sorted(eps)


# --- Tableaux budget et envie ----------------------------------------------------------
def test_budget_vers_gamme():
    assert [C.gamme_du_budget(b) for b in (50, 99, 100, 180, 181, 300)] == \
        ["Entrée de gamme"] * 2 + ["Milieu de gamme"] * 2 + ["Haut de gamme"] * 2


def test_tableaux_coherents_avec_l_optimisation():
    """Mêmes gammes et matériaux que optimizer.GAMMES ; mêmes objectifs que optimizer.OBJECTIFS."""
    assert {g: b["materiaux"] for g, b in C.BUDGETS.items()} == \
        {g: d["materiaux"] for g, d in O.GAMMES.items()}
    for poids in C.ENVIES.values():
        assert set(poids) == set(O.OBJECTIFS)
        assert all(0.0 <= w <= 2.0 for w in poids.values())
    assert C.ENVIES["Polyvalent"] == O.POIDS_DEFAUT


# --- Recommandation ----------------------------------------------------------------------
@pytest.mark.parametrize("envie", list(C.ENVIES))
@pytest.mark.parametrize("budget", [80, 130, 200])
def test_conceptions_respectent_les_contraintes(envie, budget):
    """Chaque conception déclarée conforme est recalculée par le modèle physique avec la masse du
    coureur : contraintes de la gamme respectées, PA dans le domaine du jeu de données."""
    domaine, _ = K.reference_donnees()
    for masse in (55, 90):
        r = conseil(masse, envie, budget)
        assert r["conforme"] and r["materiau"] in C.BUDGETS[r["gamme"]]["materiaux"]
        assert r["tableau"].iloc[0]["materiau"] == r["materiau"]
        contraintes = O.liste_contraintes(O.GAMMES[r["gamme"]])
        for _, l in r["tableau"].iterrows():
            pe = P.simuler(l["e_mm"], l["rho"], l["A_cm2"], l["materiau"], m_coureur=masse)
            viol = O.violations(pe, contraintes, tol_rel=O.TOL_VERIF_PHYSIQUE)
            assert (l["verdict"] == "Conforme") == (not viol), viol
            assert l["verdict"] == "Non conforme" or not pe["talonnage"]
            for p in K.PA:
                lo, hi = domaine[l["materiau"]][p]
                assert lo - 1e-9 <= l[p] <= hi + 1e-9


@pytest.mark.parametrize("envie,budget,mat", [
    ("Polyvalent", 80, "EVA"), ("Polyvalent", 130, "TPU expansé"), (PERF, 200, "PEBA"),
    ("Légèreté", 80, "EVA")])
def test_coureur_plus_lourd_semelle_plus_epaisse_ou_plus_dense(envie, budget, mat):
    """À matériau fixé, épaisseur et densité augmentent avec la masse du coureur."""
    res = [K.optimiser_materiau(mat, m, C.ENVIES[envie], O.GAMMES[C.gamme_du_budget(budget)])
           for m in MASSES]
    for a, b in zip(res, res[1:]):
        assert b["e_mm"] > a["e_mm"] and b["rho"] > a["rho"]


def test_coureur_plus_lourd_amorti_jamais_plus_fin():
    """Envie Amorti : l'épaisseur atteint la borne de 40 mm ; elle ne diminue jamais avec la masse."""
    res = [K.optimiser_materiau("EVA", m, C.ENVIES["Amorti et confort"], O.GAMMES["Entrée de gamme"])
           for m in MASSES]
    for a, b in zip(res, res[1:]):
        assert b["e_mm"] >= a["e_mm"] - 0.05 and b["rho"] >= a["rho"] - 0.5
        assert b["e_mm"] * b["rho"] > 0.999 * a["e_mm"] * a["rho"]
    assert res[-1]["e_mm"] == pytest.approx(C.BORNES_PA["e_mm"][1], abs=0.05)


@pytest.mark.parametrize("envie", list(C.ENVIES))
def test_petit_budget_conseil_sans_peba(envie):
    r = conseil(55, envie, 80)
    assert r["conforme"] and r["materiau"] != "PEBA"
    assert "PEBA" in r["ecartes"] and "PEBA" not in set(r["tableau"]["materiau"])
    assert "PEBA" in r["explication"][0]


def test_envie_amorti_donne_le_pic_de_force_le_plus_bas():
    """L'envie oriente le conseil : Amorti réduit le pic de force, Performance augmente le retour
    d'énergie, à masse et budget égaux."""
    for masse in (50, 70, 90, 100):
        for budget in (80, 130, 200):
            amorti, perf = conseil(masse, "Amorti et confort", budget), conseil(masse, PERF, budget)
            assert amorti["pe"]["F_max_PC"] < perf["pe"]["F_max_PC"]
            assert perf["pe"]["eta_E"] > amorti["pe"]["eta_E"]
            ok = amorti["tableau"][amorti["tableau"]["verdict"] == "Conforme"]
            assert amorti["pe"]["F_max_PC"] == pytest.approx(ok["F_max_PC"].min())


def test_domaine_de_masse():
    lo, hi = K.domaine_masse()
    assert K.energie_impact(hi) == pytest.approx(3.99)
    assert lo < C.PLAGE_MASSE_COUREUR[0] and hi == pytest.approx(79.2, abs=0.1)
    assert K.avertissement_masse(70) is None and "3.99 J" in K.avertissement_masse(90)
    assert conseil(90, "Polyvalent", 130)["avertissements"]
    assert not conseil(70, "Polyvalent", 130)["avertissements"]


def test_aucune_conception_conforme(monkeypatch):
    """Cahier des charges impossible : le résultat est signalé non conforme, pas masqué."""
    dur = {**O.GAMMES["Entrée de gamme"], "masse_g_max": 1.0}
    monkeypatch.setitem(O.GAMMES, "Entrée de gamme", dur)
    r = K.recommander(70, "Polyvalent", 80, n_departs=1)
    assert not r["conforme"] and (r["verdicts"]["verdict"] == "Non conforme").any()
    assert any("pas admissible" in a for a in r["avertissements"])
    assert any("n'est pas conforme" in t for t in r["explication"])


def test_entrees_invalides():
    for args in [(0, "Polyvalent", 100), (float("nan"), "Polyvalent", 100), (70, "Vitesse", 100),
                 (70, "Polyvalent", -1)]:
        with pytest.raises(ValueError):
            K.recommander(*args)


def test_duree_et_libelles():
    """Moins de 10 s avec 3 matériaux ; l'explication n'affiche aucun nom technique."""
    r = K.recommander(70, "Amorti et confort", 200)
    assert r["duree_s"] < 10
    texte = " ".join(r["explication"])
    assert not any(nom in texte for nom in ["F_max_PC", "taux_charge", "eta_E", "masse_g", "cout_rel"])
    assert "épaisseur de la semelle au maximum (40 mm)" in texte      # borne atteinte signalée
    assert set(r["tableau"].columns) <= set(C.LIBELLES)
    assert len(r["verdicts"]) == len(F.verdicts(
        r["tableau"].iloc[0], O.liste_contraintes(O.GAMMES["Haut de gamme"])))


# --- Page -----------------------------------------------------------------------------------
def test_page_conseil():
    """Clic sur le bouton, puis changement de profil : résultat affiché, avertissements présents."""
    at = AppTest.from_file(os.path.join(RACINE, "pages", "08_Conseil_coureur.py"),
                           default_timeout=120).run()
    assert not at.exception
    assert any("avis médical" in w.value or "avis \nmédical" in w.value for w in at.warning)
    at.button[0].click().run()
    assert not at.exception
    assert at.session_state["conseil"]["materiau"] == "TPU expansé"       # 70 kg, polyvalent, 130 €
    assert any("Conforme" in s.value for s in at.success)
    at.slider(key="conseil_masse").set_value(90).run()
    assert any("hors du domaine" in w.value for w in at.warning)
    assert any("Le profil a changé" in i.value for i in at.info)
    at.slider(key="conseil_budget").set_value(80).run()
    at.button[0].click().run()
    assert at.session_state["conseil"]["materiau"] == "EVA"
    assert not at.exception
