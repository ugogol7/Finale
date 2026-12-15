"""Tests du profil facultatif (allure, pointure), du mode robuste du conseil, de la fiche, de l'accueil
en trois étapes et du menu en deux sections.

Lancer depuis la racine du projet :   python -m pytest tests -v
"""

import io
import os
import sys
import tomllib
from functools import lru_cache

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)

from core import conseil as K
from core import constants as C
from core import fiche as F
from core import optimizer as O
from core import physics as P
from core import robust as R

MASSES = [50, 60, 70, 80, 90, 100]
PERF = "Performance et retour d'énergie"
conseil = lru_cache(maxsize=None)(K.recommander)


# --- Correspondances allure -> v0 et pointure -> surface -------------------------------
def test_allure_vers_vitesse_d_impact():
    assert C.v0_depuis_allure(None) == C.V0_REF == 1.2
    # 5:00 min/km = 3,333 m/s ; 0,27 x 3,333 - 0,02 = 0,88 m/s (calcul à la main)
    assert C.v0_depuis_allure(5.0) == pytest.approx(0.88)
    v = [C.v0_depuis_allure(a) for a in (3.5, 4, 5, 6, 8)]
    assert v == sorted(v, reverse=True) and v[-1] > 0          # plus lent = impact plus faible
    assert C.texte_allure(5.25) == "5:15 min/km"


def test_pointure_vers_surface():
    assert C.surface_depuis_pointure(None) is None
    assert C.longueur_pied_cm(42) == pytest.approx(26.67, abs=0.01)
    assert C.surface_depuis_pointure(43) == pytest.approx(35.0)
    A = [C.surface_depuis_pointure(p) for p in range(C.PLAGE_POINTURE[0], C.PLAGE_POINTURE[1] + 1)]
    assert A == sorted(A)
    assert C.BORNES_PA["A_cm2"][0] <= A[0] and A[-1] <= C.BORNES_PA["A_cm2"][1]


def test_hypotheses_marquees_a_justifier():
    assert all(statut == "à justifier" and len(j) > 20 for _, statut, j in C.HYPOTHESES_PROFIL)
    texte = " ".join(h for h, _, _ in C.HYPOTHESES_PROFIL)
    assert "Allure" in texte and "Pointure" in texte


# --- Profil non renseigné : résultats d'origine --------------------------------------------
@pytest.mark.parametrize("profil,mat,dims,pic", [
    ((55, "Amorti et confort", 80), "EVA", (39.99, 176.27, 20.02), 1.07),
    ((70, PERF, 200), "PEBA", (34.08, 93.94, 20.02), 1.80),
    ((70, "Polyvalent", 130), "TPU expansé", (26.20, 178.16, 20.02), 1.80),
    ((90, "Polyvalent", 130), "TPU expansé", (28.32, 187.62, 20.02), 1.80)])
def test_profil_par_defaut_inchange(profil, mat, dims, pic):
    """Valeurs relevées avant l'ajout de l'allure et de la pointure."""
    r = conseil(*profil)
    assert r["materiau"] == mat and r["v0"] == C.V0_REF
    assert [r["conception"][p] for p in K.PA] == pytest.approx(dims, rel=2e-3)
    assert r["pe"]["F_max_PC"] == pytest.approx(pic, abs=0.01)


# --- Allure et pointure renseignées ---------------------------------------------------------
@pytest.mark.parametrize("allure,pointure,budget", [(4.25, 42, 220), (5.0, 45, 150), (6.5, 38, 80)])
def test_surface_fixee_et_contraintes_respectees(allure, pointure, budget):
    """Surface imposée par la pointure pour chaque matériau ; limites recalculées par le modèle
    physique avec la masse et la vitesse d'impact du profil."""
    r = conseil(70, "Polyvalent", budget, allure=allure, pointure=pointure)
    A, v0 = C.surface_depuis_pointure(pointure), C.v0_depuis_allure(allure)
    assert r["tableau"]["A_cm2"].tolist() == pytest.approx([A] * len(r["tableau"]))
    domaine, _ = K.reference_donnees()
    contraintes = O.liste_contraintes(O.GAMMES[r["gamme"]])
    for _, l in r["tableau"].iterrows():
        pe = P.simuler(l["e_mm"], l["rho"], l["A_cm2"], l["materiau"], v0=v0, m_coureur=70)
        assert (l["verdict"] == "Conforme") == \
            (not O.violations(pe, contraintes, tol_rel=O.TOL_VERIF_PHYSIQUE))
        for p in ("e_mm", "rho"):
            lo, hi = domaine[l["materiau"]][p]
            assert lo - 1e-9 <= l[p] <= hi + 1e-9
    assert r["conforme"]
    assert not any("surface d'appui" in t and "Bornes" in t for t in r["explication"])


@pytest.mark.parametrize("mat,gamme,pointure", [
    ("EVA", "Entrée de gamme", 37), ("EVA", "Milieu de gamme", 42), ("TPU expansé", "Milieu de gamme", 42),
    ("PEBA", "Haut de gamme", 38)])
def test_plus_lourd_plus_epais_ou_plus_dense_a_pointure_fixee(mat, gamme, pointure):
    """Allure non renseignée (v0 = 1,2 m/s) : épaisseur et densité ne diminuent jamais, et l'une des
    deux au moins augmente."""
    A = C.surface_depuis_pointure(pointure)
    res = [K.optimiser_materiau(mat, m, C.ENVIES["Polyvalent"], O.GAMMES[gamme], A_cm2=A)
           for m in MASSES]
    assert all(r["conforme"] for r in res[:4])
    for a, b in zip(res[:4], res[1:4]):
        assert b["e_mm"] >= a["e_mm"] - 0.05 and b["rho"] >= a["rho"] - 0.5
        assert b["e_mm"] > a["e_mm"] + 0.05 or b["rho"] > a["rho"] + 0.5


def test_avertissements_de_domaine():
    assert K.avertissements_profil(70) == [] and K.avertissements_profil(70, 5.0) == []
    assert any("Allure hors du domaine" in a for a in K.avertissements_profil(70, 6.75))
    assert any("Masse hors du domaine" in a for a in K.avertissements_profil(90, 3.5))
    assert K.avertissements_profil(90, 5.0) == []             # impact plus faible : 90 kg dans le domaine


def test_allure_deux_niveaux():
    """Jusqu'à 5:15 : rien ; de 5:30 à 6:30 : note seule, badge inchangé ; au-delà : Extrapolé."""
    for allure, note, extrapole in [(None, False, False), (5.25, False, False), (5.5, True, False),
                                    (6.5, True, False), (6.75, False, True), (8.0, False, True)]:
        assert bool(K.note_allure(allure)) == note
        assert bool(K.avertissement_allure(allure)) == extrapole
    r = conseil(70, "Polyvalent", 130, allure=5.5, pointure=42)
    assert r["note_allure"] and r["confiance"][0] != "Extrapolé" and not r["avertissements"]
    assert r["note_allure"] in K.hypotheses_profil(r)
    r = conseil(70, "Polyvalent", 130, allure=7.0, pointure=42)
    assert r["note_allure"] is None and r["confiance"][0] == "Extrapolé"


def test_profil_hors_plage_refuse():
    for k in ({"allure": 2.0}, {"allure": 12.0}, {"pointure": 30}, {"pointure": 55}):
        with pytest.raises(ValueError):
            K.recommander(70, "Polyvalent", 130, **k)


# --- Confiance, comparatif, mode robuste ---------------------------------------------------------
def test_niveaux_de_confiance():
    loin, proche = pd.DataFrame({"proche": [False, False]}), pd.DataFrame({"proche": [True, False]})
    assert [K.confiance(True, False, loin)[0], K.confiance(True, False, proche)[0],
            K.confiance(True, True, proche)[0], K.confiance(False, True, loin)[0]] == list(K.NIVEAUX)
    assert conseil(70, "Polyvalent", 130)["confiance"][0] == "Proche d'une limite"
    assert conseil(90, "Polyvalent", 130)["confiance"][0] == "Extrapolé"


def test_comparatif_des_trois_materiaux():
    r = conseil(70, "Polyvalent", 130, comparer=True)
    comp = r["comparatif"].set_index("materiau")
    assert set(comp.index) == set(C.MATERIAUX)
    assert comp.loc["PEBA", "statut_conseil"] == "Hors budget"
    assert (comp["statut_conseil"] == "Conseillé").sum() == 1
    assert comp.index[0] == r["materiau"] == conseil(70, "Polyvalent", 130)["materiau"]


@pytest.mark.parametrize("k", [{}, {"allure": 4.25, "pointure": 42}])
def test_mode_robuste(k):
    """La conception robuste respecte les limites dans tous les scénarios de robust.py, dont E - 30 % ;
    la conception nominale, non."""
    nominal, rob = conseil(70, PERF, 220, **k), conseil(70, PERF, 220, robuste=True, **k)
    g = O.GAMMES["Haut de gamme"]
    tab = R.verifier_scenarios(rob["conception"], g, v0=rob["v0"], m_coureur=70)
    assert rob["conforme"] and rob["robuste"] and rob["tient_souple"] and tab["respecte"].all()
    assert not nominal["tient_souple"]
    assert rob["pe"]["F_max_PC"] < nominal["pe"]["F_max_PC"]


def test_robuste_impossible_signale(monkeypatch):
    """Sans conception robuste : conception nominale affichée, avec un avertissement."""
    g = {**O.GAMMES["Entrée de gamme"], "raideur_min": 60.0, "raideur_max": 65.0}
    monkeypatch.setitem(O.GAMMES, "Entrée de gamme", g)
    r = K.recommander(70, "Polyvalent", 80, n_departs=1, robuste=True)
    assert r["conforme"] and not r["robuste"]
    assert any("plus souple" in a for a in r["avertissements"])


def test_scenarios_par_defaut_inchanges():
    """Sans profil, robust.verifier_scenarios donne le coureur de référence."""
    ligne = {"materiau": "EVA", "e_mm": 25.0, "rho": 120.0, "A_cm2": 25.0}
    tab = R.verifier_scenarios(ligne, O.GAMMES["Entrée de gamme"])
    assert tab.iloc[0]["F_max_PC"] == P.simuler(25.0, 120.0, 25.0, "EVA")["F_max_PC"]


# --- Textes et fiche -----------------------------------------------------------------------------------
def test_resume_sans_jargon():
    r = conseil(70, "Polyvalent", 130)
    texte = " ".join(p for _, p in r["resume"]) + " ".join(K.DESCRIPTIONS.values())
    assert [t for t, _ in r["resume"]] == ["Toucher", "Amorti", "Retour d'énergie", "Masse"]
    for mot in ("SLSQP", "métamodèle", "eta_E", "F_max", "pondéré", "Gibson", "N/mm"):
        assert mot not in texte


def test_fiche_du_conseil():
    r = conseil(70, PERF, 220, allure=4.25, pointure=42)
    assert K.fiche(r, "pdf").startswith(b"%PDF")
    feuilles = pd.read_excel(io.BytesIO(K.fiche(r, "excel")), sheet_name=None)
    assert "42" in feuilles["Conception"]["valeur"].astype(str).tolist()
    hyp = " ".join(feuilles["Hypothèses"]["hypothèse"])
    assert "pas un avis médical" in hyp and "vitesse d'impact 1.04 m/s" in hyp


# --- Style --------------------------------------------------------------------------------------------------
def test_theme_et_palette():
    with open(os.path.join(RACINE, ".streamlit", "config.toml"), "rb") as f:
        theme = tomllib.load(f)["theme"]
    assert theme["chartCategoricalColors"][:3] == [F.COULEURS[m] for m in C.MATERIAUX]


# --- Pages ---------------------------------------------------------------------------------------------------
def test_accueil_trois_etapes_puis_resultat():
    at = AppTest.from_file(os.path.join(RACINE, "app.py"), default_timeout=300).run()
    assert not at.exception and at.header[0].value == "Trouve ta semelle"
    at.slider(key="p_masse").set_value(62).run()
    at.selectbox(key="p_pointure").set_value(39).run()
    at.button(key="p_suite").click().run()
    at.radio(key="p_envie").set_value("Amorti et confort").run()
    at.button(key="p_suite").click().run()
    at.slider(key="p_budget").set_value(90).run()
    at.button(key="p_suite").click().run()
    assert not at.exception, [e.value for e in at.exception]
    attendu = conseil(62, "Amorti et confort", 90, pointure=39)
    assert at.session_state["parcours"]["masse"] == 62           # réponses gardées entre les étapes
    assert any(attendu["materiau"] in h.proto.body for h in at.get("html"))
    assert any("avis médical" in c.value for c in at.caption)
    at.toggle(key="p_robuste").set_value(True).run()
    assert not at.exception
    at.button(key="p_modifier").click().run()
    assert at.slider(key="p_masse").value == 62 and at.selectbox(key="p_pointure").value == 39


def test_allure_lente_signalee_sur_la_page():
    at = AppTest.from_file(os.path.join(RACINE, "pages", "00_Accueil.py"), default_timeout=300).run()
    at.selectbox(key="p_allure").set_value(7.0).run()
    assert any("Ton profil sort un peu du domaine" in i.value for i in at.info)
    at.selectbox(key="p_pointure").set_value(42).run()
    for _ in range(3):
        at.button(key="p_suite").click().run()
    assert not at.exception
    assert any("Allure hors du domaine" in w.value for w in at.warning)
    assert any("fixée par ta pointure" in c.value for c in at.caption)
