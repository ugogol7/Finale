"""Tests des libellés d'affichage (core/constants.py : LIBELLES, libelle, unite, renommer_colonnes).

Les noms techniques restent dans les données ; les libellés ne servent qu'à l'affichage.
Lancer depuis la racine du projet :   python -m pytest tests -v
"""

import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import constants as C
from core import data_loader as DL
from core import dataset as D
from core import optimizer as O
from core import sensitivity as SE
from core import surrogate as S


@pytest.fixture(scope="module")
def petit_jeu():
    return D.generer_dataset(n_par_materiau=4, seed=1)


def test_libelle_pour_chaque_colonne_du_jeu(petit_jeu):
    """Chaque colonne du jeu de données a un libellé explicite, différent du nom technique."""
    for col in petit_jeu.columns:
        assert col in C.LIBELLES, f"colonne sans libellé : {col}"
        assert C.libelle(col) != col
    for col in list(S.PA_DEFAUT) + list(S.PE_DEFAUT) + list(SE.PE_SUIVIS) + list(O.OBJECTIFS):
        assert col in C.LIBELLES


def test_libelles_avec_unite():
    assert C.libelle("e_mm") == "Épaisseur de la semelle (mm)"
    assert C.libelle("rho") == "Densité de la mousse (kg/m³)"
    assert C.libelle("F_max_PC") == "Pic de force (× poids du corps)"
    assert C.libelle("cout_rel") == "Coût relatif (g équivalent EVA)"
    # chaque libellé d'une grandeur numérique se termine par une unité entre parenthèses
    for nom in ["e_mm", "rho", "A_cm2", "F_max_N", "F_max_PC", "taux_charge_PC_s", "eps_max",
                "eta_E", "masse_g", "raideur_N_mm", "cout_rel", "t_contact_ms"]:
        assert C.libelle(nom).endswith(")")


def test_libelle_sans_unite_et_unite():
    assert C.libelle("eta_E", avec_unite=False) == "Retour d'énergie"
    assert C.libelle("talonnage", avec_unite=False) == "Talonnage"
    assert C.unite("A_cm2") == "cm²"
    assert C.unite("taux_charge_PC_s") == "× poids du corps / s"
    assert C.unite("eps_max") == "" and C.unite("talonnage") == "" and C.unite("materiau") == ""


def test_noms_inconnus_et_variations():
    assert C.libelle("colonne_inconnue") == "colonne_inconnue"
    assert C.libelle(3) == 3
    assert C.libelle("var_F_max_PC_%") == "Variation : pic de force (%)"


def test_renommer_sans_modifier_l_original(petit_jeu):
    original = petit_jeu.copy()
    aff = C.renommer_colonnes(petit_jeu)
    assert list(aff.columns) == [C.libelle(c) for c in petit_jeu.columns]
    assert list(petit_jeu.columns) == list(original.columns)         # noms techniques conservés
    pd.testing.assert_frame_equal(petit_jeu, original)               # données inchangées
    assert (aff.to_numpy() == petit_jeu.to_numpy()).all()            # mêmes valeurs affichées
    aff.loc[aff.index[0], C.libelle("e_mm")] = -1.0                 # la copie est indépendante
    pd.testing.assert_frame_equal(petit_jeu, original)


def test_renommer_index():
    t = pd.DataFrame({"R2": [0.9, 0.8]}, index=pd.Index(["eta_E", "masse_g"], name="PE"))
    aff = C.renommer_colonnes(t, index=True)
    assert list(aff.index) == [C.libelle("eta_E"), C.libelle("masse_g")]
    assert list(t.index) == ["eta_E", "masse_g"]
    assert C.libelles_dict({"eta_E": "{:.3f}"}) == {C.libelle("eta_E"): "{:.3f}"}


def test_excel_garde_les_noms_techniques(petit_jeu, tmp_path):
    """Export et import Excel : les colonnes restent les noms techniques."""
    chemin_xlsx, _ = D.sauvegarder(petit_jeu, tmp_path)
    relu = DL.charger_excel(chemin_xlsx)
    assert list(relu.columns) == list(petit_jeu.columns)
    assert set(S.PA_DEFAUT) <= set(relu.columns) and "F_max_PC" in relu.columns


def test_contraintes_lisibles():
    """Les libellés des contraintes n'affichent plus de nom technique."""
    for g in O.GAMMES.values():
        for pe, _, _, lib in O.liste_contraintes(g):
            assert pe not in lib
    assert O.libelle_contrainte("F_max_PC", "max", 1.8) == "Pic de force ≤ 1.8 × poids du corps"
    assert O.libelle_contrainte("eta_E", "min", 0.7) == "Retour d'énergie ≥ 0.7"
