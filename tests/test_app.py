"""Test de l'application complète : le routeur app.py ouvre chaque page sans exception.

Lancer depuis la racine du projet :   python -m pytest tests -v
"""

import os

import pytest
from streamlit.testing.v1 import AppTest

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAGES = ["00_Accueil", "01_Contexte", "02_Modele_physique", "03_Donnees", "04_Analyse",
         "05_Modelisation", "06_Prediction", "07_Optimisation", "08_Conseil_coureur"]


@pytest.fixture(scope="module")
def app():
    return AppTest.from_file(os.path.join(RACINE, "app.py"), default_timeout=600).run()


def test_accueil(app):
    assert not app.exception
    assert app.title[0].value.startswith("Optimisation d'une semelle")


@pytest.mark.parametrize("page", PAGES)
def test_chaque_page_s_ouvre(app, page):
    app.switch_page(f"pages/{page}.py").run()
    assert not app.exception, [e.value for e in app.exception]
    assert "Accueil" in app.session_state["visites"]
