"""outils/captures.py : captures d'écran automatiques de l'application pour le manuel.

Lance l'application (streamlit run app.py), la parcourt avec Chromium sans interface (playwright)
et enregistre les captures dans manuel/captures/. Lancer depuis la racine du projet :
    pip install -r requirements-docs.txt
    python -m playwright install chromium
    python outils/captures.py
"""

import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

RACINE = Path(__file__).resolve().parent.parent
DOSSIER = RACINE / "manuel" / "captures"
PORT = 8597
URL = f"http://localhost:{PORT}"


def attendre_fin(page, pause=1.0, max_s=180):
    """Attend que Streamlit ait fini d'exécuter la page (plus d'indicateur « Running »)."""
    time.sleep(pause)
    t0 = time.time()
    while time.time() - t0 < max_s:
        en_cours = page.locator('[data-testid="stStatusWidget"]').filter(has_text="Running")
        if en_cours.count() == 0:
            break
        time.sleep(0.5)
    time.sleep(1.5)          # rendu des graphiques plotly


def capture(page, nom, titre=None, decalage=0):
    """Fait défiler jusqu'au titre (ou en haut de page) et capture la fenêtre visible."""
    if titre:
        loc = page.get_by_role("heading", name=titre).first
        loc.evaluate("e => e.scrollIntoView({block: 'start'})")
        if decalage:
            page.mouse.wheel(0, decalage)
        time.sleep(0.8)
    chemin = DOSSIER / f"{nom}.png"
    if nom.startswith("00_"):
        page.screenshot(path=str(chemin))          # accueil : avec le menu de navigation
    else:                                          # autres : zone principale seulement
        page.screenshot(path=str(chemin), clip={"x": 300, "y": 50, "width": 1200, "height": 900})
    print("capture :", chemin.name)


def _motif(texte):
    """Motif d'expression régulière compatible JavaScript (pas d'échappement « \\ » des espaces,
    refusé par les regex unicode du navigateur)."""
    return r"\s+".join(re.sub(r"([.*+?^${}()|\[\]\\])", r"\\\1", m) for m in texte.split())


def aller(page, lien):
    """Navigation par le menu latéral (même session : st.session_state conservé). Le texte du lien
    contient aussi le nom de l'icône (« functions Modèle physique ») : on compare la fin du texte."""
    page.locator('[data-testid="stSidebarNav"] a').filter(
        has_text=re.compile(_motif(lien) + r"\s*$")).first.click()
    attendre_fin(page, pause=1.5)
    page.mouse.move(700, 400)


def choisir(page, option):
    """Coche la première option de bouton radio portant ce libellé."""
    page.locator('[data-testid="stRadio"] label').filter(
        has_text=re.compile(r"^\s*" + _motif(option) + r"\s*$")).first.click()
    attendre_fin(page, pause=1.0)


def cliquer(page, libelle):
    page.get_by_role("button", name=libelle).first.click()
    attendre_fin(page, pause=1.5)


def lancer_serveur():
    proc = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "app.py",
                             "--server.headless", "true", "--server.port", str(PORT),
                             "--browser.gatherUsageStats", "false"], cwd=RACINE,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(60):
        try:
            if urllib.request.urlopen(f"{URL}/_stcore/health", timeout=2).status == 200:
                return proc
        except OSError:
            time.sleep(1)
    proc.kill()
    raise RuntimeError("Le serveur Streamlit ne démarre pas")


def main():
    DOSSIER.mkdir(parents=True, exist_ok=True)
    proc = lancer_serveur()
    try:
        with sync_playwright() as p:
            nav = p.chromium.launch()
            page = nav.new_page(viewport={"width": 1500, "height": 950}, device_scale_factor=1)
            page.goto(URL)
            attendre_fin(page, pause=3)
            capture(page, "00_accueil")

            aller(page, "Contexte")
            capture(page, "01_contexte_haut")
            capture(page, "01_contexte_pa_pe", "2. Paramètres d'action (PA)")

            aller(page, "Modèle physique")
            capture(page, "02_modele_equations")
            capture(page, "02_modele_sources", "3. Constantes et sources")
            capture(page, "02_modele_sources_suite", "3. Constantes et sources", 650)
            capture(page, "02_modele_application", "4. Application numérique sur la conception de référence")
            capture(page, "02_modele_validation", "5. Cas de validation à valeurs connues")
            capture(page, "02_modele_sensibilite", "6. Sensibilité des optimums aux hypothèses du modèle", 450)
            capture(page, "02_modele_tornado", "Paramètres les plus influents (diagramme tornado)")
            capture(page, "02_modele_sens_commentaire", "Commentaire")
            capture(page, "02_modele_robuste", "Optimisation robuste : contraintes garanties dans les 5 scénarios")

            aller(page, "Données")
            capture(page, "03_donnees_source")
            capture(page, "03_donnees_choix", "4. Choix des paramètres d'action (PA) et d'évaluation (PE)")

            aller(page, "Analyse")
            capture(page, "04_analyse_stats")
            capture(page, "04_analyse_correlation", "2. Matrice de corrélation")
            capture(page, "04_analyse_effet", "3. Effet d'un PA sur un PE")

            aller(page, "Modélisation")
            cliquer(page, "Entraîner")
            capture(page, "05_modelisation_parametres", "2. Paramètres du réseau de neurones")
            capture(page, "05_modelisation_variante", "Variante du métamodèle")
            capture(page, "05_modelisation_apprentissage", "3. Apprentissage")
            capture(page, "05_modelisation_metriques", "4. Performances sur le jeu de test : MLP et régression linéaire")
            capture(page, "05_modelisation_reel_predit", "5. Valeurs réelles et prédites (jeu de test)")
            capture(page, "05_modelisation_commentaire", "6. Commentaire et choix du modèle")
            capture(page, "05_modelisation_variantes", "7. Comparaison : MLP complet, hybride, régression linéaire")
            capture(page, "05_modelisation_kfold", "8. Validation croisée à 5 blocs")
            capture(page, "05_modelisation_residus", "9. Métriques par matériau et résidus")
            capture(page, "05_modelisation_eta", "10. Pourquoi le retour d'énergie était moins bien prédit à matériau fixé")

            aller(page, "Prédiction")
            capture(page, "06_prediction_conception")
            capture(page, "06_prediction_verdict", "4. Verdict par rapport au cahier des charges")
            capture(page, "06_prediction_comparaison", "5. Comparaison avec le modèle physique")
            capture(page, "06_prediction_fiche", "6. Schéma à l'échelle et fiche de conception")

            aller(page, "Optimisation")
            capture(page, "07_optimisation_cahier", "2. Cahier des charges")
            capture(page, "07_optimisation_objectifs", "3. Objectifs et pondérations")
            cliquer(page, "Lancer l'optimisation")
            capture(page, "07_optimisation_resultats", "4. Optimum de chaque matériau")
            capture(page, "07_optimisation_verification", "5. Vérification, schéma et fiche de conception")
            choisir(page, "Robuste")
            cliquer(page, "Lancer l'optimisation")
            capture(page, "07_optimisation_robuste", "4. Optimum de chaque matériau")
            capture(page, "07_optimisation_robuste_verif", "5. Vérification, schéma et fiche de conception", 550)
            cliquer(page, "Calculer le front de Pareto")
            capture(page, "07_optimisation_pareto", "6. Front de Pareto entre deux objectifs", 250)
            capture(page, "07_optimisation_pareto_choix", "Choix du compromis par l'ingénieur et vérification")
            capture(page, "07_optimisation_gammes", "7. Les trois gammes côte à côte et coût de la robustesse", 150)
            capture(page, "07_optimisation_cout_robustesse", "Coût de la robustesse")
            cliquer(page, "Lancer l'enrichissement")
            capture(page, "07_optimisation_enrichissement", "8. Enrichissement du métamodèle autour des optimums")

            aller(page, "Conseil coureur")
            capture(page, "08_conseil_profil")
            cliquer(page, "Obtenir le conseil")
            capture(page, "08_conseil_resultat", "2. Semelle conseillée")
            capture(page, "08_conseil_comparaison", "3. Pourquoi ce matériau")
            capture(page, "08_conseil_hypotheses", "5. Méthode et hypothèses")
            curseur = page.get_by_role("slider").first          # masse : 70 -> 90 kg
            curseur.focus()
            for _ in range(20):
                page.keyboard.press("ArrowRight")
            attendre_fin(page, pause=1.5)
            page.locator('[data-testid="stMain"]').evaluate("e => e.scrollTo(0, 0)")
            time.sleep(0.8)
            capture(page, "08_conseil_alerte_masse")

            aller(page, "Accueil")
            capture(page, "00_accueil_parcours")
            nav.close()
    finally:
        proc.kill()


if __name__ == "__main__":
    main()
