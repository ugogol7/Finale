"""outils/generer_manuel.py : génère manuel/Manuel_utilisation.pdf (reportlab).

Prérequis : manuel/captures/*.png (outils/captures.py) ; les chiffres sont recalculés par
outils/chiffres.py (exécution réelle du code). Lancer depuis la racine du projet :
    python outils/generer_manuel.py
"""

import re
import sys
from datetime import date
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, Frame, Image, KeepTogether, PageBreak,
                                PageTemplate, Paragraph, Spacer, Table, TableStyle)
from reportlab.platypus.tableofcontents import TableOfContents

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))
sys.path.insert(0, str(RACINE / "outils"))

from chiffres import URL_APP, charger_ou_calculer   # noqa: E402
from core import constants as C            # noqa: E402
from core import optimizer as O            # noqa: E402

CAPTURES = RACINE / "manuel" / "captures"
SORTIE = RACINE / "manuel" / "Manuel_utilisation.pdf"


# ---------------------------------------------------------------------------
# Polices et styles
# ---------------------------------------------------------------------------
def _polices():
    """Arial (symboles ≤ ≥ √ →) si disponible, sinon Helvetica."""
    dossiers = [Path("C:/Windows/Fonts"), Path("/usr/share/fonts/truetype/dejavu")]
    jeux = [("arial.ttf", "arialbd.ttf", "ariali.ttf"),
            ("DejaVuSans.ttf", "DejaVuSans-Bold.ttf", "DejaVuSans-Oblique.ttf")]
    for d in dossiers:
        for n, b, i in jeux:
            if (d / n).exists() and (d / b).exists() and (d / i).exists():
                pdfmetrics.registerFont(TTFont("Txt", str(d / n)))
                pdfmetrics.registerFont(TTFont("Txt-B", str(d / b)))
                pdfmetrics.registerFont(TTFont("Txt-I", str(d / i)))
                pdfmetrics.registerFontFamily("Txt", normal="Txt", bold="Txt-B", italic="Txt-I",
                                              boldItalic="Txt-B")
                return "Txt", "Txt-B"
    return "Helvetica", "Helvetica-Bold"


POL, POL_B = _polices()
BLEU = colors.HexColor("#1f4e79")
GRIS = colors.HexColor("#f2f2f2")
ss = getSampleStyleSheet()
ST = {
    "titre": ParagraphStyle("titre", fontName=POL_B, fontSize=24, leading=30, alignment=TA_CENTER,
                            textColor=BLEU, spaceAfter=12),
    "sous": ParagraphStyle("sous", fontName=POL, fontSize=13, leading=18, alignment=TA_CENTER,
                           spaceAfter=6),
    "H1": ParagraphStyle("H1", fontName=POL_B, fontSize=16, leading=20, textColor=BLEU,
                         spaceBefore=6, spaceAfter=10),
    "H2": ParagraphStyle("H2", fontName=POL_B, fontSize=12.5, leading=16, textColor=BLEU,
                         spaceBefore=10, spaceAfter=5, keepWithNext=1),
    "H3": ParagraphStyle("H3", fontName=POL_B, fontSize=10.5, leading=14, spaceBefore=6,
                         spaceAfter=3, keepWithNext=1),
    "p": ParagraphStyle("p", fontName=POL, fontSize=10, leading=14, spaceAfter=5),
    "li": ParagraphStyle("li", fontName=POL, fontSize=10, leading=14, leftIndent=14,
                         bulletIndent=4, spaceAfter=2),
    "leg": ParagraphStyle("leg", fontName="Txt-I" if POL == "Txt" else "Helvetica-Oblique",
                          fontSize=9, leading=12, alignment=TA_CENTER, textColor=colors.grey,
                          spaceAfter=10),
    "cell": ParagraphStyle("cell", fontName=POL, fontSize=8.5, leading=10.5),
    "cellb": ParagraphStyle("cellb", fontName=POL_B, fontSize=8.5, leading=10.5),
    "note": ParagraphStyle("note", fontName=POL, fontSize=9.5, leading=13, backColor=GRIS,
                           borderPadding=6, spaceBefore=4, spaceAfter=8),
    "toc1": ParagraphStyle("toc1", fontName=POL_B, fontSize=11, leading=16, leftIndent=10),
    "toc2": ParagraphStyle("toc2", fontName=POL, fontSize=10, leading=13, leftIndent=28),
}


# ---------------------------------------------------------------------------
# Aides de mise en forme
# ---------------------------------------------------------------------------
def fr(x, nd=2):
    """Nombre au format français (virgule décimale)."""
    if isinstance(x, bool):
        return "oui" if x else "non"
    if x is None:
        return "—"
    if isinstance(x, (int,)) and not isinstance(x, bool):
        return f"{x:d}"
    return f"{x:.{nd}f}".replace(".", ",")


def sg(x, nd=1):
    return f"{x:+.{nd}f}".replace(".", ",")


def esc(t):
    t = str(t).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)


class Manuel:
    def __init__(self):
        self.story = []
        self.n_fig = 0
        self.manquantes = []

    def h1(self, t):
        self.story.append(Paragraph(t, ST["H1"]))

    def h2(self, t):
        self.story.append(Paragraph(t, ST["H2"]))

    def h3(self, t):
        self.story.append(Paragraph(t, ST["H3"]))

    def p(self, t):
        self.story.append(Paragraph(t, ST["p"]))

    def note(self, t):
        self.story.append(Paragraph(t, ST["note"]))

    def liste(self, items, num=False):
        for i, t in enumerate(items, 1):
            self.story.append(Paragraph(t, ST["li"], bulletText=f"{i}." if num else "•"))
        self.story.append(Spacer(1, 4))

    def figure(self, nom, legende, largeur=16.5 * cm):
        self.n_fig += 1
        chemin = CAPTURES / f"{nom}.png"
        leg = Paragraph(f"Figure {self.n_fig} : {legende}", ST["leg"])
        if chemin.exists():
            img = Image(str(chemin))
            ratio = img.imageHeight / img.imageWidth
            img.drawWidth, img.drawHeight = largeur, largeur * ratio
            img.hAlign = "CENTER"
            bloc = Table([[img]], style=[("BOX", (0, 0), (-1, -1), 0.5, colors.lightgrey)])
            self.story.append(KeepTogether([bloc, leg]))
        else:
            self.manquantes.append(f"{nom}.png : {legende}")
            cadre = Table([[Paragraph(f"<b>Capture à insérer</b> : {legende}", ST["p"])]],
                          colWidths=[largeur], rowHeights=[6 * cm],
                          style=[("BOX", (0, 0), (-1, -1), 1, colors.grey),
                                 ("VALIGN", (0, 0), (-1, -1), "MIDDLE")])
            self.story.append(KeepTogether([cadre, leg]))

    def tableau(self, entetes, lignes, largeurs=None):
        data = [[Paragraph(esc(h), ST["cellb"]) for h in entetes]]
        data += [[Paragraph(esc(c), ST["cell"]) for c in l] for l in lignes]
        t = Table(data, colWidths=largeurs, repeatRows=1, hAlign="LEFT")
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#d9e2f3")),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, GRIS]),
            ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
        ]))
        self.story += [t, Spacer(1, 8)]

    def saut(self):
        self.story.append(PageBreak())


class Doc(BaseDocTemplate):
    def __init__(self, chemin):
        super().__init__(str(chemin), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                         topMargin=2 * cm, bottomMargin=2 * cm,
                         title="Manuel d'utilisation - Semelle de running",
                         author="Équipe projet GM5, INSA Strasbourg")
        cadre = Frame(self.leftMargin, self.bottomMargin, self.width, self.height, id="f")
        self.addPageTemplates([PageTemplate(id="p", frames=[cadre], onPage=self._pied)])
        self._n = 0

    def beforeDocument(self):
        self._n = 0          # mêmes clés de signet à chaque passe de multiBuild

    def _pied(self, canv, doc):
        if doc.page == 1:
            return
        canv.saveState()
        canv.setFont(POL, 8.5)
        canv.setFillColor(colors.grey)
        canv.drawString(2 * cm, 1.2 * cm, "Manuel d'utilisation — Optimisation d'une semelle de running")
        canv.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"page {doc.page}")
        canv.restoreState()

    def afterFlowable(self, f):
        if isinstance(f, Paragraph) and f.style.name in ("H1", "H2"):
            niveau = 0 if f.style.name == "H1" else 1
            texte = f.getPlainText()
            self._n += 1
            cle = f"s{self._n}"
            self.canv.bookmarkPage(cle)
            self.canv.addOutlineEntry(texte, cle, level=niveau, closed=niveau > 0)
            self.notify("TOCEntry", (niveau, texte, self.page, cle))


# ---------------------------------------------------------------------------
# Contenu
# ---------------------------------------------------------------------------
def construire(o):
    M = Manuel()
    mm, gam = o["metamodele"], o["gammes"]

    # Page de titre
    M.story += [Spacer(1, 4 * cm), Paragraph("Manuel d'utilisation", ST["titre"]),
                Paragraph("Optimisation d'une semelle de chaussure de running<br/>"
                          "par métamodèle IA", ST["sous"]), Spacer(1, 1 * cm),
                Paragraph("Compromis amorti / retour d'énergie / masse / coût", ST["sous"]),
                Spacer(1, 3 * cm),
                Paragraph("INSA Strasbourg — GM5, 2026-2027<br/>"
                          "Module « Optimisation de la conception avec l'IA »", ST["sous"]),
                Spacer(1, 1 * cm),
                Paragraph(f"Application en ligne : {esc(URL_APP)}", ST["sous"]),
                Paragraph(f"Version du {date.today().strftime('%d/%m/%Y')}", ST["sous"]),
                PageBreak()]
    toc = TableOfContents()
    toc.levelStyles = [ST["toc1"], ST["toc2"]]
    M.story += [Paragraph("Sommaire", ST["H3"]), toc, PageBreak()]

    # 1. Présentation
    M.h1("1. Présentation de l'application")
    M.p("L'application aide à concevoir le bloc talon de la semelle intermédiaire d'une chaussure "
        "de running. Elle répond à la question : <b>quelle épaisseur, quelle densité de mousse, "
        "quelle surface d'appui et quel matériau choisir pour réduire le pic d'effort à l'impact "
        "du talon, sans talonnage, avec un bon retour d'énergie et un coût maîtrisé ?</b>")
    M.p("Elle suit la chaîne de calcul du cours :")
    M.liste(["<b>modèle physique</b> d'impact (masse effective qui écrase la mousse) ;",
             f"<b>jeu de données</b> de {o['donnees']['n_lignes']} simulations ;",
             "<b>métamodèle hybride</b> : masse, raideur et coût par leur formule exacte, réseau "
             "de neurones (MLP) pour les PE non linéaires (pic de force, taux de chargement, "
             "déformation, retour d'énergie) ;",
             "<b>optimisation SLSQP</b> sous contraintes sur le métamodèle, une par matériau, "
             "nominale ou <b>robuste</b> (contraintes garanties si le module de la mousse varie "
             "de ± 30 %), avec front de Pareto ;",
             "<b>vérification</b> de l'optimum avec le modèle physique, enrichissement du "
             "métamodèle autour des optimums et analyse de sensibilité aux hypothèses."], num=True)
    M.p("Version 2 : hypothèses sourcées (tableau « Constantes et sources »), modèle hybride, "
        "validation croisée, enrichissement, mode robuste, verdict par contrainte, fiche de "
        "conception PDF / Excel et parcours guidé. La section 12 compare les résultats avant et "
        "après ces évolutions.")
    M.p("La page <b>Conseil coureur</b> (section 10) part de la masse, de l'envie et du budget d'un "
        "coureur pour proposer un matériau et une semelle. Ce conseil est indicatif.")
    M.tableau(["Paramètres d'action (PA)", "Unité", "Plage"], [
        ["Épaisseur au talon e_mm", "mm", f"{fr(C.BORNES_PA['e_mm'][0], 0)} à {fr(C.BORNES_PA['e_mm'][1], 0)}"],
        ["Densité de la mousse rho", "kg/m3", " ; ".join(
            f"{m} {fr(d['rho_min'], 0)} à {fr(d['rho_max'], 0)}" for m, d in C.MATERIAUX.items())],
        ["Surface d'appui A_cm2", "cm2", f"{fr(C.BORNES_PA['A_cm2'][0], 0)} à {fr(C.BORNES_PA['A_cm2'][1], 0)}"],
        ["Matériau", "-", "EVA, TPU expansé, PEBA"]], [5.5 * cm, 2 * cm, 9.5 * cm])
    M.tableau(["Paramètres d'évaluation (PE)", "Unité", "Objectif"], [
        ["Pic de force F_max_PC", "poids du corps (PC)", "minimiser"],
        ["Taux de chargement taux_charge_PC_s", "PC/s", "minimiser"],
        ["Déformation maximale eps_max", "-", f"≤ {fr(C.EPS_LIM)} (pas de talonnage)"],
        ["Retour d'énergie eta_E", "-", "maximiser"],
        ["Masse du bloc talon masse_g", "g", "limiter"],
        ["Raideur apparente raideur_N_mm", "N/mm", "souple / intermédiaire / ferme"],
        ["Coût matière relatif cout_rel", "g équivalent EVA", "minimiser"]],
        [7 * cm, 4 * cm, 6 * cm])

    # 2. Installation
    M.h1("2. Installation et lancement")
    M.h2("2.1 Utilisation en ligne")
    M.p(f"Ouvrir le lien {esc(URL_APP)} dans un navigateur. Aucune installation n'est nécessaire. "
        "Si l'application était en veille, cliquer sur « Yes, get this app back up! » et "
        "attendre environ une minute.")
    M.h2("2.2 Installation locale (Windows, PowerShell)")
    M.p("Prérequis : Python 3.12 ou plus récent. Dans le dossier du projet :")
    M.note("python -m venv .venv<br/>.venv\\Scripts\\Activate.ps1<br/>"
           "pip install -r requirements.txt<br/>streamlit run app.py")
    M.p("Le navigateur s'ouvre sur http://localhost:8501. Les pages se choisissent dans le menu "
        "de gauche (Accueil, Contexte, Modèle physique, Données, Analyse, Modélisation, "
        "Prédiction, Optimisation, Conseil coureur). Si le jeu de données ou le métamodèle sauvegardé manquent, "
        "ils sont régénérés automatiquement au premier lancement.")
    M.p("Tests : <font face='Courier'>pip install -r requirements-dev.txt</font> puis "
        f"<font face='Courier'>python -m pytest tests -v</font> ({o['n_tests']} tests).")
    M.figure("00_accueil", "page d'accueil et menu de navigation (à gauche).")
    M.p("<b>Parcours guidé</b> : l'accueil liste les 6 étapes (Contexte, Données, Analyse, "
        "Modélisation, Prédiction, Optimisation) avec leur état (fait ou à faire), un message "
        "d'aide et l'étape suivante conseillée. Chaque nom d'étape est un lien vers la page.")
    M.figure("00_accueil_parcours", "parcours guidé après avoir parcouru toutes les étapes.")
    M.saut()

    # 3. Contexte
    M.h1("3. Page Contexte")
    M.h3("À quoi sert la page")
    M.p("Elle pose le problème mécanique et définit les PA, les PE, les matériaux et les "
        "conditions de référence. Toutes les valeurs affichées sont lues dans "
        "core/constants.py.")
    M.h3("Étapes")
    M.liste(["Lire la question technique (encadré bleu).",
             "Vérifier les plages des PA et les objectifs des PE (tableaux 2 et 3).",
             "Noter les conditions de référence : coureur de "
             f"{fr(C.M_COUREUR_REF, 0)} kg, masse effective {fr(C.FRAC_MASSE_EFF * C.M_COUREUR_REF, 1)} kg, "
             f"vitesse d'impact {fr(C.V0_REF, 1)} m/s, énergie cinétique "
             f"{fr(o['application']['Ec_J'])} J."], num=True)
    M.figure("01_contexte_haut", "problème mécanique et question technique.")
    M.figure("01_contexte_pa_pe", "paramètres d'action (PA) et paramètres d'évaluation (PE).")
    M.h3("Interprétation")
    M.p("Une semelle souple réduit le pic d'effort mais peut s'écraser jusqu'à la densification "
        "(talonnage) ; une semelle épaisse et dense protège mieux mais pèse et coûte plus. Les "
        "objectifs sont contradictoires : c'est ce compromis que l'application explore.")
    M.saut()

    # 4. Modèle physique
    a = o["application"]
    M.h1("4. Page Modèle physique")
    M.h3("À quoi sert la page")
    M.p("Elle présente les équations, les hypothèses et les constantes du modèle d'impact, une "
        "application numérique calculée en direct, les cas de validation et l'analyse de "
        "sensibilité des optimums.")
    M.h3("Étapes")
    M.liste(["Lire les équations (section 1) et les hypothèses (section 2).",
             "Section 3 « Constantes et sources » : chaque constante a un statut (sourcée, "
             "partielle, industrielle, calibrée, à sourcer) et sa source ; le filtre par statut "
             "isole les valeurs « à sourcer » (surlignées en rouge).",
             "Choisir un matériau dans la section 4 : l'application numérique se met à jour.",
             "Vérifier les cas de validation (section 5) : écarts proches de 0 %.",
             "En section 6, choisir une gamme et un PE pour lire le diagramme tornado, puis lire "
             "le tableau de l'optimisation robuste."], num=True)
    M.figure("02_modele_equations", "équations du modèle à un degré de liberté.")
    M.p("Équations : m_eff·x'' = m_eff·g − F(x, x') ; F = A·σ(ε) + c·x' avec ε = x/e ; "
        "σ(ε) = E·ε·(1 + (ε/ε_d)^q / (1 − ε/ε_d)) ; E = E_s·(ρ/ρ_s)^n ; k = E·A/e ; "
        "c = 2·ζ·√(k·m_eff).")
    src = o["sources"]
    M.figure("02_modele_sources", "tableau « Constantes et sources » (statut et source de chaque valeur).")
    M.figure("02_modele_sources_suite", "valeurs à sourcer, remarque sur le module de l'EVA et références.")
    M.h3("Sources consultées et valeurs retenues")
    M.tableau(["Matériau", "rho_s kg/m3", "E_s MPa", "eta cible", "zeta", "indice de prix"],
              [[m, fr(d["rho_s"], 0), fr(d["E_s"] / 1e6, 3), fr(d["eta_cible"], 3),
                fr(d["zeta"], 4), fr(d["prix_rel"], 0)] for m, d in src["materiaux"].items()],
              [3 * cm, 2.6 * cm, 2.4 * cm, 2.4 * cm, 2.2 * cm, 3 * cm])
    M.liste([f"<b>{esc(k)}</b> : {esc(v)}" for k, v in src["references"].items()])
    M.p("<b>Valeurs encore « à sourcer »</b> : " + esc(", ".join(src["a_sourcer"])) + ".")
    M.p("<b>Module de l'EVA</b> : Chen et al. (2024) mesurent 2,8 à 7,0 MPa entre 80 et 180 kg/m3 "
        "(E_s fournisseur 112 MPa). Introduit dans ce modèle sans plateau, ce module donne un pic "
        "de force médian de 3,6 PC, hors de la plage mesurée par Lieberman (2010, 1,74 ± 0,45 PC "
        "chaussé) : la valeur E_s = 15 MPa est conservée comme module apparent, à sourcer.")
    M.figure("02_modele_application", "application numérique sur la conception de référence.")
    M.h3("Exemple reproductible : application numérique")
    M.p(f"Entrées : matériau <b>{a['materiau']}</b> (choix par défaut), e = {fr(a['e_mm'], 0)} mm, "
        f"A = {fr(a['A_cm2'], 0)} cm2, ρ = {fr(a['rho'], 0)} kg/m3. Résultats attendus :")
    pe = a["pe"]
    M.tableau(["Grandeur", "Valeur", "Unité"], [
        ["m_eff = 0,07 × 70", fr(a["m_eff"]), "kg"], ["Module E", fr(a["E_MPa"], 3), "MPa"],
        ["Raideur k = E·A/e", fr(a["k_N_mm"], 1), "N/mm"], ["Amortissement c", fr(a["c"], 1), "N·s/m"],
        ["Énergie cinétique ½·m·v0²", fr(a["Ec_J"]), "J"],
        ["Estimation linéaire v0·√(k·m)", fr(a["F_lin_PC"], 3), "PC"],
        ["F_max (simulation)", f"{fr(pe['F_max_PC'], 3)} ({fr(pe['F_max_N'], 0)} N)", "PC"],
        ["eps_max", fr(pe["eps_max"], 3), "-"], ["eta_E", fr(pe["eta_E"], 3), "-"],
        ["Taux de chargement", fr(pe["taux_charge_PC_s"], 0), "PC/s"],
        ["Masse", fr(pe["masse_g"]), "g"], ["Durée de contact", fr(pe["t_contact_ms"], 1), "ms"]],
        [7 * cm, 5 * cm, 3 * cm])
    M.p("Comparaison au calcul manuel : l'estimation linéaire sans amortissement ni "
        f"densification donne {fr(a['F_lin_PC'], 3)} PC, la simulation {fr(pe['F_max_PC'], 3)} PC : "
        "l'écart vient de la pesanteur, de l'amortissement et du raidissement de la mousse.")
    M.figure("02_modele_validation", "cas de validation à valeurs connues (mêmes cas que tests/test_physics.py).")
    M.tableau(["Cas de validation", "Attendu", "Calculé", "Écart"], [
        [v["cas"], f"{fr(v['attendu'], 4)} {v['unite']}", f"{fr(v['calcule'], 4)} {v['unite']}",
         f"{sg(100 * (v['calcule'] - v['attendu']) / v['attendu'], 3)} %"] for v in o["validation"]],
        [7.5 * cm, 3.2 * cm, 3.2 * cm, 2.6 * cm])
    M.h3("Interprétation")
    M.p("Les cas analytiques sont retrouvés à mieux que 0,5 % et le retour d'énergie calibré "
        "à 0,01 près : l'intégration numérique et la calibration de ζ sont validées. Dans les "
        f"données, les forces médianes valent {fr(o['donnees']['mediane_F']['EVA'])} PC (EVA), "
        f"{fr(o['donnees']['mediane_F']['TPU expansé'])} PC (TPU expansé) et "
        f"{fr(o['donnees']['mediane_F']['PEBA'])} PC (PEBA), dans le bas de la plage de 1,5 à 3 PC "
        "de Lieberman (2010) ; le TPU expansé est légèrement en dessous.")

    # Sensibilité
    se = o["sensibilite"]
    M.h2("4.1 Section Sensibilité")
    M.p("L'optimum de chaque gamme (réglages par défaut de la page Optimisation) est recalculé "
        "avec le modèle physique pour E −30 %, E +30 %, n = 1 et n = 2 (nominal 1,5). Quand n "
        "change, E reste ancré à la densité de référence du matériau, pour ne tester que la forme "
        "de la loi E(ρ). Les conceptions ne sont pas réoptimisées.")
    M.figure("02_modele_sensibilite", "tableau de sensibilité des optimums de gamme.")
    M.figure("02_modele_tornado", "diagramme tornado (ici : entrée de gamme, F_max_PC, choix par défaut).")
    lignes = []
    for r in se["tableau"]:
        if r["scénario"] == "nominal":
            continue
        lignes.append([r["gamme"], r["materiau"], r["scénario"], sg(r["var_F_max_PC_%"]),
                       sg(r["var_eps_max_%"]), sg(r["var_raideur_N_mm_%"]),
                       "oui" if r["respecte"] else "non"])
    M.h3("Exemple reproductible : résultats attendus")
    M.tableau(["Gamme", "Matériau", "Scénario", "ΔF_max %", "Δeps_max %", "Δk %", "Contraintes"],
              lignes, [3.2 * cm, 2.4 * cm, 2.2 * cm, 2 * cm, 2.2 * cm, 1.8 * cm, 2.2 * cm])
    inf = se["influence"]
    M.p(f"Influence maximale : E modifie F_max de {fr(inf['F_max_PC']['E'], 1)} %, le taux de "
        f"chargement de {fr(inf['taux_charge_PC_s']['E'], 1)} % et eps_max de "
        f"{fr(inf['eps_max']['E'], 1)} % ; n modifie F_max de {fr(inf['F_max_PC']['n'], 1)} % et la "
        f"raideur de {fr(inf['raideur_N_mm']['n'], 1)} %. Le retour d'énergie varie de moins de "
        f"{fr(max(inf['eta_E'].values()), 1)} %.")
    M.figure("02_modele_sens_commentaire", "commentaire automatique de la section Sensibilité.")
    M.h3("Interprétation")
    M.p("Le module E est le paramètre le plus influent. Une mousse 30 % plus souple écrase "
        "davantage, se rapproche de la densification et le pic de force <b>augmente</b> ; la "
        "raideur minimale du cahier des charges n'est plus respectée. Une mousse plus raide "
        "reste admissible. Le matériau le mieux classé par J ne change dans aucun scénario, mais "
        "les dimensions doivent être réoptimisées si E est plus faible que prévu : c'est le mode "
        "robuste.")
    rb = o["robuste"]["tableau"]
    M.h2("4.2 Optimisation robuste et coût de la robustesse")
    M.p("Le mode robuste réoptimise chaque gamme jusqu'à ce que les contraintes soient "
        "respectées, selon le modèle physique, dans les 5 scénarios (nominal, E ± 30 %, n = 1 et "
        "2). Méthode : après chaque optimisation, l'optimum est recalculé dans chaque scénario ; "
        "chaque contrainte dépassée est resserrée côté métamodèle du dépassement observé, ramené "
        "à la valeur nominale (× valeur nominale / valeur du scénario, × 1,05), puis on "
        "réoptimise. Cette boucle a été préférée à l'ajout du facteur sur E comme entrée du "
        "métamodèle, qui demandait un jeu de données cinq fois plus grand.")
    M.figure("02_modele_robuste", "optimum nominal et optimum robuste de chaque gamme.")
    M.tableau(["Gamme", "Matériau nominal → robuste", "Scénarios respectés", "J", "Masse g",
               "Coût"],
              [[g, f"{r['matériau nominal']} → {r['matériau robuste']}",
                f"{r['scénarios respectés (nominal)']} → {r['scénarios respectés (robuste)']}",
                f"{fr(r['J nominal'], 3)} → {fr(r['J robuste'], 3)}",
                f"{fr(r['masse nominal (g)'], 1)} → {fr(r['masse robuste (g)'], 1)}",
                f"{fr(r['coût nominal'], 1)} → {fr(r['coût robuste'], 1)}"] for g, r in rb.items()],
              [3 * cm, 4.2 * cm, 2.8 * cm, 2.6 * cm, 2.2 * cm, 2.2 * cm])
    M.p("Interprétation : la robustesse coûte peu en entrée de gamme (ΔJ = "
        f"{fr(rb['Entrée de gamme']['ΔJ'], 3)}) et en milieu de gamme (ΔJ = "
        f"{fr(rb['Milieu de gamme']['ΔJ'], 3)}, semelle plus dense et plus lourde). En haut de "
        "gamme, le PEBA n'a pas de conception robuste : garder F_max ≤ 1,8 PC quand E baisse de "
        "30 % impose un pic nominal d'environ 1,4 PC, et garder k ≥ 20 N/mm impose une raideur "
        "nominale d'au moins 28,6 N/mm ; ces deux conditions sont incompatibles dans son domaine "
        "avec une masse ≤ 15 g. Le TPU expansé devient le choix robuste (ΔJ = "
        f"{fr(rb['Haut de gamme']['ΔJ'], 3)}). Les scénarios sur n ne sont jamais limitants.")
    M.saut()

    # 5. Données
    d = o["donnees"]
    M.h1("5. Page Données")
    M.h3("À quoi sert la page")
    M.p("Elle charge le jeu de données (fichier généré par le modèle physique ou fichier Excel "
        "importé), permet de filtrer les matériaux et de choisir les PA (entrées) et les PE "
        "(sorties) utilisés par les pages suivantes.")
    M.h3("Étapes")
    M.liste(["Section 1 : garder le fichier par défaut (dataset_semelle.xlsx) ou importer un "
             "fichier .xlsx de même structure.",
             "Section 2 : choisir les matériaux conservés (par défaut : les trois).",
             "Section 3 : contrôler l'aperçu, les types et les valeurs manquantes.",
             "Section 4 : vérifier les PA (épaisseur, densité, surface d'appui) et les 7 PE "
             "proposés par défaut. Le message vert confirme l'enregistrement pour les autres "
             "pages."], num=True)
    M.figure("03_donnees_source", "source des données, filtre et aperçu.")
    M.figure("03_donnees_choix", "choix des PA et des PE.")
    M.h3("Libellés affichés et noms des colonnes du fichier Excel")
    M.p("L'application affiche chaque grandeur avec un libellé explicite et son unité (tableaux, "
        "axes et légendes des graphiques, listes de choix, curseurs, messages, fiche de "
        "conception). Le fichier Excel, lui, garde les noms techniques ci-dessous : un fichier "
        "importé doit utiliser ces noms de colonnes (première ligne de la première feuille). Le "
        "tableau « Colonnes, types et valeurs manquantes » de la page Données rappelle la "
        "correspondance.")
    M.tableau(["Nom technique (Excel)", "Libellé affiché"],
              [[k, C.LIBELLES[k]]
               for k in ["e_mm", "rho", "A_cm2", "materiau", "F_max_N", "F_max_PC",
                         "taux_charge_PC_s", "eps_max", "eta_E", "masse_g", "raideur_N_mm",
                         "cout_rel", "talonnage", "t_contact_ms"]],
              largeurs=[5.5 * cm, 11 * cm])
    M.h3("Exemple reproductible")
    M.p(f"Fichier par défaut, trois matériaux : <b>{d['n_lignes']} lignes</b>, {d['n_colonnes']} "
        f"colonnes, {d['manquantes']} valeur manquante, "
        + ", ".join(f"{v} lignes {k}" for k, v in d["par_materiau"].items())
        + ". Les données ont été générées par hypercube latin (seed 42, 1000 points par matériau) "
        "avec <font face='Courier'>python -m core.dataset</font>.")
    M.saut()

    # 6. Analyse
    an = o["analyse"]
    M.h1("6. Page Analyse")
    M.h3("À quoi sert la page")
    M.p("Elle décrit les données avant toute modélisation : statistiques, corrélations, effet de "
        "chaque PA sur chaque PE avec une courbe de tendance et une aide à l'interprétation.")
    M.h3("Étapes")
    M.liste(["Passer d'abord par la page Données (sinon un message le demande).",
             "Section 1 : lire les statistiques (et les médianes par matériau).",
             "Section 2 : choisir Pearson (liaison linéaire) ou Spearman (liaison monotone).",
             "Section 3 : choisir un PA, un PE, le degré de la tendance, éventuellement une "
             "tendance par matériau ; lire l'interprétation."], num=True)
    M.figure("04_analyse_stats", "statistiques descriptives.")
    M.figure("04_analyse_correlation", "matrice de corrélation de Pearson.")
    M.figure("04_analyse_effet", "effet de l'épaisseur e_mm sur le pic de force F_max_PC.")
    M.h3("Exemple reproductible")
    M.p(f"Réglages par défaut (PA = e_mm, PE = F_max_PC, degré 1). Corrélation de Pearson "
        f"e_mm / F_max_PC = {fr(an['pearson_e_F'])} ; rho / eps_max = {fr(an['pearson_rho_eps'])}. "
        f"Texte d'interprétation attendu : « {esc(an['texte'])} »")
    M.h3("Interprétation")
    M.p("Une semelle plus épaisse réduit le pic de force et une mousse plus dense écrase moins, "
        "mais chaque PA seul n'explique qu'une partie de la variation : les effets se combinent "
        "et dépendent du matériau. Cette non-linéarité justifie un métamodèle plus riche qu'une "
        "régression linéaire.")
    M.saut()

    # 7. Modélisation
    M.h1("7. Page Modélisation")
    M.h3("À quoi sert la page")
    M.p("Elle entraîne le métamodèle à partir des 3 PA et du matériau (codé par une colonne 0/1 "
        "par matériau). Variante retenue par défaut (<b>hybride</b>) : masse = ρ·e·A, raideur = "
        "E·A/e et coût = masse × indice de prix sont calculés par leur formule exacte ; un réseau "
        "de neurones (MLPRegressor) prédit les 4 PE non linéaires. Le pic de force et le taux de "
        "chargement sont appris en logarithme (erreur relative homogène), et chaque sortie est "
        "centrée-réduite avec la moyenne et l'écart-type de son matériau. La page compare cette "
        "variante au MLP complet et à la régression linéaire, et fait une validation croisée.")
    M.h3("Étapes")
    M.liste([f"Section 1 : contrôler la séparation : {mm['n_train']} lignes d'apprentissage (80 %), "
             f"{mm['n_test']} de test (20 %), random_state = 42. Les normalisations sont ajustées "
             "sur l'apprentissage seulement.",
             "Section 2 : régler le réseau (défaut : couches 64, 64 ; relu ; 2000 itérations "
             "maximum ; alpha 1e-4) et la variante (hybride ou MLP complet, PE en log, "
             "normalisation globale ou par matériau), puis cliquer sur <b>Entraîner</b>.",
             "Section 3 : vérifier la convergence (courbe de perte).",
             "Sections 4 et 5 : comparer les métriques et les graphiques réel / prédit.",
             "Section 6 : lire le commentaire automatique.",
             "Sections 7 à 10 : comparaison des variantes, validation croisée à 5 blocs, "
             "métriques par matériau et résidus, explication du cas du retour d'énergie."],
            num=True)
    M.figure("05_modelisation_parametres", "paramètres du réseau et bouton Entraîner.")
    M.figure("05_modelisation_variante", "choix de la variante du métamodèle.")
    M.figure("05_modelisation_apprentissage", "nombre d'itérations, perte finale et courbe de perte.")
    M.figure("05_modelisation_metriques", "métriques du MLP et de la régression linéaire sur le jeu de test.")
    M.figure("05_modelisation_reel_predit", "valeurs réelles (modèle physique) et prédites, droite y = x.")
    M.figure("05_modelisation_commentaire", "commentaire automatique et choix du modèle.")
    M.h3("Exemple reproductible")
    M.p(f"Réglages par défaut, bouton Entraîner : apprentissage arrêté après <b>{mm['n_iter']} "
        f"itérations</b> (perte finale {fr(mm['perte_finale'], 4)}). Résultats attendus sur le "
        "test (colonne « métamodèle » : variante hybride retenue) :")
    M.tableau(["PE", "R² métamodèle", "MAE", "Erreur max", "R² linéaire", "MAE linéaire"],
              [[p, fr(mm["mlp"][p]["R2"], 4), fr(mm["mlp"][p]["MAE"], 4),
                fr(mm["mlp"][p]["erreur_max"], 4), fr(mm["lin"][p]["R2"], 3),
                fr(mm["lin"][p]["MAE"], 4)] for p in mm["mlp"]],
              [3.6 * cm, 2.2 * cm, 2.5 * cm, 2.8 * cm, 2.4 * cm, 2.6 * cm])
    M.h3("Interprétation")
    M.p("Le métamodèle atteint un R² d'au moins "
        f"{fr(min(v['R2'] for v in mm['mlp'].values()), 3)} pour tous les PE, contre "
        f"{fr(mm['lin']['F_max_PC']['R2'], 2)} pour la régression linéaire sur le pic de force : "
        "les PE ne dépendent pas linéairement des PA (densification, loi puissance, masse = "
        "produit des PA). Le R² seul ne suffit pas : l'erreur maximale sur F_max_PC atteint "
        f"{fr(mm['mlp']['F_max_PC']['erreur_max'])} PC (cas de talonnage du PEBA). "
        + ("Alertes affichées :" if mm["alertes"] else "Aucune alerte n'est affichée."))
    if mm["alertes"]:
        M.liste([esc(t) for t in mm["alertes"]])
    M.figure("05_modelisation_variantes", "comparaison MLP complet / hybride / hybride + log + par matériau / régression linéaire.")
    var = {}
    for r in o["variantes"]:
        var.setdefault(r["variante"], {})[r["PE"]] = r
    noms_v = ["MLP complet", "Hybride", "Hybride + log + par matériau", "Régression linéaire"]
    M.h3("Exemple reproductible : comparaison des variantes (même découpage 80 / 20)")
    M.tableau(["PE"] + [f"R² {n}" for n in noms_v],
              [[p] + [fr(var[n][p]["R2"], 4) for n in noms_v] for p in mm["mlp"]],
              [3.6 * cm, 3.3 * cm, 3.3 * cm, 3.5 * cm, 3.3 * cm])
    M.tableau(["PE"] + [f"Err. rel. moy. % {n}" for n in noms_v],
              [[p] + [fr(var[n][p]["err_rel_moy_%"], 2) for n in noms_v] for p in mm["mlp"]],
              [3.6 * cm, 3.3 * cm, 3.3 * cm, 3.5 * cm, 3.3 * cm])
    M.figure("05_modelisation_kfold", "validation croisée à 5 blocs : moyenne et écart-type de R² et MAE.")
    kf = o["kfold"]
    M.h3("Exemple reproductible : validation croisée à 5 blocs")
    M.tableau(["PE", "R² MLP complet", "R² retenu", "MAE MLP complet", "MAE retenu",
               "Err. rel. % complet / retenu"],
              [[p, f"{fr(kf['MLP complet'][p]['R2_moyen'], 4)} ± {fr(kf['MLP complet'][p]['R2_ecart_type'], 4)}",
                f"{fr(kf['Hybride + log + par matériau'][p]['R2_moyen'], 4)} ± "
                f"{fr(kf['Hybride + log + par matériau'][p]['R2_ecart_type'], 4)}",
                f"{fr(kf['MLP complet'][p]['MAE_moyenne'], 3)} ± {fr(kf['MLP complet'][p]['MAE_ecart_type'], 3)}",
                f"{fr(kf['Hybride + log + par matériau'][p]['MAE_moyenne'], 3)} ± "
                f"{fr(kf['Hybride + log + par matériau'][p]['MAE_ecart_type'], 3)}",
                f"{fr(kf['MLP complet'][p]['err_rel_moy_pct'], 2)} / "
                f"{fr(kf['Hybride + log + par matériau'][p]['err_rel_moy_pct'], 2)}"]
               for p in mm["mlp"]],
              [3.3 * cm, 3 * cm, 3 * cm, 2.6 * cm, 2.6 * cm, 2.6 * cm])
    M.figure("05_modelisation_residus", "métriques par matériau et graphique des résidus (retour d'énergie).")
    pm = o["par_materiau"]
    M.h3("Retour d'énergie à matériau fixé")
    M.tableau(["Matériau", "R² eta_E MLP complet", "R² eta_E retenu", "Err. rel. % complet",
               "Err. rel. % retenu"],
              [[m, fr(pm["MLP complet"][f"{m}|eta_E"]["R2"], 3), fr(pm["retenu"][f"{m}|eta_E"]["R2"], 3),
                fr(pm["MLP complet"][f"{m}|eta_E"]["err_rel_moy_%"], 3),
                fr(pm["retenu"][f"{m}|eta_E"]["err_rel_moy_%"], 3)] for m in C.MATERIAUX],
              [3 * cm, 3.4 * cm, 3.4 * cm, 3.4 * cm, 3.4 * cm])
    M.figure("05_modelisation_eta", "explication de la faiblesse du retour d'énergie à matériau fixé.")
    M.p("Le retour d'énergie dépend surtout du matériau et varie peu à l'intérieur d'un matériau. "
        "Avec une normalisation globale, ces petites variations pèsent peu dans l'erreur que le "
        "réseau minimise, alors que le R² global reste excellent. La normalisation par matériau "
        "en fait la cible principale : le R² à matériau fixé passe au-dessus de 0,99. "
        "Le modèle hybride rend aussi exactes la masse, la raideur et le coût, dont l'erreur "
        "relative était forte sur les petites valeurs.")
    M.saut()

    # 8. Prédiction
    pr = o["prediction"]
    M.h1("8. Page Prédiction")
    M.h3("À quoi sert la page")
    M.p("Elle évalue une conception quelconque : les 7 PE prédits par le métamodèle sont comparés "
        "au calcul du modèle physique pour la même conception. Si aucun métamodèle n'est en "
        "mémoire, il est relu dans models/ ou entraîné automatiquement.")
    M.h3("Étapes")
    M.liste(["Choisir le matériau.",
             "Régler l'épaisseur, la densité et la surface avec les curseurs (l'infobulle donne "
             "le domaine d'apprentissage du matériau).",
             "Lire les PE prédits (section 3).",
             "Section 4 : choisir le cahier des charges (contraintes de base ou une gamme) ; lire "
             "le bandeau « Conception admissible » (vert) ou « Conception non admissible » "
             "(rouge), puis le verdict de chaque contrainte : Conforme (vert) ou Non conforme "
             "(rouge), marge à la limite en %, verdict du modèle physique. Un avertissement "
             "signale une contrainte à moins de 5 % de sa limite, une conception hors du domaine "
             "d'apprentissage ou un désaccord avec le modèle physique.",
             "Section 5 : tableau de comparaison métamodèle / modèle physique ; ouvrir « Courbes "
             "de l'impact » pour voir F(t) et la boucle F(x).",
             "Section 6 : schéma de la semelle à l'échelle et boutons de téléchargement de la "
             "fiche de conception (PDF ou Excel : paramètres, PE prédits et physiques, "
             "contraintes, hypothèses)."], num=True)
    M.figure("06_prediction_conception", "conception à évaluer et PE prédits.")
    M.figure("06_prediction_verdict", "verdict par contrainte et bandeau de synthèse.")
    M.figure("06_prediction_comparaison", "comparaison métamodèle / modèle physique.")
    M.figure("06_prediction_fiche", "schéma à l'échelle et téléchargement de la fiche de conception.")
    c = pr["conception"]
    M.h3("Exemple reproductible")
    M.p(f"Valeurs par défaut : <b>{c['materiau']}, e = {fr(c['e_mm'], 0)} mm, ρ = {fr(c['rho'], 0)} "
        f"kg/m3, A = {fr(c['A_cm2'], 0)} cm2</b>. Résultats attendus :")
    M.tableau(["PE", "MLP", "Modèle physique", "Écart relatif"],
              [[l["PE"], fr(l["MLP"], 4), fr(l["physique"], 4), f"{sg(l['ecart_rel_%'], 2)} %"]
               for l in pr["lignes"]], [5 * cm, 3.5 * cm, 3.5 * cm, 3.5 * cm])
    hd = pr["hors_domaine"]
    M.p(f"Hors domaine : avec <b>{hd['conception']['materiau']}</b> et ρ = "
        f"{fr(hd['conception']['rho'], 0)} kg/m3, l'application affiche un avertissement "
        f"(« {esc('; '.join(hd['alertes']))} ») : le métamodèle extrapole, il faut se fier au "
        "modèle physique.")
    vd = o["prediction_verdict"]
    M.p("Verdict attendu (contraintes de base) : "
        + " ; ".join(f"{esc(v['contrainte'])} : {v['verdict']} (marge {sg(v['marge (%)'])} %)"
                     for v in vd)
        + (" → <b>Conception admissible</b>." if all(v["verdict"] == "Conforme" for v in vd)
           else " → <b>Conception non admissible</b>."))
    M.h3("Interprétation")
    M.p("Dans le domaine d'apprentissage, les écarts restent de l'ordre du pour cent. La masse, "
        "la raideur et le coût sont exacts (formule) ; les écarts restants portent sur le pic de "
        "force, le taux de chargement et la déformation. Près d'une limite (marge inférieure à "
        "5 %), l'erreur du métamodèle ou l'incertitude sur le module de la mousse peut faire "
        "basculer le verdict : c'est pourquoi le verdict du modèle physique est affiché à côté.")
    M.saut()

    # 9. Optimisation
    gm = gam["Milieu de gamme"]
    M.h1("9. Page Optimisation")
    M.h3("À quoi sert la page")
    M.p("Elle cherche la meilleure conception pour un cahier des charges : optimisation SLSQP "
        "sur le métamodèle, une par matériau (SLSQP ne traite que des variables continues), avec "
        "plusieurs points de départ. Elle trace le front de Pareto entre deux objectifs et "
        "vérifie l'optimum retenu avec le modèle physique. L'ingénieur choisit le compromis.")
    M.p("Objectif : J = Σ w_i·z_i, où z_i est le PE ramené entre 0 et 1 par le minimum et le "
        "maximum du jeu de données (1 − z_i pour le retour d'énergie, à maximiser).")
    M.h3("Étapes")
    M.liste(["Section 2 : choisir un préréglage de gamme (défaut : Milieu de gamme) ; il remplit "
             "les matériaux, les contraintes et les pondérations, toutes modifiables. Un champ "
             "vide supprime la contrainte.",
             "Régler les marges de sécurité : 0,02 sur eps_max et 1 × RMSE du métamodèle sur les "
             "autres contraintes (défauts ; nulle pour masse, raideur et coût, exacts).",
             "Section 3 : ajuster les pondérations des objectifs.",
             "Section 4 : choisir le mode <b>Nominal</b> ou <b>Robuste</b> (et les scénarios du "
             "mode robuste), cliquer sur <b>Lancer l'optimisation</b> ; lire le tableau "
             "comparatif des matériaux.",
             "Section 5 : vérifier l'optimum avec le modèle physique (verdict de chaque "
             "contrainte, et en mode robuste le tableau des 5 scénarios), voir le schéma à "
             "l'échelle et télécharger la fiche de conception (PDF ou Excel).",
             "Section 6 : choisir deux objectifs, cliquer sur <b>Calculer le front de Pareto</b> ; "
             "survoler un point pour voir la conception et <b>cliquer</b> sur un point pour "
             "l'afficher et le vérifier (sinon, choisir un compromis dans la liste).",
             "Section 7 : comparer les trois gammes côte à côte (conceptions nominales ou "
             "robustes, schémas à la même échelle) et lire le coût de la robustesse.",
             "Section 8 : cliquer sur <b>Lancer l'enrichissement</b> pour ajouter des points "
             "simulés autour des optimums et réentraîner ; cocher « Utiliser le métamodèle "
             "enrichi » pour optimiser avec ce métamodèle."], num=True)
    M.figure("07_optimisation_cahier", "préréglage de gamme et contraintes.")
    M.figure("07_optimisation_objectifs", "pondérations des objectifs.")
    M.figure("07_optimisation_resultats", "optimum de chaque matériau (Milieu de gamme, mode nominal).")
    M.figure("07_optimisation_verification", "vérification, verdicts, schéma et fiche de l'optimum.")
    M.figure("07_optimisation_robuste", "optimum de chaque matériau en mode robuste.")
    M.figure("07_optimisation_robuste_verif", "optimum robuste : contraintes dans les 5 scénarios.")
    M.figure("07_optimisation_pareto", "front de Pareto pic de force / coût (Milieu de gamme), points cliquables.")
    M.figure("07_optimisation_pareto_choix", "choix d'un compromis du front et vérification.")
    M.figure("07_optimisation_gammes", "les trois gammes côte à côte (schémas à la même échelle).")
    M.figure("07_optimisation_cout_robustesse", "coût de la robustesse pour chaque gamme.")
    M.figure("07_optimisation_enrichissement", "enrichissement : écart métamodèle / physique avant et après.")
    M.h3("Exemple reproductible : Milieu de gamme, réglages par défaut, 5 départs")
    cg = gm["contraintes"]
    M.p(f"Matériaux EVA et TPU expansé ; F_max ≤ {fr(cg['F_max_PC_max'], 1)} PC, eta_E ≥ "
        f"{fr(cg['eta_E_min'])}, masse ≤ {fr(cg['masse_g_max'], 0)} g, coût ≤ "
        f"{fr(cg['cout_rel_max'], 0)}, raideur {fr(cg['raideur_min'], 0)} à "
        f"{fr(cg['raideur_max'], 0)} N/mm. Résultats attendus (PE prédits par le MLP) :")
    entetes = ["Matériau", "e mm", "ρ kg/m3", "A cm2", "F_max PC", "eta_E", "masse g", "k N/mm",
               "coût", "J"]
    larg = [2.4 * cm, 1.3 * cm, 1.5 * cm, 1.3 * cm, 1.7 * cm, 1.5 * cm, 1.6 * cm, 1.6 * cm,
            1.5 * cm, 1.4 * cm]

    def ligne_res(r):
        return [r["materiau"], fr(r["e_mm"], 1), fr(r["rho"], 0), fr(r["A_cm2"], 1),
                fr(r["F_max_PC"], 3), fr(r["eta_E"], 3), fr(r["masse_g"]), fr(r["raideur_N_mm"], 1),
                fr(r["cout_rel"]), fr(r["J"], 3)]
    M.tableau(entetes, [ligne_res(r) for r in gm["resultats"]], larg)
    M.p("Vérification de l'optimum retenu (" + gm["resultats"][0]["materiau"] + ") : écarts "
        "MLP / physique " + ", ".join(f"{v['PE']} {sg(v['ecart_rel_%'])} %" for v in gm["verification"])
        + (". Toutes les contraintes sont confirmées par le modèle physique."
           if not gm["violations_physique"] else ". Contraintes dépassées : "
           + esc("; ".join(gm["violations_physique"]))))
    pa = o["pareto"]
    ch = pa["choix"]
    M.p(f"Front de Pareto (défaut : pic de force / coût, 10 points par matériau) : "
        f"{pa['n_points']} points calculés, <b>{pa['n_front']} non dominés</b>, tous en "
        f"{', '.join(pa['materiaux_front'])}. Compromis sélectionné par défaut : {ch['materiau']}, "
        f"e = {fr(ch['e_mm'], 1)} mm, ρ = {fr(ch['rho'], 0)} kg/m3, A = {fr(ch['A_cm2'], 1)} cm2, "
        f"F_max = {fr(ch['F_max_PC'], 3)} PC, coût = {fr(ch['cout_rel'])}"
        + (" ; confirmé par le modèle physique." if not pa["choix_violations"] else "."))
    M.h3("Résultats des trois gammes")
    lignes = []
    for nom, g in gam.items():
        r = g["resultats"][0]
        lignes.append([nom] + ligne_res(r)[:-1] + [
            "oui" if not g["violations_physique"] else "non",
            max((abs(v["ecart_rel_%"]) for v in g["verification"]))])
    M.tableau(["Gamme"] + entetes[:-1] + ["Confirmé", "Écart max %"],
              [l[:-1] + [fr(l[-1], 1)] for l in lignes],
              [2.4 * cm, 1.9 * cm, 1.1 * cm, 1.2 * cm, 1.1 * cm, 1.3 * cm, 1.2 * cm, 1.3 * cm,
               1.3 * cm, 1.2 * cm, 1.6 * cm, 1.5 * cm])
    en = o["enrichissement"]
    M.h3("Enrichissement du métamodèle")
    M.tableau(["Gamme", "Écart max avant %", "PE", "Écart max après %", "PE", "J avant", "J après"],
              [[g, fr(r["écart max avant (%)"], 2), r["PE avant"], fr(r["écart max après (%)"], 2),
                r["PE après"], fr(r["J avant"], 3), fr(r["J après"], 3)]
               for g, r in en["resume"].items()],
              [3 * cm, 2.4 * cm, 3 * cm, 2.4 * cm, 3 * cm, 1.6 * cm, 1.6 * cm])
    tours = sorted({h["tour"] for h in en["historique"]})
    retenu = [h["tour"] for h in en["historique"] if h["retenu"]][0]
    M.p(f"Seuil {fr(en['seuil_%'], 0)} %, {len(tours) - 1} tour(s) d'enrichissement, "
        f"{en['n_ajouts']} points ajoutés, tour retenu : {retenu}. Chaque réentraînement modifie "
        "tout le réseau : l'écart d'une gamme peut remonter légèrement d'un tour à l'autre ; on "
        "garde le tour dont l'écart maximal (toutes gammes) est le plus petit.")
    M.h3("Interprétation")
    M.p("Les optimums sont presque toujours en limite de contrainte (raideur minimale, pic de "
        "force maximal). Avec le modèle hybride, la raideur est exacte et les trois optimums "
        "sont confirmés par le modèle physique ; la marge de 1 × RMSE ne porte plus que sur les "
        "PE appris par le réseau. En entrée de gamme, l'EVA s'impose par son coût ; en milieu de "
        "gamme, le TPU expansé l'emporte par son retour d'énergie ; en haut de gamme, le PEBA "
        "combine retour d'énergie élevé et faible masse, mais coûte environ 12 fois plus cher "
        "au kilogramme. Sur le front pic de force / coût, l'EVA domine : le choix d'un matériau "
        "plus cher ne se justifie que par le retour d'énergie. En mode robuste, le PEBA n'est "
        "plus admissible en haut de gamme (section 4.2).")
    M.saut()

    # 10. Conseil coureur
    co = o["conseil"]
    pd0 = co["profils"][0]
    M.h1("10. Page Conseil coureur")
    M.h3("À quoi sert la page")
    M.p("Elle traduit le profil d'un coureur (masse, envie, budget) en cahier des charges, puis "
        "propose un matériau et une conception de semelle. Le calcul utilise directement le modèle "
        "physique avec la masse du coureur : le métamodèle a été appris pour 70 kg et ne peut pas "
        "servir pour une autre masse.")
    M.note("Conseil indicatif issu d'un modèle mécanique simplifié du talon : ce n'est ni un avis "
           "médical ni un conseil d'achat. La page ne tient pas compte de la foulée, de la "
           "morphologie, des blessures ou de l'allure.")
    M.h3("Étapes")
    M.liste(["Régler la masse (50 à 100 kg), choisir l'envie et régler le budget (prix d'une paire). "
             "La gamme et les matériaux autorisés s'affichent sous le budget.",
             "Cliquer sur <b>Obtenir le conseil</b> (quelques secondes).",
             "Lire la carte du matériau conseillé, les dimensions, le verdict Conforme / Non "
             "conforme et le schéma à l'échelle.",
             "Lire « Pourquoi ce matériau », puis le tableau comparatif des matériaux autorisés et "
             "le verdict par contrainte.",
             "Lire les hypothèses (section 5 de la page). Si le profil change, cliquer de nouveau "
             "sur le bouton : un message rappelle le profil du résultat affiché."], num=True)
    M.figure("08_conseil_profil", "profil du coureur et avertissement.")
    M.h3("Méthode")
    M.p(f"La masse M du coureur change la masse effective (m_eff = {fr(C.FRAC_MASSE_EFF)} · M) et le "
        "poids du corps (M · g) qui sert à exprimer le pic de force. La vitesse d'impact reste "
        f"{fr(C.V0_REF, 1)} m/s. Pour chaque matériau autorisé, SLSQP minimise l'objectif J de la "
        "page Optimisation (3 points de départ, bornes du jeu de données) sous les limites de la "
        "gamme. Le matériau conseillé est celui de plus petit J parmi les conceptions conformes.")
    M.tableau(["Budget", "Gamme", "Matériaux autorisés"],
              [[b["texte"], g, ", ".join(b["materiaux"])] for g, b in C.BUDGETS.items()],
              [4 * cm, 4.5 * cm, 7 * cm])
    M.tableau(["Envie : poids de chaque objectif"] + [C.libelle(p, False) for p in O.OBJECTIFS],
              [[e] + [fr(w[p], 1) for p in O.OBJECTIFS] for e, w in C.ENVIES.items()],
              [5 * cm, 2.2 * cm, 2.8 * cm, 2.4 * cm, 2.4 * cm, 2 * cm])
    M.p("Ces deux tableaux sont des <b>choix de l'équipe</b>, sans source : ils sont à justifier ou "
        "à modifier dans core/constants.py.")

    def ligne_conseil(r):
        c = r["conception"]
        return [f"{fr(r['masse_kg'], 0)} kg / {r['envie']} / {fr(r['budget_eur'], 0)} €",
                r["materiau"], fr(c["e_mm"], 1), fr(c["rho"], 0), fr(c["A_cm2"], 1),
                fr(r["pe"]["F_max_PC"]), fr(r["pe"]["eta_E"], 3), fr(r["pe"]["masse_g"], 1),
                ("Conforme" if r["conforme"] else "Non conforme")
                + (" (extrapolé)" if r["avertissements"] else "")]
    M.h3("Exemple reproductible : profil par défaut")
    M.p(f"Réglages par défaut : {fr(pd0['masse_kg'], 0)} kg, {pd0['envie']}, "
        f"{fr(pd0['budget_eur'], 0)} €. Cliquer sur Obtenir le conseil. Résultat attendu : "
        f"<b>{pd0['materiau']}</b>. Comparaison attendue :")
    M.tableau(["Matériau", "e mm", "ρ kg/m3", "A cm2", "J", "Pic de force PC", "Retour d'énergie",
               "Masse g", "Coût", "Verdict"],
              [[r["materiau"], fr(r["e_mm"], 1), fr(r["rho"], 0), fr(r["A_cm2"], 1), fr(r["J"], 3),
                fr(r["F_max_PC"]), fr(r["eta_E"], 3), fr(r["masse_g"], 1), fr(r["cout_rel"], 1),
                r["verdict"]] for r in pd0["tableau"]],
              [2.4 * cm, 1.2 * cm, 1.5 * cm, 1.3 * cm, 1.3 * cm, 1.8 * cm, 1.8 * cm, 1.4 * cm,
               1.3 * cm, 2.2 * cm])
    M.figure("08_conseil_resultat", "matériau conseillé, dimensions et verdict (70 kg, polyvalent, 130 €).")
    M.p("Explication affichée :")
    M.liste([esc(t) for t in pd0["explication"]])
    M.figure("08_conseil_comparaison", "explication, tableau comparatif et verdict par contrainte.")
    M.h3("Trois autres profils")
    M.tableau(["Profil", "Matériau", "e mm", "ρ kg/m3", "A cm2", "Pic de force PC",
               "Retour d'énergie", "Masse g", "Verdict"],
              [ligne_conseil(r) for r in co["profils"][1:]],
              [4.6 * cm, 2 * cm, 1.2 * cm, 1.5 * cm, 1.2 * cm, 1.6 * cm, 1.7 * cm, 1.4 * cm, 1.9 * cm])
    M.h3("Effet de la masse du coureur (Polyvalent, 130 €)")
    M.tableau(["Masse du coureur kg", "Matériau", "Épaisseur mm", "Densité kg/m3",
               "Pic de force PC", "Masse du talon g"],
              [[str(r["masse_kg"]), r["materiau"], fr(r["e_mm"], 1), fr(r["rho"], 0),
                fr(r["F_max_PC"]), fr(r["masse_g"], 1)] for r in co["effet_masse"]],
              [3.2 * cm, 2.8 * cm, 2.6 * cm, 2.8 * cm, 2.8 * cm, 2.8 * cm])
    M.h3("Interprétation")
    M.p("À matériau fixé, un coureur plus lourd reçoit une semelle plus épaisse et plus dense : "
        "l'énergie à absorber augmente avec la masse. Les dimensions sont souvent fixées par deux "
        "limites, le pic de force maximal et la raideur minimale. Les envies Performance, Légèreté "
        "et Polyvalent donnent alors les mêmes dimensions pour un matériau donné et changent surtout "
        "le choix du matériau ; l'envie Amorti donne une semelle plus épaisse, à "
        "la borne de 40 mm du domaine étudié. La surface d'appui est toujours proche de son minimum "
        "(20 cm2) : ces bornes sont des choix de l'équipe.")
    M.p(f"Au-delà de <b>{fr(co['masse_max_kg'], 0)} kg</b>, l'énergie d'impact dépasse 3,99 J, borne "
        "haute de la plage de Chi &amp; Schmitt (2005) : la page affiche un avertissement et le "
        "conseil est extrapolé. Les conceptions sont nominales : posées sur une limite, elles ne la "
        "respectent plus si la mousse est 30 % plus souple que prévu (mode robuste, section 4.2).")
    M.figure("08_conseil_alerte_masse", "avertissements pour un coureur de 90 kg.")
    M.figure("08_conseil_hypotheses", "méthode, tableaux budget et envie, hypothèses.")
    M.saut()

    # 11. Limites
    eo = o["ecarts_optimums"]["retenu"]
    M.h1("11. Limites et hypothèses")
    M.liste([
        "<b>Préréglages de gamme</b> : matériaux autorisés, masse et coût maximaux, plage de "
        "raideur, F_max maximal et pondérations sont des choix de l'équipe ; aucun cahier des "
        "charges industriel n'a été trouvé. Le plafond de coût du haut de gamme a été porté de "
        "60 à 100 avec l'indice de prix sourcé du PEBA (12 au lieu de 3).",
        "<b>Pondérations</b> : le résultat de la somme pondérée dépend des poids choisis ; le "
        "front de Pareto montre l'ensemble des compromis indépendamment des poids.",
        f"<b>Limite de force</b> : {fr(O.CONTRAINTES_DEFAUT['F_max_PC_max'], 0)} PC par défaut "
        "(haut de la plage de Lieberman 2010), 2 PC en entrée de gamme, 1,8 PC en milieu et haut "
        "de gamme. Avec v0 = 1,2 m/s (hypothèse), la force médiane du TPU expansé "
        f"({fr(o['donnees']['mediane_F']['TPU expansé'])} PC) est légèrement sous la plage de "
        "1,5 à 3 PC.",
        "<b>Modules E_s et prix</b> : E_s de l'EVA reste une hypothèse (module apparent, la "
        "valeur mesurée par Chen 2024 donnerait des forces hors de la plage mesurée) ; E_s du "
        "PEBA est partiellement sourcé (modules en traction des grades souples). Le module du TPU "
        "expansé est calé sur 0,87 MPa à 250 kg/m3 (Meuchelböck 2024). Les indices de prix "
        "(EVA 1, TPU 2, PEBA 12) viennent d'une source industrielle (prix de granulés).",
        "<b>Retours d'énergie</b> : mesurés sur des chaussures entières (Hoogkamer 2018), pas sur "
        "la mousse seule ; la chaussure en PEBA comporte une plaque carbone.",
        "<b>Marges de sécurité de l'optimisation</b> : eps_max ≤ 0,50 − 0,02 et autres limites "
        "resserrées de 1 × RMSE du test, côté métamodèle seulement ; la vérification physique "
        "utilise les vraies limites (tolérance 0,1 %).",
        "<b>Écarts métamodèle / physique</b> aux optimums : au plus "
        + ", ".join(f"{fr(d['ecart_max_%'], 1)} % ({g.split()[0].lower()}, {d['PE_ecart_max']})"
                    for g, d in eo.items())
        + " ; erreurs plus fortes dans la queue de talonnage du PEBA. Le métamodèle n'est valable "
        "que dans le domaine d'apprentissage.",
        f"<b>Sensibilité</b> : E ± 30 % modifie le pic de force jusqu'à "
        f"{fr(inf['F_max_PC']['E'], 0)} % ; les optimums nominaux ne respectent plus toutes les "
        "contraintes pour E −30 % : le mode robuste les garantit, au prix d'un objectif dégradé.",
        "<b>Modèle physique</b> : un seul degré de liberté, compression uniforme, amortissement "
        "visqueux linéaire, loi de densification simplifiée (exposant q = 4 à sourcer), coureur "
        "de 70 kg sans variation de foulée (la masse ne varie que dans la page Conseil coureur), "
        "vitesse d'impact 1,2 m/s à sourcer.",
        "<b>Conseil coureur</b> : seuils de budget, matériaux par gamme et poids de chaque envie "
        "sont des choix de l'équipe sans source ; la vitesse d'impact est supposée indépendante de "
        f"la masse ; résultat extrapolé au-delà de {fr(o['conseil']['masse_max_kg'], 0)} kg ; conseil "
        "indicatif, sans valeur médicale.",
        "<b>Schéma de la semelle</b> : talon représenté par une ellipse de surface A, de rapport "
        "longueur / largeur 1,3 (hypothèse de forme).",
    ])
    av = o.get("avant")
    if av:
        mm_av = av["metamodele"]
        M.h1("12. Version 2 : avant / après")
        M.p("AVANT : version 1 (constantes non sourcées, MLP complet). APRÈS : version 2 "
            "(constantes sourcées, modèle hybride + log + normalisation par matériau). Les deux "
            "colonnes portent sur des jeux de données différents (constantes changées) : le "
            "tableau compare la qualité du métamodèle et des optimums, pas les valeurs des PE.")
        M.tableau(["PE", "R² avant", "R² après", "MAE avant", "MAE après", "Err. max avant",
                   "Err. max après"],
                  [[p, fr(mm_av["mlp"][p]["R2"], 4), fr(mm["mlp"][p]["R2"], 4),
                    fr(mm_av["mlp"][p]["MAE"], 4), fr(mm["mlp"][p]["MAE"], 4),
                    fr(mm_av["mlp"][p]["erreur_max"], 3), fr(mm["mlp"][p]["erreur_max"], 3)]
                   for p in mm["mlp"]],
                  [3.4 * cm, 2 * cm, 2 * cm, 2.2 * cm, 2.2 * cm, 2.6 * cm, 2.6 * cm])
        lignes = []
        for g, d in gam.items():
            r_av = av["gammes"][g]["resultats"][0]
            r = d["resultats"][0]
            lignes.append([g, f"{r_av['materiau']} → {r['materiau']}",
                           f"{fr(r_av['e_mm'], 1)} / {fr(r_av['rho'], 0)} / {fr(r_av['A_cm2'], 1)} → "
                           f"{fr(r['e_mm'], 1)} / {fr(r['rho'], 0)} / {fr(r['A_cm2'], 1)}",
                           f"{fr(r_av['F_max_PC'], 2)} → {fr(r['F_max_PC'], 2)}",
                           f"{fr(r_av['eta_E'], 3)} → {fr(r['eta_E'], 3)}",
                           f"{fr(av['ecarts_optimums'][g], 1)} → {fr(eo[g]['ecart_max_%'], 1)}"])
        M.tableau(["Gamme", "Matériau", "e mm / ρ / A cm2", "F PC", "eta_E",
                   "Écart max métamodèle / physique %"], lignes,
                  [2.8 * cm, 3.2 * cm, 4.4 * cm, 2 * cm, 2.4 * cm, 2.6 * cm])
        inf_av = av["sensibilite"]["influence"]
        M.p("Sensibilité (variation maximale du pic de force) : E "
            f"{fr(inf_av['F_max_PC']['E'], 1)} % → {fr(inf['F_max_PC']['E'], 1)} %, n "
            f"{fr(inf_av['F_max_PC']['n'], 1)} % → {fr(inf['F_max_PC']['n'], 1)} %. "
            "Le J des optimums n'est pas comparé : ses bornes de normalisation et les prix ont "
            "changé.")
    M.h2("Versions utilisées")
    v = o["versions"]
    M.p(f"Python {v['python']}, Streamlit {v['streamlit']}, scikit-learn {v['scikit-learn']}. "
        "Tous les chiffres de ce manuel ont été obtenus en exécutant le code du projet "
        "(outils/chiffres.py) ; les captures ont été produites automatiquement "
        "(outils/captures.py).")
    return M


def main():
    o = charger_ou_calculer()
    M = construire(o)
    SORTIE.parent.mkdir(parents=True, exist_ok=True)
    Doc(SORTIE).multiBuild(M.story)
    print(f"Écrit : {SORTIE} ; captures manquantes : {len(M.manquantes)}")
    for m in M.manquantes:
        print("  -", m)


if __name__ == "__main__":
    main()
