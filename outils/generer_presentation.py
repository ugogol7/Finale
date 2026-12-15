"""outils/generer_presentation.py : génère presentation/Presentation_resultats.pptx.

Graphiques (matplotlib) et chiffres issus de l'exécution réelle du code (outils/chiffres.py et
data/dataset_semelle.csv). Lancer depuis la racine du projet :
    python outils/generer_presentation.py
"""

import sys
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import pandas as pd                      # noqa: E402
from pptx import Presentation            # noqa: E402
from pptx.dml.color import RGBColor      # noqa: E402
from pptx.util import Cm, Pt             # noqa: E402

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))
sys.path.insert(0, str(RACINE / "outils"))

from chiffres import URL_APP, charger_ou_calculer   # noqa: E402
from core import constants as C            # noqa: E402

DOSSIER = RACINE / "presentation"
FIG = DOSSIER / "figures"
SORTIE = DOSSIER / "Presentation_resultats.pptx"

BLEU = RGBColor(0x1F, 0x4E, 0x79)
GRIS = RGBColor(0x59, 0x59, 0x59)
COUL = {"EVA": "#4C72B0", "TPU expansé": "#55A868", "PEBA": "#C44E52"}
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})


def fr(x, nd=2):
    return f"{x:.{nd}f}".replace(".", ",")


def L(p, unite=False):
    """Libellé lisible d'un PE (core/constants.py), sans unité par défaut."""
    return C.libelle(p, unite)


def L2(p):
    """Libellé sur deux lignes au plus, pour les étiquettes d'axe."""
    return "\n".join(textwrap.wrap(L(p), 14))


def sg(x, nd=1):
    return f"{x:+.{nd}f}".replace(".", ",")


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def figures(o):
    FIG.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(RACINE / "data" / "dataset_semelle.csv")
    mats = list(C.MATERIAUX)

    # Jeu de données : F_max par matériau
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.boxplot([df.loc[df.materiau == m, "F_max_PC"] for m in mats], tick_labels=mats,
               showfliers=True, flierprops={"markersize": 2})
    ax.axhspan(1.5, 3.0, color="orange", alpha=0.15, label="plage 1,5-3 PC (Lieberman 2010)")
    ax.set_ylabel(L("F_max_PC", True))
    ax.set_ylim(0.5, 5)
    ax.legend(loc="upper left", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "donnees_Fmax.png", dpi=200)
    plt.close(fig)

    # Métamodèle : R² MLP vs linéaire
    mm = o["metamodele"]
    pes = list(mm["mlp"])
    fig, ax = plt.subplots(figsize=(7, 4.2))
    x = range(len(pes))
    ax.bar([i - 0.2 for i in x], [mm["lin"][p]["R2"] for p in pes], 0.4, label="régression linéaire",
           color="#BBBBBB")
    ax.bar([i + 0.2 for i in x], [mm["mlp"][p]["R2"] for p in pes], 0.4, label="MLP (64, 64)",
           color="#1F4E79")
    ax.set_xticks(list(x), [L(p) for p in pes], rotation=30, ha="right")
    ax.set_ylabel("R² sur le jeu de test")
    ax.set_ylim(0.4, 1.02)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "metamodele_R2.png", dpi=200)
    plt.close(fig)

    # Front de Pareto F_max / eta_E (tous matériaux, sans contrainte de gamme)
    fp = pd.DataFrame(o["pareto_F_eta"])
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    for m in mats:
        d = fp[fp.materiau == m]
        nd = d[d.pareto]
        ax.scatter(d[~d.pareto].F_max_PC, d[~d.pareto].eta_E, marker="x", color=COUL[m], alpha=0.5)
        ax.scatter(nd.F_max_PC, nd.eta_E, color=COUL[m], label=m, s=30)
    front = fp[fp.pareto].sort_values("F_max_PC")
    ax.plot(front.F_max_PC, front.eta_E, "k:", lw=1, label="front de Pareto")
    ax.set_xlabel(L("F_max_PC", True) + ", à minimiser")
    ax.set_ylabel(L("eta_E") + " (à maximiser)")
    ax.legend(fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "pareto_F_eta.png", dpi=200)
    plt.close(fig)

    # Front F_max / coût (Milieu de gamme)
    pf = pd.DataFrame(o["pareto"]["front"])
    ch = o["pareto"]["choix"]
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    ax.plot(pf.F_max_PC, pf.cout_rel, "o-", color=COUL["EVA"], label="front (EVA)")
    ax.scatter([ch["F_max_PC"]], [ch["cout_rel"]], s=160, facecolors="none", edgecolors="k",
               lw=2, label="compromis vérifié")
    ax.set_xlabel(L("F_max_PC", True))
    ax.set_ylabel(L("cout_rel", True))
    ax.legend(fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "pareto_F_cout.png", dpi=200)
    plt.close(fig)

    # Vérification : écarts MLP / physique par gamme
    fig, ax = plt.subplots(figsize=(7, 4.2))
    gam = o["gammes"]
    noms = list(gam)
    w = 0.25
    for k, nom in enumerate(noms):
        v = gam[nom]["verification"]
        ax.bar([i + (k - 1) * w for i in range(len(v))], [r["ecart_rel_%"] for r in v], w,
               label=f"{nom} ({gam[nom]['resultats'][0]['materiau']})")
    ax.set_xticks(range(len(pes)), [L(r["PE"]) for r in gam[noms[0]]["verification"]], rotation=30,
                  ha="right")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylabel("écart MLP / modèle physique [%]")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "verification_ecarts.png", dpi=200)
    plt.close(fig)

    # Sensibilité : tornado F_max_PC, une barre par gamme et scénario
    t = pd.DataFrame(o["sensibilite"]["tableau"])
    t = t[t["scénario"] != "nominal"]
    fig, ax = plt.subplots(figsize=(7, 4.4))
    scen = ["E -30 %", "E +30 %", "n = 1", "n = 2"]
    for k, nom in enumerate(noms):
        d = t[t.gamme == nom].set_index("scénario").loc[scen]
        ax.barh([i + (k - 1) * w for i in range(len(scen))], d["var_F_max_PC_%"], w, label=nom)
    ax.set_yticks(range(len(scen)), scen)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("variation du pic de force (%)")
    ax.legend(fontsize=9, loc="center right")
    fig.tight_layout()
    fig.savefig(FIG / "sensibilite_Fmax.png", dpi=200)
    plt.close(fig)

    # Version 2 : erreur relative moyenne par variante
    var = pd.DataFrame(o["variantes"])
    noms_v = ["MLP complet", "Hybride", "Hybride + log + par matériau"]
    coul_v = ["#BBBBBB", "#7FA7CC", "#1F4E79"]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for k, (n, c) in enumerate(zip(noms_v, coul_v)):
        d = var[var.variante == n].set_index("PE").loc[pes]
        ax.bar([i + (k - 1) * 0.27 for i in range(len(pes))], d["err_rel_moy_%"], 0.27, label=n,
               color=c)
    ax.set_xticks(range(len(pes)), [L(p) for p in pes], rotation=30, ha="right")
    ax.set_ylabel("erreur relative moyenne sur le test [%]")
    ax.legend(fontsize=9, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "variantes_err_rel.png", dpi=200)
    plt.close(fig)

    # Validation croisée : R² moyen ± écart-type (PE appris par le réseau)
    kf = o["kfold"]
    pes_nl = ["F_max_PC", "taux_charge_PC_s", "eps_max", "eta_E"]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for k, (n, c) in enumerate(zip(["MLP complet", "Hybride + log + par matériau"],
                                   ["#BBBBBB", "#1F4E79"])):
        ax.bar([i + (k - 0.5) * 0.36 for i in range(len(pes_nl))],
               [kf[n][p]["R2_moyen"] for p in pes_nl], 0.36,
               yerr=[kf[n][p]["R2_ecart_type"] for p in pes_nl], capsize=4, color=c,
               label="retenu (hybride + log + par matériau)" if k else n)
    ax.set_xticks(range(len(pes_nl)), [L2(p) for p in pes_nl])
    ax.set_ylim(0.95, 1.005)
    ax.set_ylabel("R² (5 blocs) : moyenne ± écart-type")
    ax.legend(fontsize=9, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / "kfold_R2.png", dpi=200)
    plt.close(fig)

    # Écart max métamodèle / physique aux optimums : avant / après
    eo, av = o["ecarts_optimums"], o.get("avant", {})
    enr = o["enrichissement"]["resume"]
    series = [("v1 (MLP)", [av.get("ecarts_optimums", {}).get(g, float("nan")) for g in noms],
               "#BBBBBB"),
              ("v2 MLP complet", [eo["MLP complet"][g]["ecart_max_%"] for g in noms], "#E3A857"),
              ("v2 hybride", [eo["retenu"][g]["ecart_max_%"] for g in noms], "#7FA7CC"),
              ("v2 hybride enrichi", [enr[g]["écart max après (%)"] for g in noms], "#1F4E79")]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for k, (n, v, c) in enumerate(series):
        ax.bar([i + (k - 1.5) * 0.2 for i in range(len(noms))], v, 0.2, label=n, color=c)
    ax.axhline(o["enrichissement"]["seuil_%"], color="k", ls="--", lw=0.8,
               label="seuil d'enrichissement")
    ax.set_xticks(range(len(noms)), noms)
    ax.set_ylabel("écart relatif max métamodèle / physique [%]")
    ax.legend(fontsize=9, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "ecarts_avant_apres.png", dpi=200)
    plt.close(fig)

    # Coût de la robustesse : J nominal / robuste
    rb = o["robuste"]["tableau"]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.bar([i - 0.2 for i in range(3)], [rb[g]["J nominal"] for g in noms], 0.4, label="nominal",
           color="#7FA7CC")
    ax.bar([i + 0.2 for i in range(3)], [rb[g]["J robuste"] for g in noms], 0.4, label="robuste",
           color="#1F4E79")
    for i, g in enumerate(noms):
        ax.text(i + 0.2, rb[g]["J robuste"] + 0.02, rb[g]["matériau robuste"], ha="center",
                fontsize=9)
        ax.text(i - 0.2, rb[g]["J nominal"] + 0.02, rb[g]["matériau nominal"], ha="center",
                fontsize=9)
    ax.set_xticks(range(3), noms)
    ax.set_ylabel("objectif J (modèle physique, nominal)")
    ax.legend(fontsize=10, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "cout_robustesse.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Diapositives
# ---------------------------------------------------------------------------
class Deck:
    def __init__(self):
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = Cm(33.867), Cm(19.05)
        self.vide = self.prs.slide_layouts[6]
        self.n = 0

    def diapo(self, titre, notes):
        s = self.prs.slides.add_slide(self.vide)
        self.n += 1
        tb = s.shapes.add_textbox(Cm(1.5), Cm(0.8), Cm(30.8), Cm(2))
        p = tb.text_frame.paragraphs[0]
        p.text = titre
        p.font.size, p.font.bold, p.font.color.rgb = Pt(30), True, BLEU
        ligne = s.shapes.add_connector(1, Cm(1.5), Cm(2.9), Cm(32.3), Cm(2.9))
        ligne.line.color.rgb = BLEU
        pied = s.shapes.add_textbox(Cm(1.5), Cm(17.9), Cm(30.8), Cm(0.8)).text_frame.paragraphs[0]
        pied.text = f"Semelle de running — optimisation par métamodèle IA    {self.n}"
        pied.font.size, pied.font.color.rgb = Pt(10), GRIS
        s.notes_slide.notes_text_frame.text = notes
        return s

    @staticmethod
    def puces(s, items, x=1.5, y=3.4, w=30.8, h=13.5, taille=20):
        tf = s.shapes.add_textbox(Cm(x), Cm(y), Cm(w), Cm(h)).text_frame
        tf.word_wrap = True
        for i, it in enumerate(items):
            niveau = 1 if it.startswith("  ") else 0
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.text = ("– " if niveau else "• ") + it.strip()
            p.level = niveau
            p.font.size = Pt(taille - 3 * niveau)
            p.space_after = Pt(8)
        return tf

    @staticmethod
    def image(s, chemin, x, y, w=None, h=None):
        s.shapes.add_picture(str(chemin), Cm(x), Cm(y), Cm(w) if w else None, Cm(h) if h else None)

    @staticmethod
    def tableau(s, entetes, lignes, x, y, w, h, taille=13):
        t = s.shapes.add_table(len(lignes) + 1, len(entetes), Cm(x), Cm(y), Cm(w), Cm(h)).table
        for j, e in enumerate(entetes):
            t.cell(0, j).text = e
        for i, l in enumerate(lignes, 1):
            for j, v in enumerate(l):
                t.cell(i, j).text = str(v)
        for row in t.rows:
            for c in row.cells:
                for p in c.text_frame.paragraphs:
                    p.font.size = Pt(taille)


def construire(o):
    D = Deck()
    mm, gam, sens = o["metamodele"], o["gammes"], o["sensibilite"]
    a, don = o["application"], o["donnees"]

    # 1. Titre
    s = D.prs.slides.add_slide(D.vide)
    D.n += 1
    tf = s.shapes.add_textbox(Cm(2), Cm(5), Cm(30), Cm(8)).text_frame
    tf.word_wrap = True
    for i, (t, taille, gras) in enumerate([
            ("Optimisation d'une semelle de chaussure de running", 36, True),
            ("Compromis amorti / retour d'énergie / masse / coût par métamodèle IA", 22, False),
            ("", 12, False),
            ("INSA Strasbourg — GM5 2026-2027 — Optimisation de la conception avec l'IA", 16, False),
            (f"Application : {URL_APP}", 14, False)]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text, p.font.size, p.font.bold = t, Pt(taille), gras
        p.font.color.rgb = BLEU if gras else GRIS
    s.notes_slide.notes_text_frame.text = (
        "Présenter l'équipe et la question : comment dimensionner le talon d'une semelle de "
        "running avec un métamodèle IA. Annoncer le plan : démarche, résultats, validation, "
        "démonstration.")

    # 2. Contexte
    s = D.diapo("Contexte et problématique", (
        "Le talon encaisse le choc à chaque foulée. Une semelle souple amortit mais talonne ; une "
        "semelle épaisse et dense protège mais pèse et coûte. 3 PA continus plus le matériau, 7 PE. "
        "La chaîne suit le cours : modèle physique, données, métamodèle, optimisation, vérification."))
    D.puces(s, [
        "Question : quelle épaisseur, densité, surface d'appui et quel matériau pour réduire le "
        "pic d'effort au talon, sans talonnage, avec un bon retour d'énergie et un coût maîtrisé ?",
        f"PA : épaisseur {fr(C.BORNES_PA['e_mm'][0], 0)}-{fr(C.BORNES_PA['e_mm'][1], 0)} mm, "
        "densité (selon matériau), surface "
        f"{fr(C.BORNES_PA['A_cm2'][0], 0)}-{fr(C.BORNES_PA['A_cm2'][1], 0)} cm², matériau EVA / TPU expansé / PEBA",
        "PE : pic de force, taux de chargement, déformation max (≤ 0,50), retour d'énergie, "
        "masse, raideur, coût relatif",
        f"Conditions fixes : coureur {fr(C.M_COUREUR_REF, 0)} kg, masse effective "
        f"{fr(a['m_eff'], 1)} kg, v0 = {fr(C.V0_REF, 1)} m/s ({fr(a['Ec_J'], 2)} J)",
        "Démarche : modèle physique → 3000 simulations → MLP → SLSQP sous contraintes → "
        "vérification physique → sensibilité"], taille=19)

    # 3. Modèle physique
    s = D.diapo("Modèle physique et hypothèses", (
        "Un degré de liberté, loi de mousse avec densification, Gibson-Ashby pour E, "
        "amortissement calibré sur le retour d'énergie publié. Validé par des cas analytiques "
        "(ressort linéaire, pose brutale) à mieux que 0,5 %. Insister sur le statut des valeurs : "
        "sourcées, hypothèses, calibrées."))
    D.puces(s, [
        "m_eff·x'' = m_eff·g − F ;  F = A·σ(ε) + c·x' ;  ε = x/e",
        "σ(ε) = E·ε·(1 + (ε/ε_d)^q / (1 − ε/ε_d)),  ε_d = 0,55 (densification)",
        "E = E_s·(ρ/ρ_s)^n,  n = 1,5 (Gibson-Ashby) ;  c = 2ζ·√(k·m_eff), ζ calibré par matériau",
        "Sourcé : retours d'énergie (EVA 65,5 %, TPU 75,9 %, PEBA 87,0 %), module du TPU, "
        "densification, densités pleines, prix (EVA 1, TPU 2, PEBA 12, source industrielle)",
        "À sourcer : E_s EVA (module apparent), v0, forme de la densification, plages de densité",
        f"Validation : 6 cas à valeurs connues ; exemple EVA 30 mm, 150 kg/m³, 30 cm² : "
        f"Pic de force = {fr(a['pe']['F_max_PC'], 3)} × poids du corps (estimation linéaire "
        f"{fr(a['F_lin_PC'], 3)})"],
        taille=18)

    # 3 bis. Hypothèses sourcées
    src = o["sources"]
    s = D.diapo("Hypothèses sourcées", (
        "Chaque constante a maintenant un statut et une source consultée. Les retours d'énergie "
        "viennent des mesures de Hoogkamer sur chaussures entières, le module du TPU expansé de "
        "Meuchelböck, les prix d'un fabricant. Le module mesuré de l'EVA (Chen 2024) n'a pas été "
        "retenu : dans ce modèle sans plateau, il donnerait 3,6 fois le poids du corps, hors des "
        "mesures de Lieberman."))
    D.tableau(s, ["Matériau", "ρ plein (kg/m³)", "E_s (MPa)", "Retour d'énergie",
                 "Prix / kg"],
              [[m, fr(d["rho_s"], 0), fr(d["E_s"] / 1e6, 2), fr(d["eta_cible"], 3),
                fr(d["prix_rel"], 0)] for m, d in src["materiaux"].items()],
              1.5, 3.5, 15.5, 3.6, taille=13)
    D.puces(s, [
        "Hoogkamer 2018 : retours d'énergie mesurés 65,5 / 75,9 / 87,0 %",
        "Meuchelböck 2024 : ETPU 0,87 MPa à 250 kg/m³, densification 55 %",
        "Lieberman 2010 : choc de 1,5 à 3 PC (talon chaussé 1,74 ± 0,45)",
        "Arkema Pebax : densité 1,00-1,01 ; FX Footwear 2026 : prix des granulés",
        "Chen 2024 (EVA) : module mesuré non retenu (pic 3,6 PC)"],
        x=1.5, y=7.6, w=15.5, h=10, taille=14)
    D.puces(s, ["Encore à sourcer :"] + [f"  {a_}" for a_ in src["a_sourcer"]],
            x=18, y=3.4, w=15, h=14, taille=15)

    # 4. Données
    s = D.diapo("Jeu de données", (
        "1000 conceptions par matériau tirées par hypercube latin, calculées par le modèle "
        "physique, exportées en Excel. Les forces médianes sont dans le bas de la plage de "
        "Lieberman ; seul le PEBA talonne, d'où sa longue queue de distribution."))
    D.puces(s, [
        f"{don['n_lignes']} simulations : {', '.join(f'{v} {k}' for k, v in don['par_materiau'].items())}",
        "Tirage par hypercube latin (seed 42), export Excel et CSV",
        f"{don['manquantes']} valeur manquante",
        "Pic de force médian : " + ", ".join(f"{k} {fr(v)} PC" for k, v in don["mediane_F"].items()),
        "Talonnage : " + ", ".join(f"{k} {fr(v, 1)} %" for k, v in don["talonnage_%"].items()),
        "Limite : force médiane du TPU légèrement sous 1,5 PC"], w=15.5, taille=17)
    D.image(s, FIG / "donnees_Fmax.png", 17.5, 3.4, w=15.5)

    # 5. Métamodèle
    s = D.diapo("Métamodèle : réseau de neurones et régression linéaire", (
        "Split 80/20, normalisations ajustées sur l'apprentissage seulement, MLP 64-64. Le "
        "métamodèle écrase la régression linéaire sur les PE non linéaires (force, taux de "
        "chargement). On ne conclut pas sur le seul R² : erreur max, erreur relative et R² à "
        "matériau fixé sont aussi contrôlés."))
    D.image(s, FIG / "metamodele_R2.png", 1.2, 3.3, w=16.5)
    D.tableau(s, ["PE", "R² métamodèle", "MAE", "R² lin."],
              [[L(p), fr(mm["mlp"][p]["R2"], 3), fr(mm["mlp"][p]["MAE"], 3), fr(mm["lin"][p]["R2"], 2)]
               for p in mm["mlp"]], 18.5, 3.5, 14, 8, taille=12)
    D.puces(s, [f"{mm['n_train']} / {mm['n_test']} lignes, {mm['n_iter']} itérations",
                f"Erreur max sur le pic de force : {fr(mm['mlp']['F_max_PC']['erreur_max'])} × poids "
                "du corps (talonnage PEBA)",
                "Métamodèle hybride retenu (diapositive suivante)"],
            x=18.5, y=12.3, w=14.5, h=5, taille=14)

    # 5 bis. Modèle hybride
    var = {(r["variante"], r["PE"]): r for r in o["variantes"]}
    s = D.diapo("Modèle hybride : formules exactes + réseau", (
        "Masse, raideur et coût ont une formule exacte : inutile de les apprendre. Le réseau ne "
        "prédit que les 4 PE non linéaires ; pic de force et taux de chargement sont appris en "
        "log (erreur relative homogène) ; chaque sortie est normalisée par matériau. L'erreur "
        "relative baisse sur tous les PE ; la masse, la raideur et le coût deviennent exacts."))
    D.image(s, FIG / "variantes_err_rel.png", 1.2, 3.3, w=17)
    R = "Hybride + log + par matériau"
    D.puces(s, [
        "Masse = ρ·e·A, raideur = E·A/e, coût = masse × prix : formule exacte",
        "Réseau : pic de force et taux de chargement (en log), déformation maximale, retour "
        "d'énergie",
        "Normalisation des sorties par matériau",
        "Erreur relative moyenne, pic de force : "
        f"{fr(var[('MLP complet', 'F_max_PC')]['err_rel_moy_%'])} % → "
        f"{fr(var[(R, 'F_max_PC')]['err_rel_moy_%'])} %",
        "Taux de chargement : "
        f"{fr(var[('MLP complet', 'taux_charge_PC_s')]['err_rel_moy_%'])} % → "
        f"{fr(var[(R, 'taux_charge_PC_s')]['err_rel_moy_%'])} %",
        f"Coût : {fr(var[('MLP complet', 'cout_rel')]['err_rel_moy_%'])} % → 0 %",
        "Log seul sur 5 PE (MLP complet) : moins bon, non retenu"],
        x=18.6, y=3.4, w=14.5, h=14, taille=15)

    # 5 ter. Validation croisée
    kf = o["kfold"]
    pm = o["par_materiau"]
    s = D.diapo("Validation croisée à 5 blocs et retour d'énergie par matériau", (
        "Le modèle est réentraîné 5 fois, chaque bloc servant une fois de test : la variante "
        "retenue est meilleure et plus stable (écart-type plus faible). Le retour d'énergie était "
        "mal suivi à matériau fixé car il varie peu dans un matériau : la normalisation par "
        "matériau corrige ce défaut."))
    D.image(s, FIG / "kfold_R2.png", 1.2, 3.3, w=16.5)
    D.tableau(s, ["Matériau", "R² retour d'énergie, MLP complet", "R² retour d'énergie, retenu"],
              [[m, fr(pm["MLP complet"][f"{m}|eta_E"]["R2"], 3), fr(pm["retenu"][f"{m}|eta_E"]["R2"], 3)]
               for m in C.MATERIAUX], 18.5, 3.5, 14, 3.5, taille=13)
    D.puces(s, [
        f"Pic de force : R² {fr(kf['MLP complet']['F_max_PC']['R2_moyen'], 3)} ± "
        f"{fr(kf['MLP complet']['F_max_PC']['R2_ecart_type'], 3)} → "
        f"{fr(kf[R]['F_max_PC']['R2_moyen'], 3)} ± {fr(kf[R]['F_max_PC']['R2_ecart_type'], 3)}",
        f"Taux de chargement : R² {fr(kf['MLP complet']['taux_charge_PC_s']['R2_moyen'], 3)} → "
        f"{fr(kf[R]['taux_charge_PC_s']['R2_moyen'], 3)}",
        f"Retour d'énergie : MAE {fr(kf['MLP complet']['eta_E']['MAE_moyenne'], 4)} → "
        f"{fr(kf[R]['eta_E']['MAE_moyenne'], 4)}",
        "Cause : normalisation globale dominée par l'écart entre matériaux"],
        x=18.5, y=7.6, w=14.5, h=9.5, taille=14)

    # 6. Optimisation par gamme
    s = D.diapo("Optimisation SLSQP par gamme", (
        "SLSQP ne gère que des variables continues : une optimisation par matériau, 5 points de "
        "départ, puis comparaison. Objectif : somme pondérée des PE normalisés. Les préréglages de "
        "gamme sont des choix de l'équipe. Chaque gamme retient un matériau différent."))
    lignes = []
    for nom, g in gam.items():
        r = g["resultats"][0]
        lignes.append([nom, r["materiau"], fr(r["e_mm"], 1), fr(r["rho"], 0), fr(r["A_cm2"], 1),
                       fr(r["F_max_PC"], 2), fr(r["eta_E"], 3), fr(r["masse_g"], 1),
                       fr(r["cout_rel"], 1)])
    D.tableau(s, ["Gamme", "Matériau", "Épaisseur (mm)", "Densité (kg/m³)", "Surface (cm²)",
                  "Pic de force (× poids du corps)", "Retour d'énergie", "Masse (g)",
                  "Coût relatif (g éq. EVA)"], lignes, 1.5, 3.5, 30.8, 4.5, taille=13)
    D.puces(s, [
        "Entrée : EVA seule, coût ≤ 20, raideur 60-250 N/mm, pic de force ≤ 2 × poids du corps "
        "— poids fort sur le coût",
        "Milieu : EVA ou TPU, retour d'énergie ≥ 0,58, pic de force ≤ 1,8, raideur 40-150 N/mm",
        "Haut : 3 matériaux, masse ≤ 15 g, coût ≤ 100, retour d'énergie ≥ 0,70, raideur "
        "20-120 N/mm — poids fort sur retour d'énergie et masse",
        "Toujours imposée : déformation maximale ≤ 0,50 (pas de talonnage)",
        "Optimums en limite de contrainte (raideur minimale, pic de force maximal)"], y=9, h=8.5, taille=17)

    # 7. Pareto
    pa = o["pareto"]
    s = D.diapo("Fronts de Pareto (epsilon-contrainte)", (
        "Le front montre tous les compromis sans fixer de pondération. Amorti contre retour "
        "d'énergie : chaque matériau occupe une bande ; le PEBA donne le meilleur retour "
        "d'énergie. Amorti contre coût : l'EVA domine tout. L'ingénieur choisit le compromis."))
    D.image(s, FIG / "pareto_F_eta.png", 1.2, 3.3, w=15.5)
    D.image(s, FIG / "pareto_F_cout.png", 17.2, 3.3, w=15.5)
    D.puces(s, [
        "Gauche : pic de force / retour d'énergie, 3 matériaux, sans contrainte de gamme",
        f"Droite : pic de force / coût, milieu de gamme : {pa['n_front']} points non dominés sur "
        f"{pa['n_points']}, tous en {', '.join(pa['materiaux_front'])}"],
        y=14.2, h=3.5, taille=15)

    # 8. Vérification
    eo = o["ecarts_optimums"]
    en = o["enrichissement"]
    s = D.diapo("Écart métamodèle / physique aux optimums : avant / après", (
        "Chaque optimum est recalculé avec le modèle physique. En v1, le MLP se trompait de 8 à "
        "13 % sur les petites valeurs. En v2, le MLP complet viole la raideur minimale ; le modèle "
        "hybride ramène l'écart sous 5 % sans violation. La boucle d'enrichissement ajoute des "
        "simulations autour des optimums et descend sous le seuil de 2 %."))
    D.image(s, FIG / "ecarts_avant_apres.png", 1.2, 3.3, w=17)
    av = o.get("avant", {}).get("ecarts_optimums", {})
    D.puces(s, [
        "Écart max (toutes gammes) :",
        f"  v1 : {fr(max(av.values()), 1)} %" if av else "  v1 : -",
        f"  v2 MLP complet : {fr(max(d['ecart_max_%'] for d in eo['MLP complet'].values()), 1)} %"
        f", {sum(bool(d['violations_physique']) for d in eo['MLP complet'].values())} optimum(s) "
        "non admissible(s)",
        f"  v2 hybride : {fr(max(d['ecart_max_%'] for d in eo['retenu'].values()), 1)} %, "
        "tous admissibles",
        f"  v2 enrichi : {fr(max(r['écart max après (%)'] for r in en['resume'].values()), 1)} %",
        f"Enrichissement : {en['n_ajouts']} simulations ajoutées, seuil {fr(en['seuil_%'], 0)} %, "
        "on garde le meilleur tour",
        "Marge de 1 × RMSE conservée sur les PE appris par le réseau"],
        x=18.6, y=3.4, w=14.5, h=14, taille=15)

    # 9. Sensibilité
    inf = sens["influence"]
    s = D.diapo("Sensibilité : module E ± 30 %, exposant n de 1 à 2", (
        "Les optimums sont recalculés avec le modèle physique sans réoptimisation. E est le "
        "paramètre dominant : une mousse plus souple écrase plus, entre dans la densification et "
        "le pic de force augmente. Le classement des matériaux ne change pas. Donnée à "
        "fiabiliser en priorité : E_s de l'EVA et du PEBA."))
    D.image(s, FIG / "sensibilite_Fmax.png", 1.2, 3.3, w=17)
    t = pd.DataFrame(sens["tableau"])
    nn = t[t["scénario"] != "nominal"]
    perdus = nn[~nn["respecte"]]
    ok_partout = [sc for sc, d in nn.groupby("scénario") if d["respecte"].all()]
    D.puces(s, [
        f"E : pic de force jusqu'à {fr(inf['F_max_PC']['E'], 0)} %, taux de chargement "
        f"{fr(inf['taux_charge_PC_s']['E'], 0)} %, déformation max. {fr(inf['eps_max']['E'], 0)} %",
        f"n : pic de force jusqu'à {fr(inf['F_max_PC']['n'], 0)} %, raideur {fr(inf['raideur_N_mm']['n'], 0)} %",
        f"Retour d'énergie : moins de {fr(max(inf['eta_E'].values()), 1)} %",
        "Contraintes non respectées : " + ", ".join(
            f"{r['scénario']} ({r['gamme'].split()[0].lower()})" for _, r in perdus.iterrows()),
        "Optimums toujours admissibles : " + (", ".join(ok_partout) or "aucun scénario"),
        "Matériau le mieux classé par J inchangé dans tous les scénarios"
        if not t["classement_change"].any() else "Classement des matériaux modifié"],
        x=18.6, y=3.4, w=14.5, h=14, taille=14)

    # 9 bis. Optimisation robuste
    rb = o["robuste"]["tableau"]
    s = D.diapo("Optimisation robuste et coût de la robustesse", (
        "Mode robuste : on réoptimise jusqu'à ce que les contraintes tiennent dans les 5 "
        "scénarios, en resserrant côté métamodèle chaque contrainte dépassée. La robustesse coûte "
        "peu en entrée et milieu de gamme. En haut de gamme, aucune conception PEBA n'est "
        "robuste : il faut passer au TPU expansé, plus lourd mais beaucoup moins cher."))
    D.image(s, FIG / "cout_robustesse.png", 1.2, 3.3, w=15.5)
    D.tableau(s, ["Gamme", "Scénarios OK", "J", "Masse g", "Coût"],
              [[g.split()[0], f"{r['scénarios respectés (nominal)']} → {r['scénarios respectés (robuste)']}",
                f"{fr(r['J nominal'], 3)} → {fr(r['J robuste'], 3)}",
                f"{fr(r['masse nominal (g)'], 1)} → {fr(r['masse robuste (g)'], 1)}",
                f"{fr(r['coût nominal'], 1)} → {fr(r['coût robuste'], 1)}"] for g, r in rb.items()],
              17.5, 3.5, 15.5, 4, taille=12)
    D.puces(s, [
        "Boucle : optimiser → recalcul physique dans 5 scénarios → resserrer les limites "
        "dépassées (× valeur nominale / valeur du scénario) → réoptimiser",
        "Plus simple que d'ajouter E comme entrée du métamodèle (jeu 5 fois plus grand)",
        "Haut de gamme : PEBA impossible (pic de force ≤ 1,8 × poids du corps et raideur ≥ 20 "
        "N/mm pour E −30 % incompatibles avec masse ≤ 15 g) → TPU expansé",
        "Scénarios sur n jamais limitants"],
        x=17.5, y=8.2, w=15.5, h=9, taille=14)

    # 9 ter. Conseil coureur
    co = o["conseil"]
    s = D.diapo("Conseil coureur : masse, envie et budget", (
        "La page traduit un profil en cahier des charges : le budget fixe la gamme et les matériaux, "
        "l'envie fixe les poids des objectifs, la masse change le modèle physique. On optimise "
        "directement sur le modèle physique car le métamodèle n'est appris que pour 70 kg. Insister : "
        "conseil indicatif, seuils de budget et poids choisis par l'équipe, pas un avis médical. "
        f"Le profil de 90 kg dépasse le domaine de validité ({fr(co['masse_max_kg'], 0)} kg)."))
    D.tableau(s, ["Profil", "Matériau conseillé", "Épaisseur (mm)", "Densité (kg/m³)",
                  "Pic de force (× poids du corps)", "Retour d'énergie", "Verdict"],
              [[f"{fr(r['masse_kg'], 0)} kg, {r['envie'].lower()}, {fr(r['budget_eur'], 0)} €",
                r["materiau"], fr(r["conception"]["e_mm"], 1), fr(r["conception"]["rho"], 0),
                fr(r["pe"]["F_max_PC"]), fr(r["pe"]["eta_E"], 2),
                ("Conforme" if r["conforme"] else "Non conforme")
                + (" (extrapolé)" if r["avertissements"] else "")] for r in co["profils"][1:]],
              1.5, 3.5, 30.8, 4.5, taille=13)
    ef = co["effet_masse"]
    D.puces(s, [
        "Budget → gamme → matériaux : " + " ; ".join(
            f"{b['texte']} : {', '.join(b['materiaux'])}" for b in C.BUDGETS.values()),
        "Envie → poids des objectifs de la fonction J déjà utilisée",
        "Masse du coureur → masse effective (7 %) et poids du corps ; calcul sur le modèle physique",
        f"Coureur plus lourd : semelle plus épaisse et plus dense (polyvalent, 130 €, "
        f"{ef[0]['materiau']} : {fr(ef[0]['e_mm'], 1)} mm et {fr(ef[0]['rho'], 0)} kg/m³ à "
        f"{ef[0]['masse_kg']} kg ; {fr(ef[-1]['e_mm'], 1)} mm et {fr(ef[-1]['rho'], 0)} kg/m³ à "
        f"{ef[-1]['masse_kg']} kg)",
        "Conseil indicatif, pas un avis médical"], y=10.4, h=7.2, taille=17)

    # 10. Limites
    s = D.diapo("Limites", (
        "Être transparent : plusieurs valeurs restent à sourcer, le modèle est simplifié et le "
        "métamodèle n'est valable que dans son domaine. La sensibilité et le mode robuste "
        "montrent quelles hypothèses comptent le plus."))
    D.puces(s, [
        "Modèle à 1 degré de liberté, coureur de 70 kg (sauf conseil coureur), v0 = 1,2 m/s (à sourcer)",
        "E_s de l'EVA : module apparent à sourcer (le module mesuré donne des forces hors plage)",
        "Retours d'énergie mesurés sur chaussures entières (plaque carbone pour le PEBA)",
        "Prix : source industrielle ; préréglages de gamme et pondérations : choix de l'équipe",
        "Prédictions valables seulement dans le domaine d'apprentissage (alerte dans l'application)",
        "Force médiane du TPU expansé légèrement sous la plage de 1,5 à 3 fois le poids du corps",
        "Conseil coureur : seuils de budget et poids des envies choisis par l'équipe, sans source ; "
        f"extrapolé au-delà de {fr(o['conseil']['masse_max_kg'], 0)} kg (énergie d'impact > 3,99 J)"],
        taille=18)

    # 11. Conclusion
    rb = o["robuste"]["tableau"]
    s = D.diapo("Conclusion", (
        "Rappeler les résultats : hypothèses sourcées, métamodèle hybride plus précis et validé "
        "par validation croisée, optimums confirmés par la physique, mode robuste qui garantit "
        "les contraintes malgré l'incertitude sur E. Ouvrir sur les améliorations."))
    D.puces(s, [
        f"Métamodèle hybride : R² ≥ {fr(min(v['R2'] for v in mm['mlp'].values()), 3)} sur les 7 PE "
        f"(masse, raideur, coût exacts), contre {fr(mm['lin']['F_max_PC']['R2'], 2)} pour la "
        "régression linéaire sur le pic de force",
        "Optimums nominaux : " + " ; ".join(
            f"{k.split(' ')[0].lower()} → {g['resultats'][0]['materiau']}" for k, g in gam.items())
        + ", tous confirmés par la physique",
        "Optimums robustes : " + " ; ".join(
            f"{k.split(' ')[0].lower()} → {r['matériau robuste']} (ΔJ {sg(r['ΔJ'], 3)})"
            for k, r in rb.items()),
        "Le module E reste la donnée la plus influente : essais de compression à prévoir",
        "Pistes : sourcer v0 et E_s de l'EVA, étude des prix de vente, foulée du coureur"],
        taille=18)

    # 12. Démonstration
    s = D.diapo("Démonstration en direct", (
        "Ouvrir le lien la veille et le matin (mise en veille). Prévoir la version locale en "
        "secours (streamlit run app.py). Suivre exactement le scénario ci-contre, environ "
        "5 minutes."))
    D.puces(s, [
        f"Lien : {URL_APP} (secours : streamlit run app.py)",
        "Accueil : parcours guidé ; Modèle physique : constantes et sources, tornado, robuste",
        "Données → Analyse : matrice de corrélation, effet de l'épaisseur sur le pic de force",
        "Modélisation : Entraîner, comparaison des variantes, validation croisée",
        "Prédiction : EVA 30 mm / 150 kg/m³ / 30 cm² → verdict, fiche PDF ; puis gamme Haut",
        "Optimisation : Milieu de gamme → Lancer (nominal puis robuste) → Pareto (clic sur un "
        "point) → trois gammes côte à côte → enrichissement",
        "Conseil coureur : 70 kg, performance, 200 € → PEBA ; puis 80 € → EVA"], taille=18)
    return D


def main():
    o = charger_ou_calculer()
    figures(o)
    D = construire(o)
    DOSSIER.mkdir(parents=True, exist_ok=True)
    D.prs.save(SORTIE)
    print(f"Écrit : {SORTIE} ({D.n} diapositives)")


if __name__ == "__main__":
    main()
