"""core/constants.py : matériaux, constantes du modèle, bornes des PA, limite de talonnage, prix relatifs.

Chaque valeur porte un statut et une source (dictionnaires SOURCES et STATUTS ci-dessous) :
    « sourcée »        valeur lue dans une source consultée (référence complète dans REFERENCES)
    « partielle »      cohérente avec une source, mais la source ne porte pas exactement sur ce cas
    « industrielle »   source de fabricant ou de distributeur, non académique
    « calibrée »       calculée par le code à partir de valeurs sourcées
    « à sourcer »      hypothèse de l'équipe, aucune source consultée ne la confirme
Version 2 (séance 3) : sources vérifiées en ligne le 14/12/2026 ; voir CLAUDE.md pour l'AVANT / APRÈS.
"""

# --- Références réellement consultées -----------------------------------------
REFERENCES = {
    "Meuchelböck 2024": (
        "Meuchelböck J., Peiffer C., Walter L., Dippold M., Munro P., Ruckdäschel H. Influence of "
        "temperature on the compression properties of expanded thermoplastic polyurethane (ETPU). "
        "Journal of Materials Science: Materials in Engineering 19:10, 2024. "
        "https://doi.org/10.1186/s40712-024-00149-9"),
    "Chen 2024": (
        "Chen H., Sun D., Gao L., Liu X., Zhang M. Mechanical Behavior of Closed-Cell Ethylene-Vinyl "
        "Acetate Foam under Compression. Polymers 16(1):34, 2024. "
        "https://doi.org/10.3390/polym16010034"),
    "Hoogkamer 2018": (
        "Hoogkamer W., Kipp S., Frank J.H., Farina E.M., Luo G., Kram R. A Comparison of the "
        "Energetic Cost of Running in Marathon Racing Shoes. Sports Medicine 48:1009-1019, 2018. "
        "https://pmc.ncbi.nlm.nih.gov/articles/PMC5856879/"),
    "Lieberman 2010": (
        "Lieberman D.E., Venkadesan M., Werbel W.A., et al. Foot strike patterns and collision "
        "forces in habitually barefoot versus shod runners. Nature 463:531-535, 2010. "
        "https://doi.org/10.1038/nature08723"),
    "Arkema Pebax": (
        "Arkema / Formerra. Pebax elastomers - A polymer in motion (brochure produit), 2021. "
        "https://www.formerra.com/sites/default/files/2021-07/pebax-elastomers-brochure-optimized.pdf"),
    "FX Footwear 2026": (
        "FX Footwear (Fuxiang Group). Supercritical Fluid Foaming Materials: EVA, TPU, TPEE & PEBA "
        "Explained, 29/04/2026. https://fxfootwear.com/supercritical-fluid-foaming-materials/"),
    "Clark 2020": (
        "Clark K.P., Meng C.R., Stearne D.J. 'Whip from the hip': thigh angular motion, ground contact "
        "mechanics, and running speed. Biology Open 9(10):bio053546, 2020. "
        "https://doi.org/10.1242/bio.053546"),
    "Brevet US 11378477": (
        "Kent State University. Apparatus for measuring surface profile of normal and shear stress. "
        "Brevet US 11,378,477 B2, 2022. https://patents.google.com/patent/US11378477B2/en"),
    "Pointure (Wikipédia)": (
        "Shoe size, Wikipedia : pointure européenne = 3/2 × longueur du pied (cm) + 2. "
        "https://en.wikipedia.org/wiki/Shoe_size"),
}

# --- Constantes générales -------------------------------------------------
G = 9.81                    # m/s2
M_COUREUR_REF = 70.0        # kg   coureur de référence (sert à exprimer F en poids du corps)

# Masse effective de l'impact = fraction de la masse du corps.
FRAC_MASSE_EFF = 0.07

# Vitesse d'impact (vitesse de compression de la semelle à t = 0). Énergie cinétique 3,5 J.
# Essai à 1,6 m/s (6,3 J) écarté par l'équipe.
V0_REF = 1.2                # m/s

# Plage de contrôle du pic de choc (Lieberman 2010, vérifiée dans le texte de l'article) :
# « abrupt collision force of approximately 1.5-3 times body weight » ; coureurs chaussés
# attaquant par le talon : 1,74 ± 0,45 poids du corps.
PLAGE_FORCE_PC = (1.5, 3.0)
F_TALON_CHAUSSE_PC = 1.74

# --- Loi du matériau ------------------------------------------------------
N_GA = 1.5                  # exposant de Gibson-Ashby (entre 1 et 2 pour les cellules fermées)
EPS_D = 0.55                # début de densification
EPS_LIM = 0.50              # limite de talonnage : rester avant la densification
Q_DENS = 4.0                # raideur de la transition vers la densification

# --- Domaine de conception (PA) ------------------------------------------
BORNES_PA = {
    "e_mm": (15.0, 40.0),   # épaisseur de la semelle au talon, mm
    "A_cm2": (20.0, 45.0),  # surface d'appui du talon, cm2
}

# --- Matériaux ------------------------------------------------------------
# E = E_s * (rho / rho_s) ** n   (Gibson-Ashby)
MATERIAUX = {
    "EVA": {
        "rho_s": 950.0, "E_s": 15.0e6,
        "rho_min": 80.0, "rho_max": 250.0, "rho_ref": 150.0,
        "eta_cible": 0.655, "zeta": 0.0744, "prix_rel": 1.0,
    },
    "TPU expansé": {
        "rho_s": 1210.0, "E_s": 9.26376e6,
        "rho_min": 150.0, "rho_max": 280.0, "rho_ref": 250.0,
        "eta_cible": 0.759, "zeta": 0.0479, "prix_rel": 2.0,
    },
    "PEBA": {
        "rho_s": 1010.0, "E_s": 12.0e6,
        "rho_min": 55.0, "rho_max": 150.0, "rho_ref": 90.0,
        "eta_cible": 0.870, "zeta": 0.0268, "prix_rel": 12.0,
    },
}

# Configuration de référence utilisée pour la calibration de zeta
CONFIG_REF = {"e_mm": 30.0, "A_cm2": 30.0}

# --- Statut et source de chaque valeur --------------------------------------------
# (statut, source / justification). Affiché dans la page Modèle physique.
STATUTS = {
    "G": ("sourcée", "constante physique"),
    "M_COUREUR_REF": ("à sourcer", "coureur de référence choisi par l'équipe"),
    "FRAC_MASSE_EFF": ("partielle", "Chi & Schmitt 2005 (5,3 %) et Sinclair 2018 (6,9 à 12 %), "
                                    "cités en séance 1, non revérifiés en séance 3"),
    "V0_REF": ("à sourcer", "hypothèse ; énergie 3,5 J dans la plage 0,24-3,99 J de Chi & Schmitt "
                            "2005 (non revérifié)"),
    "PLAGE_FORCE_PC": ("sourcée", "Lieberman 2010 : « approximately 1.5-3 times body weight »"),
    "F_TALON_CHAUSSE_PC": ("sourcée", "Lieberman 2010 : 1,74 ± 0,45 PC (talon, chaussé)"),
    "N_GA": ("partielle", "Chen 2024 (relations de Gibson-Ashby, exposant entre 1 et 2) ; "
                          "ajustement libre sur les 5 mousses EVA de Chen : n = 1,03"),
    "EPS_D": ("sourcée", "Meuchelböck 2024 : densification à 55 % (ETPU 253 kg/m3, ambiante)"),
    "EPS_LIM": ("calibrée", "déduite de EPS_D : rester avant la densification"),
    "Q_DENS": ("à sourcer", "forme de la loi de densification choisie par l'équipe"),
    "BORNES_PA": ("à sourcer", "plages d'épaisseur et de surface choisies par l'équipe"),
    "CONFIG_REF": ("à sourcer", "conception de référence choisie par l'équipe"),
}

SOURCES_MATERIAUX = {
    "EVA": {
        "rho_s": ("sourcée", "Chen 2024 : ρs = 950 kg/m3 (données du fournisseur)"),
        "E_s": ("à sourcer", "hypothèse 15 MPa conservée. Chen 2024 mesure un module initial "
                             "2,77 à 6,98 MPa pour 80 à 180 kg/m3 (Es fournisseur 112 MPa) ; repris "
                             "dans ce modèle sans plateau, il donne un pic de force médian de 3,6 PC, "
                             "hors de Lieberman 2010 : non retenu (voir CLAUDE.md)"),
        "rho_min/max": ("partielle", "Chen 2024 : mousses EVA commerciales de 80 à 180 kg/m3 ; "
                                     "plage 150-250 kg/m3 citée dans le même article"),
        "rho_ref": ("partielle", "dans la plage 150-250 kg/m3 citée par Chen 2024"),
        "eta_cible": ("sourcée", "Hoogkamer 2018 : 65,5 % (chaussure à mousse EVA, mesure sur "
                                 "chaussure entière)"),
        "zeta": ("calibrée", "calibrée pour atteindre eta_cible (physics.calibrer_zeta)"),
        "prix_rel": ("industrielle", "FX Footwear 2026 : EVA ~1,5-2,5 $/kg (référence 1)"),
    },
    "TPU expansé": {
        "rho_s": ("sourcée", "Arkema Pebax : TPU souples 1,21-1,25 g/cm3"),
        "E_s": ("calibrée", "calée sur Meuchelböck 2024 : 0,87 MPa à 250 kg/m3 et 23 °C"),
        "rho_min/max": ("à sourcer", "plage choisie par l'équipe"),
        "rho_ref": ("sourcée", "Meuchelböck 2024 : éprouvettes de 250 kg/m3"),
        "eta_cible": ("sourcée", "Hoogkamer 2018 : 75,9 % (chaussure à mousse BOOST en TPU)"),
        "zeta": ("calibrée", "calibrée pour atteindre eta_cible"),
        "prix_rel": ("industrielle", "FX Footwear 2026 : TPU ~3-5 $/kg, soit ~2 fois l'EVA"),
    },
    "PEBA": {
        "rho_s": ("sourcée", "Arkema Pebax : 1,00-1,01 g/cm3"),
        "E_s": ("partielle", "Arkema Pebax : module en traction ISO 527 de 10 MPa (2533) à 18 MPa "
                             "(3533) pour les grades souples ; grade de la mousse non confirmé"),
        "rho_min/max": ("à sourcer", "plage choisie par l'équipe"),
        "rho_ref": ("à sourcer", "densité de mousse PEBA non confirmée par une source consultée"),
        "eta_cible": ("sourcée", "Hoogkamer 2018 : 87,0 % (chaussure ZoomX en PEBA, avec plaque "
                                 "carbone)"),
        "zeta": ("calibrée", "calibrée pour atteindre eta_cible"),
        "prix_rel": ("industrielle", "FX Footwear 2026 : PEBA ~18-30 $/kg, soit ~12 fois l'EVA "
                                     "par kg (4-5 fois par semelle, plus légère)"),
    },
}


def tableau_sources():
    """Lignes (constante, valeur, statut, source) pour l'affichage dans l'application."""
    lignes = []
    glob = {"G": G, "M_COUREUR_REF": M_COUREUR_REF, "FRAC_MASSE_EFF": FRAC_MASSE_EFF,
            "V0_REF": V0_REF, "PLAGE_FORCE_PC": PLAGE_FORCE_PC,
            "F_TALON_CHAUSSE_PC": F_TALON_CHAUSSE_PC, "N_GA": N_GA, "EPS_D": EPS_D,
            "EPS_LIM": EPS_LIM, "Q_DENS": Q_DENS, "BORNES_PA": BORNES_PA, "CONFIG_REF": CONFIG_REF}
    for k, v in glob.items():
        statut, src = STATUTS[k]
        lignes.append({"constante": k, "matériau": "—", "valeur": str(v), "statut": statut,
                       "source": src})
    for m, d in MATERIAUX.items():
        for k, (statut, src) in SOURCES_MATERIAUX[m].items():
            if k == "rho_min/max":
                val = f"{d['rho_min']:g} à {d['rho_max']:g}"
            elif k == "E_s":
                val = f"{d['E_s'] / 1e6:.3g} MPa"
            else:
                val = f"{d[k]:g}"
            lignes.append({"constante": k, "matériau": m, "valeur": val, "statut": statut,
                           "source": src})
    return lignes


def a_sourcer():
    """Constantes encore au statut « à sourcer » (liste de libellés)."""
    return [f"{l['constante']} ({l['matériau']})" if l["matériau"] != "—" else l["constante"]
            for l in tableau_sources() if l["statut"] == "à sourcer"]


# --- Conseil coureur (core/conseil.py) -----------------------------------------------
# Profil demandé à l'utilisateur : masse (kg), envie, budget (euros). Choix de l'équipe, sans source :
# voir HYPOTHESES_CONSEIL, affiché sous le résultat de la page « Trouve ta semelle ».
PLAGE_MASSE_COUREUR = (50.0, 100.0)     # kg, curseur de la page
PLAGE_BUDGET = (50, 300)                # euros, curseur de la page

# Énergie cinétique avant impact mesurée par Chi & Schmitt 2005 : 0,24 à 3,99 J. Avec
# E = 1/2 * FRAC_MASSE_EFF * masse * V0_REF**2, la borne haute correspond à un coureur de 79 kg.
PLAGE_ENERGIE_J = (0.24, 3.99)

# Budget (prix public de la paire) -> gamme de core/optimizer.GAMMES -> matériaux autorisés
# (mêmes matériaux que la gamme, vérifié par tests/test_conseil.py).
# moins de 100 : entrée ; de 100 à 180 inclus : milieu ; plus de 180 : haut.
SEUILS_BUDGET = (100.0, 180.0)
BUDGETS = {
    "Entrée de gamme": {"texte": "moins de 100 €", "materiaux": ["EVA"]},
    "Milieu de gamme": {"texte": "de 100 à 180 €", "materiaux": ["EVA", "TPU expansé"]},
    "Haut de gamme": {"texte": "plus de 180 €", "materiaux": ["EVA", "TPU expansé", "PEBA"]},
}

# Envie -> pondérations w de l'objectif J de core/optimizer.score (échelle 0 à 2, comme les curseurs
# de la page Optimisation). Règle : 2 pour ce que le coureur recherche, 0,1 à 0,5 pour le reste,
# 0 pour un critère étranger à l'envie. Amorti : masse à 0 et coût à 0,1 (la gamme les limite déjà) ;
# avec 0,2 l'EVA passait devant le TPU expansé (200 €, 90 kg) malgré un pic de force plus élevé
# (1,35 contre 1,14). Polyvalent = pondérations par défaut de l'optimisation.
ENVIES = {
    "Amorti et confort": {"F_max_PC": 2.0, "taux_charge_PC_s": 2.0, "eta_E": 0.0, "masse_g": 0.0,
                          "cout_rel": 0.1},
    "Performance et retour d'énergie": {"F_max_PC": 0.5, "taux_charge_PC_s": 0.0, "eta_E": 2.0,
                                        "masse_g": 0.5, "cout_rel": 0.2},
    "Légèreté": {"F_max_PC": 0.5, "taux_charge_PC_s": 0.0, "eta_E": 0.5, "masse_g": 2.0,
                 "cout_rel": 0.2},
    "Polyvalent": {"F_max_PC": 1.0, "taux_charge_PC_s": 0.0, "eta_E": 1.0, "masse_g": 0.5,
                   "cout_rel": 0.5},
}

# (hypothèse, statut, justification) : mêmes statuts que STATUTS
HYPOTHESES_CONSEIL = [
    ("Budget → gamme : moins de 100 €, de 100 à 180 €, plus de 180 €", "à sourcer",
     "seuils choisis par l'équipe (prix public de la paire), aucune étude de marché consultée ; le "
     "modèle ne calcule qu'un coût matière relatif, pas un prix de vente"),
    ("Gamme → matériaux autorisés et limites (masse, coût, raideur, pic de force)", "à sourcer",
     "préréglages de gamme de la page Optimisation, choix de l'équipe"),
    ("Envie → pondérations des objectifs", "à sourcer",
     "choix de l'équipe : 2 pour l'objectif recherché, 0 à 0,5 pour les autres ; Polyvalent = "
     "pondérations par défaut de la page Optimisation"),
    ("Masse effective = 7 % de la masse du coureur, quelle que soit cette masse", "partielle",
     "Chi & Schmitt 2005 (5,3 %) et Sinclair 2018 (6,9 à 12 %)"),
    ("Vitesse d'impact de 1,2 m/s, indépendante de la masse du coureur", "à sourcer",
     "même valeur que dans le reste du projet"),
    ("Domaine de validité en masse", "partielle",
     "énergie d'impact dans la plage 0,24 à 3,99 J de Chi & Schmitt 2005, soit 79 kg au plus"),
]


# --- Profil facultatif : allure et pointure (hypothèses « à justifier ») ------------------------
# Profil non renseigné : vitesse d'impact V0_REF et surface d'appui optimisée, comme avant.
#
# Allure -> vitesse d'impact : v0 = 0,27 x - 0,02, x = vitesse de course en m/s (= 1000 / (60 × allure
# en min/km)). Régression de Clark 2020 (154 essais, 3,1 à 10,0 m/s) sur la vitesse verticale de la
# CHEVILLE à la pose du pied. À justifier : on l'applique à la compression de la semelle au talon, et
# on la prolonge sous 3,1 m/s (allures plus lentes que 5:23 min/km), avec un avertissement.
# V0_REF = 1,2 m/s correspond à 4,5 m/s, soit environ 3:41 min/km.
V0_PENTE = 0.27                         # sans unité
V0_ORDONNEE = -0.02                     # m/s
PLAGE_VITESSE_MESUREE = (3.1, 10.0)     # m/s, essais de Clark 2020
# Entre 5:23 et ALLURE_EXTRAPOLEE (incluse), simple note : la droite est peu prolongée. Au-delà, le
# conseil est « Extrapolé ». Seuil à justifier (choix de l'équipe).
ALLURE_EXTRAPOLEE = 6.5                 # min/km
PLAGE_ALLURE = (3.5, 8.0)               # min/km, choix proposés dans les pages

# Pointure -> surface d'appui du talon : A = A_POINTURE_REF × (L / L_ref)², L = longueur du pied
# = (pointure - 2) × 2/3 cm. Point de calage : 35 cm² pour une taille US 10 (« rough estimation »,
# brevet US 11378477), prise ici comme équivalente à une pointure 43. À justifier : le calage, et le
# fait que la surface suive le carré de la longueur. De 35 à 48, A reste dans BORNES_PA (20 à 45 cm²).
POINTURE_REF = 43.0
A_POINTURE_REF = 35.0                   # cm2
PLAGE_POINTURE = (35, 48)


def v0_depuis_allure(allure_min_km):
    """Vitesse d'impact [m/s] pour une allure [min/km] ; None -> V0_REF."""
    if allure_min_km is None:
        return V0_REF
    return V0_PENTE * 1000.0 / (60.0 * allure_min_km) + V0_ORDONNEE


def longueur_pied_cm(pointure):
    """Longueur du pied [cm] pour une pointure européenne (pointure = 3/2 × longueur + 2)."""
    return (pointure - 2.0) * 2.0 / 3.0


def surface_depuis_pointure(pointure):
    """Surface d'appui du talon [cm2] fixée par la pointure européenne ; None -> None (optimisée)."""
    if pointure is None:
        return None
    return A_POINTURE_REF * (longueur_pied_cm(pointure) / longueur_pied_cm(POINTURE_REF)) ** 2


def texte_allure(allure_min_km):
    """5.5 -> « 5:30 min/km »."""
    if allure_min_km is None:
        return "Je ne sais pas"
    s = round(allure_min_km * 60)
    return f"{s // 60}:{s % 60:02d} min/km"


# Affichées avec HYPOTHESES_CONSEIL ; statut « à justifier » : choix de l'équipe à défendre, appuyé ou
# non sur une source qui ne porte pas exactement sur ce cas.
HYPOTHESES_PROFIL = [
    ("Allure → vitesse d'impact : v0 = 0,27 × vitesse de course (m/s) − 0,02", "à justifier",
     "régression de Clark 2020 sur la vitesse verticale de la cheville à la pose du pied (3,1 à 10 m/s) ; "
     "appliquée ici à l'écrasement de la semelle au talon, et prolongée aux allures plus lentes que "
     "5:23 min/km"),
    ("Allure entre 5:23 et 6:30 min/km : simple note ; au-delà de 6:30, conseil « Extrapolé »",
     "à justifier", "seuil choisi par l'équipe : à 6:30 min/km, la vitesse de course est 17 % sous la plus "
                    "lente mesurée par Clark 2020"),
    ("Allure non renseignée : vitesse d'impact de 1,2 m/s", "à justifier",
     "valeur de référence du projet ; avec la relation ci-dessus, c'est une allure d'environ 3:41 min/km"),
    ("Pointure → surface du talon : 35 cm² en 43, proportionnelle au carré de la longueur du pied",
     "à justifier",
     "35 cm² pour un pied de taille US 10, estimation grossière citée dans le brevet US 11378477 ; la "
     "loi en carré de la longueur est un choix de l'équipe (pied agrandi sans changer de forme)"),
    ("Pointure non renseignée : surface d'appui choisie par l'optimisation", "à justifier",
     "comportement d'origine ; elle prend presque toujours la valeur minimale, 20 cm²"),
    ("« Mousse plus souple que prévu » : module de la mousse réduit de 30 %", "à justifier",
     "même scénario que le mode robuste de la page Optimisation"),
]


def gamme_du_budget(budget_eur):
    """Nom de la gamme (clé de BUDGETS) pour un budget en euros."""
    bas, haut = SEUILS_BUDGET
    if budget_eur < bas:
        return "Entrée de gamme"
    return "Milieu de gamme" if budget_eur <= haut else "Haut de gamme"


# --- Libellés d'affichage -----------------------------------------------------------
# Les noms techniques (e_mm, F_max_PC...) restent dans le code, les fichiers Excel / CSV, les
# modèles sauvegardés et les tests ; ces libellés ne servent qu'à l'affichage (interface, fiche).
# Convention : l'unité est entre parenthèses à la fin du libellé.
LIBELLES = {
    # colonnes du jeu de données (core/dataset.py)
    "e_mm": "Épaisseur de la semelle (mm)",
    "rho": "Densité de la mousse (kg/m³)",
    "A_cm2": "Surface d'appui du talon (cm²)",
    "materiau": "Matériau",
    "F_max_N": "Force maximale (N)",
    "F_max_PC": "Pic de force (× poids du corps)",
    "taux_charge_PC_s": "Taux de chargement (× poids du corps / s)",
    "eps_max": "Déformation maximale (sans unité)",
    "eta_E": "Retour d'énergie (sans unité, entre 0 et 1)",
    "masse_g": "Masse de la semelle (g)",
    "raideur_N_mm": "Raideur (N/mm)",
    "cout_rel": "Coût relatif (g équivalent EVA)",
    "talonnage": "Talonnage (oui / non)",
    "t_contact_ms": "Durée de contact (ms)",
    # colonnes calculées par l'optimisation et la sensibilité
    "J": "Objectif pondéré J (sans unité, à minimiser)",
    "classe_raideur": "Classe de raideur",
    "faisable": "Admissible",
    "n_faisables": "Départs admissibles",
    "robuste": "Robuste (tous scénarios)",
    "iterations": "Itérations",
    "violation": "Violation résiduelle (sans unité)",
    "respecte": "Contraintes respectées",
    "materiau_retenu": "Matériau retenu",
    "gamme": "Gamme",
    # conseil coureur
    "masse_coureur_kg": "Masse du coureur (kg)",
    "budget_eur": "Budget (€)",
    "allure_min_km": "Allure habituelle (min/km)",
    "pointure": "Pointure (européenne)",
    "statut_conseil": "Statut",
    "envie": "Envie du coureur",
    "verdict": "Verdict",
}

# Contenus entre parenthèses qui ne sont pas des unités
_PAS_UNITE = ("sans unité", "oui / non", "à minimiser")


def _decouper(lib):
    """('Pic de force', '× poids du corps') : sépare le libellé et la parenthèse finale."""
    if lib.endswith(")") and " (" in lib:
        i = lib.rindex(" (")
        return lib[:i], lib[i + 2:-1]
    return lib, ""


def libelle(nom, avec_unite=True):
    """Libellé lisible d'une colonne technique, avec ou sans l'unité entre parenthèses.

    Les colonnes de variation de la sensibilité (var_<PE>_%) donnent « Variation de <libellé> (%) ».
    Un nom inconnu est renvoyé tel quel.
    """
    if not isinstance(nom, str):
        return nom
    if nom in LIBELLES:
        lib = LIBELLES[nom]
    elif nom.startswith("var_") and nom.endswith("_%") and nom[4:-2] in LIBELLES:
        lib = f"Variation : {libelle(nom[4:-2], False).lower()} (%)"
    else:
        return nom
    return lib if avec_unite else _decouper(lib)[0]


def unite(nom):
    """Unité d'une colonne technique ('' si sans unité ou inconnue)."""
    _, u = _decouper(libelle(nom))
    return "" if u.startswith(_PAS_UNITE) else u


def libelles_dict(d, avec_unite=True):
    """Même dictionnaire avec les clés techniques remplacées par leur libellé (formats de tableau)."""
    return {libelle(k, avec_unite): v for k, v in d.items()}


def renommer_colonnes(df, avec_unite=True, index=False):
    """Copie du DataFrame avec des libellés lisibles, pour l'affichage uniquement.

    Renomme les colonnes (et les étiquettes et le nom de l'index si index=True) ; le DataFrame
    d'origine et ses données ne sont pas modifiés.
    """
    out = df.rename(columns=lambda c: libelle(c, avec_unite))
    if index:
        out = out.rename(index=lambda c: libelle(c, avec_unite))
    if out.index.name is not None:
        out = out.rename_axis(libelle(out.index.name, avec_unite))
    return out
