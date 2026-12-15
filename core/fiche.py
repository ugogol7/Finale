"""core/fiche.py : schéma de la semelle à l'échelle et fiche de conception exportable (sans Streamlit).

Schéma : le bloc talon est représenté par une ellipse de surface A (hypothèse de forme [H] :
rapport longueur / largeur = 1,3, ordre de grandeur d'un talon) vue de dessus, et par un rectangle
de longueur égale au grand axe et de hauteur e vu de côté. Les deux vues sont à la même échelle (mm).

Fiche : paramètres, PE prédits (métamodèle), PE recalculés (modèle physique), vérification des
contraintes et hypothèses, en Excel (openpyxl) et en PDF (reportlab).
"""

import io
import math
from datetime import date

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from core import constants as C

RAPPORT_TALON = 1.3       # [H] longueur / largeur du talon (forme elliptique)
# Palette fixe des matériaux, dans tous les graphiques ; distinguable par les daltoniens (écart de
# couleur simulé ≥ 9, contre 3,4 pour l'ancien couple orange / vert).
COULEURS = {"EVA": "#2A78D6", "TPU expansé": "#EB6834", "PEBA": "#1BAF7A"}

# PE de la fiche, dans l'ordre ; libellés et unités : C.LIBELLES (core/constants.py)
PE_FICHE = ["F_max_PC", "taux_charge_PC_s", "eps_max", "eta_E", "masse_g", "raideur_N_mm",
            "cout_rel"]
COL_PE = "Paramètre d'évaluation"


def dimensions_talon(A_cm2, rapport=RAPPORT_TALON):
    """(longueur, largeur) en mm de l'ellipse de surface A : A = pi * a * b, a = rapport * b."""
    b = math.sqrt(A_cm2 * 100.0 / (math.pi * rapport))     # demi-largeur en mm (A en mm2)
    return 2 * rapport * b, 2 * b


def schema_semelle(e_mm, A_cm2, materiau="", titre=None, echelle_max=None):
    """Figure plotly : vue de dessus (ellipse de surface A) et vue de côté (épaisseur e), en mm.

    echelle_max : étendue commune des axes (mm), pour comparer plusieurs conceptions à la même
    échelle ; par défaut, ajustée à la conception.
    """
    L, l = dimensions_talon(A_cm2)
    coul = COULEURS.get(materiau, "#888888")
    t = [2 * math.pi * i / 120 for i in range(121)]
    X = [L / 2 * math.cos(v) for v in t]
    Y = [l / 2 * math.sin(v) for v in t]
    fig = make_subplots(rows=2, cols=1, row_heights=[0.6, 0.4], vertical_spacing=0.16,
                        subplot_titles=(f"Vue de dessus : A = {A_cm2:.1f} cm²",
                                        f"Vue de côté : e = {e_mm:.1f} mm"))
    fig.add_trace(go.Scatter(x=X, y=Y, fill="toself", fillcolor=coul, line=dict(color="black"),
                             opacity=0.7, name=materiau or "talon", hoverinfo="skip"), 1, 1)
    fig.add_trace(go.Scatter(x=[-L / 2, L / 2, L / 2, -L / 2, -L / 2], y=[0, 0, e_mm, e_mm, 0],
                             fill="toself", fillcolor=coul, line=dict(color="black"), opacity=0.7,
                             showlegend=False, hoverinfo="skip"), 2, 1)
    fig.add_trace(go.Scatter(x=[-L / 2 - 5, L / 2 + 5], y=[-1.5, -1.5], mode="lines",
                             line=dict(color="grey", width=6), showlegend=False,
                             hoverinfo="skip"), 2, 1)                 # sol
    ext = echelle_max or max(L, 45.0) + 10
    for r in (1, 2):
        fig.update_xaxes(range=[-ext / 2, ext / 2], title_text="mm" if r == 2 else None,
                         row=r, col=1)
    fig.update_yaxes(scaleanchor="x", scaleratio=1, range=[-ext / 2 * 0.8, ext / 2 * 0.8],
                     row=1, col=1)
    fig.update_yaxes(scaleanchor="x2", scaleratio=1, range=[-5, max(e_mm, 40) + 5], row=2, col=1)
    fig.update_layout(height=520, showlegend=False, margin=dict(l=10, r=10, t=60, b=10),
                      title=titre or f"{materiau} : talon {L:.0f} × {l:.0f} mm, e = {e_mm:.1f} mm")
    fig.add_annotation(text=f"Ellipse de surface A, longueur / largeur = {RAPPORT_TALON} [H]",
                       xref="paper", yref="paper", x=0, y=-0.02, showarrow=False,
                       font=dict(size=10, color="grey"))
    return fig


# ---------------------------------------------------------------------------
# Fiche de conception
# ---------------------------------------------------------------------------
def tableau_fiche(conception, pe_meta, pe_phys, contraintes_liste, violations_phys=()):
    """DataFrame PE : prédit, physique, écart relatif, unité ; plus la liste des contraintes avec
    leur verdict (modèle physique)."""
    lignes = []
    for p in PE_FICHE:
        if p not in pe_phys:
            continue
        m = float(pe_meta[p]) if pe_meta is not None and p in pe_meta else float("nan")
        ph = float(pe_phys[p])
        lignes.append({COL_PE: C.libelle(p, False), "unité": C.unite(p) or "sans unité",
                       "métamodèle": m, "modèle physique": ph,
                       "écart (%)": 100 * (m - ph) / abs(ph) if ph else float("nan"),
                       "nom technique": p})
    pe = pd.DataFrame(lignes)
    cont = (verdicts(pe_phys, contraintes_liste).drop(columns=["PE"])
            .rename(columns={"valeur": "valeur (physique)"}))
    return pe, cont


SEUIL_PROCHE = 0.05       # marge relative sous laquelle une contrainte est signalée « proche »


def verdicts(pe, contraintes_liste, tol_rel=1e-3, seuil_proche=SEUIL_PROCHE):
    """Verdict de chaque contrainte (PE, sens, limite, libellé) pour un dict de PE.

    marge (%) = distance à la limite rapportée à la limite, positive si la contrainte est
    respectée ; « proche » si 0 <= marge < seuil_proche (5 %). Tolérance relative tol_rel (0,1 %).
    """
    lignes = []
    for nom, sens, lim, lib in contraintes_liste:
        v = float(pe[nom])
        marge = ((lim - v) if sens == "max" else (v - lim)) / (abs(lim) or 1.0)
        ok = marge >= -tol_rel
        lignes.append({"contrainte": lib, "PE": nom, "valeur": v, "limite": lim,
                       "marge (%)": 100 * marge, "verdict": "Conforme" if ok else "Non conforme",
                       "proche": ok and marge < seuil_proche})
    return pd.DataFrame(lignes, columns=["contrainte", "PE", "valeur", "limite", "marge (%)",
                                         "verdict", "proche"])


def hypotheses():
    """Hypothèses du modèle à rappeler sur la fiche."""
    return [
        f"Coureur de référence {C.M_COUREUR_REF:.0f} kg, masse effective "
        f"{100 * C.FRAC_MASSE_EFF:.0f} % du corps, vitesse d'impact {C.V0_REF} m/s (à sourcer).",
        "Modèle à un degré de liberté, compression uniforme du talon, amortissement visqueux "
        "calibré sur le retour d'énergie mesuré (Hoogkamer 2018).",
        f"Module de la mousse E = E_s (rho / rho_s)^{C.N_GA} (Gibson-Ashby, rho : densité de la "
        f"mousse, rho_s : densité du polymère plein) ; densification à {C.EPS_D:.0%} de "
        f"déformation ; limite de talonnage : déformation maximale <= {C.EPS_LIM}.",
        "Indices de prix au kilogramme EVA 1, TPU expansé 2, PEBA 12 (FX Footwear 2026, "
        "source industrielle).",
        "Valeurs « à sourcer » : " + ", ".join(C.a_sourcer()) + ".",
        "Les prédictions du métamodèle ne valent que dans le domaine d'apprentissage ; le modèle "
        "physique reste la référence.",
    ]


def fiche_excel(conception, pe_meta, pe_phys, contraintes_liste, titre="Fiche de conception",
                hypotheses_liste=None, profil=()):
    """Classeur Excel (bytes) : feuilles Conception, PE, Contraintes, Hypothèses.

    hypotheses_liste : hypothèses à imprimer à la place de hypotheses() ; profil : lignes
    (paramètre, valeur, unité) du coureur, ajoutées à la conception (conseil coureur)."""
    pe, cont = tableau_fiche(conception, pe_meta, pe_phys, contraintes_liste)
    L, l = dimensions_talon(conception["A_cm2"])
    params = pd.DataFrame([
        ("Titre", titre, ""), ("Date", date.today().isoformat(), ""),
        (C.libelle("materiau"), conception["materiau"], ""),
        (C.libelle("e_mm", False), round(float(conception["e_mm"]), 2), C.unite("e_mm")),
        (C.libelle("rho", False), round(float(conception["rho"]), 1), C.unite("rho")),
        (C.libelle("A_cm2", False), round(float(conception["A_cm2"]), 2), C.unite("A_cm2")),
        ("Talon (ellipse) longueur x largeur", f"{L:.0f} x {l:.0f}", "mm"), *profil,
    ], columns=["paramètre", "valeur", "unité"])
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        params.to_excel(w, sheet_name="Conception", index=False)
        pe.to_excel(w, sheet_name="PE", index=False)
        cont.to_excel(w, sheet_name="Contraintes", index=False)
        pd.DataFrame({"hypothèse": hypotheses_liste or hypotheses()}).to_excel(w, sheet_name="Hypothèses", index=False)
        for ws in w.book.worksheets:
            for col in ws.columns:
                ws.column_dimensions[col[0].column_letter].width = min(
                    80, max(12, max(len(str(c.value or "")) for c in col) + 2))
    return buf.getvalue()


def _latin(s):
    """Caractères absents des polices PDF standard remplacés (≤, ≥, ², ±)."""
    return (str(s).replace("≤", "<=").replace("≥", ">=").replace("²", "2").replace("±", "+/-")
            .replace("·", "."))


def _fr(v, n=3):
    if isinstance(v, str):
        return v
    if v != v:          # NaN
        return "-"
    return f"{v:.{n}g}".replace(".", ",")


def fiche_pdf(conception, pe_meta, pe_phys, contraintes_liste, titre="Fiche de conception",
              hypotheses_liste=None, profil=()):
    """Fiche PDF (bytes, une page A4) : paramètres, schéma, PE, contraintes, hypothèses
    (hypotheses_liste et profil : voir fiche_excel)."""
    from reportlab.graphics.shapes import Drawing, Ellipse, Line, Rect, String
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    pe, cont = tableau_fiche(conception, pe_meta, pe_phys, contraintes_liste)
    styles = getSampleStyleSheet()
    petit = styles["BodyText"].clone("petit", fontSize=8, leading=10)
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm,
                            topMargin=12 * mm, bottomMargin=12 * mm, title=titre)
    L, l = dimensions_talon(conception["A_cm2"])
    e = float(conception["e_mm"])
    admissible = (cont["verdict"] == "Conforme").all() if len(cont) else True

    story = [Paragraph(titre, styles["Title"]),
             Paragraph(f"Semelle de running, bloc talon - {date.today().strftime('%d/%m/%Y')}",
                       styles["Normal"]), Spacer(1, 4 * mm)]
    style_tab = TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DDE6F0")),
                            ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                            ("VALIGN", (0, 0), (-1, -1), "MIDDLE")])
    params = [["Paramètre", "Valeur", "Unité"],
              [C.libelle("materiau"), conception["materiau"], ""]]
    for p in ("e_mm", "rho", "A_cm2"):
        params.append([C.libelle(p, False), _fr(float(conception[p]), 3), _latin(C.unite(p))])
    params.append(["Talon longueur x largeur", f"{L:.0f} x {l:.0f}", "mm"])
    params += [[a, _latin(b), _latin(c)] for a, b, c in profil]
    # schéma à l'échelle 1:3 (1 mm réel -> 1/3 mm sur la page)
    k = mm / 3
    d = Drawing(80 * mm, 60 * mm)
    cx, cy = 40 * mm, 38 * mm
    coul = colors.HexColor(COULEURS.get(conception["materiau"], "#888888"))
    d.add(Ellipse(cx, cy, L / 2 * k, l / 2 * k, fillColor=coul, strokeColor=colors.black))
    d.add(Rect(cx - L / 2 * k, 4 * mm, L * k, e * k, fillColor=coul, strokeColor=colors.black))
    d.add(Line(cx - L / 2 * k - 8, 4 * mm, cx + L / 2 * k + 8, 4 * mm, strokeWidth=2))
    d.add(String(2, 58 * mm, "Vue de dessus (A) et de côté (e), échelle 1:3", fontSize=7))
    t1 = Table(params, colWidths=[45 * mm, 30 * mm, 15 * mm], style=style_tab)
    story.append(Table([[t1, d]], colWidths=[95 * mm, 85 * mm]))
    story.append(Spacer(1, 3 * mm))
    verdict = "CONCEPTION ADMISSIBLE" if admissible else "CONCEPTION NON ADMISSIBLE"
    story.append(Paragraph(f"<b><font color='{'#1a7f37' if admissible else '#c62828'}'>"
                           f"{verdict}</font></b> (vérification par le modèle physique)",
                           styles["Heading3"]))
    lignes = [[COL_PE, "Unité", "Métamodèle", "Physique", "Écart (%)"]]
    for _, r in pe.iterrows():
        lignes.append([r[COL_PE], _latin(r["unité"]), _fr(r["métamodèle"], 4),
                       _fr(r["modèle physique"], 4), _fr(r["écart (%)"], 2)])
    story += [Table(lignes, colWidths=[50 * mm, 35 * mm, 28 * mm, 28 * mm, 22 * mm],
                    style=style_tab), Spacer(1, 3 * mm)]
    lc = [["Contrainte", "Valeur", "Limite", "Marge (%)", "Verdict"]]
    st_c = TableStyle(style_tab.getCommands())
    for i, (_, r) in enumerate(cont.iterrows(), start=1):
        lc.append([_latin(r["contrainte"]), _fr(r["valeur (physique)"], 4), _fr(r["limite"], 4),
                   _fr(r["marge (%)"], 2), r["verdict"]])
        st_c.add("TEXTCOLOR", (4, i), (4, i),
                 colors.HexColor("#1a7f37" if r["verdict"] == "Conforme" else "#c62828"))
    story += [Table(lc, colWidths=[76 * mm, 25 * mm, 25 * mm, 22 * mm, 29 * mm], style=st_c),
              Spacer(1, 3 * mm), Paragraph("<b>Hypothèses</b>", styles["Heading4"])]
    story += [Paragraph("- " + _latin(h).replace("<", "&lt;"), petit) for h in hypotheses_liste or hypotheses()]
    doc.build(story)
    return buf.getvalue()
