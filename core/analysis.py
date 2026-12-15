"""core/analysis.py : statistiques, corrélations et tendances PA / PE (sans Streamlit).

Pas de modélisation ici : les courbes de tendance (polynôme de degré 1 ou 2 par moindres carrés)
servent uniquement à lire l'effet d'un PA sur un PE.
"""

import numpy as np
import pandas as pd

# Seuils d'interprétation (choix de présentation, à citer dans le manuel)
SEUIL_EFFET_NUL = 0.1        # |corrélation de Spearman| en dessous : pas d'effet net
SEUIL_COURBURE = 0.05        # gain de R² du degré 2 sur le degré 1 au-delà : relation courbe
SEUILS_DISPERSION = (0.8, 0.5)   # R² >= 0,8 : faible ; >= 0,5 : moyenne ; sinon forte


def statistiques(df, colonnes):
    """Statistiques descriptives (effectif, moyenne, écart-type, min, quartiles, max) par colonne."""
    stats = df[colonnes].describe().T
    stats = stats.rename(columns={"count": "effectif", "mean": "moyenne", "std": "écart-type",
                                  "min": "min", "25%": "Q1", "50%": "médiane", "75%": "Q3",
                                  "max": "max"})
    stats["effectif"] = stats["effectif"].astype(int)
    return stats


def matrice_correlation(df, colonnes, methode="pearson"):
    """Matrice de corrélation ('pearson' : liaison linéaire ; 'spearman' : liaison monotone)."""
    return df[colonnes].corr(method=methode)


def ajuster_tendance(x, y, degre=1):
    """Ajuste y = polynôme(x) de degré 1 ou 2 par moindres carrés.

    Renvoie (coefficients du plus haut degré au terme constant, R²).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    coefs = np.polyfit(x, y, degre)
    y_ajuste = np.polyval(coefs, x)
    ss_res = float(np.sum((y - y_ajuste) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return coefs, r2


def courbe_tendance(x, coefs, n_points=100):
    """Points (x, y) de la courbe de tendance sur l'étendue de x, pour le tracé."""
    x = np.asarray(x, dtype=float)
    xs = np.linspace(np.nanmin(x), np.nanmax(x), n_points)
    return xs, np.polyval(coefs, xs)


def interpreter_effet(x, y):
    """Caractérise l'effet de x (PA) sur y (PE) : sens, forme et dispersion.

    - sens : signe de la corrélation de Spearman (liaison monotone) ;
    - forme : courbe si le degré 2 améliore R² de plus de SEUIL_COURBURE ;
    - dispersion : à partir du R² du meilleur des deux ajustements.
    """
    s = pd.Series(np.asarray(x, dtype=float))
    t = pd.Series(np.asarray(y, dtype=float))
    rho_s = float(s.corr(t, method="spearman"))
    if not np.isfinite(rho_s):
        rho_s = 0.0
    _, r2_lin = ajuster_tendance(x, y, 1)
    _, r2_quad = ajuster_tendance(x, y, 2)

    if abs(rho_s) < SEUIL_EFFET_NUL:
        sens = "nul"
    else:
        sens = "positif" if rho_s > 0 else "négatif"
    forme = "courbe" if r2_quad - r2_lin > SEUIL_COURBURE else "linéaire"
    r2 = max(r2_lin, r2_quad)
    if r2 >= SEUILS_DISPERSION[0]:
        dispersion = "faible"
    elif r2 >= SEUILS_DISPERSION[1]:
        dispersion = "moyenne"
    else:
        dispersion = "forte"

    return {"spearman": rho_s, "r2_lin": r2_lin, "r2_quad": r2_quad,
            "sens": sens, "forme": forme, "dispersion": dispersion}


def texte_interpretation(pa, pe, effet):
    """Phrase d'aide à la lecture du graphique PE = f(PA)."""
    if effet["sens"] == "nul" and effet["forme"] == "courbe" and effet["dispersion"] != "forte":
        debut = (f"Effet non monotone de {pa} sur {pe} (courbe en U ou en cloche) : "
                 f"{pe} ne varie pas toujours dans le même sens (Spearman = {effet['spearman']:.2f}).")
    elif effet["sens"] == "nul":
        debut = f"Pas d'effet net de {pa} sur {pe} (Spearman = {effet['spearman']:.2f})."
    else:
        verbe = "augmente" if effet["sens"] == "positif" else "diminue"
        debut = (f"Effet {effet['sens']} : quand {pa} augmente, {pe} {verbe} "
                 f"en moyenne (Spearman = {effet['spearman']:.2f}).")
    forme = ("La relation est plutôt linéaire" if effet["forme"] == "linéaire"
             else "La relation est courbe (le degré 2 suit mieux les points)")
    forme += f" : R² linéaire = {effet['r2_lin']:.2f}, R² degré 2 = {effet['r2_quad']:.2f}."
    disp = {
        "faible": "Dispersion faible : ce PA explique à lui seul l'essentiel des variations du PE.",
        "moyenne": "Dispersion moyenne : ce PA joue un rôle, mais les autres PA comptent aussi.",
        "forte": "Dispersion forte : ce PA seul explique peu le PE ; l'effet dépend surtout "
                 "des autres PA (ou du matériau).",
    }[effet["dispersion"]]
    return f"{debut} {forme} {disp}"
