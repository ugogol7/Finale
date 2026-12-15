"""core/dataset.py : génération du jeu de données par simulation.

Pour chaque matériau de constants.MATERIAUX :
    - tirage de n échantillons (e_mm, rho, A_cm2) par hypercube latin (LHS) :
        e_mm  dans BORNES_PA["e_mm"]   [mm]
        rho   dans [rho_min, rho_max] du matériau   [kg/m3]
        A_cm2 dans BORNES_PA["A_cm2"]  [cm2]
    - calcul des PE par le modèle physique (physics.simuler).

Le LHS découpe chaque plage en n intervalles de même largeur et place exactement un point
dans chacun : le domaine est couvert régulièrement, même avec peu de points.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import qmc

from core import constants as C
from core import physics as P

DOSSIER_DATA = Path(__file__).resolve().parent.parent / "data"
NOM_FICHIER = "dataset_semelle"


def _echantillons_lhs(materiau, n, rng):
    """Tire n points (e_mm, rho, A_cm2) par hypercube latin dans les bornes du matériau."""
    mat = C.MATERIAUX[materiau]
    bornes_inf = [C.BORNES_PA["e_mm"][0], mat["rho_min"], C.BORNES_PA["A_cm2"][0]]
    bornes_sup = [C.BORNES_PA["e_mm"][1], mat["rho_max"], C.BORNES_PA["A_cm2"][1]]
    lhs = qmc.LatinHypercube(d=3, rng=rng)
    return qmc.scale(lhs.random(n), bornes_inf, bornes_sup)


def generer_dataset(n_par_materiau=1000, seed=42):
    """Génère le jeu de données : une ligne par simulation d'impact.

    Colonnes : materiau, e_mm, rho, A_cm2, puis tous les PE renvoyés par physics.simuler.
    La même seed donne exactement le même tableau (reproductibilité).
    """
    # Un générateur indépendant par matériau, dérivé de la seed unique
    graines = np.random.SeedSequence(seed).spawn(len(C.MATERIAUX))

    lignes = []
    for materiau, graine in zip(C.MATERIAUX, graines):
        points = _echantillons_lhs(materiau, n_par_materiau, np.random.default_rng(graine))
        for e_mm, rho, A_cm2 in points:
            pe = P.simuler(float(e_mm), float(rho), float(A_cm2), materiau)
            lignes.append({"materiau": materiau, "e_mm": float(e_mm), "rho": float(rho),
                           "A_cm2": float(A_cm2), **pe})

    return pd.DataFrame(lignes)


def sauvegarder(df, dossier=DOSSIER_DATA):
    """Écrit le tableau en Excel (.xlsx) et en CSV dans le dossier data/. Renvoie les deux chemins."""
    dossier = Path(dossier)
    dossier.mkdir(parents=True, exist_ok=True)
    chemin_xlsx = dossier / f"{NOM_FICHIER}.xlsx"
    chemin_csv = dossier / f"{NOM_FICHIER}.csv"
    df.to_excel(chemin_xlsx, index=False, sheet_name="dataset")
    df.to_csv(chemin_csv, index=False, encoding="utf-8-sig")   # utf-8-sig : accents lisibles dans Excel
    return chemin_xlsx, chemin_csv


if __name__ == "__main__":
    df = generer_dataset()
    print(df.shape)
    for chemin in sauvegarder(df):
        print("Écrit :", chemin)
