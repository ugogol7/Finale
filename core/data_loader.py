"""core/data_loader.py : chargement et préparation du jeu de données (sans Streamlit).

Fonctions utilisées par la page « Données » ; elles restent testables hors de l'application.
"""

from pathlib import Path

import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from core import constants as C

CHEMIN_DEFAUT = Path(__file__).resolve().parent.parent / "data" / "dataset_semelle.xlsx"
COL_MATERIAU = "materiau"

# Sélection proposée par défaut si les colonnes existent
PA_DEFAUT = ["e_mm", "rho", "A_cm2"]
PE_DEFAUT = ["F_max_PC", "taux_charge_PC_s", "eps_max", "eta_E", "masse_g", "raideur_N_mm", "cout_rel"]


def charger_excel(source=CHEMIN_DEFAUT):
    """Lit la première feuille d'un fichier Excel (chemin ou fichier importé) et renvoie un DataFrame."""
    df = pd.read_excel(source, sheet_name=0)
    df.columns = [str(c).strip() for c in df.columns]
    return df


def resume(df):
    """Tableau descriptif des colonnes : type, nombre et pourcentage de valeurs manquantes."""
    n = len(df)
    manquantes = df.isna().sum()
    return pd.DataFrame({
        "colonne": df.columns,
        "type": [str(t) for t in df.dtypes],
        "valeurs manquantes": manquantes.values,
        "% manquantes": (100.0 * manquantes / n).round(2).values if n else 0.0,
    })


def colonnes_numeriques(df):
    """Colonnes numériques utilisables comme PA ou PE (les booléens, comme 'talonnage', sont exclus)."""
    return [c for c in df.columns if is_numeric_dtype(df[c]) and not is_bool_dtype(df[c])]


def materiaux(df):
    """Liste des matériaux présents (vide si la colonne 'materiau' n'existe pas)."""
    if COL_MATERIAU not in df.columns:
        return []
    return list(pd.unique(df[COL_MATERIAU].dropna()))


def filtrer_materiau(df, choix):
    """Garde les lignes des matériaux choisis (tableau inchangé si pas de colonne 'materiau')."""
    if COL_MATERIAU not in df.columns:
        return df
    return df[df[COL_MATERIAU].isin(choix)].reset_index(drop=True)


def verifier_selection(pa, pe, df):
    """Renvoie la liste des problèmes de la sélection PA / PE (liste vide si elle est valide)."""
    problemes = []
    if not pa:
        problemes.append("Choisir au moins un PA (entrée).")
    if not pe:
        problemes.append("Choisir au moins un PE (sortie).")
    communes = sorted(set(pa) & set(pe))
    if communes:
        problemes.append("Variables à la fois PA et PE : "
                         f"{', '.join(C.libelle(c, False) for c in communes)}.")
    numeriques = set(colonnes_numeriques(df))
    absentes = [c for c in list(pa) + list(pe) if c not in numeriques]
    if absentes:
        problemes.append("Colonnes absentes ou non numériques : "
                         f"{', '.join(C.libelle(c, False) for c in absentes)}.")
    return problemes
