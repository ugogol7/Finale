"""outils/preparer_depot.py : construit A_DEPOSER_SUR_GITHUB/ et son zip.

Copie uniquement les fichiers nécessaires à l'application en ligne et aux tests (pas de .venv,
caches, manuel ni présentation). Lancer depuis la racine du projet :
    python outils/preparer_depot.py
"""

import shutil
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
CIBLE = RACINE / "A_DEPOSER_SUR_GITHUB"

FICHIERS = ["app.py", "requirements.txt", "requirements-dev.txt", "requirements-docs.txt",
            "README.md", ".gitignore", ".streamlit/config.toml",
            "DEPLOIEMENT.md", "data/dataset_semelle.xlsx", "data/dataset_semelle.csv",
            "models/metamodele_mlp.joblib"]
MOTIFS = ["core/*.py", "pages/*.py", "tests/*.py", "outils/*.py"]


def liste_fichiers():
    fichiers = [RACINE / f for f in FICHIERS]
    for motif in MOTIFS:
        fichiers += sorted(RACINE.glob(motif))
    manquants = [str(f.relative_to(RACINE)) for f in fichiers if not f.exists()]
    if manquants:
        raise FileNotFoundError(f"Fichiers absents : {manquants}")
    return fichiers


def _vider(dossier):
    """Supprime les fichiers et sous-dossiers sans supprimer les dossiers verrouillés.

    Sous Windows, OneDrive ou l'Explorateur peuvent verrouiller un dossier (« Accès refusé ») :
    un dossier qui ne peut pas être supprimé est simplement laissé vide, puis rempli à nouveau.
    """
    for p in sorted(dossier.rglob("*"), key=lambda q: len(q.parts), reverse=True):
        if p.is_dir():
            try:
                p.rmdir()
            except OSError:
                pass
        else:
            p.unlink()


def preparer():
    if CIBLE.exists():
        _vider(CIBLE)
    fichiers = liste_fichiers()
    for f in fichiers:
        dest = CIBLE / f.relative_to(RACINE)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, dest)
    archive = shutil.make_archive(str(CIBLE), "zip", root_dir=CIBLE)
    taille = sum(f.stat().st_size for f in fichiers) / 1e6
    print(f"{len(fichiers)} fichiers copiés dans {CIBLE.name}/ ({taille:.1f} Mo)")
    print(f"Archive : {Path(archive).name} ({Path(archive).stat().st_size / 1e6:.1f} Mo)")
    plus_gros = max(fichiers, key=lambda f: f.stat().st_size)
    print(f"Plus gros fichier : {plus_gros.relative_to(RACINE)} "
          f"({plus_gros.stat().st_size / 1e6:.2f} Mo ; limite GitHub web : 25 Mo)")
    return fichiers


if __name__ == "__main__":
    preparer()
