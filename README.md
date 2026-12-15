# Optimisation d'une semelle de chaussure de running par IA

Projet GM5, INSA Strasbourg, module « Optimisation de la conception avec l'IA ».

Application Streamlit d'aide à la conception du bloc talon d'une semelle de running :
quelle épaisseur, quelle densité de mousse, quelle surface d'appui et quel matériau (EVA, TPU
expansé, PEBA) choisir pour réduire le pic d'effort à l'impact, sans talonnage, avec un bon retour
d'énergie et un coût maîtrisé ?

Chaîne de calcul : **modèle physique d'impact → jeu de données (3000 simulations) → métamodèle
hybride (formules exactes pour masse, raideur, coût ; réseau de neurones MLP pour le reste) →
optimisation SLSQP sous contraintes → vérification de l'optimum avec le modèle physique**, avec
front de Pareto cliquable, préréglages de gamme, analyse de sensibilité, mode robuste (contraintes
tenues pour E ± 30 % et n = 1 à 2), enrichissement du jeu de données et fiche de conception
(PDF / Excel).

Version 2 : constantes sourcées (tableau des sources dans la page Modèle physique), validation
croisée à 5 blocs, comparaison des variantes du métamodèle.

La page **Conseil coureur** part de la masse (50 à 100 kg), de l'envie et du budget d'un coureur et
propose un matériau et une semelle. Conseil indicatif, pas un avis médical : les seuils de budget et les
poids des envies sont des hypothèses de l'équipe (`BUDGETS`, `ENVIES` dans `core/constants.py`), et le
résultat est extrapolé au-delà de 79 kg.

Application en ligne : https://chaussures.streamlit.app/

## Installation locale (Windows, PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Python 3.12 ou plus récent. Testé avec Python 3.15, Streamlit 1.68, scikit-learn 1.10.

## Lancement

```powershell
streamlit run app.py
```

L'application s'ouvre dans le navigateur (http://localhost:8501). La page Accueil propose un
parcours guidé ; parcourir ensuite les pages du menu de gauche dans l'ordre. Si `data/dataset_semelle.xlsx` ou `models/metamodele_mlp.joblib` manquent,
ils sont régénérés automatiquement au premier lancement (environ 15 s pour le jeu de données).

## Structure

```
app.py                  routeur (menu st.navigation ; régénère le jeu de données s'il manque)
requirements.txt        dépendances de l'application
requirements-dev.txt    + pytest (tests)
core/                   calculs, sans Streamlit
  constants.py          matériaux, constantes, bornes, statut et sources des valeurs
  physics.py            modèle d'impact à 1 degré de liberté, calcul des PE (dont formules exactes)
  dataset.py            génération du jeu de données (hypercube latin) et export Excel / CSV
  data_loader.py        lecture et préparation du jeu de données
  analysis.py           statistiques, corrélations, tendances
  surrogate.py          métamodèle hybride / MLP (split 80/20, normalisation, métriques,
                        validation croisée, comparaison des variantes, sauvegarde)
  optimizer.py          SLSQP, préréglages de gamme, front de Pareto, vérification physique
  sensitivity.py        sensibilité des optimums au module E (±30 %) et à l'exposant n (1 à 2)
  robust.py             optimisation robuste (contraintes tenues dans 5 scénarios)
  enrichment.py         enrichissement du jeu de données autour des optimums
  fiche.py              schéma à l'échelle, verdicts, fiche de conception PDF / Excel
  conseil.py            conseil selon la masse, l'envie et le budget (modèle physique seul)
pages/                  les 9 pages de l'application (00_Accueil à 08_Conseil_coureur)
data/                   jeu de données (dataset_semelle.xlsx et .csv)
models/                 métamodèle sauvegardé (metamodele_mlp.joblib)
tests/                  tests pytest
```

## Tests

```powershell
pip install -r requirements-dev.txt
python -m pytest tests -v
```

138 tests : cas analytiques du modèle physique, génération et chargement des données, analyse,
métamodèle (séparation sans fuite, reproductibilité, R², modèle hybride, validation croisée),
optimisation (bornes, contraintes, écart MLP / modèle physique), sensibilité, mode robuste,
enrichissement, fiche de conception, libellés d'affichage, conseil coureur, ouverture des 9 pages.

## Noms des colonnes

L'interface affiche des libellés explicites avec unité (« Épaisseur de la semelle (mm) »,
« Pic de force (× poids du corps) »...). Les fichiers Excel / CSV, le code et le métamodèle
sauvegardé gardent les noms techniques (`e_mm`, `F_max_PC`...) : un fichier importé doit utiliser
ces noms. Correspondance : `LIBELLES` dans `core/constants.py`.

## Régénérer les données ou le modèle

```powershell
python -m core.dataset      # jeu de données (seed 42, 1000 points par matériau)
python -m core.surrogate    # apprentissage et sauvegarde du métamodèle
python -m core.sensitivity  # tableau de sensibilité
```
