# Mise en ligne de l'application (GitHub + Streamlit Community Cloud)

Aucune installation de git n'est nécessaire : tout se fait dans le navigateur.
Le dossier à envoyer est `A_DEPOSER_SUR_GITHUB/` (même contenu que `A_DEPOSER_SUR_GITHUB.zip`).
Pour le reconstruire après une modification du code : `python outils/preparer_depot.py`.

## 1. Créer le dépôt GitHub

1. Se connecter sur https://github.com (créer un compte si besoin).
2. En haut à droite : **+** > **New repository**.
3. Nom du dépôt : par exemple `semelle-running-ia`. Visibilité : **Public** (le plus simple pour
   Streamlit Community Cloud).
4. Ne cocher **ni** « Add a README file », **ni** « Add .gitignore », **ni** de licence (ces
   fichiers sont déjà dans le dossier). Cliquer **Create repository**.

## 2. Envoyer les fichiers par le site

1. Sur la page du dépôt vide, cliquer sur le lien **uploading an existing file**
   (ou, si le dépôt contient déjà un fichier : **Add file** > **Upload files**).
2. Ouvrir `A_DEPOSER_SUR_GITHUB/` dans l'Explorateur Windows, sélectionner **tout son contenu**
   (Ctrl+A : `app.py`, `core`, `pages`, `data`, `models`, `tests`, `outils`, les fichiers `.md`,
   `.txt` et `.gitignore`) et le **glisser-déposer** dans la zone de la page GitHub.
   - Glisser le *contenu* du dossier, pas le dossier lui-même : `app.py` doit se trouver à la
     racine du dépôt.
   - Ne pas envoyer le fichier `.zip` : GitHub ne le décompresse pas.
   - Le glisser-déposer conserve les sous-dossiers (Chrome, Edge ou Firefox). Le bouton
     « choose your files » ne les conserve pas : utiliser le glisser-déposer.
   - Moins de 100 fichiers et aucun fichier de plus de 25 Mo : l'envoi passe en une seule fois.
3. Attendre la fin du chargement (liste des fichiers affichée), écrire un message en bas, par
   exemple « Version de remise », puis **Commit changes**.
4. Vérifier sur la page du dépôt : `app.py`, `requirements.txt` et les dossiers `core/`, `pages/`,
   `data/`, `models/` sont visibles à la racine ; `pages/` contient les 9 fichiers `00_Accueil.py`
   à `08_Conseil_coureur.py`.

## 3. Déployer sur Streamlit Community Cloud

1. Aller sur https://share.streamlit.io et se connecter avec le compte GitHub
   (**Continue with GitHub**), autoriser l'accès demandé.
2. Cliquer **Create app** > **Deploy a public app from GitHub**
   (selon la version de l'interface : **New app**).
3. Renseigner :
   - **Repository** : `<votre-compte>/semelle-running-ia`
   - **Branch** : `main`
   - **Main file path** : `app.py`
   - **App URL** : choisir un sous-domaine lisible, par exemple `semelle-running-gm5`
4. **Advanced settings** > **Python version** : choisir la version la plus récente proposée
   (3.12 ou plus). Pas de secrets à renseigner.
5. Cliquer **Deploy**. L'installation des dépendances prend quelques minutes ; le journal
   (« Manage app », en bas à droite) affiche l'avancement.

## 4. Vérifier que le lien fonctionne

1. Ouvrir l'URL `https://<sous-domaine>.streamlit.app` dans une **fenêtre de navigation privée**
   (pour tester comme un visiteur non connecté).
2. La page Accueil s'affiche avec le parcours guidé. Le menu de gauche affiche : Accueil,
   Contexte, Modèle physique, Données, Analyse, Modélisation, Prédiction, Optimisation.
3. Ouvrir les pages dans l'ordre :
   - Contexte, Modèle physique (tableau des sources ; la section « Sensibilité » et le mode
     robuste se calculent en quelques dizaines de secondes au premier affichage), Données, Analyse ;
   - Modélisation : cliquer **Entraîner** ; R² ≥ 0,99 pour tous les PE ; comparaison des variantes
     et validation croisée (calcul plus long au premier affichage, puis mis en cache) ;
   - Prédiction : changer le matériau et les curseurs ; bandeau « Conception admissible » ;
     télécharger la fiche PDF ;
   - Optimisation : **Lancer l'optimisation** (nominal puis robuste), front de Pareto (cliquer un
     point), trois gammes côte à côte.
4. Au premier lancement en ligne, si la version de scikit-learn du serveur diffère de celle qui a
   créé `models/metamodele_mlp.joblib`, le métamodèle est réentraîné automatiquement (environ
   1 s) : c'est normal.
5. Copier l'URL dans le rapport et le manuel.

Une application inactive plusieurs jours est mise en veille : la page affiche alors un bouton
**« Yes, get this app back up! »**. Cliquer dessus et attendre environ une minute. Penser à
ouvrir le lien le matin de la présentation.

## 5. Mettre à jour l'application

Modifier le code en local, lancer `python -m pytest tests -v`, puis
`python outils/preparer_depot.py`. Sur GitHub, refaire **Add file** > **Upload files** avec les
fichiers modifiés (même emplacement) puis **Commit changes**. Streamlit Cloud redéploie
automatiquement en une à deux minutes.

**Passage à la version 2.** Le plus sûr est de renvoyer tout le contenu de
`A_DEPOSER_SUR_GITHUB/` (les fichiers existants sont remplacés). Fichiers nouveaux ou modifiés :
`app.py` (devenu le routeur du menu), `requirements.txt` (ajout de `reportlab`), `README.md`,
`DEPLOIEMENT.md`, tout `core/` (nouveaux : `robust.py`, `enrichment.py`, `fiche.py`), tout
`pages/` (nouveau : `00_Accueil.py`), tout `tests/`, `outils/`, `data/` et `models/` (jeu de
données et métamodèle régénérés). Comme `requirements.txt` change, Streamlit Cloud réinstalle les
dépendances : si l'application ne redémarre pas seule, **Manage app** > **⋮** > **Reboot app**.

## En cas de problème

| Symptôme | Cause probable | Solution |
|---|---|---|
| `ModuleNotFoundError` dans le journal | `requirements.txt` absent de la racine | vérifier qu'il est à côté de `app.py` |
| `No matching distribution found` | version de Python trop ancienne | Settings > Python version : la plus récente |
| Menu sans les 9 pages | dossier `pages/` envoyé ailleurs | `pages/` doit être à la racine, à côté de `app.py` |
| `ModuleNotFoundError: reportlab` | ancien `requirements.txt` | renvoyer `requirements.txt`, puis Reboot app |
| Menu « app, Contexte… » (ancien) | ancien `app.py` | renvoyer `app.py` et `pages/00_Accueil.py` |
| « Fichier par défaut introuvable » | `data/` non envoyé | renvoyer `data/` ; sinon la page d'accueil le régénère |
