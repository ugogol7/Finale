"""Tests du métamodèle (core/surrogate.py).

Lancer depuis la racine du projet :   python -m pytest tests -v
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import physics as P
from core import surrogate as S

CHEMIN_CSV = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "data", "dataset_semelle.csv")


@pytest.fixture(scope="module")
def df():
    return pd.read_csv(CHEMIN_CSV)


@pytest.fixture(scope="module")
def meta(df):
    return S.entrainer(df)


def test_separation_sans_fuite(meta):
    """Apprentissage et test disjoints, couvrent tout le jeu, proportions 80 / 20."""
    tr, te = set(meta["idx_train"]), set(meta["idx_test"])
    assert tr.isdisjoint(te)
    assert len(tr | te) == meta["n_lignes"]
    assert len(te) == pytest.approx(0.2 * meta["n_lignes"], abs=1)


def test_normalisation_ajustee_sur_apprentissage_seulement(df, meta):
    X = S.matrice_X(df, meta["PA"], meta["materiaux_onehot"])
    Y = df[meta["PE"]].to_numpy(dtype=float)
    assert meta["scaler_X"].mean_ == pytest.approx(X[meta["idx_train"]].mean(axis=0))
    assert meta["scaler_Y"].mean_ == pytest.approx(Y[meta["idx_train"]].mean(axis=0))
    # et différente de la moyenne sur tout le jeu (sinon le test ne prouverait rien)
    assert not np.allclose(meta["scaler_Y"].mean_, Y.mean(axis=0))


def test_codage_materiau(df, meta):
    assert meta["entrees"] == ["e_mm", "rho", "A_cm2", "mat_EVA", "mat_TPU expansé", "mat_PEBA"]
    X = S.matrice_X(df, meta["PA"], meta["materiaux_onehot"])
    assert np.all(X[:, 3:].sum(axis=1) == 1.0)


def test_reproductibilite(df, meta):
    meta2 = S.entrainer(df)
    assert np.array_equal(meta["idx_test"], meta2["idx_test"])
    assert meta2["Y_pred_mlp"] == pytest.approx(meta["Y_pred_mlp"])


def test_r2_test_raisonnable(meta):
    r2 = meta["metriques_mlp"]["R2"]
    assert (r2 > 0.95).all(), r2.to_dict()
    # le MLP fait au moins aussi bien que la régression linéaire sur chaque PE
    assert (r2 >= meta["metriques_lin"]["R2"] - 1e-3).all()


def test_evaluer_valeurs_connues():
    y = np.array([[0.0], [1.0], [2.0], [3.0]])
    p = np.array([[0.0], [1.0], [2.0], [5.0]])
    m = S.evaluer(y, p, ["a"]).loc["a"]
    assert m["MAE"] == pytest.approx(0.5)
    assert m["RMSE"] == pytest.approx(1.0)
    assert m["erreur_max"] == pytest.approx(2.0)
    assert m["R2"] == pytest.approx(1 - 4.0 / 5.0)


def test_prediction_en_unites_physiques(df, meta):
    """predire() redonne les prédictions du test et reste proche du modèle physique."""
    lignes = df.iloc[meta["idx_test"][:20]]
    pred = S.predire(meta, lignes)
    assert pred.to_numpy() == pytest.approx(meta["Y_pred_mlp"][:20])
    pe = P.simuler(30.0, 150.0, 30.0, "EVA")
    p = S.predire(meta, [{"e_mm": 30.0, "rho": 150.0, "A_cm2": 30.0, "materiau": "EVA"}]).iloc[0]
    assert p["F_max_PC"] == pytest.approx(pe["F_max_PC"], rel=0.05)
    assert p["masse_g"] == pytest.approx(pe["masse_g"], rel=0.05)


def test_fonction_rapide_identique_a_sklearn(df, meta):
    """Le calcul numpy du réseau (utilisé par l'optimiseur) redonne la prédiction de scikit-learn."""
    X = S.matrice_X(df.iloc[:50], meta["PA"], meta["materiaux_onehot"])
    assert S.fonction_rapide(meta)(X) == pytest.approx(S.predire_matrice(meta, X), rel=1e-9)


def test_hors_domaine(meta):
    ok = {"e_mm": 30.0, "rho": 100.0, "A_cm2": 30.0, "materiau": "PEBA"}
    assert S.hors_domaine(meta, ok) == []
    mauvais = dict(ok, rho=250.0)            # 250 kg/m3 : hors de la plage du PEBA
    assert len(S.hors_domaine(meta, mauvais)) == 1


def test_sauvegarde_chargement(meta, tmp_path):
    chemin = S.sauvegarder(meta, tmp_path / "m.joblib")
    m2 = S.charger(chemin)
    x = [{"e_mm": 25.0, "rho": 200.0, "A_cm2": 35.0, "materiau": "TPU expansé"}]
    assert S.predire(m2, x).to_numpy() == pytest.approx(S.predire(meta, x).to_numpy())
    assert S.compatible(m2)


def test_commentaire_signale_les_pe_mal_predits():
    fausses = pd.DataFrame({"R2": [0.99, 0.80], "MAE_rel_%": [0.5, 1.0], "err_max_rel_%": [3.0, 5.0],
                            "erreur_max": [0.1, 0.2]}, index=["bon", "mauvais"])
    msgs = S.pe_mal_predits(fausses)
    assert len(msgs) == 1 and "mauvais" in msgs[0][1]


# ---------------------------------------------------------------------------
# Version 2 : modèle hybride, log, normalisation par matériau, validation croisée
# ---------------------------------------------------------------------------
def test_pe_analytiques_identiques_au_modele_physique():
    """La formule exacte (masse, raideur, coût) donne les mêmes valeurs que physics.simuler."""
    pe = P.simuler(25.0, 120.0, 30.0, "TPU expansé")
    an = P.pe_analytiques(25.0, 120.0, 30.0, "TPU expansé")
    for p in P.PE_ANALYTIQUES:
        assert an[p] == pytest.approx(pe[p], rel=1e-12)
    # calcul manuel : masse = 120 kg/m3 * 0,025 m * 0,003 m2 = 9 g
    assert an["masse_g"] == pytest.approx(9.0)


def test_hybride_pe_analytiques_exacts(df, meta):
    """En mode hybride, masse, raideur et coût prédits = formule exacte (erreur nulle)."""
    assert meta["variante"]["mode"] == "hybride"
    assert set(meta["PE_analytiques"]) == set(P.PE_ANALYTIQUES)
    for p in P.PE_ANALYTIQUES:
        assert meta["metriques_mlp"].loc[p, "erreur_max"] < 1e-9
    assert not set(meta["PE_mlp"]) & set(P.PE_ANALYTIQUES)


def test_fonction_rapide_variantes(df):
    """fonction_rapide = predire_matrice pour chaque variante (log, par matériau, MLP complet)."""
    X = S.matrice_X(df.iloc[:40], ["e_mm", "rho", "A_cm2"], S.liste_materiaux(df))
    for v in S.VARIANTES.values():
        m = S.entrainer(df, max_iter=50, **v)
        assert S.fonction_rapide(m)(X) == pytest.approx(S.predire_matrice(m, X), rel=1e-9)


def test_transformation_cible_inversible(df):
    """Log et centrage-réduction par matériau : _depuis_cible(_vers_cible(Y)) = Y."""
    Y = df[["F_max_PC", "eta_E"]].to_numpy()
    grp = pd.factorize(df["materiau"])[0]
    tr = S._ajuster_cible(Y, grp, 3, [True, False], par_materiau=True)
    Z = S._vers_cible(Y, grp, tr)
    assert S._depuis_cible(Z, grp, tr) == pytest.approx(Y, rel=1e-12)
    # centrage-réduction par matériau : moyenne 0, écart-type 1 dans chaque groupe
    for g in range(3):
        assert Z[grp == g].mean(axis=0) == pytest.approx([0, 0], abs=1e-9)
        assert Z[grp == g].std(axis=0) == pytest.approx([1, 1], rel=1e-9)


def test_hybride_impossible_sans_materiau_connu(df):
    """Données sans colonne matériau : retour automatique au MLP complet."""
    sous = df[df["materiau"] == "EVA"].drop(columns="materiau").head(300)
    m = S.entrainer(sous, max_iter=50, mode="hybride")
    assert m["variante"]["mode"] == "mlp" and m["PE_analytiques"] == []


def test_validation_croisee(df):
    """k blocs disjoints : k lignes par PE dans le détail, moyenne et écart-type cohérents."""
    res, detail = S.validation_croisee(df.sample(600, random_state=0), k=3, max_iter=200)
    assert len(detail) == 3 * len(S.PE_DEFAUT)
    r2 = detail[detail["PE"] == "eps_max"]["R2"]
    assert res.loc["eps_max", "R2_moyen"] == pytest.approx(r2.mean())
    assert res.loc["eps_max", "R2_ecart_type"] == pytest.approx(r2.std())


def test_metriques_par_materiau_et_residus(meta):
    t = S.metriques_par_materiau(meta)
    assert set(t.index.get_level_values(0)) == set(meta["materiaux"])
    r = S.residus(meta)
    assert len(r) == len(meta["Y_test"]) * len(meta["PE"])
    assert np.allclose(r["résidu"], r["prédit"] - r["mesuré"])


def test_variante_retenue_meilleure_que_mlp_complet(df):
    """La variante retenue réduit l'erreur relative moyenne sur F_max et le taux de chargement."""
    t = S.comparer_variantes(df, {k: S.VARIANTES[k] for k in ["MLP complet",
                                                             "Hybride + log + par matériau"]})
    t = t.set_index(["variante", "PE"])["err_rel_moy_%"]
    for p in ["F_max_PC", "taux_charge_PC_s", "eta_E"]:
        assert t[("Hybride + log + par matériau", p)] < t[("MLP complet", p)]
    assert "Régression linéaire" in t.index.get_level_values(0)
