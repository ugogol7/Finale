"""outils/chiffres.py : calcule tous les chiffres cités dans le manuel et la présentation.

Les valeurs viennent de l'exécution réelle du code (mêmes fonctions et mêmes réglages par défaut
que les pages de l'application). Résultat enregistré dans manuel/chiffres.json.
    python outils/chiffres.py
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))

from core import analysis as AN          # noqa: E402
from core import constants as C          # noqa: E402
from core import data_loader as DL       # noqa: E402
from core import optimizer as O          # noqa: E402
from core import physics as P            # noqa: E402
from core import sensitivity as SE       # noqa: E402
from core import surrogate as S          # noqa: E402

PE = S.PE_DEFAUT

# Lien de l'application en ligne ; s'il change, le corriger ici puis relancer
# outils/generer_manuel.py et outils/generer_presentation.py.
URL_APP = "https://chaussures.streamlit.app/"


def _f(x):
    """Conversion en types JSON."""
    if isinstance(x, (np.floating, float)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def _records(df, cols=None):
    df = df[cols] if cols else df
    return [{k: _f(v) for k, v in r.items()} for r in df.to_dict("records")]


def calculer():
    out = {}
    df = DL.charger_excel(S.assurer_dataset())
    out["donnees"] = {
        "n_lignes": len(df), "n_colonnes": df.shape[1],
        "par_materiau": {k: int(v) for k, v in df["materiau"].value_counts().items()},
        "mediane_F": {k: float(v) for k, v in df.groupby("materiau")["F_max_PC"].median().items()},
        "talonnage_%": {k: float(100 * v) for k, v in df.groupby("materiau")["talonnage"].mean().items()},
        "manquantes": int(df.isna().sum().sum()),
    }
    eff = AN.interpreter_effet(df["e_mm"], df["F_max_PC"])
    out["analyse"] = {"pa": "e_mm", "pe": "F_max_PC", "effet": {k: _f(v) for k, v in eff.items()},
                      "texte": AN.texte_interpretation("e_mm", "F_max_PC", eff),
                      "pearson_e_F": float(df["e_mm"].corr(df["F_max_PC"])),
                      "pearson_rho_eps": float(df["rho"].corr(df["eps_max"]))}

    # Métamodèle : apprentissage par défaut (identique au bouton Entraîner)
    meta = S.entrainer(df)
    S.sauvegarder(meta)
    out["metamodele"] = {
        "n_train": len(meta["idx_train"]), "n_test": len(meta["idx_test"]),
        "n_iter": meta["n_iter"], "perte_finale": meta["perte_finale"], "duree_s": meta["duree_s"],
        "entrees": meta["entrees"],
        "mlp": {pe: {k: float(v) for k, v in r.items()} for pe, r in meta["metriques_mlp"].iterrows()},
        "lin": {pe: {k: float(v) for k, v in r.items()} for pe, r in meta["metriques_lin"].iterrows()},
        "r2_par_materiau": {m: {pe: float(v) for pe, v in s.items()}
                            for m, s in S.evaluer_par_materiau(meta).items()},
        "alertes": [t for niveau, t in S.pe_mal_predits(meta["metriques_mlp"], meta["metriques_lin"],
                                                         S.evaluer_par_materiau(meta))],
    }

    # Application numérique (EVA, conception de référence)
    mat, d = "EVA", C.MATERIAUX["EVA"]
    e_mm, A_cm2, rho = C.CONFIG_REF["e_mm"], C.CONFIG_REF["A_cm2"], d["rho_ref"]
    m_eff = C.FRAC_MASSE_EFF * C.M_COUREUR_REF
    E = P.module_young(mat, rho)
    k = E * A_cm2 * 1e-4 / (e_mm * 1e-3)
    pe = P.simuler(e_mm, rho, A_cm2, mat)
    out["application"] = {"materiau": mat, "e_mm": e_mm, "A_cm2": A_cm2, "rho": rho,
                          "m_eff": m_eff, "E_MPa": E / 1e6, "k_N_mm": k / 1000,
                          "c": 2 * d["zeta"] * math.sqrt(k * m_eff),
                          "Ec_J": 0.5 * m_eff * C.V0_REF ** 2,
                          "F_lin_PC": C.V0_REF * math.sqrt(k * m_eff) / (C.M_COUREUR_REF * C.G),
                          "pe": {kk: _f(v) for kk, v in pe.items()}}
    ref_par_mat = {}
    for nom, dm in C.MATERIAUX.items():
        p = P.simuler(e_mm, dm["rho_ref"], A_cm2, nom)
        ref_par_mat[nom] = {kk: _f(p[kk]) for kk in PE + ["talonnage"]}
    out["reference_par_materiau"] = ref_par_mat

    # Cas de validation
    E0 = P.module_young("EVA", 150.0)
    k0 = E0 * 30e-4 / 30e-3
    lin = P.simuler(30.0, 150.0, 30.0, "EVA", v0=1.0, m_eff=5.0, zeta=0.0, g=0.0, eps_d=1e6)
    stat = P.simuler(30.0, 150.0, 30.0, "EVA", v0=0.0, m_eff=5.0, zeta=0.0, eps_d=1e6)
    out["validation"] = [
        {"cas": "F_max ressort linéaire = v0·√(k·m)", "attendu": math.sqrt(k0 * 5), "calcule": lin["F_max_N"], "unite": "N"},
        {"cas": "eps_max ressort linéaire", "attendu": math.sqrt(5 / k0) / 0.03, "calcule": lin["eps_max"], "unite": "-"},
        {"cas": "Pose brutale : F_max = 2·m·g", "attendu": 2 * 5 * C.G, "calcule": stat["F_max_N"], "unite": "N"},
    ] + [{"cas": f"eta_E calibré {nom}", "attendu": dm["eta_cible"],
          "calcule": P.simuler(30.0, dm["rho_ref"], 30.0, nom)["eta_E"], "unite": "-"}
         for nom, dm in C.MATERIAUX.items()]

    # Prédiction : conception par défaut de la page (EVA, 30 mm, 150 kg/m3, 30 cm2)
    conc = {"materiau": "EVA", "e_mm": 30.0, "rho": 150.0, "A_cm2": 30.0}
    pred = S.predire(meta, [conc]).iloc[0]
    out["prediction"] = {"conception": conc, "lignes": [
        {"PE": p, "MLP": float(pred[p]), "physique": float(pe[p]),
         "ecart_rel_%": 100 * (pred[p] - pe[p]) / abs(pe[p])} for p in PE]}
    hd = {"materiau": "PEBA", "e_mm": 30.0, "rho": 250.0, "A_cm2": 30.0}
    out["prediction"]["hors_domaine"] = {"conception": hd, "alertes": S.hors_domaine(meta, hd)}

    # Optimisation : réglages par défaut de la page (Milieu de gamme, 5 départs) + 3 gammes
    gammes = {}
    for nom, g in O.GAMMES.items():
        res = O.optimiser(meta, g["materiaux"], g["poids"], g, n_departs=5)
        tab, viol, pe_phys = O.verifier_physique(meta, res.iloc[0], g)
        gammes[nom] = {
            "contraintes": {k: _f(g[k]) for k in ["F_max_PC_max", "eta_E_min", "masse_g_max",
                                                   "cout_rel_max", "raideur_min", "raideur_max"]},
            "materiaux": g["materiaux"], "poids": g["poids"],
            "resultats": _records(res, ["materiau", "e_mm", "rho", "A_cm2"] + PE
                                  + ["J", "faisable", "classe_raideur"]),
            "verification": [{"PE": i, "MLP": float(r["MLP"]), "physique": float(r["physique"]),
                              "ecart_rel_%": float(r["écart_rel_%"])} for i, r in tab.iterrows()],
            "violations_physique": viol,
        }
    out["gammes"] = gammes

    # Même optimisation sans marge (marge_rmse = 0, marge_eps = 0) : effet de la marge
    sans = {}
    for nom, g in O.GAMMES.items():
        g0 = {**g, "marge_rmse": 0.0, "marge_eps": 0.0}
        res = O.optimiser(meta, g["materiaux"], g["poids"], g0, n_departs=5)
        _, viol, _ = O.verifier_physique(meta, res.iloc[0], g)
        sans[nom] = {"materiau": res.iloc[0]["materiau"], "J": float(res.iloc[0]["J"]),
                     "violations_physique": viol}
    out["sans_marge"] = sans

    # Front de Pareto par défaut de la page (Milieu de gamme, F_max_PC / cout_rel, 10 points)
    gm = O.GAMMES["Milieu de gamme"]
    contr = {**O.CONTRAINTES_DEFAUT, **{k: gm[k] for k in ["F_max_PC_max", "eta_E_min",
                                                            "masse_g_max", "cout_rel_max",
                                                            "raideur_min", "raideur_max"]}}
    fp = O.front_pareto(meta, gm["materiaux"], "F_max_PC", "cout_rel", contr, n_points=10)
    front = fp[fp["pareto"]].sort_values("F_max_PC")
    choix = front.iloc[len(front) // 2]           # sélection par défaut de la page
    tabc, violc, _ = O.verifier_physique(meta, choix, contr)
    out["pareto"] = {
        "n_points": len(fp), "n_front": int(fp["pareto"].sum()),
        "materiaux_front": sorted(set(front["materiau"])),
        "front": _records(front, ["materiau", "e_mm", "rho", "A_cm2", "F_max_PC", "cout_rel",
                                  "eta_E", "masse_g", "raideur_N_mm"]),
        "choix": {k: _f(choix[k]) for k in ["materiau", "e_mm", "rho", "A_cm2", "F_max_PC",
                                            "cout_rel"]},
        "choix_verification": [{"PE": i, "MLP": float(r["MLP"]), "physique": float(r["physique"]),
                                "ecart_rel_%": float(r["écart_rel_%"])} for i, r in tabc.iterrows()],
        "choix_violations": violc,
    }
    # Front complet tous matériaux (figure de la présentation)
    fp3 = O.front_pareto(meta, list(C.MATERIAUX), "F_max_PC", "eta_E", None, n_points=10)
    out["pareto_F_eta"] = _records(fp3, ["materiau", "F_max_PC", "eta_E", "cout_rel", "pareto"])

    # Sensibilité
    sens = SE.analyser(meta)
    out["sensibilite"] = {
        "tableau": _records(sens.drop(columns=["violations"]).assign(violations=sens["violations"])),
        "influence": {p: {k: float(v) for k, v in r.items()}
                      for p, r in SE.classement_influence(sens).iterrows()},
        "commentaires": [t for _, t in SE.commentaire(sens)],
    }
    out.update(calculer_v2(df, meta))
    out["conseil"] = calculer_conseil()
    out["versions"] = {"python": sys.version.split()[0]}
    import sklearn
    import streamlit
    out["versions"].update({"scikit-learn": sklearn.__version__, "streamlit": streamlit.__version__})
    return out


CHEMIN_AVANT = RACINE.parent / "Projet IA_sauvegarde_v1" / "manuel" / "chiffres.json"


def _ecarts_optimums(meta):
    """{gamme : optimum, J, écart relatif max MLP / physique, PE concerné, violations}."""
    out = {}
    for nom, g in O.GAMMES.items():
        r = O.optimiser(meta, g["materiaux"], g["poids"], g, n_departs=5).iloc[0]
        tab, viol, _ = O.verifier_physique(meta, r, g)
        a = tab["écart_rel_%"].abs()
        out[nom] = {"materiau": r["materiau"], "e_mm": float(r["e_mm"]), "rho": float(r["rho"]),
                    "A_cm2": float(r["A_cm2"]), "J": float(r["J"]),
                    "ecart_max_%": float(a.max()), "PE_ecart_max": str(a.idxmax()),
                    "ecarts": {p: float(v) for p, v in tab["écart_rel_%"].items()},
                    "violations_physique": viol}
    return out


def calculer_v2(df, meta):
    """Chiffres de la version 2 : sources, variantes, validation croisée, enrichissement, mode
    robuste, et chiffres AVANT relus dans la sauvegarde de la v1 (lecture seule)."""
    from core import enrichment as EN
    from core import fiche as F
    from core import robust as R
    out = {}
    out["sources"] = {"tableau": C.tableau_sources(), "a_sourcer": C.a_sourcer(),
                      "references": C.REFERENCES,
                      "materiaux": {m: {k: _f(v) for k, v in d.items()}
                                    for m, d in C.MATERIAUX.items()}}
    out["variante"] = {k: (list(v) if isinstance(v, tuple) else v)
                       for k, v in meta["variante"].items()}
    comp = S.comparer_variantes(df)
    out["variantes"] = _records(comp)
    kf = {}
    for nom in ["MLP complet", "Hybride + log + par matériau"]:
        res, _ = S.validation_croisee(df, **S.VARIANTES[nom])
        kf[nom] = {pe: {k: float(v) for k, v in r.items()} for pe, r in res.iterrows()}
    out["kfold"] = kf
    m_complet = S.entrainer(df, **S.VARIANTES["MLP complet"])
    out["par_materiau"] = {
        nom: {f"{m}|{pe}": {"R2": float(r["R2"]), "MAE": float(r["MAE"]),
                            "err_rel_moy_%": float(r["err_rel_moy_%"])}
              for (m, pe), r in S.metriques_par_materiau(mm).iterrows()}
        for nom, mm in [("MLP complet", m_complet), ("retenu", meta)]}
    out["ecarts_optimums"] = {"MLP complet": _ecarts_optimums(m_complet),
                              "retenu": _ecarts_optimums(meta)}
    # Enrichissement (réglages par défaut de la page Optimisation)
    m_enr, d_enr, h = EN.enrichir(df, meta)
    out["enrichissement"] = {"historique": _records(h), "n_ajouts": len(d_enr) - len(df),
                             "seuil_%": EN.SEUIL_PCT,
                             "resume": {g: {k: _f(v) for k, v in r.items()}
                                        for g, r in EN.resume(h).iterrows()}}
    # Mode robuste (5 scénarios) et coût de la robustesse
    tab, det = R.cout_robustesse(meta, scenarios=R.SCENARIOS_TOUS)
    out["robuste"] = {
        "tableau": {g: {k: _f(v) for k, v in r.items()} for g, r in tab.iterrows()},
        "conceptions": {g: {"nominal": {k: _f(d["nominal"][k]) for k in ["materiau", "e_mm", "rho",
                                                                        "A_cm2"]},
                            "robuste": {k: _f(d["robuste"][k]) for k in ["materiau", "e_mm", "rho",
                                                                        "A_cm2", "iterations"]},
                            "verif_nominal": _records(d["verif_nominal"]),
                            "verif_robuste": _records(d["verif_robuste"])}
                        for g, d in det.items()},
        "candidats_haut": _records(det["Haut de gamme"]["candidats"],
                                   ["materiau", "faisable", "robuste", "iterations"]),
    }
    # Verdict de la prédiction par défaut (contraintes de base)
    conc = {"materiau": "EVA", "e_mm": 30.0, "rho": 150.0, "A_cm2": 30.0}
    pred = S.predire(meta, [conc]).iloc[0]
    liste = O.liste_contraintes({})
    out["prediction_verdict"] = _records(F.verdicts(pred, liste))
    # Nombre de tests (collecte pytest, sans les exécuter)
    import subprocess
    r = subprocess.run([sys.executable, "-m", "pytest", "tests", "--collect-only", "-q"],
                       cwd=RACINE, capture_output=True, text=True)
    n = [l for l in r.stdout.splitlines() if "collected" in l or "tests" in l]
    out["n_tests"] = int(n[-1].split()[0]) if n and n[-1].split()[0].isdigit() else None
    # AVANT : chiffres de la v1 (sauvegarde, lecture seule)
    if CHEMIN_AVANT.exists():
        av = json.loads(CHEMIN_AVANT.read_text(encoding="utf-8"))
        out["avant"] = {k: av.get(k) for k in ["donnees", "metamodele", "gammes", "sans_marge",
                                               "sensibilite"]}
        out["avant"]["ecarts_optimums"] = {
            g: max(abs(l["ecart_rel_%"]) for l in d["verification"])
            for g, d in av["gammes"].items()}
    return out


# Conseil coureur : profil par défaut de la page, puis les trois exemples du manuel
PROFILS_CONSEIL = [(70, "Polyvalent", 130), (55, "Amorti et confort", 80),
                   (70, "Performance et retour d'énergie", 200), (90, "Polyvalent", 130)]


def calculer_conseil():
    """Résultats de core/conseil.recommander pour PROFILS_CONSEIL et effet de la masse du coureur."""
    from core import conseil as K
    profils = []
    for masse, envie, budget in PROFILS_CONSEIL:
        r = K.recommander(masse, envie, budget)
        profils.append({k: r[k] for k in ["masse_kg", "envie", "budget_eur", "gamme", "materiau",
                                          "conception", "conforme", "explication", "avertissements",
                                          "ecartes", "duree_s"]}
                       | {"pe": {k: _f(v) for k, v in r["pe"].items()},
                          "tableau": _records(r["tableau"])})
    effet = []
    for masse in (50, 60, 70, 80, 90, 100):
        r = K.recommander(masse, "Polyvalent", 130)
        effet.append({"masse_kg": masse, "materiau": r["materiau"],
                      **{p: r["conception"][p] for p in K.PA},
                      "F_max_PC": float(r["pe"]["F_max_PC"]), "masse_g": float(r["pe"]["masse_g"])})
    return {"profils": profils, "effet_masse": effet, "masse_max_kg": K.domaine_masse()[1]}


def charger_ou_calculer(forcer=False):
    chemin = RACINE / "manuel" / "chiffres.json"
    if chemin.exists() and not forcer:
        return json.loads(chemin.read_text(encoding="utf-8"))
    out = calculer()
    chemin.parent.mkdir(parents=True, exist_ok=True)
    chemin.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


if __name__ == "__main__":
    o = charger_ou_calculer(forcer=True)
    print(json.dumps({k: o[k] for k in ["donnees", "prediction", "pareto"]}, ensure_ascii=False,
                     indent=1)[:4000])
