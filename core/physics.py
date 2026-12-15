"""core/physics.py : loi du matériau, ODE d'impact et calcul des PE.

Modèle (1 degré de liberté) :
    m_eff * x'' = m_eff * g - F(x, x')
    F = A * sigma(eps) + c * x'         eps = x / e
    sigma(eps) = E * eps * (1 + (eps/eps_d)^q / (1 - eps/eps_d))      (forme simplifiée à densification)
    E = E_s * (rho / rho_s)^n                                         (Gibson-Ashby)
    c = 2 * zeta * sqrt(k_lin * m_eff),  k_lin = E * A / e

Conditions initiales : x = 0, x' = v0 (la masse arrive à la vitesse v0).
La simulation s'arrête quand la force s'annule ou quand la semelle retrouve son épaisseur.
"""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from core import constants as C


# ---------------------------------------------------------------------------
# Loi du matériau
# ---------------------------------------------------------------------------
def module_young(materiau, rho, n=C.N_GA):
    """Module de compression E [Pa] de la mousse de densité rho [kg/m3]."""
    m = C.MATERIAUX[materiau]
    return m["E_s"] * (rho / m["rho_s"]) ** n


def contrainte(eps, E, eps_d=C.EPS_D, q=C.Q_DENS):
    """Contrainte de compression [Pa] pour une déformation eps (0 <= eps < eps_d)."""
    r = eps / eps_d
    return E * eps * (1.0 + r**q / (1.0 - r))


def _force_elastique(x, E, A, e, eps_d, q):
    """Force élastique de la semelle [N]. Au-delà de 98 % de eps_d : mur très raide (talonnage)."""
    eps = x / e
    eps_c = 0.98 * eps_d
    if eps <= eps_c:
        return A * contrainte(eps, E, eps_d, q)
    F_c = A * contrainte(eps_c, E, eps_d, q)
    k_mur = 1.0e3 * E * A / e
    return F_c + k_mur * (x - eps_c * e)


PE_ANALYTIQUES = ["masse_g", "raideur_N_mm", "cout_rel"]


def pe_analytiques(e_mm, rho, A_cm2, materiau, n=C.N_GA, facteur_E=1.0):
    """PE donnés par une formule exacte, sans simulation (accepte des tableaux numpy) :
        masse [g]       = rho [kg/m3] · e [m] · A [m2] · 1000 = rho · e_mm · A_cm2 · 1e-4
        raideur [N/mm]  = E · A / e / 1000 = E [Pa] · A_cm2 / e_mm · 1e-4
        coût [g éq. EVA] = masse · indice de prix du matériau
    """
    mat = C.MATERIAUX[materiau]
    masse_g = rho * e_mm * A_cm2 * 1e-4
    E = module_young(materiau, rho, n) * facteur_E
    return {"masse_g": masse_g, "raideur_N_mm": E * A_cm2 / e_mm * 1e-4,
            "cout_rel": masse_g * mat["prix_rel"]}


# ---------------------------------------------------------------------------
# Simulation d'un impact
# ---------------------------------------------------------------------------
def _trapeze(y, x):
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))


def simuler(e_mm, rho, A_cm2, materiau, v0=C.V0_REF, m_eff=None, n=C.N_GA,
            eps_d=C.EPS_D, q=C.Q_DENS, zeta=None, g=C.G, details=False, facteur_E=1.0,
            m_coureur=C.M_COUREUR_REF):
    """Simule un impact et renvoie les paramètres d'évaluation (PE).

    Entrées (PA) : e_mm [mm], rho [kg/m3], A_cm2 [cm2], materiau (clé de C.MATERIAUX).
    Les autres arguments permettent de tester le modèle (cas analytiques) ;
    facteur_E multiplie le module E (analyse de sensibilité, 1 par défaut).
    m_coureur [kg] : masse du coureur, 70 kg par défaut. Elle fixe la masse effective de l'impact
    (FRAC_MASSE_EFF * m_coureur, sauf si m_eff est donnée) et le poids du corps qui sert à exprimer
    F_max_PC et taux_charge_PC_s. La vitesse d'impact v0 ne dépend pas de la masse (hypothèse).
    """
    e = e_mm * 1e-3
    A = A_cm2 * 1e-4
    m = C.FRAC_MASSE_EFF * m_coureur if m_eff is None else m_eff
    mat = C.MATERIAUX[materiau]
    zeta = mat["zeta"] if zeta is None else zeta

    E = module_young(materiau, rho, n) * facteur_E
    k_lin = E * A / e
    c = 2.0 * zeta * np.sqrt(k_lin * m)

    def force(x, v):
        return _force_elastique(x, E, A, e, eps_d, q) + c * v

    def f(t, y):
        x, v = y
        return [v, g - force(x, v) / m]

    def ev_retour(t, y):          # la semelle retrouve son épaisseur
        return y[0]
    ev_retour.terminal = True
    ev_retour.direction = -1

    def ev_force_nulle(t, y):     # la force s'annule (décollage)
        return force(y[0], y[1])
    ev_force_nulle.terminal = True
    ev_force_nulle.direction = -1

    sol = solve_ivp(f, (0.0, 0.5), [0.0, v0], method="RK45", rtol=1e-8, atol=1e-10,
                    events=(ev_retour, ev_force_nulle), dense_output=True, max_step=2e-3)

    t_fin = sol.t[-1]
    t = np.linspace(0.0, t_fin, 4000)
    x, v = sol.sol(t)
    F = np.array([force(xi, vi) for xi, vi in zip(x, v)])

    i_max = int(np.argmax(x))
    x_max = float(x[i_max])
    i_F = int(np.argmax(F))
    F_max = float(F[i_F])
    t_pic = float(t[i_F]) if t[i_F] > 0 else float(t[1])

    E_abs = _trapeze(F[: i_max + 1], x[: i_max + 1])        # travail pendant la compression
    E_ret = -_trapeze(F[i_max:], x[i_max:])                 # travail restitué pendant la détente
    eta = float(np.clip(E_ret / E_abs, 0.0, 1.0)) if E_abs > 0 else 0.0

    poids = m_coureur * C.G
    pe = {
        "F_max_N": F_max,
        "F_max_PC": F_max / poids,                       # en multiples du poids du corps
        "taux_charge_PC_s": (F_max / poids) / t_pic,     # pente moyenne de montée de la force
        "eps_max": x_max / e,
        "eta_E": eta,                                    # retour d'énergie (0 à 1)
        **pe_analytiques(e_mm, rho, A_cm2, materiau, n, facteur_E),
        "talonnage": bool(x_max / e > C.EPS_LIM),
        "t_contact_ms": float(t_fin) * 1000.0,
    }
    if details:
        pe["t"], pe["x"], pe["v"], pe["F"] = t, x, v, F
    return pe


# ---------------------------------------------------------------------------
# Calibration de l'amortissement
# ---------------------------------------------------------------------------
def calibrer_zeta(materiau, cible=None):
    """Trouve zeta pour que le retour d'énergie de la configuration de référence vaille 'cible'."""
    mat = C.MATERIAUX[materiau]
    cible = mat["eta_cible"] if cible is None else cible

    def ecart(z):
        pe = simuler(C.CONFIG_REF["e_mm"], mat["rho_ref"], C.CONFIG_REF["A_cm2"], materiau, zeta=z)
        return pe["eta_E"] - cible

    return brentq(ecart, 0.0, 1.5, xtol=1e-4)


if __name__ == "__main__":
    for nom, mat in C.MATERIAUX.items():
        pe = simuler(C.CONFIG_REF["e_mm"], mat["rho_ref"], C.CONFIG_REF["A_cm2"], nom)
        print(nom, {k: round(v, 3) if isinstance(v, float) else v for k, v in pe.items()})
