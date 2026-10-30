"""
equilibrium_59.py -- Ammonia-water acid-base speciation for the SLMX NP model
=============================================================================
Version : 59b  (2026-10-30)

CHANGELOG
  59b  ADD speciate_fast(): warm-started Newton on ln[OH-] (monotone f),
       with bisection fallback for any node that fails the residual test.
       Used inside the model_59b time loop (one call per time step).
  59a  First version. Local-equilibrium speciation of NH3 / NH4+ / OH- / H3O+
       from two conserved components (N_T, H_T). Temperature-dependent Kw
       (Harned-Robinson) and Ka(NH4+) (Bates-Pinching). Per-node on/off switch
       so the equilibria run only in aqueous chambers (SLM-H, SLM-B).
       Units: mol/m^3 in and out (same convention as model_57).

COMPONENT FORMULATION (reaction-invariant / local-equilibrium approach)
  N_T = [NH3] + [NH4+]                 total ammonia
  H_T = [NH4+] + [H3O+] - [OH-]        proton excess, reference NH3 + H2O

  Both are invariant under the fast proton-transfer reactions
      NH3 + H2O   <=> NH4+ + OH-        Kb      (independent)
      2 H2O       <=> H3O+ + OH-        Kw      (independent)
      NH3 + H3O+  <=> NH4+ + H2O        1/Ka = Kb/Kw   (DEPENDENT -- never
                                                       given its own value)
  so the transport step carries N_T and H_T, and speciation is re-solved
  node by node after each step (operator splitting).

  Electrode reaction in this basis (charge, anode):
      2 NH4+ + 2 e-  ->  H2 + 2 NH3      =>  dH_T = -1 per e-,  dN_T = 0
  i.e. H_T plays the role of model_57's transported "H+".

  Electroneutrality with spectator ions and fixed membrane charge X:
      H_T = [BF4-] + 2[SO4^2-] + X_fixed - [Li+]

ASSUMPTIONS / CAVEATS
  * Water is the solvent at constant activity a_w (default 1). At 36 wt% NH3
    the water mole fraction is ~0.63, so a_w != 1 and activity coefficients
    are far from 1: treat Kw_eff, Kb_eff as conditional constants.
  * Kw and Ka correlations are fitted above 0 C; values at -20 C are
    extrapolations (supercooled-water region). Flagged in the validation report.
"""

import numpy as np

T_REF = 298.15
M_NH3 = 17.031  # g/mol


# ---------------------------------------------------------------------------
# Equilibrium constants (mol/L basis)
# ---------------------------------------------------------------------------
def pKw(T):
    """Harned & Robinson (1940): pKw = 4470.99/T - 6.0875 + 0.01706 T."""
    return 4470.99 / T - 6.0875 + 0.01706 * T


def pKa_NH4(T):
    """Bates & Pinching (1949): pKa = 2835.76/T - 0.6322 + 0.001225 T."""
    return 2835.76 / T - 0.6322 + 0.001225 * T


def pKb_NH3(T):
    """pKb = pKw - pKa  (derived, keeps the set thermodynamically consistent)."""
    return pKw(T) - pKa_NH4(T)


def constants(T, a_w=1.0):
    """Conditional constants in (mol/L) units.
    [H3O+][OH-]       = Kw * a_w      (2 H2O <=> H3O+ + OH-)
    [NH4+][OH-]/[NH3] = Kb * a_w      (NH3 + H2O <=> NH4+ + OH-)
    Ion activity coefficients are taken as 1 (conditional constants).
    """
    Kw = 10.0 ** (-pKw(T)) * a_w
    Kb = 10.0 ** (-pKb_NH3(T)) * a_w
    return Kw, Kb


def nh3_molarity(wt_frac, rho_g_mL=0.88):
    """NH3 concentration of an aqueous ammonia solution, mol/m^3.
    rho default 0.88 g/mL (~35 wt% at 25 C); adjust for T and loading."""
    return wt_frac * rho_g_mL * 1000.0 / M_NH3 * 1000.0  # mol/L -> mol/m^3


def proton_excess_from_charge(Li=0.0, BF4=0.0, SO4=0.0, X_fixed=0.0,
                              other_cations=0.0, other_anions=0.0):
    """H_T (mol/m^3) required by electroneutrality given spectator ions."""
    return BF4 + 2.0 * SO4 + X_fixed + other_anions - Li - other_cations


# ---------------------------------------------------------------------------
# Speciation solver
# ---------------------------------------------------------------------------
def _solve_OH(NT, HT, Kw, Kb, n_iter=110):
    """Vectorised bisection on log10[OH-] (mol/L).
    f(OH) = Kw/OH + NT*Kb/(Kb+OH) - OH - HT is strictly decreasing in OH,
    so the root is unique and bisection cannot fail."""
    lo = np.full(NT.shape, -40.0)
    hi = np.log10(NT + np.abs(HT) + 1e-3) + 1.0   # >= sqrt(Kw) always
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        OH = 10.0 ** mid
        f = Kw / OH + NT * Kb / (Kb + OH) - OH - HT
        up = f > 0.0
        lo = np.where(up, mid, lo)
        hi = np.where(up, hi, mid)
    return 10.0 ** (0.5 * (lo + hi))


def speciate(N_T, H_T, T=253.15, a_w=1.0, active=None, warn_tol=1e-6):
    """Local-equilibrium speciation.

    Parameters
    ----------
    N_T, H_T : array-like, mol/m^3
    T        : K
    a_w      : water activity (conditional-constant knob)
    active   : bool array; False -> equilibria OFF (non-aqueous chamber, e.g.
               SLM-Li). There all N_T is reported as NH3, ionic acid-base
               species are zero, and pH/pOH are NaN.

    Returns dict of arrays (mol/m^3): NH3, NH4, OH, H3O, plus pH, pOH.
    """
    N_T = np.atleast_1d(np.asarray(N_T, dtype=float))
    H_T = np.atleast_1d(np.asarray(H_T, dtype=float)) * np.ones_like(N_T)
    if active is None:
        active = np.ones(N_T.shape, dtype=bool)
    active = np.asarray(active, dtype=bool) * np.ones(N_T.shape, dtype=bool)

    Kw, Kb = constants(T, a_w)
    NT_L, HT_L = N_T / 1000.0, H_T / 1000.0

    out = {k: np.zeros_like(N_T) for k in ("NH3", "NH4", "OH", "H3O")}
    out["pH"] = np.full_like(N_T, np.nan)
    out["pOH"] = np.full_like(N_T, np.nan)

    if active.any():
        nt, ht = np.maximum(NT_L[active], 0.0), HT_L[active]
        OH = _solve_OH(nt, ht, Kw, Kb)
        H3O = Kw / OH
        NH4 = nt * Kb / (Kb + OH)
        out["OH"][active] = OH * 1000.0
        out["H3O"][active] = H3O * 1000.0
        out["NH4"][active] = NH4 * 1000.0
        out["NH3"][active] = (nt - NH4) * 1000.0
        out["pH"][active] = -np.log10(H3O)
        out["pOH"][active] = -np.log10(OH)

    inactive = ~active
    if inactive.any():
        out["NH3"][inactive] = np.maximum(N_T[inactive], 0.0)
        if np.any(np.abs(H_T[inactive]) > warn_tol):
            print(f"  [equilibrium_59] warning: |H_T| up to "
                  f"{np.abs(H_T[inactive]).max():.3e} mol/m^3 in inactive nodes")
    return out


def components(sp):
    """Recompute (N_T, H_T) from a speciation dict -- conservation check."""
    return sp["NH3"] + sp["NH4"], sp["NH4"] + sp["H3O"] - sp["OH"]


def speciate_fast(N_T, H_T, Kw, Kb, OH_guess, n_newton=8, rtol=1e-10):
    """Fast speciation for the time loop (active nodes only).

    N_T, H_T, OH_guess : arrays, mol/m^3
    Kw, Kb             : from constants(), mol/L basis
    Returns (NH4, NH3, OH, H3O) in mol/m^3.

    Newton on y = ln[OH-]: f(y) = Kw/OH + NT*Kb/(Kb+OH) - OH - HT,
    df/dy < 0 everywhere, so the root is unique; steps are clipped to
    |dy| <= 2 and any node failing the residual test falls back to bisection.
    """
    NT = np.maximum(np.asarray(N_T, float), 0.0) / 1000.0
    HT = np.asarray(H_T, float) / 1000.0
    y = np.log(np.maximum(np.asarray(OH_guess, float), 1e-27) / 1000.0)
    for _ in range(n_newton):
        OH = np.exp(y)
        f = Kw / OH + NT * Kb / (Kb + OH) - OH - HT
        df = -Kw / OH - NT * Kb * OH / (Kb + OH) ** 2 - OH
        y = y + np.clip(-f / df, -2.0, 2.0)
    OH = np.exp(y)
    f = Kw / OH + NT * Kb / (Kb + OH) - OH - HT
    scale = Kw / OH + NT * Kb / (Kb + OH) + OH + np.abs(HT)
    bad = np.abs(f) > rtol * scale
    if bad.any():
        OH[bad] = _solve_OH(NT[bad], HT[bad], Kw, Kb)
    NH4 = NT * Kb / (Kb + OH)
    return NH4 * 1000.0, (NT - NH4) * 1000.0, OH * 1000.0, Kw / OH * 1000.0
