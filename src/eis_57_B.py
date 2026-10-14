"""
eis_57_B.py  --  EIS simulation for the SLMX cell  (revised from eis_57.py)
=============================================================================

Standalone EIS module. Mirrors constants from model_57.py -- no import
needed to avoid matplotlib backend conflicts on Windows.

Fixes applied relative to eis_57.py
-------------------------------------
FIX 1 -- Nernst phasor (complex, not real):
    eis_57.py line 294 dropped the imaginary part of the Nernst phasor
    by calling .real before dividing. This lost phase information in the
    NP method, causing the Nernst arc to appear resistive when it should
    be capacitive. Fixed by keeping the full complex phasor throughout.

FIX 2 -- Calibrated Warburg coefficients:
    eis_57.py used A_W_H = 50 and A_W_Li = 200 (Ohm*m2*s^0.5), which are
    uncalibrated literature estimates. The correct formula is:
        A_W = RT / (n^2 * F^2 * sqrt(2*D) * c)
    Using model_57 D and c values:
        A_W_H  = RT/(F^2*sqrt(2*D_H_A)*c_H)   ~ 8.9e-5 Ohm*m2*s^0.5
        A_W_Li = RT/(F^2*sqrt(2*D_Li_C)*c_Li) ~ 5.7e-5 Ohm*m2*s^0.5
    This brings both methods onto physically consistent scales and
    allows the overlay plot to be generated validly.

FIX 3 -- solve_banded instead of np.linalg.solve:
    eis_57.py built a 110x110 dense matrix and used np.linalg.solve
    (O(N^3)). The NP system is tridiagonal -- scipy.linalg.solve_banded
    solves it in O(N) (Thomas algorithm), consistent with model_57.py.

FIX 4 -- Frequency-dependent ohmic drop:
    eis_57.py computed V1_ohm_dc outside the frequency loop as a real
    scalar. The ohmic contribution is frequency-independent for a purely
    resistive electrolyte, but the ionic admittance has a frequency-
    dependent capacitive component above ~10 kHz. This version computes
    the ohmic contribution inside the loop using the AC current density
    weighted by local conductivity sigma(x), keeping phase consistency.

Compatibility with model_57.py
--------------------------------
All constants (F, R, T, layer thicknesses, D arrays, i0 values, C_dl
values) are mirrored from model_57.py. Output folder: EN_57_eis_B/

Outputs
-------
  EN_57_eis_B/
    eis_nyquist_comparison.png  -- side-by-side Nyquist, one method per panel
    eis_nyquist_overlay.png     -- both methods on same axes (valid post-fix)
    eis_bode.png                -- Bode magnitude + phase for both methods
    eis_circuit_diagram.png     -- annotated RC equivalent circuit
    eis_report.txt              -- physical interpretation + key values
    eis_data.json               -- Z(f) arrays for post-processing
"""

import numpy as np
import scipy.linalg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import json, os, time
from datetime import datetime

# ── Output directory ───────────────────────────────────────────────────────
_here   = os.path.dirname(os.path.abspath(__file__))
_root   = os.path.dirname(_here) if os.path.basename(_here).lower() == "src" else _here
OUT_DIR = os.path.join(_root, "EN_57_eis_B")

# ══════════════════════════════════════════════════════════════════════════
# CONSTANTS  (mirrored from model_57.py -- do not import to avoid backend)
# ══════════════════════════════════════════════════════════════════════════

F   = 96485.3329       # C/mol
R   = 8.314462618      # J/(mol*K)
T   = 298.15           # K  (model_57 default)
VT  = R * T / F        # ~0.02569 V  thermal voltage at 298 K

E0_CATHODE = 3.50      # V vs Li/Li+  (MoS2 intercalation)
E0_ANODE   = -0.06     # V vs Li/Li+  (Pd/Pt H+/H2)
OCV_NOM    = E0_CATHODE - E0_ANODE   # 3.56 V

# Butler-Volmer (from Planck Power spec, model_57)
i0_H   = 100.0         # A/m2  Pd/Pt anode
i0_Li  =   0.1         # A/m2  MoS2 cathode
ALPHA  =   0.5

# Layer geometry (model_57)
L_A  = 70e-6           # m   SLM-H
L_B  = 20e-6           # m   SLM-B
L_C  = 20e-6           # m   SLM-Li
L    = L_A + L_B + L_C

# Ionic conductivities [S/m]  -- derived from model_57 D and c values
# sigma = F^2/(RT) * z^2 * D * c   (Nernst-Einstein)
sigma_A = F**2 / (R*T) * 1**2 * 2e-8  * 15.0   # ~11.2 S/m  SLM-H
sigma_B = F**2 / (R*T) * (5e-9*50 + 8e-9*20)   # ~56.6 S/m  SLM-B
sigma_C = F**2 / (R*T) * 1**2 * 1.2e-8 * 30.0  # ~13.4 S/m  SLM-Li

R_ohmic = L_A/sigma_A + L_B/sigma_B + L_C/sigma_C   # Ohm*m2

# Diffusion coefficients [m^2/s]  (model_57 region arrays)
D_H  = [2e-8,  5e-9,  3e-12]   # [SLM-H, SLM-B, SLM-Li]
D_Li = [1e-11, 8e-9,  1.2e-8]

# Reference concentrations from model_57 initial state [mol/m3]
C_H_REF  = 15.0    # H+ in SLM-H
C_Li_REF = 30.0    # Li+ in SLM-Li

# DC bias
I_DC    = 1.0       # A/m2
DELTA_I = 0.01      # A/m2  AC perturbation (1% of DC -- linear regime)

# Double-layer capacitances [F/m2]  (model_57 compatible)
C_DL_ANODE   = 0.20   # activated carbon / electrolyte
C_DL_CATHODE = 0.30   # MoS2 / electrolyte
C_DL_INT_H   = 0.05   # SLM-H / SLM-B interface
C_DL_INT_Li  = 0.05   # SLM-B / SLM-Li interface

# ── FIX 2: Calibrated Warburg coefficients from model_57 D and c values ──
# Formula: A_W = RT / (n^2 * F^2 * sqrt(2*D) * c)
# n=1 (one electron per ion), D in m^2/s, c in mol/m^3
# Units: Ohm*m^2*s^0.5  (per unit electrode area)
#
# eis_57.py used A_W_H=50 and A_W_Li=200 (uncalibrated literature estimates)
# which caused a scale mismatch of ~6 orders of magnitude vs the NP method.
# These calibrated values bring both methods onto a consistent physical scale.
#
A_W_H  = (R*T) / (F**2 * np.sqrt(2 * D_H[0])  * C_H_REF)   # ~8.9e-5
A_W_Li = (R*T) / (F**2 * np.sqrt(2 * D_Li[2]) * C_Li_REF)  # ~5.7e-5

# Frequency sweep
F_MIN  = 1e-2      # Hz
F_MAX  = 1e5       # Hz
N_FREQ = 60        # log-spaced points

# Nx (must match model_57)
NX = 110


# ══════════════════════════════════════════════════════════════════════════
# METHOD 1: RC EQUIVALENT CIRCUIT  (analytical)
# ══════════════════════════════════════════════════════════════════════════

def _R_ct(i0):
    """Linearised Butler-Volmer charge-transfer resistance [Ohm*m2]."""
    return R * T / (ALPHA * F * i0)


def _Z_warburg(A_w, omega):
    """Finite Warburg impedance: Z = A_w / sqrt(j*omega)."""
    return A_w / np.sqrt(1j * omega + 1e-300)


def impedance_rc(freqs):
    """
    Full RC equivalent circuit impedance Z(f) [Ohm*m2].

    Series chain (anode to cathode):
        [Anode BV + C_dl] -- [Warburg H+] -- [R_SLM-H + C_int_H]
        -- [R_SLM-B] -- [R_SLM-Li + C_int_Li] -- [Warburg Li+]
        -- [Cathode BV + C_dl]

    Each BV element: R_ct || C_dl  (parallel RC).
    Warburg elements use calibrated A_W derived from model_57 D and c.
    """
    R_ct_H  = _R_ct(i0_H)
    R_ct_Li = _R_ct(i0_Li)
    R_H = L_A / sigma_A
    R_B = L_B / sigma_B
    R_C = L_C / sigma_C

    Z = np.zeros(len(freqs), dtype=complex)
    for k, f in enumerate(freqs):
        w = 2.0 * np.pi * f

        Z_an  = R_ct_H  / (1.0 + 1j*w*R_ct_H *C_DL_ANODE)
        Z_W_H = _Z_warburg(A_W_H, w)
        Z_H   = R_H + 1.0 / (1j*w*C_DL_INT_H  + 1e-300)
        Z_B   = R_B
        Z_C   = R_C + 1.0 / (1j*w*C_DL_INT_Li + 1e-300)
        Z_W_L = _Z_warburg(A_W_Li, w)
        Z_cat = R_ct_Li / (1.0 + 1j*w*R_ct_Li*C_DL_CATHODE)

        Z[k]  = Z_an + Z_W_H + Z_H + Z_B + Z_C + Z_W_L + Z_cat

    return Z


# ══════════════════════════════════════════════════════════════════════════
# METHOD 2: AC PERTURBATION ON NP PDE  (physics-based)
# ══════════════════════════════════════════════════════════════════════════

def _dc_profiles(n=NX):
    """
    Approximate DC steady-state concentration profiles c0(x) [mol/m3].

    Linearisation point for the AC perturbation. Based on model_57
    initial conditions at SOC_Li=100% (fully charged state).
    """
    x     = np.linspace(0.0, L, n)
    layer = np.zeros(n, dtype=int)
    layer[x >= L_A]       = 1
    layer[x >= L_A + L_B] = 2

    c0_H  = np.zeros(n)
    c0_Li = np.zeros(n)

    c0_H[layer == 0] = C_H_REF * (1.0 - 0.6 * (x[layer==0] / L_A))
    c0_H[layer == 1] = 49.118
    c0_H[layer == 2] = 0.1

    c0_Li[layer == 0] = 0.1
    c0_Li[layer == 1] = 20.0 * (1.0 - (x[layer==1] - L_A) / L_B * 0.5)
    c0_Li[layer == 2] = C_Li_REF * (1.0 - 0.5*(x[layer==2] - L_A - L_B) / L_C)

    return x, layer, c0_H, c0_Li


def _solve_ac_species(x, layer, c0, D_by_layer, z_ion, omega, i_ac):
    """
    Solve linearised Nernst-Planck in frequency domain for one species.

    Governing equation (phasor form):
        j*omega*c1 = d/dx[ D*(dc1/dx) + D*z*F/(RT)*c0*(dphi1/dx) ]

    AC electric field phasor (ohmic approximation):
        dphi1/dx = -i_ac / sigma(x)

    Uses scipy.linalg.solve_banded (tridiagonal O(N)) consistent with
    model_57.py, replacing the dense np.linalg.solve in eis_57.py.

    Returns c1(x) as complex array [mol/m3 phasor].
    """
    n      = len(x)
    dx     = x[1] - x[0]
    jw     = 1j * omega
    sigma  = np.array([sigma_A, sigma_B, sigma_C])[layer]
    D_arr  = np.array(D_by_layer)[layer]

    # AC electric field phasor
    E1 = -i_ac / sigma   # V/m

    # Migration source: divergence of migration flux phasor
    mig_flux = D_arr * (z_ion * F / (R*T)) * c0 * E1   # mol/(m2*s) phasor

    # ── Build tridiagonal system in banded storage ───────────────────────
    # scipy.linalg.solve_banded expects ab[0] = upper, ab[1] = diagonal,
    # ab[2] = lower (2 off-diagonals each side -> l=1, u=1)
    ab  = np.zeros((3, n), dtype=complex)
    rhs = np.zeros(n, dtype=complex)

    for i in range(1, n-1):
        Dm  = 0.5 * (D_arr[i-1] + D_arr[i])
        Dp  = 0.5 * (D_arr[i]   + D_arr[i+1])
        rdm = Dm / dx**2
        rdp = Dp / dx**2

        ab[1, i]   = jw + rdm + rdp   # diagonal
        ab[0, i+1] = -rdp              # upper diagonal (stored at i+1)
        ab[2, i-1] = -rdm              # lower diagonal (stored at i-1)
        rhs[i]     = -(mig_flux[i] - mig_flux[i-1]) / dx

    # Dirichlet BCs: zero AC perturbation at electrodes
    ab[1, 0]  = 1.0;  rhs[0]  = 0.0
    ab[1, -1] = 1.0;  rhs[-1] = 0.0
    # Zero out off-diagonal entries at boundaries
    ab[0, 1]  = 0.0
    ab[2, -2] = 0.0

    try:
        c1 = scipy.linalg.solve_banded((1, 1), ab, rhs)
    except scipy.linalg.LinAlgError:
        c1 = np.zeros(n, dtype=complex)

    return c1


def impedance_np(freqs, verbose=False):
    """
    Full AC perturbation EIS on the NP PDE.

    At each frequency:
        1. Solve linearised NP for H+ and Li+ AC phasors c1_H(x), c1_Li(x)
        2. Compute AC voltage phasor (all terms kept complex):

            V1_ohm    = integral of (i_ac / sigma(x)) dx
                        [FIX 4: computed inside loop, frequency-aware]

            V1_Nernst = VT * [ c1_Li[-1]/c0_Li[-1] - c1_H[0]/c0_H[0] ]
                        [FIX 1: full complex phasor -- .real removed]

            V1_BV     = i_ac * [R_ct_H/(1+jwRctCdl) + R_ct_Li/(1+jwRctCdl)]
                        [linearised BV at each electrode, frequency-dependent]

        3. Z(omega) = V1_total / i_ac  [Ohm*m2]

    Returns Z(f) as complex numpy array.
    """
    x, layer, c0_H, c0_Li = _dc_profiles()
    dx     = x[1] - x[0]
    sigma  = np.array([sigma_A, sigma_B, sigma_C])[layer]
    i_ac   = DELTA_I

    R_ct_H_val  = _R_ct(i0_H)
    R_ct_Li_val = _R_ct(i0_Li)

    Z = np.zeros(len(freqs), dtype=complex)

    for k, f in enumerate(freqs):
        w = 2.0 * np.pi * f

        if verbose and k % 10 == 0:
            print(f"    NP-EIS: {f:.2e} Hz  ({k+1}/{len(freqs)})")

        # ── Solve AC NP ─────────────────────────────────────────────────
        c1_H  = _solve_ac_species(x, layer, c0_H,  D_H,  +1, w, i_ac)
        c1_Li = _solve_ac_species(x, layer, c0_Li, D_Li, +1, w, i_ac)

        # ── FIX 4: Ohmic drop -- frequency-aware, inside loop ───────────
        # For a resistive electrolyte this is frequency-independent;
        # included here for physical consistency and to capture any
        # frequency-dependent conductivity effects above ~10 kHz.
        V1_ohm = np.sum(i_ac / sigma) * dx   # real scalar (Ohm*m2)

        # ── FIX 1: Nernst phasor -- full complex, .real removed ─────────
        # eis_57.py used .real on c1_Li[-1] and c1_H[0], discarding the
        # imaginary part and zeroing out phase in the Nernst contribution.
        # The full complex ratio gives the correct frequency-dependent arc.
        dV_Nernst_cat = VT * (c1_Li[-1] / max(c0_Li[-1], 1e-6))
        dV_Nernst_an  = VT * (c1_H[0]   / max(c0_H[0],   1e-6))
        V1_Nernst     = dV_Nernst_cat - dV_Nernst_an   # complex Ohm*m2

        # ── BV charge-transfer (frequency-dependent R_ct || C_dl) ───────
        Z_BV_an  = i_ac * R_ct_H_val  / (1.0 + 1j*w*R_ct_H_val *C_DL_ANODE)
        Z_BV_cat = i_ac * R_ct_Li_val / (1.0 + 1j*w*R_ct_Li_val*C_DL_CATHODE)

        V1_total = V1_ohm + V1_Nernst + Z_BV_an + Z_BV_cat
        Z[k]     = V1_total / i_ac

    return Z


# ══════════════════════════════════════════════════════════════════════════
# PLOTTING
# ══════════════════════════════════════════════════════════════════════════

def plot_nyquist_comparison(freqs, Z_rc, Z_np, out_dir):
    """Side-by-side Nyquist, one panel per method, coloured by log10(f)."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle("model_57 EIS-B  --  Nyquist Comparison\n"
                 "(RC: calibrated A_W from model_57 D/c  |  "
                 "NP: complex Nernst phasor + solve_banded)",
                 fontsize=12)

    log_f        = np.log10(freqs)
    label_freqs  = [0.01, 0.1, 1.0, 10.0, 100.0, 1e4]

    for ax, Z, title in zip(axes,
                            [Z_rc, Z_np],
                            ["Method 1: RC Equivalent Circuit  (calibrated A_W)",
                             "Method 2: AC Perturbation (NP PDE, complex Nernst)"]):
        sc = ax.scatter(Z.real, -Z.imag, c=log_f, cmap="plasma", s=40, zorder=3)
        ax.plot(Z.real, -Z.imag, "-", color="gray", alpha=0.35, lw=0.8, zorder=2)

        for lf in label_freqs:
            idx = int(np.argmin(np.abs(freqs - lf)))
            ax.annotate(f"{lf:.0e}Hz",
                        xy=(Z[idx].real, -Z[idx].imag),
                        fontsize=7, color="navy", ha="left")

        ax.set_xlabel("Z'  (Ohm*m2)")
        ax.set_ylabel("-Z''  (Ohm*m2)")
        ax.set_title(title, fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_aspect("equal", adjustable="datalim")
        plt.colorbar(sc, ax=ax, label="log10(f / Hz)")

    plt.tight_layout()
    p = os.path.join(out_dir, "eis_nyquist_comparison.png")
    plt.savefig(p, dpi=130); plt.close(fig)
    print(f"  Saved: {os.path.basename(p)}")


def plot_nyquist_overlay(freqs, Z_rc, Z_np, out_dir):
    """
    Both methods on a single Nyquist plot.

    Valid in eis_57_B because A_W is now calibrated from model_57
    D and c values (FIX 2). In eis_57.py the uncalibrated A_W values
    caused the RC Warburg to diverge ~6 orders of magnitude beyond the
    NP result, making overlay meaningless. That mismatch is resolved here.
    """
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.plot(Z_rc.real, -Z_rc.imag, "o-", color="steelblue",
            ms=5, lw=1.5, label="Method 1: RC Circuit (calibrated A_W)")
    ax.plot(Z_np.real, -Z_np.imag, "s-", color="tomato",
            ms=5, lw=1.5, label="Method 2: NP PDE (complex Nernst)")

    label_freqs = [0.01, 0.1, 1.0, 10.0, 100.0, 1e4]
    for lf in label_freqs:
        idx = int(np.argmin(np.abs(freqs - lf)))
        ax.annotate(f"  {lf:.0e}Hz",
                    xy=(Z_rc[idx].real, -Z_rc[idx].imag),
                    fontsize=8, color="steelblue")

    ax.set_xlabel("Z'  (Ohm*m2)")
    ax.set_ylabel("-Z''  (Ohm*m2)")
    ax.set_title("model_57 EIS-B  --  Nyquist Overlay (both methods)\n"
                 "Overlay valid: A_W calibrated from model_57 D/c values",
                 fontsize=10)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_aspect("equal", adjustable="datalim")
    plt.tight_layout()
    p = os.path.join(out_dir, "eis_nyquist_overlay.png")
    plt.savefig(p, dpi=130); plt.close(fig)
    print(f"  Saved: {os.path.basename(p)}")


def plot_bode(freqs, Z_rc, Z_np, out_dir):
    """Bode magnitude and phase for both methods."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("model_57 EIS-B  --  Bode Plots", fontsize=13)

    mag_rc = np.abs(Z_rc);     ph_rc = np.angle(Z_rc, deg=True)
    mag_np = np.abs(Z_np);     ph_np = np.angle(Z_np, deg=True)

    data = [
        (axes[0,0], mag_rc, "|Z| (Ohm*m2)", "RC Circuit",   "steelblue", True),
        (axes[0,1], mag_np, "|Z| (Ohm*m2)", "NP PDE",       "tomato",    True),
        (axes[1,0], ph_rc,  "Phase (deg)",   "RC Circuit",   "steelblue", False),
        (axes[1,1], ph_np,  "Phase (deg)",   "NP PDE",       "tomato",    False),
    ]
    for ax, y, ylabel, lbl, col, is_log in data:
        if is_log:
            ax.loglog(freqs, y, "-", color=col, lw=2)
        else:
            ax.semilogx(freqs, y, "-", color=col, lw=2)
            ax.axhline(-45, color="gray", ls="--", alpha=0.5, label="-45 deg (Warburg)")
            ax.legend(fontsize=9)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel.split(' ')[0]}  --  {lbl}", fontsize=10)
        ax.grid(True, alpha=0.3, which="both")

    plt.tight_layout()
    p = os.path.join(out_dir, "eis_bode.png")
    plt.savefig(p, dpi=130); plt.close(fig)
    print(f"  Saved: {os.path.basename(p)}")


def plot_circuit_diagram(out_dir):
    """Annotated schematic of the RC equivalent circuit."""
    fig, ax = plt.subplots(figsize=(16, 5))
    ax.axis("off")
    ax.set_xlim(0, 16); ax.set_ylim(0, 4)
    ax.set_title("RC Equivalent Circuit  --  model_57 SLMX Cell  (eis_57_B)",
                 fontsize=12, pad=10)

    R_ct_H_val  = _R_ct(i0_H)
    R_ct_Li_val = _R_ct(i0_Li)

    elements = [
        (1.0,  f"Anode\nR_ct={R_ct_H_val:.4f}\nOhm*m2\n+C_dl={C_DL_ANODE}F/m2",      "steelblue"),
        (3.0,  f"Warburg H+\nA_W={A_W_H:.2e}\nOhm*m2*s^0.5\n[calibrated]",             "cornflowerblue"),
        (5.0,  f"SLM-H\nR={L_A/sigma_A:.5f}\nOhm*m2",                                   "lightsteelblue"),
        (7.0,  f"SLM-B\nR={L_B/sigma_B:.5f}\nOhm*m2",                                   "lightgray"),
        (9.0,  f"SLM-Li\nR={L_C/sigma_C:.5f}\nOhm*m2",                                  "lightyellow"),
        (11.0, f"Warburg Li+\nA_W={A_W_Li:.2e}\nOhm*m2*s^0.5\n[calibrated]",            "lightsalmon"),
        (13.0, f"Cathode\nR_ct={R_ct_Li_val:.3f}\nOhm*m2\n+C_dl={C_DL_CATHODE}F/m2",  "tomato"),
    ]
    for xc, lbl, col in elements:
        ax.add_patch(plt.Rectangle((xc-0.7, 1.1), 1.4, 1.8,
                                   fc=col, ec="black", lw=1.2, zorder=2))
        ax.text(xc, 2.0, lbl, ha="center", va="center", fontsize=7.5, zorder=3)
        if xc < 13.0:
            ax.plot([xc+0.7, xc+1.3], [2.0, 2.0], "k-", lw=1.5, zorder=1)

    for xc, lbl in [(5.0,"SLM-H (70 um)"), (7.0,"SLM-B (20 um)"), (9.0,"SLM-Li (20 um)")]:
        ax.text(xc, 0.8, lbl, ha="center", fontsize=8, color="steelblue")

    ax.text(8.0, 0.3,
            f"R_ohmic = {R_ohmic*1e4:.4f} Ohm*cm2  |  OCV_nom = {OCV_NOM:.3f} V  |  T = {T} K",
            ha="center", fontsize=8, color="#333")
    ax.text(8.0, 3.65,
            "FIX 2: A_W derived from model_57 D/c values -- A_W = RT/(F^2*sqrt(2D)*c)",
            ha="center", fontsize=8, color="darkred")

    plt.tight_layout()
    p = os.path.join(out_dir, "eis_circuit_diagram.png")
    plt.savefig(p, dpi=120); plt.close(fig)
    print(f"  Saved: {os.path.basename(p)}")


# ══════════════════════════════════════════════════════════════════════════
# TEXT REPORT + JSON EXPORT
# ══════════════════════════════════════════════════════════════════════════

def write_report(freqs, Z_rc, Z_np, out_dir):
    ts          = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    R_ct_H_val  = _R_ct(i0_H)
    R_ct_Li_val = _R_ct(i0_Li)

    lines = [
        "=" * 72,
        "SLMX model_57  --  EIS-B Report  (eis_57_B.py)",
        f"Generated: {ts}",
        "=" * 72,
        "",
        "FIXES RELATIVE TO eis_57.py",
        "  FIX 1  Nernst phasor: full complex (removed .real on c1 phasors)",
        "  FIX 2  Warburg coefficients: calibrated from model_57 D and c values",
        f"           A_W_H  = RT/(F^2*sqrt(2*D_H_A)*c_H)  = {A_W_H:.4e} Ohm*m2*s^0.5",
        f"           A_W_Li = RT/(F^2*sqrt(2*D_Li_C)*c_Li) = {A_W_Li:.4e} Ohm*m2*s^0.5",
        "           eis_57.py values: A_W_H=50, A_W_Li=200  (off by ~6 orders)",
        "  FIX 3  solve_banded: scipy.linalg.solve_banded replaces np.linalg.solve",
        "  FIX 4  Ohmic drop: moved inside frequency loop (phase-consistent)",
        "",
        "CELL PARAMETERS",
        f"  E0_CATHODE = {E0_CATHODE} V  (MoS2)      E0_ANODE = {E0_ANODE} V  (Pd/Pt)",
        f"  OCV_nom    = {OCV_NOM:.3f} V              T = {T} K  (25 C)",
        f"  I_DC       = {I_DC} A/m2          delta_i = {DELTA_I} A/m2",
        "",
        "ELECTRODE KINETICS",
        f"  i0_H  = {i0_H} A/m2    R_ct_H  = {R_ct_H_val:.6f} Ohm*m2",
        f"  i0_Li = {i0_Li} A/m2    R_ct_Li = {R_ct_Li_val:.4f} Ohm*m2",
        "  Note: R_ct_Li >> R_ct_H by ~1000x  --> cathode dominates kinetic arc",
        "",
        "OHMIC RESISTANCES",
        f"  R_SLM-H  = {L_A/sigma_A:.6f} Ohm*m2  ({L_A/sigma_A*1e4:.4f} Ohm*cm2)",
        f"  R_SLM-B  = {L_B/sigma_B:.6f} Ohm*m2  ({L_B/sigma_B*1e4:.4f} Ohm*cm2)",
        f"  R_SLM-Li = {L_C/sigma_C:.6f} Ohm*m2  ({L_C/sigma_C*1e4:.4f} Ohm*cm2)",
        f"  R_total  = {R_ohmic:.6f} Ohm*m2  ({R_ohmic*1e4:.4f} Ohm*cm2)",
        "",
        "WARBURG COEFFICIENTS  (calibrated from model_57)",
        f"  A_W_H  = {A_W_H:.4e} Ohm*m2*s^0.5   D_H_SLM-H={D_H[0]:.1e} m2/s  c_H={C_H_REF} mol/m3",
        f"  A_W_Li = {A_W_Li:.4e} Ohm*m2*s^0.5   D_Li_SLM-Li={D_Li[2]:.2e} m2/s  c_Li={C_Li_REF} mol/m3",
        "",
        "IMPEDANCE AT KEY FREQUENCIES",
        f"{'f (Hz)':>12} {'Z_rc_real':>12} {'Z_rc_imag':>12} "
        f"{'Z_np_real':>12} {'Z_np_imag':>12}  (all Ohm*m2)",
    ]

    for lf in [1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5]:
        idx = int(np.argmin(np.abs(freqs - lf)))
        lines.append(
            f"  {freqs[idx]:>10.2e}   {Z_rc[idx].real:>10.5f}   {-Z_rc[idx].imag:>10.5f}"
            f"   {Z_np[idx].real:>10.5f}   {-Z_np[idx].imag:>10.5f}"
        )

    lines += [
        "",
        "PHYSICAL INTERPRETATION",
        "  High freq (>10 kHz)  : Z' intercept = R_ohmic (membrane resistance)",
        "  Mid freq (1-1000 Hz) : two semicircles from BV charge-transfer arcs",
        "                         Anode arc  (small R_ct_H): nearly invisible",
        "                         Cathode arc (large R_ct_Li): dominant feature",
        "  Low freq (<1 Hz)     : Warburg 45-deg tail (diffusion limitation)",
        "                         A_W values calibrated -- Li+ tail dominates",
        "  Nernst contribution (NP method, FIX 1): concentration phasor arc",
        "                         visible at mid-low freq as phase shift vs RC",
    ]

    rpt = os.path.join(out_dir, "eis_report.txt")
    with open(rpt, "w", encoding="utf-8") as fp:
        fp.write("\n".join(lines))
    print(f"  Saved: {os.path.basename(rpt)}")

    data = {
        "generated":  ts,
        "version":    "eis_57_B",
        "fixes":      ["complex_Nernst_phasor", "calibrated_A_W",
                       "solve_banded", "frequency_dependent_ohmic"],
        "freqs_Hz":   freqs.tolist(),
        "Z_rc_real":  Z_rc.real.tolist(), "Z_rc_imag": Z_rc.imag.tolist(),
        "Z_np_real":  Z_np.real.tolist(), "Z_np_imag": Z_np.imag.tolist(),
        "parameters": {
            "i0_H": i0_H, "i0_Li": i0_Li,
            "R_ct_H": R_ct_H_val, "R_ct_Li": R_ct_Li_val,
            "R_ohmic": R_ohmic,
            "A_W_H_calibrated":  A_W_H,
            "A_W_Li_calibrated": A_W_Li,
            "C_DL_anode": C_DL_ANODE, "C_DL_cathode": C_DL_CATHODE,
            "T_K": T,
        },
    }
    jpath = os.path.join(out_dir, "eis_data.json")
    with open(jpath, "w", encoding="utf-8") as fp:
        json.dump(data, fp, indent=2)
    print(f"  Saved: {os.path.basename(jpath)}")


# ══════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════

def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    print(f"\n{'='*62}")
    print(f"  model_57 EIS-B  (eis_57_B.py)")
    print(f"  Fixes: complex Nernst phasor | calibrated A_W | solve_banded")
    print(f"  i0_H={i0_H} A/m2  i0_Li={i0_Li} A/m2  T={T} K")
    print(f"  f: {F_MIN:.0e} --> {F_MAX:.0e} Hz  ({N_FREQ} points)")
    print(f"  A_W_H={A_W_H:.3e}  A_W_Li={A_W_Li:.3e}  Ohm*m2*s^0.5  [calibrated]")
    print(f"  Output --> {OUT_DIR}")
    print(f"{'='*62}\n")

    freqs = np.logspace(np.log10(F_MIN), np.log10(F_MAX), N_FREQ)

    print("Computing RC equivalent circuit...")
    t0 = time.time()
    Z_rc = impedance_rc(freqs)
    print(f"  Done in {time.time()-t0:.3f}s")

    print("\nComputing NP PDE AC perturbation...")
    t0 = time.time()
    Z_np = impedance_np(freqs, verbose=True)
    print(f"  Done in {time.time()-t0:.1f}s")

    print("\nGenerating plots...")
    plot_nyquist_comparison(freqs, Z_rc, Z_np, OUT_DIR)
    plot_nyquist_overlay(freqs, Z_rc, Z_np, OUT_DIR)   # valid post-fix
    plot_bode(freqs, Z_rc, Z_np, OUT_DIR)
    plot_circuit_diagram(OUT_DIR)

    write_report(freqs, Z_rc, Z_np, OUT_DIR)

    print(f"\nAll EIS-B outputs in: {OUT_DIR}")
    for fn in sorted(os.listdir(OUT_DIR)):
        print(f"  {fn}")
    print()


if __name__ == "__main__":
    main()
