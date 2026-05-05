"""
eis_58.py  —  Electrochemical Impedance Spectroscopy for the SLMX cell.

Two methods implemented and compared side-by-side:

METHOD 1: RC Equivalent Circuit (analytical, fast)
  Models each layer as R (ohmic) + C (double-layer) in series,
  with Warburg element for diffusion tails.
  Z_total(omega) = sum of Z_layer(omega) + Z_electrode(omega)

METHOD 2: Full AC Perturbation on the Nernst-Planck PDE (physics-based, slow)
  Linearizes the NP PDE around a DC operating point.
  Solves the frequency-domain equations at each omega:
      j*omega*c1 = d/dx[D*dc1/dx + D*z*F/(RT)*c0*(dphi1/dx)]
  Extracts Z(omega) = V1 / i1  where V1, i1 are AC amplitudes.

Output: EN_58_eis/
  - eis_nyquist_comparison.png
  - eis_bode_comparison.png
  - eis_report.txt
  - eis_data.json
"""

import numpy as np
import os, sys, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datetime import datetime

sys.path.insert(0, os.path.dirname(__file__))
from model_58 import (
    F, R, T, L_H, L_B, L_C, L_TOT,
    SIGMA_H, SIGMA_B, SIGMA_LI,
    i0_H, i0_Li, ALPHA, OCV_NOM,
    D, IH, ILI, N_NODES, build_grid, D_at
)

# ── Settings ──────────────────────────────────────────────────────────────────
# Frequency sweep: 10 mHz to 100 kHz (log-spaced)
F_MIN    = 1e-2    # Hz
F_MAX    = 1e5     # Hz
N_FREQ   = 60      # points per decade × decades

# DC bias point
I_DC     = 1.0     # A/m²  (bias current for linearization)
DELTA_I  = 0.01    # A/m²  (AC perturbation amplitude, << I_DC)

# Double-layer capacitances (F/m²) — typical values for each interface
CDL_ANODE   = 0.20   # F/m²  activated carbon/electrolyte
CDL_SLM_H   = 0.05   # F/m²  SLM-H/SLM-B interface
CDL_SLM_LI  = 0.05   # F/m²  SLM-B/SLM-Li interface
CDL_CATHODE = 0.30   # F/m²  MoS2/electrolyte

# Warburg pre-factor (simplified, Ω·s^0.5 / m²)
AW_H   = 50.0    # H+ diffusion limitation (anode/SLM-H)
AW_Li  = 200.0   # Li+ diffusion limitation (SLM-Li/cathode, more restrictive)

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "EN_58_eis")
OUT_DIR = os.path.normpath(OUT_DIR)


# ─────────────────────────────────────────────────────────────────────────────
# METHOD 1: RC Equivalent Circuit
# ─────────────────────────────────────────────────────────────────────────────

def z_rc_series(R_ohm, C_dl, omega):
    """Impedance of R in series with C_dl: Z = R + 1/(j*omega*C)"""
    return R_ohm + 1.0 / (1j * omega * C_dl + 1e-30)

def z_warburg(A_w, omega):
    """Finite Warburg: Z_W = A_w / sqrt(j*omega) = A_w*(1-j)/sqrt(2*omega)"""
    return A_w / np.sqrt(1j * omega + 1e-30)

def z_bv_linearized(i0, omega):
    """
    Linearized Butler-Volmer charge-transfer impedance.
    R_ct = RT / (alpha * F * i0)  (charge transfer resistance)
    Z_BV = R_ct / (1 + j*omega*R_ct*C_dl)   — simplified; C_dl in parallel
    """
    R_ct = R * T / (ALPHA * F * i0)
    return R_ct  # frequency-independent for this simplified form

def impedance_rc_model(freqs):
    """
    Full RC equivalent circuit impedance Z(f) in Ω·m².

    Circuit (series):
      Z_anode_BV + Z_anode_DL + Z_SLM-H_ohm + Z_Warburg_H
      + Z_interface_H/B_DL + Z_SLM-B_ohm
      + Z_interface_B/Li_DL + Z_SLM-Li_ohm + Z_Warburg_Li
      + Z_cathode_BV + Z_cathode_DL
    """
    Z = np.zeros(len(freqs), dtype=complex)

    # Ohmic resistances of each layer (Ω·m²)
    R_H  = L_H  / SIGMA_H
    R_B  = L_B  / SIGMA_B
    R_Li = L_C  / SIGMA_LI

    # Linearized BV charge-transfer resistances
    R_ct_H  = z_bv_linearized(i0_H,  None)   # Ω·m²
    R_ct_Li = z_bv_linearized(i0_Li, None)

    for k, f in enumerate(freqs):
        omega = 2 * np.pi * f

        # Anode: BV (R_ct) in parallel with C_dl, then Warburg in series
        Z_ct_a  = R_ct_H / (1 + 1j * omega * R_ct_H * CDL_ANODE)
        Z_W_H   = z_warburg(AW_H, omega)

        # SLM-H layer (purely ohmic bulk + interface capacitance)
        Z_SLMH  = R_H + 1.0 / (1j * omega * CDL_SLM_H + 1e-30)

        # SLM-B layer
        Z_SLMB  = R_B + 1.0 / (1j * omega * CDL_SLM_LI + 1e-30)

        # SLM-Li layer + Warburg
        Z_SLMLi = R_Li
        Z_W_Li  = z_warburg(AW_Li, omega)

        # Cathode: BV in parallel with C_dl
        Z_ct_c  = R_ct_Li / (1 + 1j * omega * R_ct_Li * CDL_CATHODE)

        Z[k] = Z_ct_a + Z_W_H + Z_SLMH + Z_SLMB + Z_SLMLi + Z_W_Li + Z_ct_c

    return Z


# ─────────────────────────────────────────────────────────────────────────────
# METHOD 2: AC Perturbation on the NP PDE (frequency domain)
# ─────────────────────────────────────────────────────────────────────────────

def _dc_concentration_profile():
    """
    Approximate DC steady-state concentration profiles for H+ and Li+.
    Used as the linearization point c0(x) for the AC perturbation.
    """
    x, layer = build_grid()
    n = len(x)
    c0_H  = np.zeros(n)
    c0_Li = np.zeros(n)

    # Piecewise linear approximation for charge state
    # H+: high in SLM-H, decays toward SLM-B
    c0_H[layer == 0]  = 500.0 - 300.0 * (x[layer == 0] / L_H)
    c0_H[layer == 1]  = 50.0
    c0_H[layer == 2]  = 1.0

    # Li+: high in SLM-Li, moderate in SLM-B
    c0_Li[layer == 0] = 1.0
    c0_Li[layer == 1] = 200.0
    c0_Li[layer == 2] = 800.0 - 600.0 * ((x[layer == 2] - L_H - L_B) / L_C)

    return x, layer, c0_H, c0_Li


def _solve_ac_np_single_species(x, layer, c0, D_arr, z_s, omega, i_ac):
    """
    Solve the linearized NP equation in frequency domain for one species.

    Governing equation (phasor form):
        j*omega*c1 = d/dx [ D*(dc1/dx) + D*z*F/(RT)*c0*(dphi1/dx) ]

    With phi1 computed from current continuity:
        dphi1/dx = -i_ac / (sigma(x))   [ohmic approximation for AC phi]

    Returns: c1(x) as complex array [phasor amplitude, mol/m³]
    """
    n   = len(x)
    dx  = x[1] - x[0]
    jw  = 1j * omega

    sigma_arr = np.array([SIGMA_H, SIGMA_B, SIGMA_LI])[layer]
    # AC electric field phasor (V/m)
    E1 = -i_ac / sigma_arr

    # Migration source term: S(x) = -d/dx[D*z*F/(RT)*c0*E1]
    mig_coef = z_s * F / (R * T)
    mig_flux = D_arr * mig_coef * c0 * E1  # mol/(m²·s) phasor

    # Build finite-difference system: (jw*I - L)*c1 = S
    # L = diffusion operator (tridiagonal)
    diag  = np.zeros(n, dtype=complex)
    upper = np.zeros(n - 1, dtype=complex)
    lower = np.zeros(n - 1, dtype=complex)
    rhs   = np.zeros(n, dtype=complex)

    for i in range(1, n - 1):
        Dm = 0.5 * (D_arr[i-1] + D_arr[i])
        Dp = 0.5 * (D_arr[i]   + D_arr[i+1])
        rd_m = Dm / dx**2
        rd_p = Dp / dx**2
        diag[i]    = jw + rd_m + rd_p
        lower[i-1] = -rd_m
        upper[i]   = -rd_p
        # Source: divergence of migration flux
        rhs[i] = -(mig_flux[i] - mig_flux[i-1]) / dx

    # Boundary conditions: zero AC perturbation at electrodes
    diag[0]  = 1.0; rhs[0]  = 0.0
    diag[-1] = 1.0; rhs[-1] = 0.0

    # Solve with numpy (small system — 110 nodes, complex)
    # Build full matrix (sparse would be better for large n)
    A = np.diag(diag) + np.diag(upper, 1) + np.diag(lower, -1)
    try:
        c1 = np.linalg.solve(A, rhs)
    except np.linalg.LinAlgError:
        c1 = np.zeros(n, dtype=complex)

    return c1


def impedance_np_model(freqs, verbose=False):
    """
    Full AC perturbation EIS on NP PDE.
    Returns Z(f) = V1(f) / i_ac  in Ω·m²
    """
    x, layer, c0_H, c0_Li = _dc_concentration_profile()
    n   = len(x)
    dx  = x[1] - x[0]

    sigma_arr = np.array([SIGMA_H, SIGMA_B, SIGMA_LI])[layer]
    D_H   = D_at(IH,  layer)
    D_Li  = D_at(ILI, layer)

    i_ac  = DELTA_I   # A/m² — AC current amplitude
    Z     = np.zeros(len(freqs), dtype=complex)

    # DC BV charge-transfer resistances
    R_ct_H  = R * T / (ALPHA * F * i0_H)
    R_ct_Li = R * T / (ALPHA * F * i0_Li)

    for k, f in enumerate(freqs):
        omega = 2 * np.pi * f

        if verbose and k % 10 == 0:
            print(f"  NP-EIS: f = {f:.3e} Hz  ({k+1}/{len(freqs)})")

        # ── Solve linearized NP for H+ and Li+ ────────────────────────────
        c1_H  = _solve_ac_np_single_species(x, layer, c0_H,  D_H,  +1, omega, i_ac)
        c1_Li = _solve_ac_np_single_species(x, layer, c0_Li, D_Li, +1, omega, i_ac)

        # ── AC potential phasor: V1 = ohmic + reaction overpotential ──────
        # Ohmic contribution: integrate -i_ac/sigma over domain
        V1_ohm = np.sum(i_ac / sigma_arr) * dx

        # Anode reaction: perturbation in Nernst potential from c1_H at x=0
        # Delta_V_Nernst = (RT/F) * c1_H[0] / c0_H[0]  (linearized)
        dV_anode = (R * T / F) * (c1_H[0].real / (c0_H[0] + 1e-10))

        # Cathode reaction: from c1_Li at x=-1
        dV_cathode = (R * T / F) * (c1_Li[-1].real / (c0_Li[-1] + 1e-10))

        # BV charge transfer at electrodes
        V1_ct_H  = i_ac * R_ct_H  / (1 + 1j * omega * R_ct_H  * CDL_ANODE)
        V1_ct_Li = i_ac * R_ct_Li / (1 + 1j * omega * R_ct_Li * CDL_CATHODE)

        # Total AC voltage phasor
        V1_total = V1_ohm + V1_ct_H + V1_ct_Li + dV_anode + dV_cathode

        Z[k] = V1_total / i_ac

    return Z


# ─────────────────────────────────────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────────────────────────────────────

def plot_nyquist_comparison(freqs, Z_rc, Z_np, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle("model_58 EIS — Nyquist Plot Comparison", fontsize=14)

    colors_rc = plt.cm.coolwarm(np.linspace(0, 1, len(freqs)))
    colors_np = plt.cm.viridis(np.linspace(0, 1, len(freqs)))

    for ax, Z, title, colors in zip(
        axes, [Z_rc, Z_np],
        ['Method 1: RC Equivalent Circuit', 'Method 2: AC Perturbation (NP PDE)'],
        [colors_rc, colors_np]
    ):
        sc = ax.scatter(Z.real, -Z.imag, c=np.log10(freqs),
                        cmap='plasma', s=40, zorder=3)
        ax.plot(Z.real, -Z.imag, '-', color='gray', alpha=0.4, lw=0.8, zorder=2)

        # Label key frequencies
        label_freqs = [0.01, 0.1, 1.0, 10.0, 100.0, 1e4]
        for lf in label_freqs:
            idx = np.argmin(np.abs(freqs - lf))
            ax.annotate(f"{lf:.0e}Hz", xy=(Z[idx].real, -Z[idx].imag),
                        fontsize=7, color='navy', ha='left')

        ax.set_xlabel("Z' (Ω·m²)")
        ax.set_ylabel("-Z'' (Ω·m²)")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal', adjustable='datalim')
        plt.colorbar(sc, ax=ax, label='log₁₀(f / Hz)')

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "eis_nyquist_comparison.png"), dpi=130)
    plt.close(fig)
    print(f"  Nyquist plot saved.")


def plot_nyquist_overlay(freqs, Z_rc, Z_np, out_dir):
    """Single overlay Nyquist for quick visual comparison."""
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.plot(Z_rc.real, -Z_rc.imag, 'o-', color='steelblue', ms=5, lw=1.5,
            label='RC Equiv. Circuit')
    ax.plot(Z_np.real, -Z_np.imag, 's-', color='tomato',    ms=5, lw=1.5,
            label='NP PDE (AC perturb.)')

    # Annotate shared key points
    for lf in [0.01, 1.0, 100.0, 1e4]:
        idx = np.argmin(np.abs(freqs - lf))
        ax.annotate(f"{lf:.0e}Hz",
                    xy=(Z_rc[idx].real, -Z_rc[idx].imag), fontsize=8, color='steelblue')

    ax.set_xlabel("Z' (Ω·m²)"); ax.set_ylabel("-Z'' (Ω·m²)")
    ax.set_title("model_58 EIS — Nyquist Overlay (both methods)")
    ax.legend(fontsize=11); ax.grid(True, alpha=0.3)
    ax.set_aspect('equal', adjustable='datalim')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "eis_nyquist_overlay.png"), dpi=130)
    plt.close(fig)
    print(f"  Overlay Nyquist saved.")



def plot_bode(freqs, Z_rc, Z_np, out_dir):
    """Fixed: avoid using |x| as variable name."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("model_58 EIS — Bode Plots (both methods)", fontsize=14)

    mag_rc = np.abs(Z_rc)
    ph_rc  = np.angle(Z_rc, deg=True)
    mag_np = np.abs(Z_np)
    ph_np  = np.angle(Z_np, deg=True)

    pairs = [
        (axes[0, 0], mag_rc, '|Z| (Ω·m²)', 'RC Circuit',  'steelblue', True),
        (axes[0, 1], mag_np, '|Z| (Ω·m²)', 'NP PDE',      'tomato',    True),
        (axes[1, 0], ph_rc,  'Phase (°)',   'RC Circuit',  'steelblue', False),
        (axes[1, 1], ph_np,  'Phase (°)',   'NP PDE',      'tomato',    False),
    ]
    for ax, y, ylabel, lbl, col, is_log in pairs:
        if is_log:
            ax.loglog(freqs, y, '-', color=col, lw=2)
        else:
            ax.semilogx(freqs, y, '-', color=col, lw=2)
            ax.axhline(-45, color='gray', ls='--', alpha=0.5, label='-45°')
            ax.legend(fontsize=9)
        ax.set_xlabel("Frequency (Hz)"); ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel.split(' ')[0]} — {lbl}")
        ax.grid(True, alpha=0.3, which='both')

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "eis_bode_comparison.png"), dpi=130)
    plt.close(fig)
    print(f"  Bode plot saved.")


# ─────────────────────────────────────────────────────────────────────────────
# Physical interpretation diagram
# ─────────────────────────────────────────────────────────────────────────────

def plot_circuit_diagram(out_dir):
    """Annotated circuit schematic of the RC equivalent circuit."""
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.axis('off')
    ax.set_xlim(0, 14); ax.set_ylim(0, 4)
    ax.set_title("RC Equivalent Circuit — SLMX Cell (model_58 EIS)", fontsize=13, pad=12)

    # Elements (x_center, label, color)
    elements = [
        (1.0,  "Anode\nR_ct_H\n+ C_dl",    "steelblue"),
        (3.0,  "Warburg\n(H+ diff.)",        "cornflowerblue"),
        (5.0,  "SLM-H\nR_ohm + C_int",      "lightsteelblue"),
        (7.0,  "SLM-B\nR_ohm + C_int",      "lightgray"),
        (9.0,  "SLM-Li\nR_ohm",             "lightyellow"),
        (11.0, "Warburg\n(Li+ diff.)",       "lightsalmon"),
        (13.0, "Cathode\nR_ct_Li\n+ C_dl",  "tomato"),
    ]

    for xc, lbl, col in elements:
        ax.add_patch(plt.Rectangle((xc - 0.7, 1.2), 1.4, 1.6,
                                   fc=col, ec='black', lw=1.2, zorder=2))
        ax.text(xc, 2.0, lbl, ha='center', va='center', fontsize=8.5, zorder=3)
        # Connecting wire
        if xc < 13.0:
            ax.plot([xc + 0.7, xc + 1.3], [2.0, 2.0], 'k-', lw=1.5, zorder=1)

    # Resistance annotations below boxes
    R_ct_H  = R * T / (ALPHA * F * i0_H)
    R_ct_Li = R * T / (ALPHA * F * i0_Li)
    R_H_val = L_H / SIGMA_H
    R_B_val = L_B / SIGMA_B
    R_Li_val= L_C / SIGMA_LI

    annots = [
        (1.0,  f"R_ct={R_ct_H:.4f}\nΩ·m²"),
        (5.0,  f"R={R_H_val:.4f} Ω·m²"),
        (7.0,  f"R={R_B_val:.4f} Ω·m²"),
        (9.0,  f"R={R_Li_val:.4f} Ω·m²"),
        (13.0, f"R_ct={R_ct_Li:.3f}\nΩ·m²"),
    ]
    for xc, txt in annots:
        ax.text(xc, 0.9, txt, ha='center', va='top', fontsize=7.5, color='#333333')

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "eis_circuit_diagram.png"), dpi=120)
    plt.close(fig)
    print(f"  Circuit diagram saved.")


# ─────────────────────────────────────────────────────────────────────────────
# Text report + JSON export
# ─────────────────────────────────────────────────────────────────────────────

def write_report(freqs, Z_rc, Z_np, out_dir):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "SLMX model_58 — EIS Report",
        f"Generated: {ts}",
        "",
        "TWO METHODS COMPARED:",
        "  Method 1: RC Equivalent Circuit (analytical)",
        "  Method 2: AC Perturbation on NP PDE (numerical, linearized)",
        "",
        "PARAMETERS:",
        f"  i0_H      = {i0_H} A/m²   R_ct_H  = {R*T/(ALPHA*F*i0_H):.6f} Ω·m²",
        f"  i0_Li     = {i0_Li} A/m²   R_ct_Li = {R*T/(ALPHA*F*i0_Li):.4f} Ω·m²",
        f"  R_SLM-H   = {L_H/SIGMA_H:.6f} Ω·m²",
        f"  R_SLM-B   = {L_B/SIGMA_B:.6f} Ω·m²",
        f"  R_SLM-Li  = {L_C/SIGMA_LI:.6f} Ω·m²",
        f"  C_dl anode    = {CDL_ANODE} F/m²",
        f"  C_dl cathode  = {CDL_CATHODE} F/m²",
        f"  A_W (H+)  = {AW_H} Ω·s^0.5/m²",
        f"  A_W (Li+) = {AW_Li} Ω·s^0.5/m²",
        "",
        "FREQUENCY RANGE:",
        f"  {F_MIN:.0e} Hz  to  {F_MAX:.0e} Hz  ({len(freqs)} points)",
        "",
        "IMPEDANCE SUMMARY (selected frequencies):",
        f"{'f (Hz)':>12} {'Z_rc_real':>12} {'Z_rc_imag':>12} {'Z_np_real':>12} {'Z_np_imag':>12}",
    ]
    label_f = [1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5]
    for lf in label_f:
        idx = np.argmin(np.abs(freqs - lf))
        lines.append(f"  {freqs[idx]:>10.2e}   {Z_rc[idx].real:>10.4f}   {-Z_rc[idx].imag:>10.4f}"
                     f"   {Z_np[idx].real:>10.4f}   {-Z_np[idx].imag:>10.4f}")

    lines += [
        "",
        "PHYSICAL INTERPRETATION:",
        "  High freq (>1 kHz) : dominated by ohmic (R_SLM) → semicircle apex",
        "  Mid freq (1-100 Hz): charge transfer arcs (R_ct_H, R_ct_Li)",
        "                       R_ct_Li >> R_ct_H → larger arc at cathode",
        "  Low freq (<0.1 Hz) : Warburg tail (diffusion limitation)",
        "                       Li+ more restrictive (larger A_W) → steeper tail",
    ]

    with open(os.path.join(out_dir, "eis_report.txt"), "w") as f:
        f.write("\n".join(lines))

    # JSON
    data = {
        "generated": ts,
        "freqs_Hz": freqs.tolist(),
        "Z_rc_real": Z_rc.real.tolist(),
        "Z_rc_imag": Z_rc.imag.tolist(),
        "Z_np_real": Z_np.real.tolist(),
        "Z_np_imag": Z_np.imag.tolist(),
    }
    with open(os.path.join(out_dir, "eis_data.json"), "w") as f:
        json.dump(data, f)

    print(f"  EIS report + JSON saved.")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  model_58 EIS  —  RC circuit + NP PDE AC perturbation")
    print(f"  Frequency: {F_MIN:.0e}–{F_MAX:.0e} Hz")
    print(f"  Output → {OUT_DIR}")
    print(f"{'='*60}\n")

    # Build frequency array (log-spaced)
    freqs = np.logspace(np.log10(F_MIN), np.log10(F_MAX), N_FREQ)

    # ── Method 1: RC model (fast) ─────────────────────────────────────────────
    print("Computing RC equivalent circuit impedance...")
    import time
    t0 = time.time()
    Z_rc = impedance_rc_model(freqs)
    print(f"  Done in {time.time()-t0:.2f}s")

    # ── Method 2: NP PDE AC perturbation ─────────────────────────────────────
    print("\nComputing NP PDE AC perturbation impedance...")
    t0 = time.time()
    Z_np = impedance_np_model(freqs, verbose=True)
    print(f"  Done in {time.time()-t0:.1f}s")

    # ── Plots ─────────────────────────────────────────────────────────────────
    print("\nGenerating plots...")
    plot_nyquist_comparison(freqs, Z_rc, Z_np, OUT_DIR)
    plot_nyquist_overlay(freqs, Z_rc, Z_np, OUT_DIR)
    plot_bode(freqs, Z_rc, Z_np, OUT_DIR)
    plot_circuit_diagram(OUT_DIR)

    # ── Reports ───────────────────────────────────────────────────────────────
    write_report(freqs, Z_rc, Z_np, OUT_DIR)

    print(f"\nAll EIS outputs in: {OUT_DIR}")
    print("Files:")
    for f in sorted(os.listdir(OUT_DIR)):
        print(f"  {f}")
    print()


if __name__ == "__main__":
    main()
