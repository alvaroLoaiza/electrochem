"""
eis_63.py  --  Electrochemical Impedance Spectroscopy for the SLMX cell (model_63)
==================================================================================
Version 63 (2026-11-11). Based on eis_57.py (same two methods, same outputs).

Parameters are read from model_63 (geometry, D table, R_ct / ETA_MODE, cathode
capacity, E0) and the linearisation point is a REAL model_63 cell state:
a saved end_state.npz (STATE_DIR) or, if None, a short fresh charge run.

TWO METHODS, compared side by side (and now also overlaid):

  Method 1 -- Equivalent circuit (analytical)
     Z = R_ohm
       + [R_ct,an || C_dl,an] + [R_ct,cat || C_dl,cat]
       + Z_W,NH4 (SLM-H) + Z_W,Li (SLM-Li)        finite-length Warburg,
             Z_W = R_D tanh(sqrt(jw tau)) / sqrt(jw tau),
             R_D = (1-t)^2 (RT/F^2) L / (D c), tau = L^2 / D  (model D, c, L;
             t = transference of the reacting ion in that layer)
       + Z_SOC,cat + Z_SOC,an                       electrode state-of-charge
             (chemical) capacitance: Z = (dE/dq) / (jw)

  Method 2 -- AC perturbation of the Nernst-Planck equation (numerical)
     For NH4+ (reacts at the anode) and Li+ (reacts at the cathode):
        jw c1 dx + J1(i+1/2) - J1(i-1/2) = electrode source
        J1 = -D dc1/dx + z D (F/RT) c0 E1,   E1 = i_ac / sigma(x)  (ohmic field)
     on the model's c0(x), D(x), sigma(x); reaction flux +-i_ac/F at the
     reacting electrode, zero flux elsewhere.
     V1 = i_ac R_ohm + i_ac [R_ct||C_dl] (both electrodes)
        + VT (c1/c0) at each reacting face (concentration overpotential, complex)
        + i_ac Z_SOC (both electrodes);   Z = V1 / i_ac

CHANGES vs eis_57
  * Method 2 BC: eis_57 imposed c1 = 0 at both electrodes (Dirichlet) and then
    read the Nernst term from those same boundary values -> always zero, so
    its "NP" result was only ohmic + BV. Now the electrode reaction flux is the
    boundary condition, and the complex Nernst term is kept (eis_57 used .real).
  * Interface "capacitors" in series with each layer removed: a series C blocks
    DC current (the cell conducts DC) and made Z diverge at low f. Bulk layers
    are pure resistances here (geometric C relaxes far above 100 kHz).
  * Frequency range extended to 10 MHz: with the V8 R_ct (7.5 mOhm cm2 per
    electrode) and C_dl ~0.2-0.3 F/m2 the charge-transfer arcs sit near 1 MHz.
  * Warburg prefactors computed from D, c, L and transference (eis_57: arbitrary 50 / 200),
    so the two methods are comparable and an overlay is produced again.
  * Electrode SOC (chemical) capacitance added: in a dual-ion cell neither the
    electrodes nor the electrolyte reach a DC steady state, so the low-f end is
    capacitive (rises steeply) rather than closing on the real axis.
  * Everything (R_ohm, R_ct, D, L, c0, capacity) comes from model_63.

Approximations (state them when presenting):
  * Single-ion diffusion in a fixed ohmic field (no coupled electroneutral
    AC solve); fine for the trend, not for the exact low-f shape.
  * C_dl values are placeholders (eis_57 values); no measured data yet.
  * R_ct from the model's ETA_MODE ("rct": V8 15 mOhm cm2 split equally).

Outputs (EN_63_eis/):
  eis_nyquist_comparison.png, eis_nyquist_overlay.png, eis_bode.png,
  eis_circuit_diagram.png, eis_report.txt, eis_data.json
"""

import os, sys, json, time
from datetime import datetime
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model_63 as m

# --- Settings -----------------------------------------------------------------
STATE_DIR = None        # e.g. "EN_63_cycles/cycle_01_charge"; None = fresh short charge
FRESH_T   = 2800.0      # s of charge for the fresh state (~half of a full charge)
I_AC      = 0.01        # A/m^2 perturbation amplitude (linear regime)
F_MIN, F_MAX, N_FREQ = 1e-2, 1e7, 90   # up to 10 MHz: with V8 R_ct the arcs sit near 1 MHz

C_DL_ANODE   = 0.20     # F/m^2  PLACEHOLDER (eis_57 value)
C_DL_CATHODE = 0.30     # F/m^2  PLACEHOLDER (eis_57 value)

# model_63 BV parameters live inside run_simulation; mirrored here for ETA_MODE="bv"
I0_H, I0_LI, ALPHA = 100.0, 0.1, 0.5

_here = os.path.dirname(os.path.abspath(__file__))
_root = os.path.dirname(_here) if os.path.basename(_here) == "src" else _here
OUT_DIR = os.path.join(_root, f"{m.TAG}_eis")

F, R, T = m.F, m.R, m.T
VT = R * T / F
TO_CM2 = 1e4            # Ohm m^2 -> Ohm cm^2


# =============================================================================
# DC STATE (linearisation point) and derived parameters
# =============================================================================
def load_state():
    if STATE_DIR is None:
        d = os.path.join(_root, f"{m.TAG}_eis", "_dc_state")
        print(f"  building fresh DC state: {FRESH_T:.0f} s charge at 1 A/m^2 ...")
        m.run_simulation(mode="charge", x_max=None, SOC_Li_init=1.0, output_dir=d,
                         max_sim_time=FRESH_T, save_frames=False, verbose=False)
        src = d
    else:
        src = STATE_DIR if os.path.isabs(STATE_DIR) else os.path.join(_root, STATE_DIR)
    data = np.load(os.path.join(src, "end_state.npz"))
    with open(os.path.join(src, "end_state_meta.json")) as f:
        meta = json.load(f)
    st = {k: data[k] for k in ("cNH4", "cOH", "cLi", "cBF4", "cSO4")}
    st["Q_Li"], st["Q_H2"], st["src"] = meta["Q_Li_remain"], meta["Q_H2_stored"], src
    if len(st["cLi"]) != m.Nx:
        raise ValueError(f"state has {len(st['cLi'])} nodes, model_63 has {m.Nx}")
    return st


def derived(st):
    p = {}
    sig = F**2/(R*T) * (m.node_D("NH4")*st["cNH4"] + m.node_D("OH")*st["cOH"]
                        + m.node_D("Li")*st["cLi"] + m.node_D("BF4")*st["cBF4"]
                        + 4*m.node_D("SO4")*st["cSO4"])
    p["sigma"] = np.maximum(sig, 1e-12)
    p["R_layers"] = {nm: float(np.sum(m.dx / p["sigma"][mk])) for nm, mk in
                     (("SLM-H", m.mask_A), ("SLM-B", m.mask_B), ("SLM-Li", m.mask_C))}
    p["R_ohm"] = float(np.sum(m.dx / p["sigma"]))
    if m.ETA_MODE == "rct":
        p["R_ct_an"] = p["R_ct_cat"] = 0.5 * m.RCT_SPEC
        p["ct_note"] = f"ETA_MODE=rct: V8 R_ct {m.RCT_SPEC*TO_CM2*1e3:.0f} mOhm cm2 split equally"
    elif m.ETA_MODE == "bv":
        p["R_ct_an"] = R*T/(ALPHA*F*I0_H); p["R_ct_cat"] = R*T/(ALPHA*F*I0_LI)
        p["ct_note"] = "ETA_MODE=bv: R_ct = RT/(alpha F i0)"
    else:
        p["R_ct_an"] = p["R_ct_cat"] = 0.0
        p["ct_note"] = "ETA_MODE=fixed: eta does not depend on i -> R_ct = 0"
    # Warburg from the model: NH4+ in SLM-H (anode side), Li+ in SLM-Li (cathode side)
    for key, sp, mk, L, k in (("an", "cNH4", m.mask_A, m.L_A, "NH4"), ("cat", "cLi", m.mask_C, m.L_C, "Li")):
        c = float(np.mean(st[sp][mk])); D = float(m.D_TABLE[k][0 if key == "an" else 2])
        # transference of the reacting ion in that layer: only the share of current
        # NOT carried by migration has to be supplied by diffusion -> (1 - t)^2
        num = (m.node_D(k) * st[sp])[mk]
        den = (m.node_D("NH4")*st["cNH4"] + m.node_D("OH")*st["cOH"] + m.node_D("Li")*st["cLi"]
               + m.node_D("BF4")*st["cBF4"] + 4*m.node_D("SO4")*st["cSO4"])[mk]
        t_ion = float(np.mean(num / np.maximum(den, 1e-30)))
        p[f"t_{key}"] = t_ion
        p[f"RD_{key}"] = (1 - t_ion)**2 * (R*T/F**2) * L / (D * max(c, 1e-9))
        p[f"tau_{key}"] = L**2 / D
        p[f"c_{key}"], p[f"D_{key}"] = c, D
    # electrode SOC (chemical) capacitance: dE/dq in V per (C/m^2)
    QL, QH = m.Q_LI_SPEC, m.Q_LI_SPEC / 2
    xLi = np.clip(st["Q_Li"] / QL, 1e-4, 1 - 1e-4)
    fH = np.clip(st["Q_H2"] / QH, 1e-4, 1 - 1e-4)
    p["dEdq_cat"] = VT / (xLi * (1 - xLi)) / (QL * F)      # |dE_cat/dx| / (Q_Li_max F)
    p["dEdq_an"] = 0.5 * VT / fH / (QH * 2 * F)              # |dE_an/df| / (Q_H2_max 2F)
    p["xLi"], p["fH"] = float(xLi), float(fH)
    return p


# =============================================================================
# METHOD 1: EQUIVALENT CIRCUIT
# =============================================================================
def _par(Rct, C, w):
    return Rct / (1 + 1j * w * Rct * C) if Rct > 0 else 0.0


def _warburg_fl(RD, tau, w):
    s = np.sqrt(1j * w * tau)
    return RD * np.tanh(s) / s


def impedance_circuit(freqs, p):
    Z = np.zeros(len(freqs), complex)
    for k, f in enumerate(freqs):
        w = 2 * np.pi * f
        Z[k] = (p["R_ohm"]
                + _par(p["R_ct_an"], C_DL_ANODE, w) + _par(p["R_ct_cat"], C_DL_CATHODE, w)
                + _warburg_fl(p["RD_an"], p["tau_an"], w) + _warburg_fl(p["RD_cat"], p["tau_cat"], w)
                + (p["dEdq_cat"] + p["dEdq_an"]) / (1j * w))
    return Z


# =============================================================================
# METHOD 2: AC PERTURBATION OF THE NERNST-PLANCK EQUATION
# =============================================================================
def _ac_species(c0, Dnode, z, sigma, w, i_ac, src_node, src_sign):
    """Finite-volume frequency-domain solve for one species; returns c1 (complex)."""
    n, dx = m.Nx, m.dx
    Df = m._hm(Dnode[:-1], Dnode[1:])
    cf = 0.5 * (c0[:-1] + c0[1:])
    E1 = i_ac / (0.5 * (sigma[:-1] + sigma[1:]))           # ohmic AC field at faces
    Jmig = z * Df * (F / (R*T)) * cf * E1                  # fixed migration flux phasor
    A = np.zeros((n, n), complex)
    b = np.zeros(n, complex)
    for i in range(n):
        A[i, i] = 1j * w * dx
    for f in range(n - 1):                                 # J_f = -Df (c_r - c_l)/dx + Jmig_f
        g = Df[f] / dx
        A[f, f] += g;      A[f, f+1] -= g;   b[f] -= Jmig[f]
        A[f+1, f+1] += g;  A[f+1, f] -= g;   b[f+1] += Jmig[f]
    b[src_node] += src_sign * i_ac / F                     # electrode reaction (mol/m^2/s)
    return np.linalg.solve(A, b)


def impedance_np(freqs, st, p, verbose=False):
    """AC current taken in the DISCHARGE direction: H2 -> NH4+ at x=0 (source),
    Li+ -> cathode at x=L (sink); cations migrate toward the cathode."""
    Z = np.zeros(len(freqs), complex)
    DN, DL = m.node_D("NH4"), m.node_D("Li")
    for k, f in enumerate(freqs):
        w = 2 * np.pi * f
        if verbose and k % 15 == 0:
            print(f"  NP-EIS: {f:.2e} Hz ({k+1}/{len(freqs)})")
        c1N = _ac_species(st["cNH4"], DN, +1, p["sigma"], w, I_AC, 0, +1.0)
        c1L = _ac_species(st["cLi"], DL, +1, p["sigma"], w, I_AC, m.Nx - 1, -1.0)
        V_conc = VT * (c1N[0] / max(st["cNH4"][0], 1e-9) - c1L[-1] / max(st["cLi"][-1], 1e-9))
        V = (I_AC * p["R_ohm"]
             + I_AC * (_par(p["R_ct_an"], C_DL_ANODE, w) + _par(p["R_ct_cat"], C_DL_CATHODE, w))
             + V_conc
             + I_AC * (p["dEdq_cat"] + p["dEdq_an"]) / (1j * w))
        Z[k] = V / I_AC
    return Z


# =============================================================================
# PLOTS
# =============================================================================
LBL_F = [0.01, 1.0, 100.0, 1e4, 1e5, 1e6, 1e7]


def _nyq(ax, freqs, Z, title):
    sc = ax.scatter(Z.real * TO_CM2 * 1e3, -Z.imag * TO_CM2 * 1e3, c=np.log10(freqs),
                    cmap="plasma", s=36, zorder=3)
    ax.plot(Z.real * TO_CM2 * 1e3, -Z.imag * TO_CM2 * 1e3, "-", color="gray", alpha=0.35, lw=0.8)
    for lf in LBL_F:
        i = int(np.argmin(np.abs(freqs - lf)))
        ax.annotate(f"{lf:.0e} Hz", (Z[i].real * TO_CM2 * 1e3, -Z[i].imag * TO_CM2 * 1e3),
                    fontsize=7, color="navy")
    ax.set_xlabel("Z'  (mOhm cm$^2$)"); ax.set_ylabel("-Z''  (mOhm cm$^2$)")
    ax.set_title(title); ax.grid(alpha=0.3)
    return sc


def plot_nyquist_comparison(freqs, Z1, Z2, out):
    fig, ax = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle(f"{m.TAG} EIS -- Nyquist (each method on its own axes)", fontsize=14)
    for a, Z, t in zip(ax, (Z1, Z2), ("Method 1: equivalent circuit", "Method 2: AC perturbation (NP)")):
        sc = _nyq(a, freqs, Z, t); plt.colorbar(sc, ax=a, label="log10(f / Hz)")
    fig.tight_layout(); fig.savefig(os.path.join(out, "eis_nyquist_comparison.png"), dpi=130); plt.close(fig)


def plot_nyquist_overlay(freqs, Z1, Z2, out, p):
    fig, ax = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle(f"{m.TAG} EIS -- Nyquist overlay (left: f >= 1 Hz; right: f >= 10 kHz, arcs)", fontsize=14)
    for a, msk in zip(ax, (freqs >= 1.0, freqs >= 1e4)):
        a.plot(Z2.real[msk]*TO_CM2*1e3, -Z2.imag[msk]*TO_CM2*1e3, "s-", ms=5, lw=2.2, color="tomato",
               label="Method 2: NP perturbation")
        a.plot(Z1.real[msk]*TO_CM2*1e3, -Z1.imag[msk]*TO_CM2*1e3, "o--", ms=6, lw=1.2, color="steelblue",
               mfc="none", label="Method 1: circuit")
        a.axvline(p["R_ohm"]*TO_CM2*1e3, ls=":", color="k", lw=1, label="R_ohm")
        a.set_xlabel("Z'  (mOhm cm$^2$)"); a.set_ylabel("-Z''  (mOhm cm$^2$)"); a.grid(alpha=0.3); a.legend()
    fig.tight_layout(); fig.savefig(os.path.join(out, "eis_nyquist_overlay.png"), dpi=130); plt.close(fig)


def plot_bode(freqs, Z1, Z2, out):
    fig, ax = plt.subplots(2, 1, figsize=(10, 9), sharex=True)
    fig.suptitle(f"{m.TAG} EIS -- Bode (both methods)", fontsize=14)
    for Z, c, lab in ((Z1, "steelblue", "Method 1: circuit"), (Z2, "tomato", "Method 2: NP")):
        ax[0].loglog(freqs, np.abs(Z)*TO_CM2*1e3, "-", color=c, lw=2, label=lab)
        ax[1].semilogx(freqs, np.angle(Z, deg=True), "-", color=c, lw=2, label=lab)
    ax[0].set_ylabel("|Z|  (mOhm cm$^2$)"); ax[1].set_ylabel("Phase (deg)")
    ax[1].axhline(-45, ls="--", color="gray", alpha=0.5); ax[1].axhline(-90, ls=":", color="gray", alpha=0.5)
    ax[1].set_xlabel("Frequency (Hz)")
    for a in ax:
        a.grid(alpha=0.3, which="both"); a.legend()
    fig.tight_layout(); fig.savefig(os.path.join(out, "eis_bode.png"), dpi=130); plt.close(fig)


def plot_circuit_diagram(p, out):
    fig, ax = plt.subplots(figsize=(17, 5)); ax.axis("off"); ax.set_xlim(0, 17); ax.set_ylim(0, 4)
    ax.set_title(f"Equivalent circuit -- {m.TAG} SLMX cell (values in mOhm cm$^2$)", fontsize=13, pad=10)
    mo = lambda r: r * TO_CM2 * 1e3
    el = [
        (1.0, f"Anode\nR_ct={mo(p['R_ct_an']):.2f}\n|| C_dl={C_DL_ANODE} F/m2", "steelblue"),
        (3.0, f"SOC cap.\nanode (H2)", "lightblue"),
        (5.0, f"Warburg NH4+\nSLM-H\nR_D={mo(p['RD_an']):.3g}", "cornflowerblue"),
        (7.0, f"SLM-H\nR={mo(p['R_layers']['SLM-H']):.3f}", "lightsteelblue"),
        (9.0, f"SLM-B\nR={mo(p['R_layers']['SLM-B']):.3f}", "lightgray"),
        (11.0, f"SLM-Li\nR={mo(p['R_layers']['SLM-Li']):.3f}", "lightyellow"),
        (13.0, f"Warburg Li+\nSLM-Li\nR_D={mo(p['RD_cat']):.3g}", "lightsalmon"),
        (15.0, f"Cathode\nR_ct={mo(p['R_ct_cat']):.2f}\n|| C_dl={C_DL_CATHODE} F/m2\n+ SOC cap.", "tomato"),
    ]
    for xc, lbl, col in el:
        ax.add_patch(plt.Rectangle((xc - 0.8, 1.1), 1.6, 1.8, fc=col, ec="black", lw=1.2, zorder=2))
        ax.text(xc, 2.0, lbl, ha="center", va="center", fontsize=7.5, zorder=3)
        if xc < 15.0:
            ax.plot([xc + 0.8, xc + 1.2], [2.0, 2.0], "k-", lw=1.5, zorder=1)
    for xc, t in ((7.0, f"SLM-H ({m.L_A*1e6:.0f} um)"), (9.0, f"SLM-B ({m.L_B*1e6:.0f} um)"),
                  (11.0, f"SLM-Li ({m.L_C*1e6:.0f} um)")):
        ax.text(xc, 0.8, t, ha="center", fontsize=8)
    ax.text(8.5, 0.3, f"R_ohm = {mo(p['R_ohm']):.3f} mOhm cm2  |  {p['ct_note']}  |  T = {T} K",
            ha="center", fontsize=8, color="#333")
    fig.tight_layout(); fig.savefig(os.path.join(out, "eis_circuit_diagram.png"), dpi=120); plt.close(fig)


# =============================================================================
# REPORT + JSON
# =============================================================================
def write_report(freqs, Z1, Z2, st, p, out):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    mo = lambda r: r * TO_CM2 * 1e3
    L = ["=" * 76, f"SLMX {m.TAG} -- EIS report (eis_63.py)", f"Generated: {ts}", "=" * 76, "",
         f"DC STATE: {st['src']}",
         f"  SOC_Li (cathode fill x) = {p['xLi']*100:.2f} %   SOC_H2 = {p['fH']*100:.2f} %",
         f"  T = {T} K   i_ac = {I_AC} A/m2", "",
         "OHMIC (from the state's species, sigma = F^2/RT sum z^2 D c)"]
    for nm, r in p["R_layers"].items():
        L.append(f"  R {nm:<7s} = {mo(r):10.4f} mOhm cm2")
    L += [f"  R_ohm total = {mo(p['R_ohm']):10.4f} mOhm cm2", "",
          "CHARGE TRANSFER", f"  {p['ct_note']}",
          f"  R_ct anode = {mo(p['R_ct_an']):.3f} mOhm cm2   C_dl = {C_DL_ANODE} F/m2 (placeholder)",
          f"  R_ct cathode = {mo(p['R_ct_cat']):.3f} mOhm cm2   C_dl = {C_DL_CATHODE} F/m2 (placeholder)", "",
          "DIFFUSION (finite-length Warburg from model D, c, L)",
          f"  anode side  NH4+ in SLM-H : D={p['D_an']:.2e} m2/s c={p['c_an']:.0f} mol/m3 "
          f"t={p['t_an']:.4f} R_D={mo(p['RD_an']):.4g} mOhm cm2 tau={p['tau_an']:.3g} s",
          f"  cathode side Li+ in SLM-Li: D={p['D_cat']:.2e} m2/s c={p['c_cat']:.0f} mol/m3 "
          f"t={p['t_cat']:.4f} R_D={mo(p['RD_cat']):.4g} mOhm cm2 tau={p['tau_cat']:.3g} s",
          "  (R_D includes (1 - t)^2: a layer where the reacting ion carries all the current",
          "   has no concentration polarisation)", "",
          "ELECTRODE SOC (chemical) CAPACITANCE",
          f"  cathode dE/dq = {p['dEdq_cat']:.3e} V/(C/m2) -> C = {1/p['dEdq_cat']:.3g} F/m2",
          f"  anode   dE/dq = {p['dEdq_an']:.3e} V/(C/m2) -> C = {1/p['dEdq_an']:.3g} F/m2", "",
          f"{'f (Hz)':>10} {'Z1 re':>11} {'-Z1 im':>11} {'Z2 re':>11} {'-Z2 im':>11}   (mOhm cm2)"]
    for lf in (1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6, 1e7):
        i = int(np.argmin(np.abs(freqs - lf)))
        L.append(f"{freqs[i]:>10.2e} {mo(Z1[i].real):>11.4f} {-mo(Z1[i].imag):>11.4f} "
                 f"{mo(Z2[i].real):>11.4f} {-mo(Z2[i].imag):>11.4f}")
    L += ["", "READING THE SPECTRA",
          "  High f : intercept at R_ohm (membrane stack).",
          "  Mid f  : R_ct || C_dl arcs (small with the V8 R_ct = 15 mOhm cm2).",
          "  Low f  : diffusion (Warburg-like) then a steep capacitive rise: in a dual-ion",
          "           cell the electrodes AND the electrolyte salt store charge, so there is",
          "           no DC steady state and Z does not close on the real axis.",
          "  Mid f  : the anode and cathode arcs merge into one (R_ct C_dl ~0.15-0.2 us each).",
          "  Method 1 vs 2: identical from 10 MHz to ~1 kHz (same R_ohm, R_ct, C_dl).",
          "           At low f Method 2 rises more steeply: the NP solve also sees the",
          "           ELECTROLYTE salt inventory changing (Li+ taken from SLM-Li/SLM-B with",
          "           no DC steady state -- the dual-ion storage), which the circuit's",
          "           transmissive Warburg does not include.",
          "", "LIMITATIONS",
          "  Single-ion AC diffusion in a fixed ohmic field (no coupled electroneutral AC",
          "  solve); C_dl are placeholders; V8 conductivities in the spec are ~100-400x",
          "  lower than the model's (see model_63 output), which would raise R_ohm accordingly."]
    with open(os.path.join(out, "eis_report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    data = {"generated": ts, "model": m.TAG, "state": st["src"], "freqs_Hz": freqs.tolist(),
            "Z1_real_Ohm_m2": Z1.real.tolist(), "Z1_imag_Ohm_m2": Z1.imag.tolist(),
            "Z2_real_Ohm_m2": Z2.real.tolist(), "Z2_imag_Ohm_m2": Z2.imag.tolist(),
            "parameters": {k: (float(v) if isinstance(v, (float, int, np.floating)) else v)
                           for k, v in p.items() if k not in ("sigma",)}}
    with open(os.path.join(out, "eis_data.json"), "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=float)


# =============================================================================
# MAIN
# =============================================================================
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"\n{'='*64}\n  {m.TAG} EIS -- equivalent circuit + NP AC perturbation\n"
          f"  f: {F_MIN:.0e} -> {F_MAX:.0e} Hz ({N_FREQ} pts)   output -> {OUT_DIR}\n{'='*64}")
    st = load_state(); p = derived(st)
    print(f"  state: {st['src']}\n  R_ohm = {p['R_ohm']*TO_CM2*1e3:.3f} mOhm cm2   {p['ct_note']}")
    freqs = np.logspace(np.log10(F_MIN), np.log10(F_MAX), N_FREQ)
    t0 = time.time(); Z1 = impedance_circuit(freqs, p); print(f"  Method 1 done ({time.time()-t0:.3f} s)")
    t0 = time.time(); Z2 = impedance_np(freqs, st, p, verbose=True); print(f"  Method 2 done ({time.time()-t0:.1f} s)")
    plot_nyquist_comparison(freqs, Z1, Z2, OUT_DIR)
    plot_nyquist_overlay(freqs, Z1, Z2, OUT_DIR, p)
    plot_bode(freqs, Z1, Z2, OUT_DIR)
    plot_circuit_diagram(p, OUT_DIR)
    write_report(freqs, Z1, Z2, st, p, OUT_DIR)
    print(f"\n  All EIS outputs in {OUT_DIR}")
    for fn in sorted(os.listdir(OUT_DIR)):
        print(f"    {fn}")


if __name__ == "__main__":
    main()
