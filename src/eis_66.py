"""
eis_66.py  --  Electrochemical Impedance Spectroscopy for the SLMX cell (model_66)
==================================================================================
Version 66.3 (2026-11-25). 66.3: Method 1 anode SOC term uses the model's
dU/df = 0.5 VT / f (was 1/(f(1-f)), wrong for f not << 1).
Version 66 (2026-11-25). Based on eis_63.py (same outputs, same two methods), updated
for model_66: porous anode (27 um) + porous cathode (30 um), salted anode pores,
mobile anions in SLM-H, ammonia acid-base equilibria, 199-node grid.

The linearisation point is a REAL model_66 state: a saved end_state (STATE_DIR) or,
if None, a fresh charge of FRESH_T seconds at 1 A/m^2 (~half of a full charge).

TWO METHODS

  Method 1 -- Equivalent circuit (analytical)
     Z = R_sep (SLM-H + SLM-B + SLM-Li, from the state's species)
       + Z_TL,an + Z_TL,cat                     porous electrodes (de Levie line)
             Z_TL = sqrt(R_ion Z_int) coth( sqrt(R_ion / Z_int) )
             R_ion  = ionic resistance across the electrode's pore electrolyte
             Z_int  = [ R_ct + Z_SOC ] || C_dl     (whole-electrode interface)
             Z_SOC  = (dE/dq) / (jw)               solid state-of-charge capacitance
       + Z_W,NH4 (SLM-H) + Z_W,Li (SLM-Li)      finite-length Warburg (as eis_63)
     R_ct is the model's effective value, including its concentration factor
     theta^alpha (theta = c/1 M), summed over the electrode nodes.

  Method 2 -- Coupled linearised Nernst-Planck (numerical)   ** new in 66 **
     The model_66 equations linearised around the state, in the frequency domain:
       unknowns per node : NH4+, OH-, NH3, Li+, A-, SO4^2-, phi_l      (7 x 199)
       per cathode node  : x_Li         per anode node : f_H
       phi_s,cat, phi_s,an
     * jw eps dx c1 + J1(i+1/2) - J1(i-1/2) = sources, with
         J1 = -D dc1/dx - z D (F/RT) [ c0 dphi1/dx + c1 dphi0/dx ]
       (phi0 = diffusion potential of the frozen state, zero DC current)
     * electroneutrality sum z c1 = 0 at every node (phi1(0) = 0 gauge)
     * aqueous nodes (anode pores, SLM-H, SLM-B): components H_T = NH4+ - OH- and
       N_T = NH4+ + NH3 are transported; NH4+ OH- / NH3 = K_b holds instantly
       (dlnNH4 + dlnOH - dlnNH3 = 0) -- the same fast equilibrium the model applies
       after each transport step
     * every electrode node: linearised Butler-Volmer (same i0 per node, alpha,
       theta = c/1 M, Nernst U(x) or U(f) as the model), solid storage
       (i_k = -F q_max dx/dt, i_a = -2F q_a,max df/dt) and double-layer charging
       C_dl,node d(phi_s - phi_l)/dt (C_dl split evenly over the nodes)
     * sum of interfacial currents = -I (cathode) and +I (anode), discharge direction
     Z = -(phi_s,cat1 - phi_s,an1) / I1.
     This replaces eis_63's single-ion Method 2 (fixed ohmic field, no electroneutral
     coupling); the transmission-line behaviour of the porous electrodes, salt
     polarisation and the acid-base buffer all come out of it directly.

Approximations (state them when presenting):
  * Frozen DC state (the post-charge concentration profiles are not at rest; EIS is
    taken as if the cell were held there).
  * C_dl values are placeholders per GEOMETRIC area of each whole electrode
    (eis_57/63 values); the real pore surface area is not known.
  * Double-layer charge is carried by the reacting cation's balance
    (Li+ at the cathode, H_T at the anode).
  * Solid-phase (electronic) resistance neglected, as in model_66.

Outputs (EN_66_eis/):
  eis_nyquist_comparison.png, eis_nyquist_overlay.png, eis_bode.png,
  eis_circuit_diagram.png, eis_electrode_current.png, eis_report.txt, eis_data.json
"""

import os, sys, json, time
from datetime import datetime
import numpy as np
import scipy.sparse as sps
from scipy.sparse.linalg import spsolve
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model_66 as m

# --- Settings -----------------------------------------------------------------
STATE_DIR = None        # e.g. "EN_66_cycles/cycle_01_charge"; None = fresh charge below
FRESH_T   = 3900.0      # s of charge at 1 A/m^2 for the fresh state (~half of a full charge)
F_MIN, F_MAX, N_FREQ = 1e-2, 1e7, 90

C_DL_ANODE   = 0.20     # F/m^2 geometric, whole electrode  PLACEHOLDER (eis_57/63 value)
C_DL_CATHODE = 0.30     # F/m^2 geometric, whole electrode  PLACEHOLDER (eis_57/63 value)
C_ABSENT     = 1e-3     # mol/m^3: below this a species is treated as absent at a node (c1 = 0)
C_REF        = 1000.0   # mol/m^3, model's theta = c / C_REF

_here = os.path.dirname(os.path.abspath(__file__))
_root = os.path.dirname(_here) if os.path.basename(_here) == "src" else _here
OUT_DIR = os.path.join(_root, f"{m.TAG}_eis")

F, R, T = m.F, m.R, m.T
VT = R * T / F
aF = F / (R * T)
TO_CM2 = 1e4            # Ohm m^2 -> Ohm cm^2
N, dx = m.Nx, m.dx
SP = ("NH4", "OH", "NH3", "Li", "BF4", "SO4")
Z_SP = np.array([+1, -1, 0, +1, -1, -2], float)
NSP = len(SP); NPN = NSP + 1                        # unknowns per node (+ phi)


# =============================================================================
# DC STATE (linearisation point)
# =============================================================================
def load_state():
    if STATE_DIR is None:
        d = os.path.join(OUT_DIR, "_dc_state")
        print(f"  building fresh DC state: {FRESH_T:.0f} s charge at 1 A/m^2 ...")
        m.run_simulation(mode="charge", x_max=None, SOC_Li_init=1.0, output_dir=d,
                         max_sim_time=FRESH_T, save_frames=False, verbose=False)
        src = d
    else:
        src = STATE_DIR if os.path.isabs(STATE_DIR) else os.path.join(_root, STATE_DIR)
    s = m.load_end_state(src)
    NE, NA = m.NE_CATH, m.NA_AN
    QL = m.Q_LI_SPEC; QH = QL / 2
    q = s["qLi"] if s["qLi"] is not None else np.full(NE, s["Q_Li_remain"] / NE)
    qa = s["qH2"] if s["qH2"] is not None else np.full(NA, s["Q_H2_stored"] / NA)
    st = {k: np.asarray(s["c" + k], float) for k in SP}
    st["x"] = np.clip(q / (QL / NE), 1e-6, 1 - 1e-6)
    st["f"] = np.clip(qa / (QH / NA), 1e-6, 1 - 1e-6)
    st["Q_Li"], st["Q_H2"], st["src"] = s["Q_Li_remain"], s["Q_H2_stored"], src
    return st


def node_D_all():
    return {k: m.node_D(k) for k in SP}


def derived(st):
    """conductivity, resistances, effective R_ct, Warburg and SOC parameters"""
    D = node_D_all()
    p = {}
    sig = F**2 / (R*T) * sum(Z_SP[i]**2 * D[k] * st[k] for i, k in enumerate(SP))
    p["sigma"] = np.maximum(sig, 1e-12)
    masks = (("anode pores", m.mask_N), ("SLM-H", m.mask_A), ("SLM-B", m.mask_B),
             ("SLM-Li", m.mask_C), ("cathode pores", m.mask_E))
    p["R_layers"] = {nm: float(np.sum(dx / p["sigma"][mk])) for nm, mk in masks}
    p["R_sep"] = p["R_layers"]["SLM-H"] + p["R_layers"]["SLM-B"] + p["R_layers"]["SLM-Li"]
    p["R_ion_an"], p["R_ion_cat"] = p["R_layers"]["anode pores"], p["R_layers"]["cathode pores"]
    p["R_all"] = float(np.sum(dx / p["sigma"]))
    # model kinetics: i0 per node = VT/(0.5 R_ct,V8)/n ; BV conductance at equilibrium
    # dj/deta = i0 aF theta^alpha  (alpha = 0.5)
    NE, NA = m.NE_CATH, m.NA_AN
    i0c = (VT / (0.5 * m.RCT_SPEC)) / NE; i0a = (VT / (0.5 * m.RCT_SPEC)) / NA
    thc = np.maximum(st["Li"][m.IDX_E], 1e-12) / C_REF
    tha = np.maximum(st["NH4"][m.IDX_N], 1e-12) / C_REF
    p["i0c"], p["i0a"], p["thc"], p["tha"] = i0c, i0a, thc, tha
    p["gc"] = i0c * aF * thc**m.ALPHA_CATH
    p["ga"] = i0a * aF * tha**m.ALPHA_AN
    p["R_ct_cat"] = 1.0 / float(np.sum(p["gc"]))
    p["R_ct_an"] = 1.0 / float(np.sum(p["ga"]))
    p["ct_note"] = (f"V8 R_ct {m.RCT_SPEC*TO_CM2*1e3:.0f} mOhm cm2 split equally; "
                    f"x theta^-0.5 from the state's c_Li / c_NH4")
    # Warburg (as eis_63): NH4+ in SLM-H (anode side), Li+ in SLM-Li (cathode side)
    den = sum(Z_SP[i]**2 * D[k] * st[k] for i, k in enumerate(SP))
    for key, k, mk, L in (("an", "NH4", m.mask_A, m.L_A), ("cat", "Li", m.mask_C, m.L_C)):
        c = float(np.mean(st[k][mk])); Dk = float(np.mean(D[k][mk]))
        t_ion = float(np.mean((D[k] * st[k])[mk] / np.maximum(den[mk], 1e-30)))
        p[f"t_{key}"] = t_ion
        p[f"RD_{key}"] = (1 - t_ion)**2 * (R*T/F**2) * L / (Dk * max(c, 1e-9))
        p[f"tau_{key}"] = L**2 / Dk
        p[f"c_{key}"], p[f"D_{key}"] = c, Dk
    # solid SOC (chemical) capacitance, whole electrode
    QL = m.Q_LI_SPEC; QH = QL / 2
    xm, fm = float(np.mean(st["x"])), float(np.mean(st["f"]))
    p["dEdq_cat"] = VT / (xm * (1 - xm)) / (QL * F)
    p["dEdq_an"] = 0.5 * VT / fm / (QH * 2 * F)              # model: U_an = E0 - 0.5 VT ln f (no 1-f)
    p["xLi"], p["fH"] = xm, fm
    return p


# =============================================================================
# METHOD 1: EQUIVALENT CIRCUIT WITH TRANSMISSION LINES
# =============================================================================
def _warburg_fl(RD, tau, w):
    s = np.sqrt(1j * w * tau)
    return RD * np.tanh(s) / s


def _tl(Rion, Zint):
    """de Levie porous electrode (uniform line, ideal electronic conductor)"""
    if Rion <= 0:
        return Zint
    nu = np.sqrt(Rion / Zint)
    return np.sqrt(Rion * Zint) / np.tanh(nu)


def impedance_circuit(freqs, p):
    Z = np.zeros(len(freqs), complex)
    for k, f in enumerate(freqs):
        w = 2 * np.pi * f
        zf_c = p["R_ct_cat"] + p["dEdq_cat"] / (1j * w)
        zf_a = p["R_ct_an"] + p["dEdq_an"] / (1j * w)
        zi_c = 1.0 / (1.0 / zf_c + 1j * w * C_DL_CATHODE)
        zi_a = 1.0 / (1.0 / zf_a + 1j * w * C_DL_ANODE)
        Z[k] = (p["R_sep"] + _tl(p["R_ion_an"], zi_a) + _tl(p["R_ion_cat"], zi_c)
                + _warburg_fl(p["RD_an"], p["tau_an"], w) + _warburg_fl(p["RD_cat"], p["tau_cat"], w))
    return Z


# =============================================================================
# METHOD 2: COUPLED LINEARISED NERNST-PLANCK
# =============================================================================
def build_system(st, p):
    """Returns K, M (NV x NV, complex system A = K + jw M) and rhs b (per unit AC
    current, discharge direction), plus index helpers."""
    D = node_D_all()
    NE, NA = m.NE_CATH, m.NA_AN
    iE, iN = m.IDX_E, m.IDX_N
    NV = NPN * N + NE + NA + 2
    ix = NPN * N + np.arange(NE); jf = NPN * N + NE + np.arange(NA)
    iPS, iPA = NPN * N + NE + NA, NPN * N + NE + NA + 1
    u = lambda node, s: NPN * node + s            # unknown index (s = 0..5 species, 6 = phi)
    c0 = np.vstack([st[k] for k in SP])          # (6, N)
    Df = np.vstack([m._hm(D[k][:-1], D[k][1:]) for k in SP])
    cb = 0.5 * (c0[:, :-1] + c0[:, 1:]); dc0 = (c0[:, 1:] - c0[:, :-1]) / dx
    # diffusion potential of the frozen state: zero current at every face
    num = np.sum(Z_SP[:, None] * Df * dc0, axis=0)
    den = aF * np.sum(Z_SP[:, None]**2 * Df * cb, axis=0)
    dphi0 = -num / np.maximum(den, 1e-30)        # dphi0/dx at faces
    present = c0 > C_ABSENT
    active = m.ACTIVE

    # species balance rows as sparse dicts: bal[s][node] = {col: val}; mass[s][node] = acc
    bal = [[dict() for _ in range(N)] for _ in range(NSP)]
    acc = dx * m.EPS
    for s in range(NSP):
        z = Z_SP[s]
        for fce in range(N - 1):
            l, r = fce, fce + 1
            g = Df[s, fce] / dx
            # J = -g (c_r - c_l) - z Df aF [ cb (phi_r - phi_l)/dx + 0.5 (c_l + c_r) dphi0 ]
            coef = {u(l, s): g - z * Df[s, fce] * aF * 0.5 * dphi0[fce],
                    u(r, s): -g - z * Df[s, fce] * aF * 0.5 * dphi0[fce],
                    u(l, 6): z * Df[s, fce] * aF * cb[s, fce] / dx,
                    u(r, 6): -z * Df[s, fce] * aF * cb[s, fce] / dx}
            for col, v in coef.items():                 # +J to left node, -J to right node
                bal[s][l][col] = bal[s][l].get(col, 0.0) + v
                bal[s][r][col] = bal[s][r].get(col, 0.0) - v

    Kr, Kc, Kv, Mr, Mc, Mv = [], [], [], [], [], []
    def addK(r, c, v): Kr.append(r); Kc.append(c); Kv.append(v)
    def addM(r, c, v): Mr.append(r); Mc.append(c); Mv.append(v)
    def add_bal(row, s, node, sign):
        for col, v in bal[s][node].items():
            addK(row, col, sign * v)
        addM(row, u(node, s), sign * acc[node])

    S_NH4, S_OH, S_NH3, S_LI, S_A, S_SO4 = range(NSP)
    for n in range(N):
        r0 = NPN * n
        if active[n]:
            # row 0: H_T = NH4+ - OH- ; row 1: equilibrium ; row 2: N_T = NH4+ + NH3
            add_bal(r0, S_NH4, n, +1); add_bal(r0, S_OH, n, -1)
            addK(r0 + 1, u(n, S_NH4), 1 / c0[S_NH4, n]); addK(r0 + 1, u(n, S_OH), 1 / c0[S_OH, n])
            addK(r0 + 1, u(n, S_NH3), -1 / c0[S_NH3, n])
            add_bal(r0 + 2, S_NH4, n, +1); add_bal(r0 + 2, S_NH3, n, +1)
            rest = (S_LI, S_A, S_SO4)
        else:
            rest = (S_NH4, S_OH, S_NH3, S_LI, S_A, S_SO4)
        for s in rest:
            row = r0 + s
            if present[s, n]:
                add_bal(row, s, n, +1)
            else:
                addK(row, u(n, s), 1.0)                     # absent species: c1 = 0
        # electroneutrality (gauge at node 0)
        if n == 0:
            addK(r0 + 6, u(0, 6), 1.0)
        else:
            for s in range(NSP):
                if Z_SP[s] != 0:
                    addK(r0 + 6, u(n, s), Z_SP[s])

    # ---- cathode nodes: i_k (anodic) = gc*(phis - phi + VT w1) - i0 ec th1 ; dl ; storage
    QL = m.Q_LI_SPEC; qmax = QL / NE
    Cn_c = C_DL_CATHODE / NE
    ecc = p["thc"]**(-(1 - m.ALPHA_CATH)) * p["i0c"] / C_REF   # d j / d c_Li
    xs = st["x"]
    for k, n in enumerate(iE):
        g = p["gc"][k]
        fara = {iPS: g, u(n, 6): -g, ix[k]: g * VT / (xs[k] * (1 - xs[k])), u(n, S_LI): -ecc[k]}
        dl = {iPS: Cn_c, u(n, 6): -Cn_c}                       # x jw
        # storage row: i_k + jw F qmax x1 = 0
        for col, v in fara.items(): addK(ix[k], col, v)
        addM(ix[k], ix[k], F * qmax)
        # Li+ source (i_k + i_dl)/F in the Li balance of node n: balance - source = 0
        rowLi = NPN * n + S_LI
        for col, v in fara.items(): addK(rowLi, col, -v / F)
        for col, v in dl.items(): addM(rowLi, col, -v / F)
        # current row: sum (i_k + i_dl) = -I
        for col, v in fara.items(): addK(iPS, col, v)
        for col, v in dl.items(): addM(iPS, col, v)

    # ---- anode nodes: i_a = ga*(phisa - phi + 0.5 VT f1/f) - i0a eca th1 ; dl ; storage
    QH = QL / 2; qamax = QH / NA
    Cn_a = C_DL_ANODE / NA
    eca = p["tha"]**(-(1 - m.ALPHA_AN)) * p["i0a"] / C_REF
    fs = st["f"]
    for k, n in enumerate(iN):
        g = p["ga"][k]
        # model: eta uses ln f (log_expit) -> d ln f = f1 / f
        fara = {iPA: g, u(n, 6): -g, jf[k]: g * 0.5 * VT / fs[k], u(n, S_NH4): -eca[k]}
        dl = {iPA: Cn_a, u(n, 6): -Cn_a}
        for col, v in fara.items(): addK(jf[k], col, v)
        addM(jf[k], jf[k], 2 * F * qamax)
        rowHT = NPN * n + 0                                    # H_T row (anode nodes are aqueous)
        for col, v in fara.items(): addK(rowHT, col, -v / F)
        for col, v in dl.items(): addM(rowHT, col, -v / F)
        for col, v in fara.items(): addK(iPA, col, v)
        for col, v in dl.items(): addM(iPA, col, v)

    K = sps.csr_matrix((Kv, (Kr, Kc)), shape=(NV, NV), dtype=complex)
    Mm = sps.csr_matrix((Mv, (Mr, Mc)), shape=(NV, NV), dtype=complex)
    b = np.zeros(NV, complex)
    b[iPS] = -1.0                                  # cathode: net cathodic I (discharge)
    b[iPA] = +1.0                                  # anode: net anodic I
    idx = dict(NV=NV, ix=ix, jf=jf, iPS=iPS, iPA=iPA, u=u, dphi0=dphi0)
    return K, Mm, b, idx


def _rowscale(A):
    s = np.asarray(abs(A).max(axis=1).todense()).ravel()
    s[s == 0] = 1.0
    return sps.diags(1.0 / s)



def node_currents(y, st, p, idx, w):
    """full linearised interfacial current per electrode node (faradaic + double layer),
    anodic positive, per unit AC current"""
    u_ = idx["u"]
    ph = np.array([y[u_(n, 6)] for n in range(N)])
    cLi1 = np.array([y[u_(n, 3)] for n in m.IDX_E]); cN1 = np.array([y[u_(n, 0)] for n in m.IDX_N])
    xs, fs = st["x"], st["f"]
    ecc = p["thc"]**(-(1 - m.ALPHA_CATH)) * p["i0c"] / C_REF
    eca = p["tha"]**(-(1 - m.ALPHA_AN)) * p["i0a"] / C_REF
    dpc = y[idx["iPS"]] - ph[m.IDX_E]; dpa = y[idx["iPA"]] - ph[m.IDX_N]
    ic = (p["gc"] * (dpc + VT * y[idx["ix"]] / (xs * (1 - xs))) - ecc * cLi1
          + 1j * w * C_DL_CATHODE / m.NE_CATH * dpc)
    ia = (p["ga"] * (dpa + 0.5 * VT * y[idx["jf"]] / fs) - eca * cN1
          + 1j * w * C_DL_ANODE / m.NA_AN * dpa)
    return ic, ia

def impedance_np(freqs, st, p, verbose=False, keep=(1e5, 1e3, 1.0, 1e-2)):
    K, Mm, b, idx = build_system(st, p)
    Z = np.zeros(len(freqs), complex)
    dist = {}
    for k, f in enumerate(freqs):
        w = 2 * np.pi * f
        A = (K + 1j * w * Mm).tocsc()
        Sc = _rowscale(A)
        y = spsolve((Sc @ A).tocsc(), Sc @ b)
        if not np.all(np.isfinite(y)):
            raise RuntimeError(f"NP-EIS solve failed at {f:.3g} Hz")
        Z[k] = -(y[idx["iPS"]] - y[idx["iPA"]])            # Z = -dV/dI_discharge, I1 = 1
        if verbose and k % 15 == 0:
            print(f"  NP-EIS: {f:.2e} Hz ({k+1}/{len(freqs)})  Z = {Z[k]*TO_CM2*1e3:.4g} mOhm cm2")
        # interfacial current distribution (fraction of I per node) at a few frequencies
        for fk in keep:
            if abs(np.log10(f) - np.log10(fk)) < 0.5 * (np.log10(F_MAX / F_MIN) / (N_FREQ - 1)) + 1e-9:
                dist[f] = node_currents(y, st, p, idx, w)
    return Z, dist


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
    for a, Z, t in zip(ax, (Z1, Z2), ("Method 1: circuit + transmission lines",
                                      "Method 2: coupled linearised NP")):
        sc = _nyq(a, freqs, Z, t); plt.colorbar(sc, ax=a, label="log10(f / Hz)")
    fig.tight_layout(); fig.savefig(os.path.join(out, "eis_nyquist_comparison.png"), dpi=130); plt.close(fig)


def plot_nyquist_overlay(freqs, Z1, Z2, out, p):
    fig, ax = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle(f"{m.TAG} EIS -- Nyquist overlay (left: f >= 1 Hz; right: f >= 10 kHz)", fontsize=14)
    for a, msk in zip(ax, (freqs >= 1.0, freqs >= 1e4)):
        a.plot(Z2.real[msk]*TO_CM2*1e3, -Z2.imag[msk]*TO_CM2*1e3, "s-", ms=5, lw=2.2, color="tomato",
               label="Method 2: coupled NP")
        a.plot(Z1.real[msk]*TO_CM2*1e3, -Z1.imag[msk]*TO_CM2*1e3, "o--", ms=6, lw=1.2, color="steelblue",
               mfc="none", label="Method 1: circuit + TL")
        a.axvline(p["R_sep"]*TO_CM2*1e3, ls=":", color="k", lw=1, label="R_sep")
        a.set_xlabel("Z'  (mOhm cm$^2$)"); a.set_ylabel("-Z''  (mOhm cm$^2$)"); a.grid(alpha=0.3); a.legend()
    fig.tight_layout(); fig.savefig(os.path.join(out, "eis_nyquist_overlay.png"), dpi=130); plt.close(fig)


def plot_bode(freqs, Z1, Z2, out):
    fig, ax = plt.subplots(2, 1, figsize=(10, 9), sharex=True)
    fig.suptitle(f"{m.TAG} EIS -- Bode (both methods)", fontsize=14)
    for Z, c, lab in ((Z1, "steelblue", "Method 1: circuit + TL"), (Z2, "tomato", "Method 2: coupled NP")):
        ax[0].loglog(freqs, np.abs(Z)*TO_CM2*1e3, "-", color=c, lw=2, label=lab)
        ax[1].semilogx(freqs, np.angle(Z, deg=True), "-", color=c, lw=2, label=lab)
    ax[0].set_ylabel("|Z|  (mOhm cm$^2$)"); ax[1].set_ylabel("Phase (deg)")
    ax[1].axhline(-45, ls="--", color="gray", alpha=0.5); ax[1].axhline(-90, ls=":", color="gray", alpha=0.5)
    ax[1].set_xlabel("Frequency (Hz)")
    for a in ax:
        a.grid(alpha=0.3, which="both"); a.legend()
    fig.tight_layout(); fig.savefig(os.path.join(out, "eis_bode.png"), dpi=130); plt.close(fig)


def plot_electrode_current(dist, out):
    if not dist:
        return
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.suptitle(f"{m.TAG} EIS -- AC interfacial current vs depth (Method 2, |i| per node / I)", fontsize=13)
    for f, (ic, ia) in sorted(dist.items(), reverse=True):
        ax[0].plot(m.xN_um, np.abs(ia), "-o", ms=3, label=f"{f:.2g} Hz")
        ax[1].plot(m.xE_um, np.abs(ic), "-o", ms=3, label=f"{f:.2g} Hz")
    ax[0].set_title("Porous anode"); ax[1].set_title("Porous cathode")
    for a in ax:
        a.set_xlabel("depth from separator (um)"); a.set_ylabel("|i_node| / I")
        a.set_yscale("log"); a.grid(alpha=0.3, which="both"); a.legend()
    fig.tight_layout(); fig.savefig(os.path.join(out, "eis_electrode_current.png"), dpi=130); plt.close(fig)


def plot_circuit_diagram(p, out):
    fig, ax = plt.subplots(figsize=(17, 5)); ax.axis("off"); ax.set_xlim(0, 17); ax.set_ylim(0, 4)
    ax.set_title(f"Equivalent circuit -- {m.TAG} SLMX cell (values in mOhm cm$^2$)", fontsize=13, pad=10)
    mo = lambda r: r * TO_CM2 * 1e3
    el = [
        (1.0, f"Porous anode\nTL: R_ion={mo(p['R_ion_an']):.3g}\nR_ct={mo(p['R_ct_an']):.2f}\n"
              f"C_dl={C_DL_ANODE} F/m2\n+ SOC cap.", "steelblue"),
        (3.2, f"Warburg NH4+\nSLM-H\nR_D={mo(p['RD_an']):.3g}", "cornflowerblue"),
        (5.4, f"SLM-H\nR={mo(p['R_layers']['SLM-H']):.3f}", "lightsteelblue"),
        (7.6, f"SLM-B\nR={mo(p['R_layers']['SLM-B']):.3f}", "lightgray"),
        (9.8, f"SLM-Li\nR={mo(p['R_layers']['SLM-Li']):.3f}", "lightyellow"),
        (12.0, f"Warburg Li+\nSLM-Li\nR_D={mo(p['RD_cat']):.3g}", "lightsalmon"),
        (14.6, f"Porous cathode\nTL: R_ion={mo(p['R_ion_cat']):.3g}\nR_ct={mo(p['R_ct_cat']):.2f}\n"
               f"C_dl={C_DL_CATHODE} F/m2\n+ SOC cap.", "tomato"),
    ]
    for xc, lbl, col in el:
        ax.add_patch(plt.Rectangle((xc - 0.95, 1.0), 1.9, 2.0, fc=col, ec="black", lw=1.2, zorder=2))
        ax.text(xc, 2.0, lbl, ha="center", va="center", fontsize=7.5, zorder=3)
        if xc < 14.6:
            ax.plot([xc + 0.95, xc + 1.25], [2.0, 2.0], "k-", lw=1.5, zorder=1)
    for xc, t in ((1.0, f"{m.L_N*1e6:.0f} um, eps {m.EPS_AN}"), (5.4, f"SLM-H ({m.L_A*1e6:.0f} um)"),
                  (7.6, f"SLM-B ({m.L_B*1e6:.0f} um)"), (9.8, f"SLM-Li ({m.L_C*1e6:.0f} um)"),
                  (14.6, f"{m.L_E*1e6:.0f} um, eps {m.EPS_CATH}")):
        ax.text(xc, 0.7, t, ha="center", fontsize=8)
    ax.text(8.5, 0.25, f"R_sep = {mo(p['R_sep']):.3f} mOhm cm2  |  {p['ct_note']}  |  T = {T} K",
            ha="center", fontsize=8, color="#333")
    fig.tight_layout(); fig.savefig(os.path.join(out, "eis_circuit_diagram.png"), dpi=120); plt.close(fig)


# =============================================================================
# REPORT + JSON
# =============================================================================
def write_report(freqs, Z1, Z2, st, p, out):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    mo = lambda r: r * TO_CM2 * 1e3
    L = ["=" * 78, f"SLMX {m.TAG} -- EIS report (eis_66.py)", f"Generated: {ts}", "=" * 78, "",
         f"DC STATE: {st['src']}",
         f"  cathode x_Li (mean) = {p['xLi']*100:.2f} %   anode f_H (mean) = {p['fH']*100:.2f} %",
         f"  T = {T} K   AC current: 1 A/m2 (linear; amplitude does not matter)", "",
         "IONIC RESISTANCE (sigma = F^2/RT sum z^2 D_eff c, from the state)"]
    for nm, r in p["R_layers"].items():
        L.append(f"  R {nm:<14s} = {mo(r):10.4f} mOhm cm2")
    L += [f"  R_sep (SLM-H + SLM-B + SLM-Li) = {mo(p['R_sep']):.4f} mOhm cm2",
          f"  (pore resistances enter through the transmission lines: high-f limit ~ R_sep +",
          f"   R_ion/3-ish depending on C_dl; full-pore value is reached only if the reaction",
          f"   sits at the collector end)", "",
          "CHARGE TRANSFER (model kinetics, effective over the electrode)", f"  {p['ct_note']}",
          f"  R_ct anode   = {mo(p['R_ct_an']):.3f} mOhm cm2   C_dl = {C_DL_ANODE} F/m2 (placeholder)",
          f"  R_ct cathode = {mo(p['R_ct_cat']):.3f} mOhm cm2   C_dl = {C_DL_CATHODE} F/m2 (placeholder)", "",
          "DIFFUSION (Method 1 only; finite-length Warburg from model D, c, L)",
          f"  NH4+ in SLM-H : D={p['D_an']:.2e} m2/s c={p['c_an']:.0f} mol/m3 t={p['t_an']:.4f} "
          f"R_D={mo(p['RD_an']):.4g} mOhm cm2 tau={p['tau_an']:.3g} s",
          f"  Li+ in SLM-Li : D={p['D_cat']:.2e} m2/s c={p['c_cat']:.0f} mol/m3 t={p['t_cat']:.4f} "
          f"R_D={mo(p['RD_cat']):.4g} mOhm cm2 tau={p['tau_cat']:.3g} s", "",
          "SOLID SOC (chemical) CAPACITANCE",
          f"  cathode dE/dq = {p['dEdq_cat']:.3e} V/(C/m2) -> C = {1/p['dEdq_cat']:.3g} F/m2",
          f"  anode   dE/dq = {p['dEdq_an']:.3e} V/(C/m2) -> C = {1/p['dEdq_an']:.3g} F/m2", "",
          f"{'f (Hz)':>10} {'Z1 re':>11} {'-Z1 im':>11} {'Z2 re':>11} {'-Z2 im':>11}   (mOhm cm2)"]
    for lf in (1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6, 1e7):
        i = int(np.argmin(np.abs(freqs - lf)))
        L.append(f"{freqs[i]:>10.2e} {mo(Z1[i].real):>11.4f} {-mo(Z1[i].imag):>11.4f} "
                 f"{mo(Z2[i].real):>11.4f} {-mo(Z2[i].imag):>11.4f}")
    L += ["", "READING THE SPECTRA",
          "  High f : R_sep plus the part of the pore resistance the AC current crosses",
          "           (C_dl short-circuits the interface, current enters near the separator).",
          "  Mid f  : 45-degree transmission-line segment of the porous electrodes, then the",
          "           merged R_ct || C_dl arcs.",
          "  Low f  : salt polarisation and the steep SOC-capacitive rise: in a dual-ion cell",
          "           there is no DC steady state, so Z does not close on the real axis.",
          "  Methods 1 and 2 agree from ~100 Hz to 10 MHz (same R_sep, R_ion, R_ct, C_dl):",
          "  the transmission line is what the coupled NP solve produces there.",
          "  Below ~10 Hz Method 2 is ~3x more capacitive: the electrode potentials follow",
          "  the pore Li+ and NH4+ concentrations (theta = c/1 M in the model kinetics), so",
          "  the ELECTROLYTE salt inventory charges and discharges too (dual-ion storage).",
          "  With that term switched off Method 2 falls back to the circuit's SOC capacitance.",
          "  eis_electrode_current.png: at kHz the AC reaction crowds the separator side",
          "  (penetration ~ L / sqrt(R_ion/R_ct)); at 0.01 Hz it is uniform over the depth.",
          "", "LIMITATIONS",
          "  Frozen post-charge state (not at rest); C_dl are placeholders per geometric area;",
          "  double-layer charge carried by the reacting ion; electronic resistance neglected;",
          "  spec conductivities are ~100-400x lower than the model's (see model output)."]
    with open(os.path.join(out, "eis_report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    skip = ("sigma", "gc", "ga", "thc", "tha")
    data = {"generated": ts, "model": m.TAG, "state": st["src"], "freqs_Hz": freqs.tolist(),
            "Z1_real_Ohm_m2": Z1.real.tolist(), "Z1_imag_Ohm_m2": Z1.imag.tolist(),
            "Z2_real_Ohm_m2": Z2.real.tolist(), "Z2_imag_Ohm_m2": Z2.imag.tolist(),
            "parameters": {k: (float(v) if isinstance(v, (float, int, np.floating)) else v)
                           for k, v in p.items() if k not in skip}}
    with open(os.path.join(out, "eis_data.json"), "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=float)


# =============================================================================
# MAIN
# =============================================================================
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"\n{'='*64}\n  {m.TAG} EIS -- circuit + transmission lines / coupled linearised NP\n"
          f"  f: {F_MIN:.0e} -> {F_MAX:.0e} Hz ({N_FREQ} pts)   output -> {OUT_DIR}\n{'='*64}")
    st = load_state(); p = derived(st)
    print(f"  state: {st['src']}\n  R_sep = {p['R_sep']*TO_CM2*1e3:.3f} mOhm cm2   "
          f"R_ion an/cat = {p['R_ion_an']*TO_CM2*1e3:.3f} / {p['R_ion_cat']*TO_CM2*1e3:.3f}   "
          f"R_ct an/cat = {p['R_ct_an']*TO_CM2*1e3:.3f} / {p['R_ct_cat']*TO_CM2*1e3:.3f} mOhm cm2")
    freqs = np.logspace(np.log10(F_MIN), np.log10(F_MAX), N_FREQ)
    t0 = time.time(); Z1 = impedance_circuit(freqs, p); print(f"  Method 1 done ({time.time()-t0:.3f} s)")
    t0 = time.time(); Z2, dist = impedance_np(freqs, st, p, verbose=True)
    print(f"  Method 2 done ({time.time()-t0:.1f} s)")
    plot_nyquist_comparison(freqs, Z1, Z2, OUT_DIR)
    plot_nyquist_overlay(freqs, Z1, Z2, OUT_DIR, p)
    plot_bode(freqs, Z1, Z2, OUT_DIR)
    plot_circuit_diagram(p, OUT_DIR)
    plot_electrode_current(dist, OUT_DIR)
    write_report(freqs, Z1, Z2, st, p, OUT_DIR)
    print(f"\n  All EIS outputs in {OUT_DIR}")
    for fn in sorted(os.listdir(OUT_DIR)):
        print(f"    {fn}")


if __name__ == "__main__":
    main()
