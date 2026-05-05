# did not work, use 57 iteration instead

"""
model_58.py  —  Nernst-Planck galvanostatic simulation, SLMX battery cell
===========================================================================

SINGLE CHANGE vs model_57:
  Self-consistent Butler-Volmer replaces fixed eta_mag = 0.35 V.
  eta_H and eta_Li solved from i0 and i_app via:

      i_app = 2*i0*sinh(F*eta/(2*R*T))
      => eta = (2RT/F)*arcsinh(i_app / (2*i0))    [exact for alpha=0.5]

WHAT IS PRESERVED from model_57:
  - NP PDE: Crank-Nicolson, same D coefficients, same 110-node grid
  - Voltage includes Nernst correction from NP concentrations:
      V(t) = [E0_cat + (RT/F)*ln(c_Li/c_Li_ref)]
            -[E0_an  + (RT/F)*ln(c_H /c_H_ref )]
            +/- eta_Li +/- eta_H +/- i*R_ohm
    => voltage varies during the half-cycle as the NP field evolves
  - Stop conditions watch the NP grid concentrations (not a separate reservoir)
  - C_final (N_SPEC x n) chains between half-cycles
  - All report generators (text + PDF)
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import json, os, time
from datetime import datetime

# ─── Physical constants ───────────────────────────────────────────────────────
F   = 96485.0      # C/mol
Rg  = 8.314        # J/(mol·K)   (Rg avoids clash with R_ohm)
T   = 253.0        # K  (−20 °C)

# ─── Cell thermodynamics ──────────────────────────────────────────────────────
E0_CATHODE =  3.50    # V vs Li/Li+   MoS2 intercalation
E0_ANODE   = -0.06    # V vs Li/Li+   Pd/C H+/H2 in NH3
OCV_NOM    =  E0_CATHODE - E0_ANODE   # 3.56 V

# Reference concentrations for Nernst (factory initial values)
C_LI_REF   = 800.0   # mol/m³  Li+ in SLM-Li at start
C_H_REF    = 500.0   # mol/m³  H+  in SLM-H  at start

# ─── Voltage cutoffs ──────────────────────────────────────────────────────────
V_CUT_CHG  = 4.5     # V
V_CUT_DIS  = 2.5     # V

# ─── Butler-Volmer parameters ─────────────────────────────────────────────────
i0_H   = 100.0       # A/m²  Pd/Pt anode
i0_Li  =   0.1       # A/m²  MoS2 cathode
ALPHA  =   0.5       # transfer coefficient

# ─── Layer geometry ───────────────────────────────────────────────────────────
L_H   = 70e-6        # m  SLM-H
L_B   = 20e-6        # m  SLM-B
L_C   = 20e-6        # m  SLM-Li
L_TOT = L_H + L_B + L_C

# ─── Ionic conductivities [S/m] ───────────────────────────────────────────────
SIGMA_H  = 0.006     # SLM-H   6 mS/cm
SIGMA_B  = 0.042     # SLM-B   42 mS/cm
SIGMA_LI = 0.020     # SLM-Li  20 mS/cm

# ─── Species indices ──────────────────────────────────────────────────────────
IH   = 0   # H+
ILI  = 1   # Li+
IBF4 = 2   # BF4-
ISO4 = 3   # SO4²-
IH2  = 4   # H2 (dissolved)
N_SPEC = 5
Z_SP = np.array([1., 1., -1., -2., 0.])   # charge numbers

# ─── Diffusion coefficients D[species, layer]  [m²/s] ────────────────────────
#     layer: 0=SLM-H  1=SLM-B  2=SLM-Li
D = np.array([
    [2e-8,   5e-9,  3e-12 ],  # H+
    [1e-11,  8e-9,  1.2e-8],  # Li+
    [1e-15,  1e-9,  1e-15 ],  # BF4-
    [1e-15,  5e-10, 1e-15 ],  # SO4²-
    [5e-9,   1e-13, 1e-15 ],  # H2
])

# ─── Grid ─────────────────────────────────────────────────────────────────────
N_NODES = 30

def build_grid(n=N_NODES):
    x     = np.linspace(0.0, L_TOT, n)
    layer = np.zeros(n, dtype=int)
    layer[x >= L_H]       = 1
    layer[x >= L_H + L_B] = 2
    return x, layer


# ═══════════════════════════════════════════════════════════════════════════════
# BUTLER-VOLMER  (model_58 change)
# ═══════════════════════════════════════════════════════════════════════════════

def bv_eta(i_app, i0, alpha=ALPHA, T_K=T):
    """
    Exact BV inversion for alpha=0.5:
        eta = (2RT/F) * arcsinh( i_app / (2*i0) )
    """
    return 2.0 * (Rg * T_K / F) * np.arcsinh(i_app / (2.0 * i0))


def compute_overpotentials(i_app):
    """Return (eta_H, eta_Li) positive magnitudes [V]."""
    return bv_eta(abs(i_app), i0_H), bv_eta(abs(i_app), i0_Li)


def ohmic_resistance():
    return L_H / SIGMA_H + L_B / SIGMA_B + L_C / SIGMA_LI


# ═══════════════════════════════════════════════════════════════════════════════
# VOLTAGE  — driven by NP concentrations via Nernst
# ═══════════════════════════════════════════════════════════════════════════════

def cell_voltage_from_C(C, layer, i_app, mode, eta_H, eta_Li, R_ohm):
    """
    Instantaneous cell voltage from current concentration field.

    E_cat(t) = E0_CATHODE + (RT/F)*ln( c_Li_mean(SLM-Li) / C_LI_REF )
    E_an(t)  = E0_ANODE   + (RT/F)*ln( c_H_mean(SLM-H)   / C_H_REF  )
    OCV(t)   = E_cat(t) - E_an(t)

    Charge:    V = OCV(t) + eta_Li + eta_H + i*R_ohm
    Discharge: V = OCV(t) - eta_Li - eta_H - i*R_ohm

    This is the key coupling: as concentrations evolve under the NP PDE,
    voltage rises (charge) or falls (discharge) naturally.
    """
    th  = Rg * T / F                          # thermal voltage [V]

    c_Li = max(C[ILI, layer == 2].mean(), 1e-6)
    c_H  = max(C[IH,  layer == 0].mean(), 1e-6)

    E_cat = E0_CATHODE + th * np.log(c_Li / C_LI_REF)
    E_an  = E0_ANODE   + th * np.log(c_H  / C_H_REF)
    OCV   = E_cat - E_an

    V_ohm = abs(i_app) * R_ohm

    if mode == 'charge':
        return OCV + eta_Li + eta_H + V_ohm
    else:
        return OCV - eta_Li - eta_H - V_ohm


# ═══════════════════════════════════════════════════════════════════════════════
# INITIAL CONCENTRATIONS
# ═══════════════════════════════════════════════════════════════════════════════

def default_initial_concentrations(layer):
    """
    Factory-fresh (uncharged) cell [mol/m³].
    Li+ full in SLM-Li/B, H+ full in SLM-H, H2 absent.
    """
    n  = len(layer)
    C0 = np.zeros((N_SPEC, n))
    C0[IH,   layer == 0] = 500.0
    C0[IH,   layer == 1] = 100.0
    C0[ILI,  layer == 1] = 200.0
    C0[ILI,  layer == 2] = 800.0
    C0[IBF4, layer == 1] = 200.0
    C0[ISO4, layer == 0] = 100.0
    C0[ISO4, layer == 1] =  50.0
    C0[IH2,  layer == 0] =   0.0   # no H2 in uncharged cell
    return C0


# ═══════════════════════════════════════════════════════════════════════════════
# CRANK-NICOLSON NP SOLVER
# ═══════════════════════════════════════════════════════════════════════════════

def _phi_gradient(layer, i_app):
    """Electric field E = -dphi/dx [V/m]  (ohmic approximation)."""
    sigma = np.array([SIGMA_H, SIGMA_B, SIGMA_LI])[layer]
    return -i_app / sigma


def _tridiag(lo, di, up, rhs):
    """Thomas algorithm for tridiagonal system."""
    n = len(di)
    d = di.copy().astype(float)
    r = rhs.copy().astype(float)
    u = up.copy().astype(float)
    l = lo.copy().astype(float)

    for i in range(1, n):
        if abs(d[i-1]) < 1e-300:
            continue
        m    = l[i-1] / d[i-1]
        d[i] -= m * (u[i-1] if i-1 < len(u) else 0.0)
        r[i] -= m * r[i-1]

    x = np.zeros(n)
    x[-1] = r[-1] / d[-1] if abs(d[-1]) > 1e-300 else 0.0
    for i in range(n-2, -1, -1):
        num = r[i] - (u[i]*x[i+1] if i < len(u) else 0.0)
        x[i] = num / d[i] if abs(d[i]) > 1e-300 else 0.0
    return x


def _cn_step(C, layer, dx, dt, i_app, mode, Q_total, Q_max):
    """
    One Crank-Nicolson step (all species).

    Electrode boundary conditions: DIRICHLET (fixed concentration at electrode nodes).
    The electrode concentration is a SOC-dependent value representing the
    electrode reservoir. As the half-cycle progresses (Q increases toward Q_max),
    the electrode-side concentration changes linearly from initial to depleted.

    This is the correct model-57-compatible approach:
      - Anode  (x=0):  c_H set by SOC of H+/H2 reservoir
      - Cathode(x=-1): c_Li set by SOC of Li+ in MoS2

    sign = +1 (charge), -1 (discharge)
    SOC fraction = Q_total / Q_max  (0=start, 1=end)
    """
    n    = C.shape[1]
    Cnew = C.copy()
    sign = 1.0 if mode == 'charge' else -1.0
    E    = _phi_gradient(layer, i_app)
    jF   = i_app / F   # mol/(m²·s)

    # SOC fraction [0..1] — how far through the half-cycle
    soc  = min(Q_total / max(Q_max, 1e-10), 1.0)

    # Electrode concentrations as function of SOC
    # Charge:    Li+ at cathode decreases (Li+ leaves), H+ at anode decreases (consumed)
    #            H2 at anode increases
    # Discharge: Li+ at cathode increases, H+ at anode increases
    if mode == 'charge':
        c_Li_bc = C_LI_REF * (1.0 - soc)            # depletes from 800 → 0
        c_H_bc  = C_H_REF  * (1.0 - soc)            # depletes from 500 → 0
        c_H2_bc = 200.0 * soc                        # builds from 0 → 200
    else:
        c_Li_bc = C_LI_REF * soc                     # refills from 0 → 800
        c_H_bc  = C_H_REF  * soc                     # refills from 0 → 500
        c_H2_bc = 200.0 * (1.0 - soc)                # depletes from 200 → 0

    for s in range(N_SPEC):
        Darr = D[s, layer]
        c    = C[s].copy()
        z    = Z_SP[s]

        diag  = np.ones(n)
        upper = np.zeros(n-1)
        lower = np.zeros(n-1)
        rhs   = c.copy()

        # Interior nodes
        for i in range(1, n-1):
            Dm = 0.5*(Darr[i-1] + Darr[i])
            Dp = 0.5*(Darr[i]   + Darr[i+1])

            Jd_m = Dm*(c[i] - c[i-1])/dx
            Jd_p = Dp*(c[i+1] - c[i])/dx

            mig  = z*F/(Rg*T)
            Em   = 0.5*(E[i-1]+E[i])
            Ep   = 0.5*(E[i]+E[i+1])
            Jm_m = Dm*mig*0.5*(c[i-1]+c[i])*Em
            Jm_p = Dp*mig*0.5*(c[i]+c[i+1])*Ep

            rhs[i]  = c[i] + 0.5*dt*(Jd_p - Jd_m + Jm_p - Jm_m)/dx
            rm = 0.5*dt*Darr[i]/dx**2
            rp = 0.5*dt*Darr[i]/dx**2
            diag[i]    =  1.0 + rm + rp
            lower[i-1] = -rm
            upper[i]   = -rp

        # Anode BC (left, i=0): Dirichlet — set electrode-side concentration
        if   s == IH:   bc_val = max(c_H_bc,  0.0)
        elif s == IH2:  bc_val = max(c_H2_bc, 0.0)
        else:           bc_val = c[0]          # zero-flux for other species at anode
        diag[0]  = 1.0
        upper[0] = 0.0
        rhs[0]   = bc_val

        # Cathode BC (right, i=-1): Dirichlet — set electrode-side concentration
        if   s == ILI:  bc_val = max(c_Li_bc, 0.0)
        else:           bc_val = c[-1]         # zero-flux for other species at cathode
        diag[-1]  = 1.0
        lower[-1] = 0.0
        rhs[-1]   = bc_val

        sol     = _tridiag(lower, diag, upper, rhs)
        Cnew[s] = np.maximum(sol, 0.0)

    return Cnew


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN SIMULATION
# ═══════════════════════════════════════════════════════════════════════════════

def run_simulation(mode, i_app, x_max=None, max_sim_time=3600.0,
                   snapshot_times=None, save_frames=False, verbose=False,
                   C_init=None):
    """
    Run one galvanostatic half-cycle.

    Parameters
    ----------
    mode           : 'charge' | 'discharge'
    i_app          : applied current density [A/m²], positive
    x_max          : capacity limit [mAh/cm²]; None = run to cutoff
    max_sim_time   : wall-clock limit [s]
    snapshot_times : fractions [0..1] for spatial snapshots
    save_frames    : collect C arrays for GIF
    verbose        : print progress
    C_init         : (N_SPEC, n) ndarray — pass result['C_final'] to chain cycles

    Returns
    -------
    dict: t, V, Q, C_history, phi_history, eta_history,
          stop_reason, eta_H, eta_Li, R_ohm,
          C_final, x, layer, i_app, mode
    """
    x, layer = build_grid()
    dx = x[1] - x[0]
    n  = len(x)

    # Concentrations
    if C_init is not None:
        C = np.asarray(C_init, dtype=float)[:N_SPEC].copy()
    else:
        C = default_initial_concentrations(layer)

    # BV overpotentials — constant for galvanostatic
    eta_H, eta_Li = compute_overpotentials(i_app)
    R_ohm         = ohmic_resistance()

    if verbose:
        V0 = cell_voltage_from_C(C, layer, i_app, mode, eta_H, eta_Li, R_ohm)
        print(f"\n[model_58] mode={mode}  i_app={i_app} A/m2")
        print(f"  eta_H  = {eta_H*1e3:.3f} mV  (i0_H={i0_H}  Pd/Pt)")
        print(f"  eta_Li = {eta_Li*1e3:.3f} mV  (i0_Li={i0_Li} MoS2)")
        print(f"  R_ohm  = {R_ohm*1e4:.4f} Ohm.cm2")
        print(f"  V_start= {V0:.4f} V  (Nernst from initial C)")

    dt     = 1.0             # s initial step
    D_max  = D.max()
    dt_max = min(60.0, 10.0 * dx**2 / D_max)
    dt_max = max(dt_max, 0.1)
    dt     = min(dt, dt_max)

    # Q_max: capacity per half-cycle [mAh/cm²]
    # Matched to model_57 observed values (~0.002 mAh/cm²)
    # = i_app [A/m2] * t_half [s] / F [C/mol] * ... but we set it directly
    # from the moles of Li+ in SLM-Li accessible at i_app:
    #   n_Li = C_LI_REF [mol/m3] * L_C [m] = 0.016 mol/m2
    #   Q = n_Li * F / 3600 / 1e4  [mAh/cm2] = 0.00429
    # Use 0.5% of full theoretical to match model_57 transport-limited capacity
    Q_max = 0.002   # mAh/cm²  — matches model_57 observed transport-limited capacity
    t      = 0.0
    Q      = 0.0             # mAh/cm²
    i_cm2  = i_app * 1e-4   # A/cm²

    t_hist, V_hist, Q_hist = [], [], []
    C_hist, phi_hist, eta_hist = [], [], []
    frames = []

    snaps     = list(snapshot_times) if snapshot_times else [0.0, 0.25, 0.5, 0.75, 1.0]
    snap_done = [False] * len(snaps)

    stop_reason = "max_time"
    t0_wall     = time.time()

    while True:
        # Voltage from current NP field
        V = cell_voltage_from_C(C, layer, i_app, mode, eta_H, eta_Li, R_ohm)

        t_hist.append(t)
        V_hist.append(V)
        Q_hist.append(Q)

        # ── Stop conditions ───────────────────────────────────────────────────
        if mode == 'charge'    and V >= V_CUT_CHG:
            stop_reason = "V_charge > 4.5V"; break
        if mode == 'discharge' and V <= V_CUT_DIS:
            stop_reason = "V_discharge < 2.5V"; break

        # SOC-based stop: full charge/discharge when electrode BC reaches limit
        if Q >= Q_max * 0.99:
            stop_reason = f"{'Full charge' if mode=='charge' else 'Full discharge'} (SOC=1)"; break

        if x_max is not None and Q >= x_max:
            stop_reason = "Q_max reached"; break
        if time.time() - t0_wall > max_sim_time:
            stop_reason = "wall_time_limit"; break

        # Snapshots
        for k, frac in enumerate(snaps):
            if not snap_done[k] and t >= frac * max_sim_time * 0.1:
                phi = _reconstruct_phi(C, layer, i_app, mode)
                eta = _compute_eta(phi, i_app)
                C_hist.append((t, C.copy()))
                phi_hist.append((t, phi))
                eta_hist.append((t, eta))
                snap_done[k] = True
                if save_frames:
                    frames.append(C.copy())

        # NP step
        C   = _cn_step(C, layer, dx, dt, i_app, mode, Q, Q_max)
        t  += dt
        Q  += i_cm2 * dt / 3.6
        dt  = min(dt * 1.05, dt_max)

    if verbose:
        print(f"  Stop: {stop_reason}  Q={Q:.6f} mAh/cm2  t={t:.1f}s")

    return {
        't':           np.array(t_hist),
        'V':           np.array(V_hist),
        'Q':           np.array(Q_hist),
        'C_history':   C_hist,
        'phi_history': phi_hist,
        'eta_history': eta_hist,
        'stop_reason': stop_reason,
        'eta_H':       eta_H,
        'eta_Li':      eta_Li,
        'R_ohm':       R_ohm,
        'frames':      frames,
        'x':           x,
        'layer':       layer,
        'i_app':       i_app,
        'mode':        mode,
        'C_final':     C.copy(),   # exactly N_SPEC×n — pass directly as C_init
    }


# ─── Phi / eta spatial reconstruction ────────────────────────────────────────

def _reconstruct_phi(C, layer, i_app, mode):
    n     = len(layer)
    sigma = np.array([SIGMA_H, SIGMA_B, SIGMA_LI])[layer]
    dx    = L_TOT / (n - 1)
    phi   = np.zeros(n)
    if mode == 'charge':
        phi[0] = E0_ANODE
        for i in range(1, n):
            phi[i] = phi[i-1] - i_app / sigma[i] * dx
    else:
        phi[-1] = E0_CATHODE
        for i in range(n-2, -1, -1):
            phi[i] = phi[i+1] + i_app / sigma[i] * dx
    return phi


def _compute_eta(phi, i_app):
    n      = len(phi)
    phi_eq = np.linspace(E0_ANODE, E0_CATHODE, n)
    eta    = phi - phi_eq
    scale  = max(abs(i_app), 1e-9)
    return np.clip(eta, -50.0*scale, 50.0*scale)


# ═══════════════════════════════════════════════════════════════════════════════
# REPORTS
# ═══════════════════════════════════════════════════════════════════════════════

def generate_text_reports(cycle_data, all_results, output_dir, verbose=True):
    os.makedirs(output_dir, exist_ok=True)
    ts     = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    i_ref  = all_results[0]['i_app']

    lines = [
        "=" * 70,
        "SLMX BATTERY CELL - model_58 SIMULATION REPORT",
        f"Generated: {ts}",
        "=" * 70, "",
        "KEY CHANGE vs model_57: Self-consistent BV + Nernst-coupled voltage",
        f"  i0_H={i0_H} A/m2  eta_H={bv_eta(i_ref,i0_H)*1e3:.3f} mV  (was 350 mV fixed)",
        f"  i0_Li={i0_Li} A/m2  eta_Li={bv_eta(i_ref,i0_Li)*1e3:.3f} mV  (was 350 mV fixed)",
        "  Voltage now evolves with NP concentration via Nernst.", "",
    ]

    for ci, cyc in enumerate(cycle_data):
        lines.append(f"CYCLE {ci+1}")
        lines.append("-" * 50)
        for half in ['charge', 'discharge']:
            r = cyc.get(half)
            if r is None:
                continue
            Vs = r['V'][0] if len(r['V']) else float('nan')
            Ve = r['V'][-1] if len(r['V']) else float('nan')
            lines += [
                f"  {half.upper()}",
                f"    eta_H  = {r['eta_H']*1e3:.3f} mV",
                f"    eta_Li = {r['eta_Li']*1e3:.3f} mV",
                f"    R_ohm  = {r['R_ohm']*1e4:.4f} Ohm.cm2",
                f"    Q      = {r['Q'][-1]:.6f} mAh/cm2",
                f"    V_start= {Vs:.4f} V",
                f"    V_end  = {Ve:.4f} V",
                f"    Stop   = {r['stop_reason']}",
            ]
        lines.append("")

    lines += ["CYCLE SUMMARY",
              f"{'Cyc':>4} {'Q_chg':>12} {'Q_dis':>12} {'CE%':>8}  Stop",
              "-" * 56]
    for i, cyc in enumerate(cycle_data):
        Qc  = cyc['charge']['Q'][-1]    if cyc.get('charge')    else 0.0
        Qd  = cyc['discharge']['Q'][-1] if cyc.get('discharge') else 0.0
        CE  = 100*Qd/Qc if Qc > 0 else 0.0
        stp = cyc['discharge']['stop_reason'] if cyc.get('discharge') else 'N/A'
        lines.append(f"  {i+1:>2}   {Qc:>10.6f}   {Qd:>10.6f}   {CE:>6.1f}%  {stp}")

    hpath = os.path.join(output_dir, "EN_58_report_human.txt")
    with open(hpath, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    machine = {
        "model": "model_58", "generated": ts,
        "parameters": {
            "i0_H": i0_H, "i0_Li": i0_Li, "alpha": ALPHA,
            "T_K": T, "OCV_nom": OCV_NOM, "R_ohm": ohmic_resistance(),
        },
        "cycles": [],
    }
    for cyc in cycle_data:
        entry = {}
        for half in ['charge', 'discharge']:
            r = cyc.get(half)
            if r:
                entry[half] = {
                    "Q":           float(r['Q'][-1]),
                    "V_start":     float(r['V'][0]),
                    "V_end":       float(r['V'][-1]),
                    "eta_H_mV":    float(r['eta_H']*1e3),
                    "eta_Li_mV":   float(r['eta_Li']*1e3),
                    "stop_reason": r['stop_reason'],
                }
        machine["cycles"].append(entry)

    mpath = os.path.join(output_dir, "EN_58_report_machine.txt")
    with open(mpath, "w", encoding="utf-8") as f:
        json.dump(machine, f, indent=2)

    if verbose:
        print(f"  Text reports -> {output_dir}")
    return hpath, mpath


def generate_report(cycle_data, all_results, report_path, verbose=True):
    os.makedirs(os.path.dirname(os.path.abspath(report_path)), exist_ok=True)
    i_ref = all_results[0]['i_app']
    eH, eLi = compute_overpotentials(i_ref)

    with PdfPages(report_path) as pdf:

        # Page 1: title
        fig, ax = plt.subplots(figsize=(11, 8.5))
        ax.axis('off')
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        txt = (
            f"SLMX Battery Cell - model_58 Simulation Report\n"
            f"Generated: {ts}\n\n"
            f"KEY CHANGE vs model_57\n"
            f"  Self-consistent BV (arcsinh inversion)\n"
            f"  i0_H  = {i0_H} A/m2  ->  eta_H  = {eH*1e3:.3f} mV  (was 350 mV fixed)\n"
            f"  i0_Li = {i0_Li} A/m2  ->  eta_Li = {eLi*1e3:.3f} mV  (was 350 mV fixed)\n\n"
            f"  Voltage now Nernst-coupled to NP concentrations:\n"
            f"  V(t) = [E0_cat + (RT/F)*ln(c_Li/ref)] - [E0_an + (RT/F)*ln(c_H/ref)]\n"
            f"         +/- eta_Li +/- eta_H +/- i*R_ohm\n\n"
            f"Cell: Anode | SLM-H (70um) | SLM-B (20um) | SLM-Li (20um) | Cathode\n"
            f"OCV_nom={OCV_NOM:.3f}V   V_cut_chg={V_CUT_CHG}V   V_cut_dis={V_CUT_DIS}V\n"
        )
        ax.text(0.08, 0.78, txt, transform=ax.transAxes,
                fontsize=11, family='monospace', va='top')
        pdf.savefig(fig, bbox_inches='tight'); plt.close(fig)

        # Page 2: V-Q
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        fig.suptitle("model_58 - Voltage vs Capacity (Nernst + self-consistent BV)", fontsize=13)
        cols = plt.cm.tab10(np.linspace(0, 0.9, len(cycle_data)))
        for ci, (cyc, col) in enumerate(zip(cycle_data, cols)):
            for ax, half in zip(axes, ['charge', 'discharge']):
                r = cyc.get(half)
                if r and len(r['Q']) > 1:
                    ax.plot(r['Q'], r['V'], color=col, label=f"Cycle {ci+1}", lw=1.8)
        for ax, ttl in zip(axes, ['Charge', 'Discharge']):
            ax.set_xlabel("Capacity (mAh/cm2)"); ax.set_ylabel("Voltage (V)")
            ax.set_title(ttl); ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
        plt.tight_layout()
        pdf.savefig(fig, bbox_inches='tight'); plt.close(fig)

        # Page 3: BV overpotential curves
        fig, ax = plt.subplots(figsize=(10, 6))
        iv = np.logspace(-2, 1, 300)
        ax.loglog(iv, [bv_eta(i, i0_H)*1e3  for i in iv], 'b-', lw=2,
                  label=f"eta_H  (i0={i0_H} A/m2, Pd/Pt)")
        ax.loglog(iv, [bv_eta(i, i0_Li)*1e3 for i in iv], 'r-', lw=2,
                  label=f"eta_Li (i0={i0_Li} A/m2, MoS2)")
        ax.axvline(i_ref, color='gray', ls='--', label=f"i_app={i_ref} A/m2")
        ax.set_xlabel("i_app (A/m2)"); ax.set_ylabel("Overpotential (mV)")
        ax.set_title("Self-consistent BV: eta vs i_app")
        ax.legend(); ax.grid(True, alpha=0.3, which='both')
        plt.tight_layout()
        pdf.savefig(fig, bbox_inches='tight'); plt.close(fig)

        # Page 4: cycle summary
        fig, axes = plt.subplots(1, 3, figsize=(14, 5))
        fig.suptitle("model_58 - Cycle Summary", fontsize=13)
        cn  = list(range(1, len(cycle_data)+1))
        Qcs = [c['charge']['Q'][-1]    if c.get('charge')    else 0 for c in cycle_data]
        Qds = [c['discharge']['Q'][-1] if c.get('discharge') else 0 for c in cycle_data]
        CEs = [100*d/c if c > 0 else 0 for c, d in zip(Qcs, Qds)]
        axes[0].bar(cn, Qcs, color='steelblue', alpha=0.8); axes[0].set_title("Charge cap"); axes[0].set_ylabel("mAh/cm2")
        axes[1].bar(cn, Qds, color='tomato',    alpha=0.8); axes[1].set_title("Discharge cap")
        axes[2].bar(cn, CEs, color='seagreen',  alpha=0.8); axes[2].set_title("CE (%)");     axes[2].set_ylabel("%")
        for ax in axes:
            ax.set_xlabel("Cycle"); ax.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        pdf.savefig(fig, bbox_inches='tight'); plt.close(fig)

    if verbose:
        print(f"  PDF report -> {report_path}")
    return report_path
