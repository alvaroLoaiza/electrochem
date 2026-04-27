# model_50.py
# Nernst-Planck galvanostatic simulation for SLMX cell.
# Can be used standalone or imported by cycle_runner_50.py.
#
# Usage (standalone):  python model_50.py
# Usage (from cycler): from model_50 import run_simulation

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.linalg import solve_banded
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os, time, json
import imageio.v2 as imageio

# =============================================================================
# PHYSICAL CONSTANTS
# =============================================================================
F  = 96485.3329
R  = 8.314462618
T  = 298.15
VT = R * T / F

# =============================================================================
# ELECTRODE STANDARD POTENTIALS
# =============================================================================
E0_CATHODE         =  3.50   # V vs Li/Li+  MoS2 intercalation midpoint
E0_ANODE           = -0.06   # V vs Li/Li+  Pd/C H+/H2 in SLMX electrolyte
V_CUTOFF_CHARGE    =  4.5    # V  upper cutoff
V_CUTOFF_DISCHARGE =  2.5    # V  lower cutoff

# =============================================================================
# GEOMETRY  (module-level, shared across all calls)
# =============================================================================
L_A = 70e-6   # SLM-H thickness  [m]
L_B = 20e-6   # SLM-B thickness  [m]
L_C = 20e-6   # SLM-Li thickness [m]
L   = L_A + L_B + L_C
Nx  = 110
x    = np.linspace(0.0, L, Nx)
dx   = x[1] - x[0]
x_um = x * 1e6

mask_A = x <= L_A + 1e-15
mask_B = (x > L_A) & (x <= L_A + L_B + 1e-15)
mask_C = x > (L_A + L_B)

zH   = +1
zLi  = +1
zBF4 = -1
zSO4 = -2

# =============================================================================
# DIFFUSIVITIES  (harmonic-mean at faces)
# =============================================================================
def _hm(a, b):
    a = np.maximum(a, 1e-30)
    b = np.maximum(b, 1e-30)
    return 2 * a * b / (a + b)

def _build_D():
    DH_n   = np.zeros(Nx)
    DLi_n  = np.zeros(Nx)
    DBF4_n = np.zeros(Nx)
    DSO4_n = np.zeros(Nx)
    DH2_n  = np.zeros(Nx)

    # SLM-H  (region A)
    DH_n[mask_A]   = 2e-8;  DLi_n[mask_A]  = 1e-11
    DBF4_n[mask_A] = 1e-15; DSO4_n[mask_A] = 1e-15; DH2_n[mask_A] = 5e-9

    # SLM-B  (region B)
    DH_n[mask_B]   = 5e-9;  DLi_n[mask_B]  = 8e-9
    DBF4_n[mask_B] = 1e-9;  DSO4_n[mask_B] = 5e-10; DH2_n[mask_B] = 1e-13

    # SLM-Li (region C)
    DH_n[mask_C]   = 3e-12; DLi_n[mask_C]  = 1.2e-8
    DBF4_n[mask_C] = 1e-15; DSO4_n[mask_C] = 1e-15; DH2_n[mask_C] = 1e-15

    return (
        _hm(DH_n[:-1],   DH_n[1:]),
        _hm(DLi_n[:-1],  DLi_n[1:]),
        _hm(DBF4_n[:-1], DBF4_n[1:]),
        _hm(DSO4_n[:-1], DSO4_n[1:]),
        _hm(DH2_n[:-1],  DH2_n[1:]),
    )

DH_f, DLi_f, DBF4_f, DSO4_f, DH2_f = _build_D()

# Fixed charge groups  [mol/m^3]
cfix_H  = np.zeros(Nx); cfix_H[mask_A]  = 25.0   # SO3- in SLM-H
cfix_Li = np.zeros(Nx); cfix_Li[mask_C] = 30.0   # SO3- in SLM-Li

# =============================================================================
# STATE  SAVE / LOAD
# =============================================================================
def save_end_state(directory, cH, cLi, cBF4, cSO4, cH2,
                   Q_Li_remain, Q_H2_stored, t_end):
    path = os.path.join(directory, "end_state")
    np.savez(path, cH=cH, cLi=cLi, cBF4=cBF4, cSO4=cSO4, cH2=cH2)
    with open(path + "_meta.json", "w") as f:
        json.dump({
            "Q_Li_remain": float(Q_Li_remain),
            "Q_H2_stored": float(Q_H2_stored),
            "t_end":       float(t_end),
            "Nx": Nx, "L": float(L),
        }, f, indent=2)
    print(f"  End state saved -> {path}.npz")


def load_end_state(path):
    if os.path.isdir(path):
        path = os.path.join(path, "end_state")
    data = np.load(path + ".npz")
    with open(path + "_meta.json") as f:
        meta = json.load(f)
    print(f"  Loaded state from {path}  (t_end={meta['t_end']:.1f}s)")
    return (
        data["cH"], data["cLi"], data["cBF4"], data["cSO4"], data["cH2"],
        meta["Q_Li_remain"], meta["Q_H2_stored"],
    )

# =============================================================================
# ANIMATION HELPER  — builds frame list, does NOT write GIF
# =============================================================================
def _make_frames(saved_states, saved_times, Q_Li_max, Q_H2_max,
                 mode, i_app, frames_dir, cycle_label=""):
    ymax = 0.0
    for s in saved_states:
        for blk in range(4):
            ymax = max(ymax, np.max(s[blk * Nx:(blk + 1) * Nx]) / 1000)
    ymax = min(ymax * 1.15, 0.5)

    n      = len(saved_states)
    stride = max(1, n // 200)
    print(f"  Frames: {n} states, stride {stride} -> {n // stride} frames")

    frames = []
    for k, (tk, s) in enumerate(
            zip(saved_times[::stride], saved_states[::stride])):
        ch  = s[0 * Nx:1 * Nx] / 1000
        cl  = s[1 * Nx:2 * Nx] / 1000
        cb  = s[2 * Nx:3 * Nx] / 1000
        cs  = s[3 * Nx:4 * Nx] / 1000
        ch2 = s[4 * Nx:5 * Nx] / 1000
        QLi   = s[5 * Nx]
        QH2   = s[5 * Nx + 1]
        SOCLi = QLi / Q_Li_max * 100
        SOCH2 = QH2 / Q_H2_max * 100

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        ax = axes[0]
        ax.plot(x_um, ch,  lw=1.5, label="H+")
        ax.plot(x_um, cl,  lw=1.5, label="Li+")
        ax.plot(x_um, cb,  lw=1,   label="BF4-")
        ax.plot(x_um, cs,  lw=1,   label="SO4^2-")
        ax.plot(x_um, ch2, lw=1,   label="H2")
        ax.plot(x_um, cfix_H  / 1000, "--", lw=0.8, color="gray")
        ax.plot(x_um, cfix_Li / 1000, "--", lw=0.8, color="saddlebrown")
        ax.axvline(L_A * 1e6,          ls=":", lw=1, color="k")
        ax.axvline((L_A + L_B) * 1e6, ls=":", lw=1, color="k")
        ax.set_xlim(0, L * 1e6)
        ax.set_ylim(0, ymax)
        ax.set_xlabel("x (um)")
        ax.set_ylabel("c (M)")
        ax.set_title("Full domain")
        ax.legend(fontsize=7)

        ax2 = axes[1]
        if mode == "charge":
            msk = x_um <= L_A * 1e6 + 2
            ax2.plot(x_um[msk], ch[msk],  lw=2, color="steelblue", label="H+")
            ax2.plot(x_um[msk], ch2[msk], lw=2, color="purple",    label="H2")
            ax2.set_xlim(0, L_A * 1e6 + 2)
            ax2.set_title("SLM-H (anode): H+ & H2")
        else:
            msk = x_um >= (L_A + L_B) * 1e6 - 2
            ax2.plot(x_um[msk], ch[msk], lw=2, color="steelblue", label="H+")
            ax2.plot(x_um[msk], cl[msk], lw=2, color="orange",    label="Li+")
            ax2.set_xlim((L_A + L_B) * 1e6 - 2, L * 1e6)
            ax2.set_title("SLM-Li (cathode): H+ & Li+")
        ax2.set_xlabel("x (um)")
        ax2.set_ylabel("c (M)")
        ax2.legend(fontsize=9)

        cyc_str = f"  [{cycle_label}]" if cycle_label else ""
        title = (f"EN_50{cyc_str}  t={tk:.1f}s  {mode}  i={i_app} A/m^2"
                 f"  SOC_Li={SOCLi:.2f}%  SOC_H2={SOCH2:.2f}%")
        fig.suptitle(title, fontsize=11)
        fig.tight_layout()

        fp = os.path.join(frames_dir, f"frame_{k:04d}.png")
        fig.savefig(fp, dpi=100)
        plt.close(fig)
        frames.append(imageio.imread(fp))

    print(f"  Frames generated: {len(frames)}")
    return frames

# =============================================================================
# MAIN SIMULATION
# =============================================================================
def run_simulation(
    mode          = "charge",
    i_app         = 1.0,
    x_max         = 0.001,
    SOC_Li_init   = 1.0,
    max_sim_time  = 2000.0,
    output_dir    = None,
    load_file     = None,
    save_frames   = True,
    verbose       = True,
    cycle_label   = "",
):
    # ── output directory ──────────────────────────────────────────────────
    _script_dir   = os.path.dirname(os.path.abspath(__file__))
    _project_root = (os.path.dirname(_script_dir)
                     if os.path.basename(_script_dir) == "src"
                     else _script_dir)

    if output_dir is None:
        output_dir = os.path.join(_project_root, f"EN_50_{mode}")
    elif not os.path.isabs(output_dir):
        output_dir = os.path.join(_project_root, output_dir)

    frames_dir = os.path.join(output_dir, "frames")
    os.makedirs(output_dir,  exist_ok=True)
    os.makedirs(frames_dir,  exist_ok=True)

    print(f"  output_dir -> {output_dir}")   # confirm path at runtime

    # ── capacities ────────────────────────────────────────────────────────
    Q_Li_max = 0.16 / 0.160 * x_max
    Q_H2_max = Q_Li_max / 2

    # ── Butler-Volmer parameters ──────────────────────────────────────────
    i0_H      = 0.5;  alpha_H   = 0.5;  eta_H_mag  = 0.35
    i0_Li     = 0.5;  alpha_Li  = 0.5;  eta_Li_mag = 0.35
    m_H_ox    = 0.5;  m_H_red   = 0.5
    m_Li_ox   = 0.5;  m_Li_red  = 0.5
    c_ref     = 1000.0

    # ── ohmic resistance ──────────────────────────────────────────────────
    sigma_A = F**2 / (R * T) * 1**2 * 2e-8  * 15.0
    sigma_B = F**2 / (R * T) * (5e-9 * 50 + 8e-9 * 20)
    sigma_C = F**2 / (R * T) * 1**2 * 1.2e-8 * 30.0
    R_ohmic = L_A / sigma_A + L_B / sigma_B + L_C / sigma_C

    # ── numerical limits ──────────────────────────────────────────────────
    c_floor         = 1.0
    c_cap           = 2e4
    cH2_cap         = 100.0
    flux_clip       = 500.0
    dphi_hard_max   = 150.0
    c_floor_H_anode = 5.0
    c_floor_Li_cath = 5.0

    def M(c):
        return 1000.0 * c

    # ── initial conditions ────────────────────────────────────────────────
    if load_file is not None:
        (cH0, cLi0, cBF40, cSO40, cH20,
         Q_Li_remain, Q_H2_stored) = load_end_state(load_file)
        cH0   = np.clip(cH0,   c_floor, c_cap)
        cLi0  = np.clip(cLi0,  c_floor, c_cap)
        cBF40 = np.clip(cBF40, c_floor, c_cap)
        cSO40 = np.clip(cSO40, c_floor, c_cap)
        cH20  = np.clip(cH20,  c_floor, cH2_cap)
    else:
        Q_Li_remain = SOC_Li_init * Q_Li_max
        Q_H2_stored = (0.0 if mode == "charge" else 1.0) * Q_H2_max

        frac   = 1.0 - SOC_Li_init
        cLi_B  = 1e-4 + frac * (0.060987 - 1e-4)

        cH0   = np.full(Nx, c_floor)
        cLi0  = np.full(Nx, c_floor)
        cBF40 = np.full(Nx, c_floor)
        cSO40 = np.full(Nx, c_floor)
        cH20  = np.full(Nx, c_floor)

        cH0[mask_A]   = M(0.015);   cLi0[mask_A]  = M(1e-4)
        cBF40[mask_A] = M(1e-5);    cSO40[mask_A] = M(1e-5);  cH20[mask_A] = M(1e-5)

        cH0[mask_B]   = M(0.049118); cLi0[mask_B]  = M(cLi_B)
        cBF40[mask_B] = M(0.018343); cSO40[mask_B] = M(0.045881); cH20[mask_B] = M(1e-6)

        cH0[mask_C]   = M(1e-4);    cLi0[mask_C]  = M(0.030)
        cBF40[mask_C] = M(1e-5);    cSO40[mask_C] = M(1e-5);  cH20[mask_C] = M(1e-8)

        if mode == "discharge":
            cH20[x <= L_A * 0.20] = M(0.050)

        for arr in [cH0, cLi0, cBF40, cSO40, cH20]:
            arr[:] = gaussian_filter1d(arr, sigma=2)
            arr[:] = np.maximum(arr, c_floor)

    # ── physics helpers ───────────────────────────────────────────────────
    def bv(i0, eta, alpha, a_ox, a_red):
        b = F / (R * T)
        return i0 * (
            a_ox * np.exp(np.clip( alpha       * b * eta, -50, 50)) -
            a_red* np.exp(np.clip(-(1 - alpha) * b * eta, -50, 50))
        )

    def get_currents(cH_l, cH2_l, cLi_r, QLi, QH2):
        cH_l  = max(float(cH_l),  c_floor)
        cLi_r = max(float(cLi_r), c_floor)
        xf  = np.clip(QLi / Q_Li_max, 0, 1)
        hf  = np.clip(QH2 / Q_H2_max, 0, 1)
        aLr = max(xf,       1e-8) ** m_Li_red
        aLo = max(1 - xf,   1e-8) ** m_Li_ox
        aHo = max(hf,       1e-8) ** m_H_ox
        aHr = max(cH_l / c_ref, 1e-8) ** m_H_red

        if mode == "charge":
            iH  = min(i_app, max(0.0, -bv(i0_H,  -eta_H_mag,  alpha_H,  aHo, aHr)))
            if cH_l <= 3 * c_floor:
                iH = 0.0
            iLi = min(i_app, max(0.0,  bv(i0_Li, +eta_Li_mag, alpha_Li, aLr, aLo)))
            if xf <= 1e-4:
                iLi = 0.0
            ic = -(iH + iLi) / 2
            return iH, iLi, ic, -iH / F, -iLi / F, +iH / (2 * F)
        else:
            iH  = min(i_app, max(0.0,  bv(i0_H,  +eta_H_mag,  alpha_H,  aHo, aHr)))
            if hf <= 1e-4:
                iH = 0.0
            iLi = min(i_app, max(0.0, -bv(i0_Li, -eta_Li_mag, alpha_Li, aLr, aLo)))
            if cLi_r <= 3 * c_floor:
                iLi = 0.0
            ic = +(iH + iLi) / 2
            return iH, iLi, ic, +iH / F, +iLi / F, -iH / (2 * F)

    def compute_voltage(cH_l, cLi_r, Q_Li_rem, Q_H2_stor, mode):
        x_Li  = np.clip(Q_Li_rem  / Q_Li_max, 1e-4, 1 - 1e-4)
        H2_f  = np.clip(Q_H2_stor / Q_H2_max, 1e-4, 1 - 1e-4)
        cH_n  = max(float(cH_l),  c_floor) / c_ref
        E_cat = E0_CATHODE - (R * T / F) * np.log(x_Li / (1 - x_Li))
        E_an  = E0_ANODE   - (R * T / F) * np.log(H2_f ** 0.5 / cH_n)
        OCV   = E_cat - E_an
        if mode == "charge":
            V = OCV + eta_H_mag + eta_Li_mag + i_app * R_ohmic
        else:
            V = OCV - eta_H_mag - eta_Li_mag - i_app * R_ohmic
        return V, OCV, E_cat, E_an

    def dphi(cH, cLi, cBF4, cSO4, ic):
        def fa(a):
            return np.maximum(0.5 * (a[:-1] + a[1:]), c_floor)
        num = (ic / F
               + zH   * DH_f   * (cH[1:]   - cH[:-1])   / dx
               + zLi  * DLi_f  * (cLi[1:]  - cLi[:-1])  / dx
               + zBF4 * DBF4_f * (cBF4[1:] - cBF4[:-1]) / dx
               + zSO4 * DSO4_f * (cSO4[1:] - cSO4[:-1]) / dx)
        den = np.maximum(
            DH_f * fa(cH) + DLi_f * fa(cLi) +
            DBF4_f * fa(cBF4) + 4 * DSO4_f * fa(cSO4), 1e-30)
        raw = -VT * num / den
        return np.nan_to_num(
            dphi_hard_max * np.tanh(raw / dphi_hard_max), nan=0.0)

    def step(c, Df, z, dp, dt, JL, JR):
        c  = np.clip(c, c_floor, c_cap)
        vf = -(z * Df * F / R / T) * dp
        Jm = np.clip(np.where(vf >= 0, c[:-1], c[1:]) * vf, -flux_clip, flux_clip)
        S  = np.zeros(Nx)
        S[0]    = -(Jm[0]) / dx
        S[1:-1] = -(Jm[1:] - Jm[:-1]) / dx
        S[-1]   =  (Jm[-1]) / dx
        r  = dt / (2 * dx**2)
        DL = np.empty(Nx)
        DL[0]    = Df[0]
        DL[1:-1] = Df[:-1] + Df[1:]
        DL[-1]   = Df[-1]
        ab = np.zeros((3, Nx))
        ab[1, :]  = 1 + r * DL
        ab[0, 1:] = -r * Df
        ab[2, :-1]= -r * Df
        rhs = c.copy()
        rhs[0]    += r * Df[0]  * (c[1]  - c[0])
        rhs[1:-1] += r * (Df[:-1] * (c[:-2] - c[1:-1]) -
                          Df[1:]  * (c[1:-1] - c[2:]))
        rhs[-1]   += r * Df[-1] * (c[-2] - c[-1])
        rhs       += dt * S
        rhs[0]    += dt * JL / dx
        rhs[-1]   -= dt * JR / dx
        return np.clip(solve_banded((1, 1), ab, rhs), c_floor, c_cap)

    def step_n(c, Df, dt, JL, JR):
        c  = np.clip(c, c_floor, cH2_cap)
        r  = dt / (2 * dx**2)
        DL = np.empty(Nx)
        DL[0]    = Df[0]
        DL[1:-1] = Df[:-1] + Df[1:]
        DL[-1]   = Df[-1]
        ab = np.zeros((3, Nx))
        ab[1, :]  = 1 + r * DL
        ab[0, 1:] = -r * Df
        ab[2, :-1]= -r * Df
        rhs = c.copy()
        rhs[0]    += r * Df[0]  * (c[1]  - c[0])
        rhs[1:-1] += r * (Df[:-1] * (c[:-2] - c[1:-1]) -
                          Df[1:]  * (c[1:-1] - c[2:]))
        rhs[-1]   += r * Df[-1] * (c[-2] - c[-1])
        rhs[0]    += dt * JL / dx
        rhs[-1]   -= dt * JR / dx
        return np.clip(solve_banded((1, 1), ab, rhs), c_floor, cH2_cap)

    # ── timestep ──────────────────────────────────────────────────────────
    v_max      = np.max(DH_f) * F / (R * T) * dphi_hard_max
    dt         = max(min(0.45 * dx / max(v_max, 1e-20), 0.05), 1e-5)
    save_every = max(1, int(0.5 / dt))

    # ── state ─────────────────────────────────────────────────────────────
    cH   = cH0.copy()
    cLi  = cLi0.copy()
    cBF4 = cBF40.copy()
    cSO4 = cSO40.copy()
    cH2  = cH20.copy()

    saved_states = []
    saved_times  = []
    times  = []; iH_h  = []; iLi_h = []; SLi_h = []; SH2_h = []
    cHL_h  = []; cLiR_h= []; V_h   = []; OCV_h = []
    mol_H  = 0.0; mol_Li = 0.0; mol_charge = 0.0
    step_n_count    = 0
    t               = 0.0
    wall0           = time.time()
    cathode_printed = False
    stop_reason     = "max_sim_time reached"

    if verbose:
        hdr = (f"  {'t(s)':>7}  {'iH':>7}  {'iLi':>7}  {'SOC_Li%':>9}  "
               f"{'SOC_H2%':>9}  {'cH_L':>8}  {'cLi_R':>8}  {'V(V)':>7}  {'wall':>6}")
        print(hdr)
        print("  " + "-" * (len(hdr) - 2))

    # ── time loop ─────────────────────────────────────────────────────────
    while t < max_sim_time:
        iH, iLi, ic, JHl, JLir, JH2l = get_currents(
            cH[0], cH2[0], cLi[-1], Q_Li_remain, Q_H2_stored)
        dp   = dphi(cH, cLi, cBF4, cSO4, ic)
        cH   = step(cH,   DH_f,   zH,   dp, dt, JHl,  0.0)
        cLi  = step(cLi,  DLi_f,  zLi,  dp, dt, 0.0,  JLir)
        cBF4 = step(cBF4, DBF4_f, zBF4, dp, dt, 0.0,  0.0)
        cSO4 = step(cSO4, DSO4_f, zSO4, dp, dt, 0.0,  0.0)
        cH2  = step_n(cH2, DH2_f, dt, JH2l, 0.0)

        if mode == "charge":
            Q_Li_remain -= iLi * dt / F
            Q_H2_stored += iH  * dt / (2 * F)
        else:
            Q_Li_remain += iLi * dt / F
            Q_H2_stored -= iH  * dt / (2 * F)

        Q_Li_remain = np.clip(Q_Li_remain, 0, Q_Li_max)
        Q_H2_stored = np.clip(Q_H2_stored, 0, Q_H2_max)

        t            += dt
        step_n_count += 1
        mol_H        += iH  * dt / F
        mol_Li       += iLi * dt / F
        mol_charge   += abs(ic) * dt / F

        if step_n_count % save_every == 0 or t >= max_sim_time:
            SLi   = Q_Li_remain / Q_Li_max * 100
            SH2   = Q_H2_stored / Q_H2_max * 100
            V_now, OCV_now, _, _ = compute_voltage(
                cH[0], cLi[-1], Q_Li_remain, Q_H2_stored, mode)
            saved_states.append(
                np.hstack([cH, cLi, cBF4, cSO4, cH2,
                           [Q_Li_remain], [Q_H2_stored]]))
            saved_times.append(t)
            times.append(t);    iH_h.append(iH);    iLi_h.append(iLi)
            SLi_h.append(SLi);  SH2_h.append(SH2)
            cHL_h.append(cH[0]  / 1000)
            cLiR_h.append(cLi[-1] / 1000)
            V_h.append(V_now);  OCV_h.append(OCV_now)
            if verbose:
                w = time.time() - wall0
                print(f"  {t:7.1f}  {iH:7.4f}  {iLi:7.4f}  {SLi:9.3f}  "
                      f"{SH2:9.3f}  {cH[0]:8.3f}  {cLi[-1]:8.3f}  "
                      f"{V_now:7.3f}  {w:5.0f}s")
            if np.isnan(cH).any():
                stop_reason = "NaN"
                break

        # stop criteria
        V_now, _, _, _ = compute_voltage(
            cH[0], cLi[-1], Q_Li_remain, Q_H2_stored, mode)

        if mode == "charge":
            if V_now > V_CUTOFF_CHARGE and t > 10:
                stop_reason = f"V_charge > {V_CUTOFF_CHARGE}V (V={V_now:.3f}V)"; break
            if cH[0] < c_floor_H_anode and t > 10:
                stop_reason = "H+ at anode depleted"; break
            if Q_H2_stored >= 0.999 * Q_H2_max and t > 10:
                stop_reason = "H2 storage full"; break
            if Q_Li_remain / Q_Li_max < 1e-4 and not cathode_printed:
                if verbose:
                    print(f"  [INFO] Cathode solid depleted at t={t:.1f}s")
                cathode_printed = True
            if iH < 0.001 and iLi < 0.001 and t > 50:
                stop_reason = "currents zero"; break
        else:
            if V_now < V_CUTOFF_DISCHARGE and t > 10:
                stop_reason = f"V_discharge < {V_CUTOFF_DISCHARGE}V (V={V_now:.3f}V)"; break
            if cLi[-1] < c_floor_Li_cath and t > 10:
                stop_reason = "Li+ at cathode depleted"; break
            if Q_H2_stored <= 0.001 * Q_H2_max and t > 10:
                stop_reason = "H2 storage empty"; break
            if Q_Li_remain >= 0.999 * Q_Li_max and t > 10:
                stop_reason = "cathode solid full"; break
            if iH < 0.001 and iLi < 0.001 and t > 50:
                stop_reason = "currents zero"; break

    save_end_state(output_dir, cH, cLi, cBF4, cSO4, cH2,
                   Q_Li_remain, Q_H2_stored, t)

    # unit conversion: mol/m² -> mAh/cm²
    # F [C/mol] / 3600 [s/hr] / 10000 [cm²/m²] * 1000 [mA/A] = F/36000
    mAh_Li    = mol_Li     * F / 36000
    mAh_H     = mol_H      * F / 36000
    mAh_total = mol_charge * F / 36000

    if verbose:
        print(f"\n  Stop: {stop_reason}")
        print(f"  Final SOC: Li={Q_Li_remain/Q_Li_max*100:.2f}%  "
              f"H2={Q_H2_stored/Q_H2_max*100:.2f}%")
        print(f"  Capacity:  total={mAh_total:.4f}  Li={mAh_Li:.4f}  "
              f"H={mAh_H:.4f}  mAh/cm^2")

    _make_plots(cH, cLi, cBF4, cSO4, cH2,
                Q_Li_remain / Q_Li_max * 100,
                Q_H2_stored / Q_H2_max * 100,
                times, iH_h, iLi_h, SLi_h, SH2_h, cHL_h, cLiR_h,
                mode, t, output_dir,
                V_h=V_h, OCV_h=OCV_h, mAh_total=mAh_total,
                i_app=i_app)

    gif_frames = []
    if save_frames and len(saved_states) > 1:
        gif_frames = _make_frames(saved_states, saved_times,
                                  Q_Li_max, Q_H2_max,
                                  mode, i_app, frames_dir,
                                  cycle_label=cycle_label)

    return dict(
        mode=mode, t_end=t, stop_reason=stop_reason,
        mAh_Li=mAh_Li, mAh_H=mAh_H, mAh_total=mAh_total,
        SOC_Li_final=Q_Li_remain / Q_Li_max * 100,
        SOC_H2_final=Q_H2_stored / Q_H2_max * 100,
        output_dir=output_dir,
        times=times, iH_hist=iH_h, iLi_hist=iLi_h,
        SOC_Li_hist=SLi_h, SOC_H2_hist=SH2_h,
        cH_left_hist=cHL_h, cLi_right_hist=cLiR_h,
        V_hist=V_h, OCV_hist=OCV_h,
        Q_Li_max=Q_Li_max, Q_H2_max=Q_H2_max,
        gif_frames=gif_frames,
    )

# =============================================================================
# PLOT HELPER
# =============================================================================
def _make_plots(cH, cLi, cBF4, cSO4, cH2, SOC_Li, SOC_H2,
                times, iH_h, iLi_h, SLi_h, SH2_h, cHL_h, cLiR_h,
                mode, t, output_dir, V_h=None, OCV_h=None, mAh_total=0.0,
                i_app=1.0):
    tag = f"{mode}_t{t:.0f}s"

    # concentration profiles
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(x_um, cH   / 1000, lw=2,   label="H+")
    ax.plot(x_um, cLi  / 1000, lw=2,   label="Li+")
    ax.plot(x_um, cBF4 / 1000, lw=1.5, label="BF4-")
    ax.plot(x_um, cSO4 / 1000, lw=1.5, label="SO4^2-")
    ax.plot(x_um, cH2  / 1000, lw=1.5, label="H2")
    ax.plot(x_um, cfix_H  / 1000, "--", lw=1, color="gray",
            label="SO3_fix (SLM-H)")
    ax.plot(x_um, cfix_Li / 1000, "--", lw=1, color="saddlebrown",
            label="SO3_fix (SLM-Li)")
    ax.axvline(L_A * 1e6,          ls=":", lw=1.5, color="k")
    ax.axvline((L_A + L_B) * 1e6, ls=":", lw=1.5, color="k")
    ax.set_xlabel("x (um)")
    ax.set_ylabel("c (M)")
    ax.set_title(f"EN_50  t={t:.0f}s  {mode}  "
                 f"SOC_Li={SOC_Li:.2f}%  SOC_H2={SOC_H2:.2f}%")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, f"profiles_{tag}.png"), dpi=300)
    plt.close(fig)

    # current & SOC
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    axes[0].plot(times, iH_h,  lw=2, label="i_H (anode)")
    axes[0].plot(times, iLi_h, lw=2, label="i_Li (cathode)")
    axes[0].set_ylabel("Current (A/m^2)")
    axes[0].legend()
    axes[1].plot(times, SLi_h, lw=2, label="SOC_Li %")
    axes[1].plot(times, SH2_h, lw=2, label="SOC_H2 %")
    axes[1].set_xlabel("t (s)")
    axes[1].set_ylabel("SOC (%)")
    axes[1].legend()
    fig.suptitle(f"EN_50  {mode}")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, f"SOC_{tag}.png"), dpi=300)
    plt.close(fig)

    # face concentrations
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(times, [c * 1000 for c in cHL_h],  lw=2, color="steelblue")
    axes[0].set_xlabel("t (s)")
    axes[0].set_ylabel("cH at x=0 (mM)")
    axes[0].set_title("H+ at anode face")
    axes[1].plot(times, [c * 1000 for c in cLiR_h], lw=2, color="orange")
    axes[1].set_xlabel("t (s)")
    axes[1].set_ylabel("cLi at x=L (mM)")
    axes[1].set_title("Li+ at cathode face")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, f"face_conc_{tag}.png"), dpi=300)
    plt.close(fig)

    # V-Q curve
    if V_h is not None and len(V_h) > 1:
        Q_cum = [i_app * tt / 3600 / 10 for tt in times]
        fig, ax = plt.subplots(figsize=(9, 5))
        color = "steelblue" if mode == "charge" else "orange"
        ax.plot(Q_cum, V_h,   lw=2,        color=color, label=f"{mode} V(t)")
        ax.plot(Q_cum, OCV_h, lw=1.5, ls="--", color="gray", label="OCV (Nernst)")
        ax.axhline(V_CUTOFF_CHARGE,    ls=":", color="red",  lw=1,
                   label=f"V_cutoff_charge={V_CUTOFF_CHARGE}V")
        ax.axhline(V_CUTOFF_DISCHARGE, ls=":", color="blue", lw=1,
                   label=f"V_cutoff_discharge={V_CUTOFF_DISCHARGE}V")
        ax.set_xlabel("Cumulative capacity (mAh/cm²)")
        ax.set_ylabel("Cell voltage (V)")
        ax.set_title(f"EN_50  V-Q curve  {mode}  "
                     f"SOC_Li={SOC_Li:.1f}%  SOC_H2={SOC_H2:.1f}%")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(output_dir, f"VQ_{tag}.png"), dpi=300)
        plt.close(fig)

    print(f"  Plots saved -> {output_dir}/")

# =============================================================================
# STANDALONE ENTRY POINT
# =============================================================================
if __name__ == "__main__":
    result = run_simulation(
        mode         = "charge",
        i_app        = 1.0,
        x_max        = 0.001,
        SOC_Li_init  = 1.0,
        max_sim_time = 2000.0,
        output_dir   = None,
        load_file    = None,
        save_frames  = True,
        verbose      = True,
        cycle_label  = "standalone",
    )
    if result["gif_frames"]:
        gif_path = os.path.join(result["output_dir"], "animation_charge.gif")
        imageio.mimsave(gif_path, result["gif_frames"], duration=0.4)
        print(f"Animation -> {gif_path}")
