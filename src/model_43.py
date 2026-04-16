# model_43.py
# Clean authoritative version combining all fixes from models 24-27.
#
# CHARGE mode:  H+ + e- -> 1/2 H2  (anode, x=0)
#               LixMoS2 -> Li+ + MoS2 + e-  (cathode, x=L)
#
# DISCHARGE mode: 1/2 H2 -> H+ + e-  (anode, x=0)
#                 Li+ + MoS2 + e- -> LixMoS2  (cathode, x=L)
#
# Numerics: IMEX — diffusion implicit (CN tridiagonal), migration explicit (upwind)
# Electric field: electroneutral approximation (EN), tanh-capped at dphi_hard_max
# Solid inventories: Q_Li_remain, Q_H2_stored tracked as scalars [mol/m^2]

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.linalg import solve_banded
import matplotlib.pyplot as plt
import os, time
import imageio.v2 as imageio


# =============================================================================
# STATE SAVE / LOAD  (pass charge end-state to discharge initial condition)
# =============================================================================
import json

def save_end_state(filename, cH, cLi, cBF4, cSO4, cH2,
                   Q_Li_remain, Q_H2_stored, t_end):
    """Save final concentration arrays and solid inventories to .npz + metadata."""
    np.savez(filename,
             cH=cH, cLi=cLi, cBF4=cBF4, cSO4=cSO4, cH2=cH2)
    meta = dict(Q_Li_remain=float(Q_Li_remain),
                Q_H2_stored=float(Q_H2_stored),
                t_end=float(t_end),
                Nx=int(Nx), L=float(L))
    with open(filename + "_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"End state saved → {filename}.npz + {filename}_meta.json")

def load_end_state(filename):
    """Load a previously saved end state. Returns arrays and scalars."""
    data = np.load(filename + ".npz")
    with open(filename + "_meta.json") as f:
        meta = json.load(f)
    print(f"Loaded state from {filename}  (t_end={meta['t_end']:.1f}s)")
    return (data['cH'], data['cLi'], data['cBF4'], data['cSO4'], data['cH2'],
            meta['Q_Li_remain'], meta['Q_H2_stored'])

# To load a charge end-state as discharge initial condition, set:
#   LOAD_STATE_FILE = "EN_43_charge/end_state"   (without extension)
# and set mode = "discharge"
LOAD_STATE_FILE = "EN_43_charge/end_state"   # set to a path string to load, or None to use defaults

# =============================================================================
# USER SETTINGS -- change these
# =============================================================================
mode           = "discharge"      # "charge" or "discharge"
i_app_request  = 1.0           # A/m^2
SOC_Li_init    = 1.0           # starting fill fraction: 1.0=full solid, ready to release Li+
x_max          = 0.001         # max Li stoichiometry in LixMoS2 (x_max=0.001 -> Li0.001MoS2)
                               # This caps total capacity: Q_Li_max = loading/M_MoS2 * x_max
                               # x_max=1.0: full intercalation (260 mAh/g theoretical)
                               # x_max=0.1: limited to Li0.1MoS2 (26 mAh/g, fast cycles)
max_sim_time   = 2000.0        # seconds of SIMULATION TIME -- stops at t=2000s
# =============================================================================

output_dir = f"EN_43_{mode}"
frames_dir = os.path.join(output_dir, "frames")
os.makedirs(output_dir, exist_ok=True)
os.makedirs(frames_dir, exist_ok=True)
print("Output:", os.path.abspath(output_dir))

# ---- Physical constants ----
F  = 96485.3329
R  = 8.314462618
T  = 298.15
VT = R * T / F   # thermal voltage ~0.02569 V

# ---- BV kinetics ----
i0_H       = 0.5;   alpha_H    = 0.5;   eta_H_mag  = 0.35
i0_Li      = 0.5;   alpha_Li   = 0.5;   eta_Li_mag = 0.35
m_H_ox     = 0.5;   m_H_red    = 0.5
m_Li_ox    = 0.5;   m_Li_red   = 0.5
c_ref      = 1000.0             # mol/m^3
c_ref_H2   = 1000.0

# ---- Solid inventories ----
# Cathode: LixMoS2,  loading 16 mg/cm^2,  M_MoS2=160 g/mol
# x_max set in USER SETTINGS above
Q_Li_max   = 0.16 / 0.160 * x_max  # mol/m^2 (scales with x_max)
# Anode: Pd/C H2 storage, 0.5 wt%, loading 16 mg/cm^2
# H2 stoichiometrically matched to Li: Q_H2_max = Q_Li_max/2
# (1 H2 per 2e-, 1 Li+ per 1e- => H2 capacity = Li capacity / 2)
Q_H2_max   = Q_Li_max / 2          # mol/m^2

SOC_H2_init = 0.0 if mode == "charge" else 1.0
Q_Li_remain = SOC_Li_init * Q_Li_max
Q_H2_stored = SOC_H2_init * Q_H2_max

print(f"x_max    = {x_max}  ->  Li{x_max}MoS2 max stoichiometry")
print(f"Q_Li_max = {Q_Li_max:.4f} mol/m^2  ({Q_Li_max*F/3600*10:.2f} mAh/cm^2)")
print(f"Q_H2_max = {Q_H2_max:.4f} mol/m^2")
print(f"SOC start: Li={SOC_Li_init*100:.3f}%  H2={SOC_H2_init*100:.0f}%")
print(f"Est. Li depletion @ {i_app_request} A/m^2: {Q_Li_remain*F/i_app_request:.0f} s\n")

# ---- Geometry ----
L_A = 70e-6;  L_B = 20e-6;  L_C = 20e-6
L   = L_A + L_B + L_C
Nx  = 110
x   = np.linspace(0.0, L, Nx)
dx  = x[1] - x[0]
mask_A = x <= L_A + 1e-15
mask_B = (x > L_A) & (x <= L_A + L_B + 1e-15)
mask_C = x > (L_A + L_B)

# ---- Ion charges ----
zH = +1;  zLi = +1;  zBF4 = -1;  zSO4 = -2

# ---- Numerical parameters ----
c_floor       = 1.0      # mol/m^3 minimum concentration
c_cap         = 2.0e4    # mol/m^3 maximum concentration
cH2_cap       = 100.0    # mol/m^3 hard cap for H2
flux_clip     = 500.0
dphi_hard_max = 150.0    # V/m, tanh soft cap on electric field

def M(c): return 1000.0 * c   # mol/m^3 from mol/L

# ---- Diffusivities (node-centered) ----
DH_n=np.zeros(Nx); DLi_n=np.zeros(Nx); DBF4_n=np.zeros(Nx)
DSO4_n=np.zeros(Nx); DH2_n=np.zeros(Nx)

# SLM-H: proton-selective
DH_n[mask_A]=2e-8;  DLi_n[mask_A]=1e-11; DBF4_n[mask_A]=1e-15
DSO4_n[mask_A]=1e-15; DH2_n[mask_A]=5e-9
# SLM-B: mixed bridge
DH_n[mask_B]=5e-9;  DLi_n[mask_B]=8e-9;  DBF4_n[mask_B]=1e-9
DSO4_n[mask_B]=5e-10; DH2_n[mask_B]=1e-13
# SLM-Li: lithium-selective
DH_n[mask_C]=3e-12; DLi_n[mask_C]=1.2e-8; DBF4_n[mask_C]=1e-15
DSO4_n[mask_C]=1e-15; DH2_n[mask_C]=1e-15

def hm(a, b):
    a = np.maximum(a, 1e-30); b = np.maximum(b, 1e-30)
    return 2*a*b/(a+b)

DH_f   = hm(DH_n[:-1],   DH_n[1:])
DLi_f  = hm(DLi_n[:-1],  DLi_n[1:])
DBF4_f = hm(DBF4_n[:-1], DBF4_n[1:])
DSO4_f = hm(DSO4_n[:-1], DSO4_n[1:])
DH2_f  = hm(DH2_n[:-1],  DH2_n[1:])

# ---- Fixed charges ----
cfix_H  = np.zeros(Nx); cfix_H[mask_A]  = M(0.025)   # SO3- fixed charge in SLM-H (negative)
cfix_Li = np.zeros(Nx); cfix_Li[mask_C] = M(0.030)   # SO3- fixed charge in SLM-Li (negative)
# Both are NEGATIVE fixed charges (sulfonated polymer groups).
# SLM-H SO3- is balanced by H+  (proton selective)
# SLM-Li SO3- is balanced by Li+ (lithium selective)
# In EN formula both are subtracted: rho = cH+cLi-cBF4-2*cSO4 - cfix_H - cfix_Li

# ---- Initial concentrations ----
cH0=np.full(Nx,c_floor); cLi0=np.full(Nx,c_floor)
cBF40=np.full(Nx,c_floor); cSO40=np.full(Nx,c_floor); cH20=np.full(Nx,c_floor)

# SLM-H: Donnan equilibrium -- SO3- fixed charge (25 mM) balanced by H+
# H+ = cfix_H = 25 mM is the Donnan equilibrium value (independent of SOC).
# SOC affects what fraction has been consumed, but we START at equilibrium.
# Li+ is excluded (D=1e-11), BF4-/SO4²- excluded (D=1e-15).
_cH_A_Donnan  = 0.015   # M ~ cfix_H = 25 mM (slightly under, allows room to deplete)
cH0[mask_A]  = M(_cH_A_Donnan)
cLi0[mask_A] = M(1e-4)    # excluded by Donnan (SO3- repels Li+? No -- H+ is preferred)
cBF40[mask_A]= M(1e-5)    # excluded
cSO40[mask_A]= M(1e-5)    # excluded
cH20[mask_A] = M(1e-5)

# SLM-B: scale Li+ with SOC (Li+ in bridge layer tracks solid inventory)
_Li_elec_frac = 1.0 - SOC_Li_init   # 0=charged(no free Li+), 1=discharged(full Li+)
_cLi_B_max  = 0.060987   # M at fully discharged
_cLi_B_min  = 1e-4       # M at fully charged
_cLi_B_init = _cLi_B_min + _Li_elec_frac * (_cLi_B_max - _cLi_B_min)

cH0[mask_B]=M(0.049118); cLi0[mask_B]=M(_cLi_B_init); cBF40[mask_B]=M(0.018343)
cSO40[mask_B]=M(0.045881); cH20[mask_B]=M(1e-6)

# SLM-Li: Donnan equilibrium -- SO3- fixed charge (30 mM) balanced by Li+
# Analogous to SLM-H where SO3- (25 mM) is balanced by H+.
# Li+ concentration here is set by the fixed charge, NOT by bulk SOC.
# BF4- and SO4²- are excluded (D~1e-15), H+ is excluded by Donnan repulsion.
# EN: cLi_C - cfix_Li = 0  =>  cLi_C = cfix_Li = 30 mM
_cLi_C_Donnan = 0.030    # M = cfix_Li value, Donnan equilibrium
_cH_C_Donnan  = 1e-4     # M trace (excluded by Donnan potential, same as Li+ in SLM-H)
cH0[mask_C]  = M(_cH_C_Donnan)
cLi0[mask_C] = M(_cLi_C_Donnan)
cBF40[mask_C]= M(1e-5)   # excluded (D=1e-15), just numerical floor
cSO40[mask_C]= M(1e-5)   # excluded (D=1e-15), just numerical floor
cH20[mask_C] = M(1e-8)

# For discharge: seed dissolved H2 near anode (first 20% of SLM-A)
# This represents H2 produced and stored during a prior charge cycle.
# Without this, the anode has no dissolved H2 to oxidize at t=0.
if mode == "discharge":
    x_20pct = L_A * 0.20
    cH20[x <= x_20pct] = M(0.050)   # 50 mM H2 near anode face

for arr in [cH0, cLi0, cBF40, cSO40, cH20]:
    arr[:] = gaussian_filter1d(arr, sigma=2)
    arr[:] = np.maximum(arr, c_floor)

case_tag = f"{mode}_SOCLi{SOC_Li_init*1000:.0f}e-3_i{i_app_request:.2f}".replace(".","p")

# Capture initial face concentrations for dynamic cutoff thresholds.
# These are set AFTER load_end_state() so they reflect the actual starting state.
# Cutoff triggers when face concentration drops below cutoff_frac of its t=0 value.
cutoff_frac    = 0.02          # 2% of initial -- closer to true depletion
cH_anode_init  = None          # set at start of run (after possible state load)
cLi_cath_init  = None          # set at start of run

# Load end state from a previous run if specified
if LOAD_STATE_FILE is not None:
    cH0, cLi0, cBF40, cSO40, cH20, Q_Li_remain, Q_H2_stored = load_end_state(LOAD_STATE_FILE)
    print(f"Using loaded state as initial condition (mode={mode})")
    case_tag = f"{mode}_from_loaded_state"

# =============================================================================
# PHYSICS FUNCTIONS
# =============================================================================

def face2node(dphi_f):
    """Interpolate face array (Nx-1) to node array (Nx) for plotting."""
    d = np.zeros(Nx)
    d[0] = dphi_f[0]
    d[1:-1] = 0.5*(dphi_f[:-1] + dphi_f[1:])
    d[-1] = dphi_f[-1]
    return d

def bv_raw(i0, eta, alpha, a_ox, a_red):
    """Butler-Volmer with pre-computed activities."""
    beta = F / (R*T)
    return i0 * (a_ox * np.exp(np.clip( alpha*beta*eta,      -50, 50))
               - a_red* np.exp(np.clip(-(1-alpha)*beta*eta,  -50, 50)))

def get_currents(cH_l, cH2_l, cLi_r, Q_Li_rem, Q_H2_stor):
    """
    Compute electrode currents with SOC-dependent solid activities
    and hard gates to prevent phantom currents at depletion.

    Sign convention (charge mode):
      i_cell < 0: ionic current flows LEFT (cations toward anode)
      JH_l  < 0: H+ exits left boundary (consumed at anode)
      JLi_r < 0: Li+ enters domain from right (released from cathode)
      JH2_l > 0: H2 enters domain from left (produced at anode)   [charge]
      JH2_l < 0: H2 exits domain from left  (consumed at anode)   [discharge]
    """
    cH_l  = max(float(cH_l),  c_floor)
    cLi_r = max(float(cLi_r), c_floor)

    x_Li_frac = np.clip(Q_Li_rem  / Q_Li_max, 0.0, 1.0)
    H2_frac   = np.clip(Q_H2_stor / Q_H2_max, 0.0, 1.0)

    a_Li_red = max(x_Li_frac,     1e-8)**m_Li_red   # Li in solid (charge: releases Li)
    a_Li_ox  = max(1-x_Li_frac,   1e-8)**m_Li_ox    # vacancy (discharge: accepts Li)
    a_H2_ox  = max(H2_frac,       1e-8)**m_H_ox     # H2 at anode (discharge: oxidized)
    a_H_red  = max(cH_l/c_ref,    1e-8)**m_H_red    # H+ at anode (charge: reduced)

    if mode == "charge":
        # Anode: H+ + e- -> 1/2 H2  (cathodic, eta < 0)
        i_H  = bv_raw(i0_H,  -eta_H_mag,  alpha_H,  a_ox=a_H2_ox, a_red=a_H_red)
        iH   = min(i_app_request, max(0.0, -i_H))
        if cH_l <= 3.0 * c_floor:   iH = 0.0   # hard gate: no H+ left

        # Cathode: LixMoS2 -> Li+ + MoS2 + e-  (anodic, eta > 0)
        i_Li = bv_raw(i0_Li, +eta_Li_mag, alpha_Li, a_ox=a_Li_red, a_red=a_Li_ox)
        iLi  = min(i_app_request, max(0.0,  i_Li))
        if x_Li_frac <= 1e-4:        iLi = 0.0  # hard gate: solid empty

        i_cell = -(iH + iLi) / 2.0  # negative: cations flow left

    else:  # discharge
        # Anode: 1/2 H2 -> H+ + e-  (anodic, eta > 0)
        i_H  = bv_raw(i0_H,  +eta_H_mag,  alpha_H,  a_ox=a_H2_ox, a_red=a_H_red)
        iH   = min(i_app_request, max(0.0,  i_H))
        if H2_frac <= 1e-4:          iH = 0.0   # hard gate: no H2 left

        # Cathode: Li+ + MoS2 + e- -> LixMoS2  (cathodic, eta < 0)
        i_Li = bv_raw(i0_Li, -eta_Li_mag, alpha_Li, a_ox=a_Li_red, a_red=a_Li_ox)
        iLi  = min(i_app_request, max(0.0, -i_Li))
        if cLi_r <= 3.0 * c_floor:  iLi = 0.0  # hard gate: no Li+ in electrolyte

        i_cell = +(iH + iLi) / 2.0  # positive: cations flow right

    # Boundary fluxes — sign convention:
    #   JL_bc > 0: flux ENTERS domain from left  (increases c[0])
    #   JR_bc < 0: flux ENTERS domain from right (increases c[-1])
    #   JR_bc > 0: flux EXITS  domain to right   (decreases c[-1])
    #
    # CHARGE:
    #   Anode:   H+ consumed at x=0  → exits left  → JH_l  = -iH/F  < 0
    #   Cathode: Li+ released at x=L → enters from right → JLi_r = -iLi/F < 0
    #   Anode:   H2 produced  at x=0 → enters domain   → JH2_l = +iH/(2F) > 0
    #
    # DISCHARGE:
    #   Anode:   H2 consumed at x=0, H+ produced → JH_l  = +iH/F  > 0 (H+ enters)
    #   Cathode: Li+ consumed at x=L → exits right → JLi_r = +iLi/F > 0
    #   Anode:   H2 consumed at x=0 → exits left  → JH2_l = -iH/(2F) < 0
    if mode == "charge":
        JH_l  = -iH  / F       # H+ exits left (consumed)
        JLi_r = -iLi / F       # Li+ enters from right (released from solid)
        JH2_l = +iH  / (2*F)   # H2 enters domain (produced)
    else:
        JH_l  = +iH  / F       # H+ enters domain from left (produced at anode)
        JLi_r = +iLi / F       # Li+ exits right (consumed into cathode solid)
        JH2_l = -iH  / (2*F)   # H2 exits left (consumed at anode)
    return iH, iLi, i_cell, JH_l, JLi_r, JH2_l

def compute_dphi(cH, cLi, cBF4, cSO4, i_cell):
    """
    EN electric field at faces from current continuity + electroneutrality.
    Result is tanh-capped at dphi_hard_max for numerical stability.
    """
    cHf   = np.maximum(0.5*(cH[:-1]   + cH[1:]),   c_floor)
    cLif  = np.maximum(0.5*(cLi[:-1]  + cLi[1:]),  c_floor)
    cBF4f = np.maximum(0.5*(cBF4[:-1] + cBF4[1:]), c_floor)
    cSO4f = np.maximum(0.5*(cSO4[:-1] + cSO4[1:]), c_floor)

    num = (i_cell/F
           + zH  *DH_f  *(cH[1:]   - cH[:-1]  )/dx
           + zLi *DLi_f *(cLi[1:]  - cLi[:-1] )/dx
           + zBF4*DBF4_f*(cBF4[1:] - cBF4[:-1])/dx
           + zSO4*DSO4_f*(cSO4[1:] - cSO4[:-1])/dx)

    den = np.maximum(
        DH_f*cHf + DLi_f*cLif + DBF4_f*cBF4f + 4.0*DSO4_f*cSO4f,
        1e-30)

    raw = -VT * num / den
    return np.nan_to_num(dphi_hard_max * np.tanh(raw / dphi_hard_max), nan=0.0)

def imex_step(c_old, D_f, z, dphi_f, dt, JL_bc, JR_bc):
    """
    IMEX timestep for a charged species:
      - Migration: explicit upwind (stable under CFL)
      - Diffusion: implicit Crank-Nicolson (unconditionally stable)
    JL_bc: flux at left face  [mol/m^2/s], positive = enters domain
    JR_bc: flux at right face [mol/m^2/s], negative = enters domain from right
           (applied as rhs[-1] -= dt*JR_bc/dx, so negative JR_bc increases c[-1])
    """
    c = np.clip(c_old, c_floor, c_cap)

    # Upwind migration
    v_f  = -(z * D_f * F/R/T) * dphi_f          # advection velocity [m/s]
    c_up = np.where(v_f >= 0, c[:-1], c[1:])    # upwind concentration
    J_m  = np.clip(v_f * c_up, -flux_clip, flux_clip)

    # Migration divergence (explicit source)
    S = np.zeros(Nx)
    S[0]    = -(J_m[0]) / dx
    S[1:-1] = -(J_m[1:] - J_m[:-1]) / dx
    S[-1]   =  (J_m[-1]) / dx

    # CN diffusion matrix (banded: [super, main, sub])
    r  = dt / (2.0 * dx**2)
    DL = np.empty(Nx)
    DL[0] = D_f[0];  DL[1:-1] = D_f[:-1] + D_f[1:];  DL[-1] = D_f[-1]
    ab = np.zeros((3, Nx))
    ab[1, :]   = 1.0 + r * DL
    ab[0, 1:]  = -r * D_f
    ab[2, :-1] = -r * D_f

    # RHS: explicit half of diffusion
    rhs = c.copy()
    rhs[0]    += r * D_f[0]  * (c[1]  - c[0])
    rhs[1:-1] += r * (D_f[:-1]*(c[:-2] - c[1:-1]) - D_f[1:]*(c[1:-1] - c[2:]))
    rhs[-1]   += r * D_f[-1] * (c[-2] - c[-1])

    rhs += dt * S               # migration source
    rhs[0]  += dt * JL_bc / dx  # left BC
    rhs[-1] -= dt * JR_bc / dx  # right BC

    return np.clip(solve_banded((1,1), ab, rhs), c_floor, c_cap)

def imex_neutral(c_old, D_f, dt, JL_bc, JR_bc):
    """CN diffusion only for neutral H2 (no migration term)."""
    c = np.clip(c_old, c_floor, cH2_cap)
    r  = dt / (2.0 * dx**2)
    DL = np.empty(Nx)
    DL[0] = D_f[0];  DL[1:-1] = D_f[:-1] + D_f[1:];  DL[-1] = D_f[-1]
    ab = np.zeros((3, Nx))
    ab[1, :]   = 1.0 + r * DL
    ab[0, 1:]  = -r * D_f
    ab[2, :-1] = -r * D_f
    rhs = c.copy()
    rhs[0]    += r * D_f[0]  * (c[1]  - c[0])
    rhs[1:-1] += r * (D_f[:-1]*(c[:-2] - c[1:-1]) - D_f[1:]*(c[1:-1] - c[2:]))
    rhs[-1]   += r * D_f[-1] * (c[-2] - c[-1])
    rhs[0]  += dt * JL_bc / dx
    rhs[-1] -= dt * JR_bc / dx
    return np.clip(solve_banded((1,1), ab, rhs), c_floor, cH2_cap)

# =============================================================================
# TIMESTEP SIZE
# =============================================================================
v_max   = np.max(DH_f) * F/(R*T) * dphi_hard_max
dt_cfl  = 0.45 * dx / max(v_max, 1e-20)
dt      = max(min(dt_cfl, 0.05), 1e-5)
print(f"dt = {dt:.5f} s  (CFL limited by migration)")

# =============================================================================
# MAIN LOOP
# =============================================================================
save_every = max(1, int(0.5 / dt))   # save every ~0.5 s of sim time

cH   = cH0.copy();   cLi  = cLi0.copy()
cBF4 = cBF40.copy(); cSO4 = cSO40.copy(); cH2 = cH20.copy()

saved_states=[]; saved_times=[]
times=[]; iH_hist=[]; iLi_hist=[]
SOC_Li_hist=[]; SOC_H2_hist=[]
cH_left_hist=[]; cLi_right_hist=[]
mol_H=0.0; mol_Li=0.0; step=0; t=0.0
wall_start = time.time()

print(f"\nmode={mode}  i_app={i_app_request} A/m²  Nx={Nx}  dx={dx*1e6:.2f}μm  dt={dt:.5f}s")
hdr = (f"{'t(s)':>8}  {'iH':>7}  {'iLi':>7}  {'SOC_Li%':>9}  {'SOC_H2%':>9}  "
       f"{'cH_L(mM)':>10}  {'cLi_R(mM)':>11}  {'EN_res':>10}  {'wall':>6}")
print(hdr); print("-"*len(hdr))

cathode_printed = False

# Record initial face concentrations (after load, before first step)
cH_anode_init = max(cH0[0],   c_floor)   # H+ at anode face at t=0
cLi_cath_init = max(cLi0[-1], c_floor)   # Li+ at cathode face at t=0
print(f"Initial face concentrations:")
print(f"  cH  at anode  (x=0):  {cH_anode_init/1000:.4f} M")
print(f"  cLi at cathode (x=L): {cLi_cath_init/1000:.4f} M")
print(f"  Cutoff at {cutoff_frac*100:.0f}% of initial:")
print(f"    cH  cutoff: {cH_anode_init*cutoff_frac/1000:.5f} M")
print(f"    cLi cutoff: {cLi_cath_init*cutoff_frac/1000:.5f} M\n")

while t < max_sim_time:

    # ── Physics ────────────────────────────────────────────────────────────
    iH, iLi, i_cell, JH_l, JLi_r, JH2_l = get_currents(
        cH[0], cH2[0], cLi[-1], Q_Li_remain, Q_H2_stored)

    dphi = compute_dphi(cH, cLi, cBF4, cSO4, i_cell)

    cH   = imex_step(cH,   DH_f,   zH,   dphi, dt, JH_l,  0.0   )
    cLi  = imex_step(cLi,  DLi_f,  zLi,  dphi, dt, 0.0,   JLi_r )
    cBF4 = imex_step(cBF4, DBF4_f, zBF4, dphi, dt, 0.0,   0.0   )
    cSO4 = imex_step(cSO4, DSO4_f, zSO4, dphi, dt, 0.0,   0.0   )
    cH2  = imex_neutral(cH2, DH2_f, dt, JH2_l, 0.0)

    # ── Update solid inventories ───────────────────────────────────────────
    if mode == "charge":
        Q_Li_remain -= iLi * dt / F        # cathode loses Li to electrolyte
        Q_H2_stored += iH  * dt / (2*F)   # anode gains H2
    else:
        Q_Li_remain += iLi * dt / F        # cathode gains Li from electrolyte
        Q_H2_stored -= iH  * dt / (2*F)   # anode loses H2
    Q_Li_remain = np.clip(Q_Li_remain, 0.0, Q_Li_max)
    Q_H2_stored = np.clip(Q_H2_stored, 0.0, Q_H2_max)

    t += dt;  step += 1
    mol_H  += iH  * dt / F
    mol_Li += iLi * dt / F

    # ── Save & print ───────────────────────────────────────────────────────
    if step % save_every == 0 or t >= max_sim_time:
        SOC_Li = Q_Li_remain / Q_Li_max * 100
        SOC_H2 = Q_H2_stored / Q_H2_max * 100
        rho    = cH + cLi - cBF4 - 2*cSO4 - cfix_H - cfix_Li
        EN_res = np.mean(np.abs(rho))
        w      = time.time() - wall_start

        saved_states.append(np.hstack([cH, cLi, cBF4, cSO4, cH2,
                                        [Q_Li_remain], [Q_H2_stored]]))
        saved_times.append(t)
        times.append(t);         iH_hist.append(iH);      iLi_hist.append(iLi)
        SOC_Li_hist.append(SOC_Li); SOC_H2_hist.append(SOC_H2)
        cH_left_hist.append(cH[0]/1000)
        cLi_right_hist.append(cLi[-1]/1000)

        print(f"{t:8.1f}  {iH:7.4f}  {iLi:7.4f}  {SOC_Li:9.3f}  {SOC_H2:9.3f}  "
              f"{cH[0]:10.3f}  {cLi[-1]:11.3f}  {EN_res:10.3e}  {w:5.0f}s")

        if np.isnan(cH).any():
            print("NaN detected — stopping"); break

    # ── Stop conditions ────────────────────────────────────────────────────
    # PRIMARY stops: electrode face concentrations (equivalent to voltage cutoff)
    # These mimic real galvanostatic experiment cutoff conditions.
    # SECONDARY: solid SOC warnings (informational only, don't stop the run)

    if mode == "charge":
        # PRIMARY: H+ at anode face depleted (anode starved -> voltage would spike)
        if cH[0] <= cutoff_frac * cH_anode_init and t > 10:
            print(f"\n[CUTOFF] H+ at anode < {cutoff_frac*100:.0f}% of initial ({cH[0]/1000:.4f} M) at t={t:.1f}s")
            print(f"         Equivalent to upper voltage cutoff in real experiment"); break
        # PRIMARY: H2 storage full (can't store more H2 physically)
        if Q_H2_stored >= 0.999 * Q_H2_max and t > 10:
            print(f"\n[CUTOFF] H2 storage full at t={t:.1f}s"); break
        # SECONDARY: solid Li exhausted (informational)
        if Q_Li_remain / Q_Li_max < 1e-4 and not cathode_printed:
            print(f"\n[INFO] Cathode solid fully depleted at t={t:.1f}s "
                  f"(electrolyte H+ still drives reaction)")
            cathode_printed = True
        # SAFETY: both currents dead
        if iH < 0.001 and iLi < 0.001 and t > 50:
            print(f"\n[SAFETY] Both currents ~ 0 at t={t:.1f}s"); break

    else:  # discharge
        # PRIMARY: Li+ at cathode face depleted (cathode starved -> voltage would drop)
        if cLi[-1] <= cutoff_frac * cLi_cath_init and t > 10:
            print(f"\n[CUTOFF] Li+ at cathode < {cutoff_frac*100:.0f}% of initial ({cLi[-1]/1000:.4f} M) at t={t:.1f}s")
            print(f"         Equivalent to lower voltage cutoff in real experiment"); break
        # PRIMARY: H+ at anode face depleted (anode starved in discharge)
        if cH[0] >= (1.0 - cutoff_frac) * cH_anode_init and t > 10:
            print(f"\n[CUTOFF] H+ at anode recovered to {(1-cutoff_frac)*100:.0f}% of initial at t={t:.1f}s"); break
        # PRIMARY: H2 storage empty (no fuel left at anode)
        if Q_H2_stored <= 0.001 * Q_H2_max and t > 10:
            print(f"\n[CUTOFF] H2 storage empty at t={t:.1f}s"); break
        # SAFETY: both currents dead
        if iH < 0.001 and iLi < 0.001 and t > 50:
            print(f"\n[SAFETY] Both currents ~ 0 at t={t:.1f}s"); break

# =============================================================================
# POST-PROCESSING
# =============================================================================
rho_net  = cH + cLi - cBF4 - 2*cSO4 - cfix_H - cfix_Li
_, _, icf, *_ = get_currents(cH[0], cH2[0], cLi[-1], Q_Li_remain, Q_H2_stored)
dphi_fin  = compute_dphi(cH, cLi, cBF4, cSO4, icf)
dphi_node = face2node(dphi_fin)
phi_fin   = np.zeros(Nx)
for k in range(Nx-1):
    phi_fin[k+1] = phi_fin[k] + dphi_fin[k] * dx

print(f"\nFinal SOC: Li={Q_Li_remain/Q_Li_max*100:.3f}%  H2={Q_H2_stored/Q_H2_max*100:.2f}%")
# Auto-save end state so discharge can load it
save_end_state(f"{output_dir}/end_state",
               cH, cLi, cBF4, cSO4, cH2, Q_Li_remain, Q_H2_stored, t)
print(f"Charge passed: Li={mol_Li*F/3600*10:.4f} mAh/cm²   H={mol_H*F/3600*10:.4f} mAh/cm²")

x_um = x * 1e6

# ── Concentration profiles ────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9,5))
ax.plot(x_um, cH/1000,   lw=2,   label="H+")
ax.plot(x_um, cLi/1000,  lw=2,   label="Li+")
ax.plot(x_um, cBF4/1000, lw=1.5, label="BF4-")
ax.plot(x_um, cSO4/1000, lw=1.5, label="SO4²-")
ax.plot(x_um, cH2/1000,  lw=1.5, label="H2")
ax.plot(x_um, cfix_H/1000,  "--", lw=1, color="gray",        label="SO3_fix-")
ax.plot(x_um, cfix_Li/1000, "--", lw=1, color="saddlebrown", label="SO3_fix- (SLM-Li)")
ax.axvline(L_A*1e6,        ls=":", lw=1.5, color="k")
ax.axvline((L_A+L_B)*1e6, ls=":", lw=1.5, color="k")
ax.set_xlabel("x (μm)"); ax.set_ylabel("c (M)")
ax.set_title(f"EN_43  t={t:.0f}s  {mode}  i={i_app_request}A/m²\n"
             f"SOC_Li={Q_Li_remain/Q_Li_max*100:.3f}%  SOC_H2={Q_H2_stored/Q_H2_max*100:.2f}%")
ax.legend(fontsize=8); fig.tight_layout()
fig.savefig(f"{output_dir}/profiles_{case_tag}.png", dpi=300); plt.close(fig)

# ── Currents + SOC ────────────────────────────────────────────────────────
fig, axes = plt.subplots(2,1, figsize=(9,7), sharex=True)
axes[0].plot(times, iH_hist,  lw=2, label="i_H (anode)")
axes[0].plot(times, iLi_hist, lw=2, label="i_Li (cathode)")
axes[0].axhline(i_app_request, ls="--", color="k", lw=1, label="i_app")
axes[0].set_ylabel("Current (A/m²)"); axes[0].legend()
axes[0].set_title("Electrode currents and SOC")
axes[1].plot(times, SOC_Li_hist, lw=2, label="SOC_Li cathode %")
axes[1].plot(times, SOC_H2_hist, lw=2, label="SOC_H2 anode %")
axes[1].set_xlabel("t (s)"); axes[1].set_ylabel("SOC (%)"); axes[1].legend()
fig.tight_layout(); fig.savefig(f"{output_dir}/SOC_{case_tag}.png", dpi=300); plt.close(fig)

# ── Anode face concentrations vs time ────────────────────────────────────
fig, axes = plt.subplots(1,2, figsize=(12,4))
axes[0].plot(times, [c*1000 for c in cH_left_hist],  lw=2, color="steelblue", label="cH at x=0")
axes[0].axhline(0.05*15, ls="--", color="red", lw=1, label="5% threshold (0.75 mM)")
axes[0].set_xlabel("t (s)"); axes[0].set_ylabel("cH (mM)"); axes[0].legend()
axes[0].set_title("H+ at anode face vs time")
axes[1].plot(times, [c*1000 for c in cLi_right_hist], lw=2, color="orange", label="cLi at x=L")
axes[1].axhline(0.05*20, ls="--", color="red", lw=1, label="5% threshold (1.0 mM)")
axes[1].set_xlabel("t (s)"); axes[1].set_ylabel("cLi (mM)"); axes[1].legend()
axes[1].set_title("Li+ at cathode face vs time")
fig.tight_layout(); fig.savefig(f"{output_dir}/face_conc_{case_tag}.png", dpi=300); plt.close(fig)

# ── Electrolyte potential ─────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9,4))
ax.plot(x_um, phi_fin*1000)
ax.axvline(L_A*1e6, ls=":", lw=1.5, color="k")
ax.axvline((L_A+L_B)*1e6, ls=":", lw=1.5, color="k")
ax.set_xlabel("x (μm)"); ax.set_ylabel("φ (mV)")
ax.set_title("Electrolyte potential (final)")
fig.tight_layout(); fig.savefig(f"{output_dir}/potential_{case_tag}.png", dpi=300); plt.close(fig)

# ── EN residual ───────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9,4))
ax.semilogy(x_um, np.abs(rho_net)+0.01)
ax.axvline(L_A*1e6, ls=":", lw=1.5, color="k")
ax.axvline((L_A+L_B)*1e6, ls=":", lw=1.5, color="k")
ax.set_xlabel("x (μm)"); ax.set_ylabel("|ρ_net| (mol/m³)")
ax.set_title("Electroneutrality residual (final)")
fig.tight_layout(); fig.savefig(f"{output_dir}/rho_net_{case_tag}.png", dpi=300); plt.close(fig)

print(f"Static plots saved to {output_dir}/")

# =============================================================================
# ANIMATION
# =============================================================================
if len(saved_states) > 1:
    # y-scale from data (exclude H2)
    ymax = 0.0
    for s in saved_states:
        for blk in [0,1,2,3]:
            ymax = max(ymax, np.max(s[blk*Nx:(blk+1)*Nx])/1000)
    ymax = min(ymax * 1.15, 0.5)

    # Subsample to ~200 frames max
    n_saved = len(saved_states)
    stride  = max(1, n_saved // 200)
    print(f"Animation: {n_saved} states → stride {stride} → {n_saved//stride} frames")

    gif_frames = []
    for k, (tk, s) in enumerate(zip(saved_times[::stride], saved_states[::stride])):
        ch  = s[0*Nx:1*Nx]/1000;  cl  = s[1*Nx:2*Nx]/1000
        cb  = s[2*Nx:3*Nx]/1000;  cs  = s[3*Nx:4*Nx]/1000
        ch2 = s[4*Nx:5*Nx]/1000
        QLi = s[5*Nx];  QH2 = s[5*Nx+1]
        SOCLi = QLi/Q_Li_max*100;  SOCH2 = QH2/Q_H2_max*100

        fig, axes = plt.subplots(1,2, figsize=(14,5))

        # Left: full domain
        ax = axes[0]
        ax.plot(x_um, ch,  lw=1.5, label="H+")
        ax.plot(x_um, cl,  lw=1.5, label="Li+")
        ax.plot(x_um, cb,  lw=1,   label="BF4-")
        ax.plot(x_um, cs,  lw=1,   label="SO4²-")
        ax.plot(x_um, ch2, lw=1,   label="H2")
        ax.plot(x_um, cfix_H/1000,  "--", lw=0.8, color="gray")
        ax.plot(x_um, cfix_Li/1000, "--", lw=0.8, color="saddlebrown")  # SO3- in SLM-Li
        ax.axvline(L_A*1e6,        ls=":", lw=1, color="k")
        ax.axvline((L_A+L_B)*1e6, ls=":", lw=1, color="k")
        ax.set_xlim(0, L*1e6);  ax.set_ylim(0, ymax)
        ax.set_xlabel("x (μm)");  ax.set_ylabel("c (M)")
        ax.set_title("Full domain");  ax.legend(fontsize=7)

        # Right: mode-specific zoom
        ax2 = axes[1]
        if mode == "charge":
            # SLM-A zoom: H+ depleting, H2 building
            msk = x_um <= L_A*1e6 + 2
            ax2.plot(x_um[msk], ch[msk],  lw=2, color="steelblue", label="H+")
            ax2.plot(x_um[msk], ch2[msk], lw=2, color="purple",    label="H2")
            ax2.set_xlim(0, L_A*1e6+2)
            ax2.set_title("SLM-A: H+ depletion & H2 buildup")
        else:
            # SLM-Li zoom: Li+ depleting into cathode
            msk = x_um >= (L_A + L_B)*1e6 - 2
            ax2.plot(x_um[msk], cl[msk],  lw=2, color="orange",    label="Li+")
            ax2.plot(x_um[msk], ch[msk],  lw=2, color="steelblue", label="H+")
            ax2.plot(x_um[msk], ch2[msk], lw=2, color="purple",    label="H2 (consumed)")
            ax2.set_xlim((L_A+L_B)*1e6-2, L*1e6)
            ax2.set_title("SLM-Li: Li+ depletion into cathode")
        ax2.set_xlabel("x (μm)");  ax2.set_ylabel("c (M)")
        ax2.legend(fontsize=9)

        fig.suptitle(f"EN_43  t={tk:.1f}s  {mode}  i={i_app_request}A/m²  "
                     f"SOC_Li={SOCLi:.3f}%  SOC_H2={SOCH2:.2f}%", fontsize=11)
        fig.tight_layout()

        fp = os.path.join(frames_dir, f"frame_{k:04d}.png")
        fig.savefig(fp, dpi=100);  plt.close(fig)
        gif_frames.append(imageio.imread(fp))

    gif_path = os.path.join(output_dir, f"animation_{case_tag}.gif")
    imageio.mimsave(gif_path, gif_frames, duration=0.4)
    print(f"Animation → {gif_path}")

print("\nDone.")