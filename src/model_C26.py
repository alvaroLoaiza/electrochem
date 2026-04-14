# Scaled PNP — stabilized with Scharfetter-Gummel upwinding + adaptive gamma ramp
#
# Key changes vs previous version:
#   1. Scharfetter-Gummel (SG) flux for charged species — eliminates central-difference
#      instability at high migration (high Péclet). This is THE standard fix for PNP.
#   2. Adaptive gamma ramp: gamma increases only when the solver succeeds AND
#      max|rho*| is decreasing or stable. Falls back if solver fails.
#   3. Neumann BC on phi* at right boundary (dφ/dx = 0) rather than Dirichlet,
#      to avoid imposing a zero-field condition that fights the applied current.
#   4. Debye-length check printed at startup so you know how resolved the mesh is.
#   5. Tighter Radau tolerances when gamma > 0.5.

import numpy as np
from scipy.integrate import solve_ivp
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import diags, lil_matrix
from scipy.sparse.linalg import spsolve
import matplotlib.pyplot as plt
import os
import imageio.v2 as imageio

# ---------- output directory ----------
output_dir = "PNP_SG_gamma_ramp_C"
frames_dir = os.path.join(output_dir, "frames")
os.makedirs(output_dir, exist_ok=True)
os.makedirs(frames_dir, exist_ok=True)
print("Saving results to:", os.path.abspath(output_dir))

# ---------- physical constants ----------
F    = 96485.3329
R    = 8.314462618
T    = 298.15
Vth  = R * T / F
eps0 = 8.854187817e-12

# ---------- operating mode ----------
mode          = "charge"
i_app_request = 0.05   # A/m^2

# ---------- Butler-Volmer parameters ----------
i0_H       = 0.05;  alpha_a_H  = 0.5;  alpha_c_H  = 0.5;  eta_H_mag  = 0.20
i0_Li      = 0.05;  alpha_a_Li = 0.5;  alpha_c_Li = 0.5;  eta_Li_mag = 0.20
m_H_red    = 1.0;   m_H_ox     = 0.5
m_Li_red   = 1.0;   m_Li_ox    = 1.0
c_ref_m3   = 1000.0;  c_ref_H2_m3 = 1000.0
a_solid_red = 1.0;  a_solid_ox  = 1.0

# ---------- geometry ----------
L_A = 70e-6;  L_B = 20e-6;  L_C = 20e-6
L_total = L_A + L_B + L_C
Nx = 120
x  = np.linspace(0.0, L_total, Nx)
dx = x[1] - x[0]

mask_A = x <= L_A + 1e-15
mask_B = (x > L_A) & (x <= L_A + L_B + 1e-15)
mask_C = x > (L_A + L_B)

# ---------- charges ----------
zH = +1;  zLi = +1;  zBF4 = -1;  zSO4 = -2;  zH2 = 0

def M_to_molm3(c_M): return 1000.0 * c_M

# ---------- numerical guards ----------
c_floor_dim = 1.0;    c_cap_dim   = 2.0e4
c_floor     = c_floor_dim / c_ref_m3
c_cap       = c_cap_dim   / c_ref_m3
phi_star_clip   = 80.0
dphi_star_clip  = 1e4
flux_clip       = 500.0
rhs_clip        = 5e4
rho_star_clip   = 10.0

# ---------- material properties ----------
DH_node_dim   = np.zeros(Nx);  DLi_node_dim  = np.zeros(Nx)
DBF4_node_dim = np.zeros(Nx);  DSO4_node_dim = np.zeros(Nx)
DH2_node_dim  = np.zeros(Nx);  eps_r_node    = np.zeros(Nx)

_eps_r_A = 40.0;  _eps_r_B = 80.0;  _eps_r_C = 40.0

DH_node_dim[mask_A]   = 2.0e-8;   DLi_node_dim[mask_A]  = 1.0e-11
DBF4_node_dim[mask_A] = 1.0e-15;  DSO4_node_dim[mask_A] = 1.0e-15
DH2_node_dim[mask_A]  = 5.0e-9;   eps_r_node[mask_A]    = _eps_r_A

DH_node_dim[mask_B]   = 5.0e-9;   DLi_node_dim[mask_B]  = 8.0e-9
DBF4_node_dim[mask_B] = 1.0e-9;   DSO4_node_dim[mask_B] = 5.0e-10
DH2_node_dim[mask_B]  = 1.0e-13;  eps_r_node[mask_B]    = _eps_r_B

DH_node_dim[mask_C]   = 3.0e-12;  DLi_node_dim[mask_C]  = 1.2e-8
DBF4_node_dim[mask_C] = 1.0e-15;  DSO4_node_dim[mask_C] = 1.0e-15
DH2_node_dim[mask_C]  = 1.0e-15;  eps_r_node[mask_C]    = _eps_r_C

def harmonic_mean(a, b, floor=1e-30):
    a = np.maximum(a, floor);  b = np.maximum(b, floor)
    return 2.0 * a * b / (a + b)

# ---------- scaling ----------
L_ref  = L_total
D_ref  = max(np.max(DH_node_dim), np.max(DLi_node_dim),
             np.max(DBF4_node_dim), np.max(DSO4_node_dim), np.max(DH2_node_dim))
t_ref  = L_ref**2 / D_ref
eps_ref = eps0 * _eps_r_B
lambda2 = (F**2 * c_ref_m3 * L_ref**2) / (eps_ref * R * T)

x_star  = x / L_ref
dx_star = x_star[1] - x_star[0]

DH_node   = DH_node_dim   / D_ref;  DLi_node  = DLi_node_dim  / D_ref
DBF4_node = DBF4_node_dim / D_ref;  DSO4_node = DSO4_node_dim / D_ref
DH2_node  = DH2_node_dim  / D_ref
eps_rel_node = (eps0 * eps_r_node) / eps_ref

DH_face   = harmonic_mean(DH_node[:-1],   DH_node[1:])
DLi_face  = harmonic_mean(DLi_node[:-1],  DLi_node[1:])
DBF4_face = harmonic_mean(DBF4_node[:-1], DBF4_node[1:])
DSO4_face = harmonic_mean(DSO4_node[:-1], DSO4_node[1:])
DH2_face  = harmonic_mean(DH2_node[:-1],  DH2_node[1:])
eps_face  = harmonic_mean(eps_rel_node[:-1], eps_rel_node[1:])

# ---------- fixed charges ----------
cfix_H_dim  = np.zeros(Nx);  cfix_Li_dim = np.zeros(Nx)
cfix_H_dim[mask_A]  = M_to_molm3(0.025)
cfix_Li_dim[mask_C] = M_to_molm3(0.030)
cfix_H  = cfix_H_dim  / c_ref_m3
cfix_Li = cfix_Li_dim / c_ref_m3

# ---------- Debye length check ----------
# lambda_D = sqrt(eps*RT / (F^2 * c_ref)) in SML-B (worst case)
lambda_D = np.sqrt((eps0 * _eps_r_B * R * T) / (F**2 * c_ref_m3))
print(f"\nDebye length in SML-B: {lambda_D*1e9:.2f} nm  |  mesh spacing dx = {dx*1e9:.1f} nm")
print(f"lambda2 = {lambda2:.3e}  (large → stiff Poisson)\n")

# ---------- initial conditions ----------
cH0_dim   = np.full(Nx, c_floor_dim);  cLi0_dim  = np.full(Nx, c_floor_dim)
cBF40_dim = np.full(Nx, c_floor_dim);  cSO40_dim = np.full(Nx, c_floor_dim)
cH20_dim  = np.full(Nx, c_floor_dim)

cH0_dim[mask_A]   = M_to_molm3(0.015);   cLi0_dim[mask_A]  = M_to_molm3(1e-4)
cBF40_dim[mask_A] = M_to_molm3(1e-5);    cSO40_dim[mask_A] = M_to_molm3(1e-5)
cH20_dim[mask_A]  = M_to_molm3(1e-5)

cH0_dim[mask_B]   = M_to_molm3(0.049118); cLi0_dim[mask_B]  = M_to_molm3(0.060987)
cBF40_dim[mask_B] = M_to_molm3(0.018343); cSO40_dim[mask_B] = M_to_molm3(0.045881)
cH20_dim[mask_B]  = M_to_molm3(1e-6)

cH0_dim[mask_C]   = M_to_molm3(1e-4);    cLi0_dim[mask_C]  = M_to_molm3(0.020)
cBF40_dim[mask_C] = M_to_molm3(1e-5);    cSO40_dim[mask_C] = M_to_molm3(1e-5)
cH20_dim[mask_C]  = M_to_molm3(1e-8)

for arr in [cH0_dim, cLi0_dim, cBF40_dim, cSO40_dim]:
    arr[:] = gaussian_filter1d(arr, sigma=2)
cH20_dim[:] = gaussian_filter1d(cH20_dim, sigma=1)

cH0   = cH0_dim   / c_ref_m3;  cLi0  = cLi0_dim  / c_ref_m3
cBF40 = cBF40_dim / c_ref_m3;  cSO40 = cSO40_dim / c_ref_m3
cH20  = cH20_dim  / c_ref_m3

y0 = np.hstack([cH0, cLi0, cBF40, cSO40, cH20])
case_tag = f"{mode}_Ireq{i_app_request:.4f}".replace('.', 'p')

# ---------- unpack ----------
def unpack_state(y):
    cH   = np.clip(y[0*Nx:1*Nx], c_floor, c_cap)
    cLi  = np.clip(y[1*Nx:2*Nx], c_floor, c_cap)
    cBF4 = np.clip(y[2*Nx:3*Nx], c_floor, c_cap)
    cSO4 = np.clip(y[3*Nx:4*Nx], c_floor, c_cap)
    cH2  = np.clip(y[4*Nx:5*Nx], c_floor, c_cap)
    return cH, cLi, cBF4, cSO4, cH2

# ---------- Butler-Volmer ----------
def butler_volmer_current(i0, eta, alpha_a, alpha_c, a_ox=1.0, a_red=1.0):
    beta = F / (R * T)
    return i0 * (a_ox  * np.exp(np.clip( alpha_a * beta * eta, -50, 50))
               - a_red * np.exp(np.clip(-alpha_c * beta * eta, -50, 50)))

def get_boundary_currents(cH_left_star, cH2_left_star, cLi_right_star):
    cH_left_dim  = max(cH_left_star  * c_ref_m3, c_floor_dim)
    cH2_left_dim = max(cH2_left_star * c_ref_m3, c_floor_dim)
    cLi_right_dim = max(cLi_right_star * c_ref_m3, c_floor_dim)

    a_H_ox   = (cH2_left_dim / c_ref_H2_m3) ** m_H_ox
    a_H_red  = (cH_left_dim  / c_ref_m3)    ** m_H_red
    a_Li_ox  = a_solid_ox  ** m_Li_ox
    a_Li_red = (cLi_right_dim / c_ref_m3) ** m_Li_red * a_solid_red

    if mode.lower() == "charge":
        eta_H  = -eta_H_mag;  eta_Li = +eta_Li_mag
        i_H_net  = butler_volmer_current(i0_H,  eta_H,  alpha_a_H,  alpha_c_H,  a_H_ox,  a_H_red)
        i_Li_net = butler_volmer_current(i0_Li, eta_Li, alpha_a_Li, alpha_c_Li, a_Li_ox, a_Li_red)
        iH_lim   = max(0.0, -i_H_net)
        iLi_lim  = max(0.0,  i_Li_net)
        i_mag    = min(i_app_request, iH_lim, iLi_lim)
        i_target = -i_mag
    else:
        eta_H  = +eta_H_mag;  eta_Li = -eta_Li_mag
        i_H_net  = butler_volmer_current(i0_H,  eta_H,  alpha_a_H,  alpha_c_H,  a_H_ox,  a_H_red)
        i_Li_net = butler_volmer_current(i0_Li, eta_Li, alpha_a_Li, alpha_c_Li, a_Li_ox, a_Li_red)
        iH_lim   = max(0.0,  i_H_net)
        iLi_lim  = max(0.0, -i_Li_net)
        i_mag    = min(i_app_request, iH_lim, iLi_lim)
        i_target = +i_mag

    J_ref          = c_ref_m3 * D_ref / L_ref
    JH_left_star   = (i_target / F)        / J_ref
    JLi_right_star = (-i_target / F)       / J_ref
    JH2_left_star  = (-0.5 * i_target / F) / J_ref
    return i_mag, iH_lim, iLi_lim, i_target, JH_left_star, JLi_right_star, JH2_left_star

# ---------- Poisson matrix (mixed BCs) ----------
# Left: Dirichlet phi*=0   Right: Neumann dφ*/dx*=0 (ghost-cell, one-sided)
def build_poisson_matrix():
    n = Nx
    lower = np.zeros(n - 1);  main = np.zeros(n);  upper = np.zeros(n - 1)

    # Left Dirichlet
    main[0] = 1.0

    for i in range(1, n - 1):
        eL = eps_face[i - 1];  eR = eps_face[i]
        lower[i-1] = eL / dx_star**2
        main[i]    = -(eL + eR) / dx_star**2
        upper[i]   = eR / dx_star**2

    # Right Neumann: (phi[-1] - phi[-2]) / dx* = 0  → phi[-1] = phi[-2]
    # Implemented as: phi[-1] - phi[-2] = 0
    lower[-1] = -1.0;  main[-1] = 1.0

    return diags([lower, main, upper], offsets=[-1, 0, 1], format="csc")

_POISSON_A = build_poisson_matrix()

def solve_phi_star(cH, cLi, cBF4, cSO4):
    rho_star = (zH * cH + zLi * cLi + zBF4 * cBF4 + zSO4 * cSO4
                - cfix_H - cfix_Li)
    rho_star = np.clip(rho_star, -rho_star_clip, rho_star_clip)

    b = -lambda2 * rho_star
    b[0]  = 0.0   # Dirichlet left
    b[-1] = 0.0   # Neumann right  (rhs = 0)

    phi_star = np.asarray(spsolve(_POISSON_A, b))
    phi_star = np.nan_to_num(phi_star, nan=0.0,
                             posinf=phi_star_clip, neginf=-phi_star_clip)
    return np.clip(phi_star, -phi_star_clip, phi_star_clip), rho_star

def field_from_phi_star(phi_star):
    dphi = (phi_star[1:] - phi_star[:-1]) / dx_star
    dphi = np.nan_to_num(dphi, nan=0.0, posinf=dphi_star_clip, neginf=-dphi_star_clip)
    return np.clip(dphi, -dphi_star_clip, dphi_star_clip)

# ---------- Scharfetter-Gummel flux ----------
# Numerically stable for arbitrary Péclet number Pe = z * dphi* / (something)
# J_SG = D_face * B(-Pe)*c_L - B(Pe)*c_R) / dx* ... Bernoulli form
# where B(x) = x / (exp(x) - 1)
def bernoulli(x):
    """Bernoulli function B(x) = x/(exp(x)-1), stable for all x."""
    out = np.ones_like(x, dtype=float)
    small = np.abs(x) < 1e-6
    large_pos = x >  500.0
    large_neg = x < -500.0
    mid = ~small & ~large_pos & ~large_neg

    out[small]     = 1.0 - x[small] / 2.0 + x[small]**2 / 12.0
    out[large_pos] = x[large_pos] * np.exp(-x[large_pos])  # → 0
    out[large_neg] = -x[large_neg]                          # → |x|
    out[mid]       = x[mid] / (np.exp(x[mid]) - 1.0)
    return out

def face_flux_SG(c, D_face, z, dphi_star_dx_face, gamma):
    """
    Scharfetter-Gummel flux with migration factor gamma.

    Pe_face = gamma * z * dphi_star_dx_face * dx_star  (dimensionless Péclet)
    J_face  = -D_face/dx_star * [ B(-Pe)*c_R - B(Pe)*c_L ]   ...but sign convention:
              J_face  = D_face/dx_star * [ B(Pe)*c_L - B(-Pe)*c_R ]
    At gamma→0 this reduces to central-difference diffusion only.
    """
    c = np.clip(c, c_floor, c_cap)
    c_L = c[:-1];  c_R = c[1:]

    Pe = gamma * z * dphi_star_dx_face * dx_star
    Pe = np.clip(Pe, -200.0, 200.0)

    B_pos = bernoulli( Pe)   # B(Pe)
    B_neg = bernoulli(-Pe)   # B(-Pe)

    J = (D_face / dx_star) * (B_pos * c_L - B_neg * c_R)
    J = np.nan_to_num(J, nan=0.0, posinf=flux_clip, neginf=-flux_clip)
    return np.clip(J, -flux_clip, flux_clip)

def face_flux_neutral(c, D_face):
    c   = np.clip(c, c_floor, c_cap)
    dc  = (c[1:] - c[:-1]) / dx_star
    J   = -D_face * np.clip(dc, -1e5, 1e5)
    J   = np.nan_to_num(J, nan=0.0, posinf=flux_clip, neginf=-flux_clip)
    return np.clip(J, -flux_clip, flux_clip)

def divergence_from_faces(J_face, J_left, J_right):
    dJ = np.zeros(Nx)
    dJ[0]    = (J_face[0]  - J_left)   / dx_star
    dJ[1:-1] = (J_face[1:] - J_face[:-1]) / dx_star
    dJ[-1]   = (J_right    - J_face[-1])  / dx_star
    dJ = np.nan_to_num(dJ, nan=0.0, posinf=rhs_clip, neginf=-rhs_clip)
    return np.clip(dJ, -rhs_clip, rhs_clip)

# ---------- RHS factory (gamma is a mutable container so rhs can read it) ----------
gamma_state = [0.01]   # start low; will be ramped

def rhs(t_star, y):
    gamma = gamma_state[0]
    cH, cLi, cBF4, cSO4, cH2 = unpack_state(y)

    _, _, _, _, JH_left, JLi_right, JH2_left = get_boundary_currents(
        cH[0], cH2[0], cLi[-1])

    phi_star, _ = solve_phi_star(cH, cLi, cBF4, cSO4)
    E_face      = field_from_phi_star(phi_star)

    JH_face   = face_flux_SG(cH,   DH_face,   zH,   E_face, gamma)
    JLi_face  = face_flux_SG(cLi,  DLi_face,  zLi,  E_face, gamma)
    JBF4_face = face_flux_SG(cBF4, DBF4_face, zBF4, E_face, gamma)
    JSO4_face = face_flux_SG(cSO4, DSO4_face, zSO4, E_face, gamma)
    JH2_face  = face_flux_neutral(cH2, DH2_face)

    dcH_dt   = -divergence_from_faces(JH_face,   JH_left,  0.0)
    dcLi_dt  = -divergence_from_faces(JLi_face,  0.0,       JLi_right)
    dcBF4_dt = -divergence_from_faces(JBF4_face, 0.0,       0.0)
    dcSO4_dt = -divergence_from_faces(JSO4_face, 0.0,       0.0)
    dcH2_dt  = -divergence_from_faces(JH2_face,  JH2_left, 0.0)

    out = np.hstack([dcH_dt, dcLi_dt, dcBF4_dt, dcSO4_dt, dcH2_dt])
    out = np.nan_to_num(out, nan=0.0, posinf=rhs_clip, neginf=-rhs_clip)
    return np.clip(out, -rhs_clip, rhs_clip)

# ---------- gamma ramp schedule ----------
# gamma increases by gamma_step after each successful chunk,
# but only if max|rho*| didn't grow more than rho_growth_tol relative to previous.
gamma_min       = 0.01
gamma_max       = 1.00
gamma_step      = 0.05    # increment per successful chunk
gamma_backstep  = 0.5     # multiply gamma by this on failure or rho growth
rho_growth_tol  = 2.0     # allow rho* to double before pulling back gamma

gamma_state[0]  = gamma_min
prev_rho_max    = None

# ---------- time stepping ----------
t_chunk_dim = 0.05
t_max_dim   = 5.0
t_chunk     = t_chunk_dim / t_ref
t_max       = t_max_dim   / t_ref

saved_states      = []
saved_times_star  = []
saved_gammas      = []

t0        = 0.0
y_current = y0.copy()
consecutive_fails = 0

while t0 < t_max:
    gamma_now = gamma_state[0]

    # tighter tolerances at high gamma
    atol = 1e-8 if gamma_now > 0.5 else 1e-7
    rtol = 1e-6 if gamma_now > 0.5 else 1e-5

    sol = solve_ivp(
        rhs,
        (t0, min(t0 + t_chunk, t_max)),
        y_current,
        method="Radau",
        t_eval=[min(t0 + t_chunk, t_max)],
        atol=atol,
        rtol=rtol,
        max_step=t_chunk / 10.0,
        jac_sparsity=None,   # let Radau estimate; add sparsity pattern if slow
    )

    if not sol.success:
        consecutive_fails += 1
        new_gamma = max(gamma_min, gamma_now * gamma_backstep)
        print(f"  [FAIL #{consecutive_fails}] t*={t0:.4f}  gamma {gamma_now:.3f} → {new_gamma:.3f}  | {sol.message}")
        gamma_state[0] = new_gamma
        if consecutive_fails >= 5:
            print("Too many consecutive failures — stopping.")
            break
        continue   # retry same chunk with reduced gamma

    consecutive_fails = 0
    y_new = np.clip(sol.y[:, -1].copy(), c_floor, c_cap)
    t_new = sol.t[-1]

    # evaluate health
    cH_n, cLi_n, cBF4_n, cSO4_n, cH2_n = unpack_state(y_new)
    phi_star_n, rho_star_n = solve_phi_star(cH_n, cLi_n, cBF4_n, cSO4_n)
    rho_max = np.max(np.abs(rho_star_n))
    i_mag, iH_lim, iLi_lim, _, _, _, _ = get_boundary_currents(
        cH_n[0], cH2_n[0], cLi_n[-1])

    # decide whether to ramp gamma up
    if prev_rho_max is not None and rho_max > rho_growth_tol * prev_rho_max:
        new_gamma = max(gamma_min, gamma_now * gamma_backstep)
        print(f"  [RHO GROWTH] rho*={rho_max:.3e} > {rho_growth_tol}x{prev_rho_max:.3e} → gamma {gamma_now:.3f} → {new_gamma:.3f}")
        gamma_state[0] = new_gamma
    else:
        new_gamma = min(gamma_max, gamma_now + gamma_step)
        gamma_state[0] = new_gamma

    prev_rho_max  = rho_max
    y_current     = y_new
    t0            = t_new

    saved_states.append(y_current.copy())
    saved_times_star.append(t0)
    saved_gammas.append(gamma_now)

    print(
        f"t={t0 * t_ref:.3f} s  gamma={gamma_now:.3f}→{gamma_state[0]:.3f}  "
        f"i={i_mag:.3e} A/m²  max|rho*|={rho_max:.3e}  "
        f"phi*_range=[{phi_star_n.min():.2f},{phi_star_n.max():.2f}]"
    )

# ---------- final diagnostics ----------
cH_f, cLi_f, cBF4_f, cSO4_f, cH2_f = unpack_state(y_current)
phi_star_f, rho_star_f = solve_phi_star(cH_f, cLi_f, cBF4_f, cSO4_f)

cfix_H_plot  = cfix_H_dim  / 1000.0
cfix_Li_plot = cfix_Li_dim / 1000.0

def to_M(c_star): return c_star * c_ref_m3 / 1000.0

title_time = f"{t0 * t_ref:.2f}"

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

ax = axes[0]
ax.plot(x * 1e6, to_M(cH_f),   label="H+")
ax.plot(x * 1e6, to_M(cLi_f),  label="Li+")
ax.plot(x * 1e6, to_M(cBF4_f), label="BF4-")
ax.plot(x * 1e6, to_M(cSO4_f), label="SO4²-")
ax.plot(x * 1e6, to_M(cH2_f),  label="H2")
ax.plot(x * 1e6, cfix_H_plot,  "--", label="SO3_fix-")
ax.plot(x * 1e6, cfix_Li_plot, "--", label="XLi_fix-")
ax.axvline(L_A * 1e6, ls=":", lw=1, color="k")
ax.axvline((L_A + L_B) * 1e6, ls=":", lw=1, color="k")
ax.set_xlabel("x (µm)");  ax.set_ylabel("Concentration (M)")
ax.set_title(f"Concentrations at t={title_time} s");  ax.legend(fontsize=7)

ax = axes[1]
ax.plot(x * 1e6, rho_star_f * c_ref_m3)
ax.axvline(L_A * 1e6, ls=":", lw=1, color="k")
ax.axvline((L_A + L_B) * 1e6, ls=":", lw=1, color="k")
ax.set_xlabel("x (µm)");  ax.set_ylabel("Net charge density / F (mol/m³)")
ax.set_title("Charge density")

ax = axes[2]
ax.plot(x * 1e6, phi_star_f * Vth * 1000)
ax.axvline(L_A * 1e6, ls=":", lw=1, color="k")
ax.axvline((L_A + L_B) * 1e6, ls=":", lw=1, color="k")
ax.set_xlabel("x (µm)");  ax.set_ylabel("φ (mV)")
ax.set_title("Electrostatic potential")

plt.suptitle(f"PNP-SG  γ_final={gamma_state[0]:.3f}  t={title_time} s", fontsize=11)
plt.tight_layout()
plt.savefig(f"{output_dir}/profiles_{case_tag}.png", dpi=200)
plt.close()

# gamma ramp history
if saved_gammas:
    plt.figure(figsize=(6, 3))
    plt.plot([t * t_ref for t in saved_times_star], saved_gammas, "o-", ms=3)
    plt.xlabel("t (s)");  plt.ylabel("γ_migr")
    plt.title("Migration damping ramp history")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/gamma_history_{case_tag}.png", dpi=150)
    plt.close()

print("\nScaling summary:")
print(f"  L_ref   = {L_ref:.3e} m")
print(f"  D_ref   = {D_ref:.3e} m²/s")
print(f"  t_ref   = {t_ref:.3e} s")
print(f"  Vth     = {Vth*1000:.2f} mV")
print(f"  lambda² = {lambda2:.3e}")
print(f"  gamma reached: {max(saved_gammas) if saved_gammas else 0:.3f}")
print(f"\nSaved → {output_dir}/")

# ---------- animation ----------
if len(saved_states) > 0:
    all_vals = np.concatenate([to_M(unpack_state(s)[k]) for s in saved_states for k in range(5)]
                              + [cfix_H_plot, cfix_Li_plot])
    ymin = np.nanmin(all_vals);  ymax = np.nanmax(all_vals)
    ypad = 0.05 * max(ymax - ymin, 1e-6)

    gif_frames = []
    for k, (tk, state, gk) in enumerate(zip(saved_times_star, saved_states, saved_gammas)):
        cHk, cLik, cBF4k, cSO4k, cH2k = unpack_state(state)
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(x * 1e6, to_M(cHk),   label="H+")
        ax.plot(x * 1e6, to_M(cLik),  label="Li+")
        ax.plot(x * 1e6, to_M(cBF4k), label="BF4-")
        ax.plot(x * 1e6, to_M(cSO4k), label="SO4²-")
        ax.plot(x * 1e6, to_M(cH2k),  label="H2")
        ax.plot(x * 1e6, cfix_H_plot,  "--", lw=1, label="SO3_fix-")
        ax.plot(x * 1e6, cfix_Li_plot, "--", lw=1, label="XLi_fix-")
        ax.axvline(L_A * 1e6, ls=":", lw=1, color="k")
        ax.axvline((L_A + L_B) * 1e6, ls=":", lw=1, color="k")
        ax.set_ylim(ymin - ypad, ymax + 1.15 * ypad)
        ax.set_xlabel("x (µm)");  ax.set_ylabel("c (M)")
        ax.set_title(f"t={tk*t_ref:.2f} s   γ={gk:.3f}   mode={mode}")
        ax.legend(fontsize=7)
        plt.tight_layout()
        fp = os.path.join(frames_dir, f"frame_{k:04d}.png")
        fig.savefig(fp, dpi=150);  plt.close(fig)
        gif_frames.append(imageio.imread(fp))

    gif_path = os.path.join(output_dir, f"animation_{case_tag}.gif")
    imageio.mimsave(gif_path, gif_frames, duration=0.4)
    print(f"  Animation → {gif_path}")