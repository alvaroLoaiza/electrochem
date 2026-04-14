# Scaled PNP version of the current dual-ion membrane model
#
# Main idea:
#   Solve the transport problem in dimensionless variables for better numerical conditioning,
#   then convert back to dimensional units for reporting and plots.
#
# Dimensionless variables:
#   x*   = x / L_ref
#   t*   = t / t_ref, with t_ref = L_ref^2 / D_ref
#   c*   = c / c_ref
#   phi* = F * phi / (R T)
#
# Flux form in scaled variables:
#   J*_i = -D*_i ( dc*_i/dx* + z_i c*_i dphi*/dx* )
#
# Poisson form in scaled variables:
#   -d/dx*( eps*_r dphi*/dx* ) = lambda2 * rho*
#
# where
#   rho* = sum(z_i c*_i) - cfix*_H - cfix*_Li
#   lambda2 = F^2 c_ref L_ref^2 / (eps_ref R T)
#
# Notes:
#   - This is still a first PNP branch, but better scaled than the dimensional version.
#   - We keep all charged species dynamic: H+, Li+, BF4-, SO4^2-
#   - H2 remains neutral and diffuses only.
#   - Boundary BV fluxes are converted into scaled flux boundary conditions.

import numpy as np
from scipy.integrate import solve_ivp
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import diags, lil_matrix
from scipy.sparse.linalg import spsolve
import matplotlib.pyplot as plt
import os
import imageio.v2 as imageio

# ---------- output directory ----------
output_dir = "PNP_mod25_scaled_gammamgr"
frames_dir = os.path.join(output_dir, "frames")
os.makedirs(output_dir, exist_ok=True)
os.makedirs(frames_dir, exist_ok=True)
print("Saving results to:", os.path.abspath(output_dir))

# ---------- physical constants ----------
F = 96485.3329
R = 8.314462618
T = 298.15
Vth = R * T / F

eps0 = 8.854187817e-12

# ---------- operating mode ----------
mode = "charge"          # "charge" or "discharge"
i_app_request = 0.05      # A/m^2

# ---------- Butler-Volmer parameters ----------
i0_H = 0.05
alpha_a_H = 0.5
alpha_c_H = 0.5
eta_H_mag = 0.20

i0_Li = 0.05
alpha_a_Li = 0.5
alpha_c_Li = 0.5
eta_Li_mag = 0.20

m_H_red = 1.0
m_H_ox  = 0.5
m_Li_red = 1.0
m_Li_ox  = 1.0

c_ref_m3 = 1000.0
c_ref_H2_m3 = 1000.0
a_solid_red = 1.0
a_solid_ox = 1.0

# ---------- geometry ----------
L_A = 70e-6
L_B = 20e-6
L_C = 20e-6
L_total = L_A + L_B + L_C

Nx = 120
x = np.linspace(0.0, L_total, Nx)
dx = x[1] - x[0]

mask_A = x <= L_A + 1e-15
mask_B = (x > L_A) & (x <= L_A + L_B + 1e-15)
mask_C = x > (L_A + L_B)

# ---------- charges ----------
zH   = +1
zLi  = +1
zBF4 = -1
zSO4 = -2
zH2  = 0

# ---------- helpers ----------
def M_to_molm3(c_M: float) -> float:
    return 1000.0 * c_M

# ---------- numerical guards in scaled variables ----------
c_floor_dim = 1.0
c_cap_dim = 2.0e4
c_floor = c_floor_dim / c_ref_m3
c_cap = c_cap_dim / c_ref_m3

phi_star_clip = 80.0
dphi_star_clip = 1e4
migr_clip = 100.0
flux_clip = 500.0
rhs_clip = 5e4
rho_star_clip = 10.0

# ---------- material properties ----------
DH_node_dim   = np.zeros(Nx)
DLi_node_dim  = np.zeros(Nx)
DBF4_node_dim = np.zeros(Nx)
DSO4_node_dim = np.zeros(Nx)
DH2_node_dim  = np.zeros(Nx)
eps_r_node = np.zeros(Nx)

# relative permittivities
_eps_r_A = 40.0
_eps_r_B = 80.0
_eps_r_C = 40.0

# SML-H
DH_node_dim[mask_A]   = 2.0e-8
DLi_node_dim[mask_A]  = 1.0e-11
DBF4_node_dim[mask_A] = 1.0e-15
DSO4_node_dim[mask_A] = 1.0e-15
DH2_node_dim[mask_A]  = 5.0e-9
eps_r_node[mask_A] = _eps_r_A

# SML-B
DH_node_dim[mask_B]   = 5.0e-9
DLi_node_dim[mask_B]  = 8.0e-9
DBF4_node_dim[mask_B] = 1.0e-9
DSO4_node_dim[mask_B] = 5.0e-10
DH2_node_dim[mask_B]  = 1.0e-13
eps_r_node[mask_B] = _eps_r_B

# SML-Li
DH_node_dim[mask_C]   = 3.0e-12
DLi_node_dim[mask_C]  = 1.2e-8
DBF4_node_dim[mask_C] = 1.0e-15
DSO4_node_dim[mask_C] = 1.0e-15
DH2_node_dim[mask_C]  = 1.0e-15
eps_r_node[mask_C] = _eps_r_C

def harmonic_mean(a: np.ndarray, b: np.ndarray, floor: float = 1e-30) -> np.ndarray:
    a = np.maximum(a, floor)
    b = np.maximum(b, floor)
    return 2.0 * a * b / (a + b)

# ---------- scaling choices ----------
L_ref = L_total
D_ref = max(np.max(DH_node_dim), np.max(DLi_node_dim), np.max(DBF4_node_dim), np.max(DSO4_node_dim), np.max(DH2_node_dim))
t_ref = L_ref**2 / D_ref
eps_ref = eps0 * _eps_r_B
lambda2 = (F**2 * c_ref_m3 * L_ref**2) / (eps_ref * R * T)

x_star = x / L_ref
dx_star = x_star[1] - x_star[0]

DH_node   = DH_node_dim / D_ref
DLi_node  = DLi_node_dim / D_ref
DBF4_node = DBF4_node_dim / D_ref
DSO4_node = DSO4_node_dim / D_ref
DH2_node  = DH2_node_dim / D_ref
eps_rel_node = (eps0 * eps_r_node) / eps_ref

DH_face   = harmonic_mean(DH_node[:-1],   DH_node[1:])
DLi_face  = harmonic_mean(DLi_node[:-1],  DLi_node[1:])
DBF4_face = harmonic_mean(DBF4_node[:-1], DBF4_node[1:])
DSO4_face = harmonic_mean(DSO4_node[:-1], DSO4_node[1:])
DH2_face  = harmonic_mean(DH2_node[:-1],  DH2_node[1:])
eps_face  = harmonic_mean(eps_rel_node[:-1], eps_rel_node[1:])

# ---------- fixed charges ----------
cfix_H_M  = 0.025
cfix_Li_M = 0.030

cfix_H_dim = np.zeros(Nx)
cfix_Li_dim = np.zeros(Nx)
cfix_H_dim[mask_A] = M_to_molm3(cfix_H_M)
cfix_Li_dim[mask_C] = M_to_molm3(cfix_Li_M)

cfix_H = cfix_H_dim / c_ref_m3
cfix_Li = cfix_Li_dim / c_ref_m3

# ---------- initial mobile concentrations (dimensional input, scaled internally) ----------
cH_A_M   = 0.015
cLi_A_M  = 1e-4
cBF4_A_M = 1e-5
cSO4_A_M = 1e-5
cH2_A_M  = 1e-5

cH_B_M   = 0.049118
cLi_B_M  = 0.060987
cBF4_B_M = 0.018343
cSO4_B_M = 0.045881
cH2_B_M  = 1e-6

cH_C_M   = 1e-4
cLi_C_M  = 0.020
cBF4_C_M = 1e-5
cSO4_C_M = 1e-5
cH2_C_M  = 1e-8

cH0_dim   = np.full(Nx, c_floor_dim)
cLi0_dim  = np.full(Nx, c_floor_dim)
cBF40_dim = np.full(Nx, c_floor_dim)
cSO40_dim = np.full(Nx, c_floor_dim)
cH20_dim  = np.full(Nx, c_floor_dim)

cH0_dim[mask_A]   = M_to_molm3(cH_A_M)
cLi0_dim[mask_A]  = M_to_molm3(cLi_A_M)
cBF40_dim[mask_A] = max(M_to_molm3(cBF4_A_M), c_floor_dim)
cSO40_dim[mask_A] = max(M_to_molm3(cSO4_A_M), c_floor_dim)
cH20_dim[mask_A]  = max(M_to_molm3(cH2_A_M), c_floor_dim)

cH0_dim[mask_B]   = M_to_molm3(cH_B_M)
cLi0_dim[mask_B]  = M_to_molm3(cLi_B_M)
cBF40_dim[mask_B] = M_to_molm3(cBF4_B_M)
cSO40_dim[mask_B] = M_to_molm3(cSO4_B_M)
cH20_dim[mask_B]  = max(M_to_molm3(cH2_B_M), c_floor_dim)

cH0_dim[mask_C]   = M_to_molm3(cH_C_M)
cLi0_dim[mask_C]  = M_to_molm3(cLi_C_M)
cBF40_dim[mask_C] = max(M_to_molm3(cBF4_C_M), c_floor_dim)
cSO40_dim[mask_C] = max(M_to_molm3(cSO4_C_M), c_floor_dim)
cH20_dim[mask_C]  = max(M_to_molm3(cH2_C_M), c_floor_dim)

# smooth in dimensional space, then scale
cH0_dim   = gaussian_filter1d(cH0_dim, sigma=2)
cLi0_dim  = gaussian_filter1d(cLi0_dim, sigma=2)
cBF40_dim = gaussian_filter1d(cBF40_dim, sigma=2)
cSO40_dim = gaussian_filter1d(cSO40_dim, sigma=2)
cH20_dim  = gaussian_filter1d(cH20_dim, sigma=1)

cH0   = cH0_dim / c_ref_m3
cLi0  = cLi0_dim / c_ref_m3
cBF40 = cBF40_dim / c_ref_m3
cSO40 = cSO40_dim / c_ref_m3
cH20  = cH20_dim / c_ref_m3

y0 = np.hstack([cH0, cLi0, cBF40, cSO40, cH20])
case_tag = f"{mode}_Ireq{i_app_request:.4f}".replace('.', 'p')

# ---------- unpack ----------
def unpack_state(y: np.ndarray):
    cH   = np.clip(y[0:Nx],        c_floor, c_cap)
    cLi  = np.clip(y[Nx:2*Nx],     c_floor, c_cap)
    cBF4 = np.clip(y[2*Nx:3*Nx],   c_floor, c_cap)
    cSO4 = np.clip(y[3*Nx:4*Nx],   c_floor, c_cap)
    cH2  = np.clip(y[4*Nx:5*Nx],   c_floor, c_cap)
    return cH, cLi, cBF4, cSO4, cH2

# ---------- BV helpers in dimensional concentrations ----------
def butler_volmer_current(i0, eta, alpha_a, alpha_c, a_ox=1.0, a_red=1.0):
    beta = F / (R * T)
    term_ox  = a_ox  * np.exp(np.clip(alpha_a * beta * eta, -50.0, 50.0))
    term_red = a_red * np.exp(np.clip(-alpha_c * beta * eta, -50.0, 50.0))
    return i0 * (term_ox - term_red)

def get_boundary_currents(cH_left_star, cH2_left_star, cLi_right_star):
    cH_left_dim = max(cH_left_star * c_ref_m3, c_floor_dim)
    cH2_left_dim = max(cH2_left_star * c_ref_m3, c_floor_dim)
    cLi_right_dim = max(cLi_right_star * c_ref_m3, c_floor_dim)

    a_H_ox  = (cH2_left_dim / c_ref_H2_m3) ** m_H_ox
    a_H_red = (cH_left_dim / c_ref_m3) ** m_H_red

    a_Li_ox  = a_solid_ox ** m_Li_ox
    a_Li_red = (cLi_right_dim / c_ref_m3) ** m_Li_red * a_solid_red

    if mode.lower() == "charge":
        eta_H = -eta_H_mag
        i_H_net = butler_volmer_current(i0_H, eta_H, alpha_a_H, alpha_c_H, a_ox=a_H_ox, a_red=a_H_red)
        iH_lim = max(0.0, -i_H_net)

        eta_Li = +eta_Li_mag
        i_Li_net = butler_volmer_current(i0_Li, eta_Li, alpha_a_Li, alpha_c_Li, a_ox=a_Li_ox, a_red=a_Li_red)
        iLi_lim = max(0.0, i_Li_net)

        i_mag = min(i_app_request, iH_lim, iLi_lim)
        i_target = -i_mag
    else:
        eta_H = +eta_H_mag
        i_H_net = butler_volmer_current(i0_H, eta_H, alpha_a_H, alpha_c_H, a_ox=a_H_ox, a_red=a_H_red)
        iH_lim = max(0.0, i_H_net)

        eta_Li = -eta_Li_mag
        i_Li_net = butler_volmer_current(i0_Li, eta_Li, alpha_a_Li, alpha_c_Li, a_ox=a_Li_ox, a_red=a_Li_red)
        iLi_lim = max(0.0, -i_Li_net)

        i_mag = min(i_app_request, iH_lim, iLi_lim)
        i_target = +i_mag

    # dimensional molar fluxes [mol/m^2/s]
    JH_left_dim   = i_target / F
    JLi_right_dim = -i_target / F
    JH2_left_dim  = -0.5 * JH_left_dim

    # scale flux with c_ref * D_ref / L_ref
    J_ref = c_ref_m3 * D_ref / L_ref
    JH_left_star   = JH_left_dim / J_ref
    JLi_right_star = JLi_right_dim / J_ref
    JH2_left_star  = JH2_left_dim / J_ref

    return i_mag, iH_lim, iLi_lim, i_target, JH_left_star, JLi_right_star, JH2_left_star

# ---------- spatial helpers in scaled coordinates ----------
def grad_face(c: np.ndarray) -> np.ndarray:
    raw = c[1:] - c[:-1]
    raw = np.clip(raw, -10.0, 10.0)
    g = raw / dx_star
    return np.clip(g, -1e5, 1e5)

def face_average(c: np.ndarray) -> np.ndarray:
    return 0.5 * (c[1:] + c[:-1])

# ---------- scaled Poisson solver ----------
def build_poisson_matrix():
    n = Nx
    lower = np.zeros(n - 1)
    main = np.zeros(n)
    upper = np.zeros(n - 1)

    # Dirichlet phi*=0 at both ends for first scaled branch
    main[0] = 1.0
    main[-1] = 1.0

    for i in range(1, n - 1):
        eL = eps_face[i - 1]
        eR = eps_face[i]
        lower[i - 1] = eL / dx_star**2
        main[i] = -(eL + eR) / dx_star**2
        upper[i] = eR / dx_star**2

    return diags([lower, main, upper], offsets=[-1, 0, 1], format="csc")

_POISSON_A = build_poisson_matrix()

def solve_phi_star(cH, cLi, cBF4, cSO4):
    rho_star = zH * cH + zLi * cLi + zBF4 * cBF4 + zSO4 * cSO4 - cfix_H - cfix_Li
    rho_star = np.clip(rho_star, -rho_star_clip, rho_star_clip)

    # -div(eps_rel grad phi*) = lambda2 * rho*
    b = -lambda2 * rho_star
    b[0] = 0.0
    b[-1] = 0.0

    phi_star = spsolve(_POISSON_A, b)
    phi_star = np.asarray(phi_star)
    phi_star = np.nan_to_num(phi_star, nan=0.0, posinf=phi_star_clip, neginf=-phi_star_clip)
    return np.clip(phi_star, -phi_star_clip, phi_star_clip), rho_star

def field_from_phi_star(phi_star):
    dphi_star_dx = (phi_star[1:] - phi_star[:-1]) / dx_star
    dphi_star_dx = np.nan_to_num(dphi_star_dx, nan=0.0, posinf=dphi_star_clip, neginf=-dphi_star_clip)
    return np.clip(dphi_star_dx, -dphi_star_clip, dphi_star_clip)

# ---------- scaled fluxes ----------
def face_flux_charged_scaled(c, D_face, z, dphi_star_dx_face):
    c = np.clip(c, c_floor, c_cap)
    dc_dx_face = grad_face(c)
    c_face = np.clip(face_average(c), c_floor, c_cap)

    gamma_migr = 0.001
    migr = gamma_migr * z * D_face * c_face * dphi_star_dx_face
    migr = np.nan_to_num(migr, nan=0.0, posinf=migr_clip, neginf=-migr_clip)
    migr = np.clip(migr, -migr_clip, migr_clip)

    J = -D_face * dc_dx_face - migr
    J = np.nan_to_num(J, nan=0.0, posinf=flux_clip, neginf=-flux_clip)
    return np.clip(J, -flux_clip, flux_clip)

def face_flux_neutral_scaled(c, D_face):
    c = np.clip(c, c_floor, c_cap)
    dc_dx_face = grad_face(c)
    J = -D_face * dc_dx_face
    J = np.nan_to_num(J, nan=0.0, posinf=flux_clip, neginf=-flux_clip)
    return np.clip(J, -flux_clip, flux_clip)

def divergence_from_faces(J_face, J_left, J_right):
    dJdx = np.zeros(Nx)
    dJdx[0] = (J_face[0] - J_left) / dx_star
    dJdx[1:-1] = (J_face[1:] - J_face[:-1]) / dx_star
    dJdx[-1] = (J_right - J_face[-1]) / dx_star
    dJdx = np.nan_to_num(dJdx, nan=0.0, posinf=rhs_clip, neginf=-rhs_clip)
    return np.clip(dJdx, -rhs_clip, rhs_clip)

# ---------- RHS in scaled form ----------
def rhs(t_star, y):
    cH, cLi, cBF4, cSO4, cH2 = unpack_state(y)

    i_mag, iH_lim, iLi_lim, i_target, JH_left, JLi_right, JH2_left = get_boundary_currents(cH[0], cH2[0], cLi[-1])

    phi_star, rho_star = solve_phi_star(cH, cLi, cBF4, cSO4)
    dphi_star_dx_face = field_from_phi_star(phi_star)

    JH_right   = 0.0
    JLi_left   = 0.0
    JBF4_left  = 0.0
    JBF4_right = 0.0
    JSO4_left  = 0.0
    JSO4_right = 0.0
    JH2_right  = 0.0

    JH_face   = face_flux_charged_scaled(cH,   DH_face,   zH,   dphi_star_dx_face)
    JLi_face  = face_flux_charged_scaled(cLi,  DLi_face,  zLi,  dphi_star_dx_face)
    JBF4_face = face_flux_charged_scaled(cBF4, DBF4_face, zBF4, dphi_star_dx_face)
    JSO4_face = face_flux_charged_scaled(cSO4, DSO4_face, zSO4, dphi_star_dx_face)
    JH2_face  = face_flux_neutral_scaled(cH2, DH2_face)

    dcH_dt   = -divergence_from_faces(JH_face,   JH_left,   JH_right)
    dcLi_dt  = -divergence_from_faces(JLi_face,  JLi_left,  JLi_right)
    dcBF4_dt = -divergence_from_faces(JBF4_face, JBF4_left, JBF4_right)
    dcSO4_dt = -divergence_from_faces(JSO4_face, JSO4_left, JSO4_right)
    dcH2_dt  = -divergence_from_faces(JH2_face,  JH2_left,  JH2_right)

    out = np.hstack([dcH_dt, dcLi_dt, dcBF4_dt, dcSO4_dt, dcH2_dt])
    out = np.nan_to_num(out, nan=0.0, posinf=rhs_clip, neginf=-rhs_clip)
    return np.clip(out, -rhs_clip, rhs_clip)

# ---------- sparse Jacobian hint ----------
nvar = 5 * Nx
jac_sparsity = lil_matrix((nvar, nvar), dtype=int)
band = 10
for i in range(nvar):
    j0 = max(0, i - band)
    j1 = min(nvar, i + band + 1)
    jac_sparsity[i, j0:j1] = 1
jac_sparsity = jac_sparsity.tocsr()

# ---------- time stepping in scaled time ----------
t_chunk_dim = 0.05
t_max_dim = 5.0

t_chunk = t_chunk_dim / t_ref
t_max = t_max_dim / t_ref

saved_states = []
saved_times_star = []

t0 = 0.0
y_current = y0.copy()

while t0 < t_max:
    sol_chunk = solve_ivp(
        rhs,
        (t0, min(t0 + t_chunk, t_max)),
        y_current,
        method="Radau",
        t_eval=[min(t0 + t_chunk, t_max)],
        atol=1e-7,
        rtol=1e-5,
        max_step=t_chunk / 5.0,
    )

    if not sol_chunk.success:
        print("Solver failed at scaled t =", t0)
        print(sol_chunk.message)
        break

    y_current = np.clip(sol_chunk.y[:, -1].copy(), c_floor, c_cap)
    t0 = sol_chunk.t[-1]

    saved_states.append(y_current.copy())
    saved_times_star.append(t0)

    cH_now, cLi_now, cBF4_now, cSO4_now, cH2_now = unpack_state(y_current)
    phi_star_now, rho_star_now = solve_phi_star(cH_now, cLi_now, cBF4_now, cSO4_now)
    i_mag, iH_lim, iLi_lim, _, _, _, _ = get_boundary_currents(cH_now[0], cH2_now[0], cLi_now[-1])

    print(
        f"t = {t0 * t_ref:.3f} s   "
        f"i_act = {i_mag:.3e} A/m^2   "
        f"iH_lim = {iH_lim:.3e}   "
        f"iLi_lim = {iLi_lim:.3e}   "
        f"max|rho*| = {np.max(np.abs(rho_star_now)):.3e}"
    )

# ---------- final state and back-conversion ----------
cH_star, cLi_star, cBF4_star, cSO4_star, cH2_star = unpack_state(y_current)
phi_star_final, rho_star_final = solve_phi_star(cH_star, cLi_star, cBF4_star, cSO4_star)

cH_dim   = cH_star * c_ref_m3
cLi_dim  = cLi_star * c_ref_m3
cBF4_dim = cBF4_star * c_ref_m3
cSO4_dim = cSO4_star * c_ref_m3
cH2_dim  = cH2_star * c_ref_m3
phi_dim  = phi_star_final * Vth
rho_dim_molar = rho_star_final * c_ref_m3

# ---------- plotting in dimensional units ----------
cH_plot = cH_dim / 1000.0
cLi_plot = cLi_dim / 1000.0
cBF4_plot = cBF4_dim / 1000.0
cSO4_plot = cSO4_dim / 1000.0
cH2_plot = cH2_dim / 1000.0
cfix_H_plot = cfix_H_dim / 1000.0
cfix_Li_plot = cfix_Li_dim / 1000.0

title_time = f"{t0 * t_ref:.2f}"

plt.figure(figsize=(8, 5))
plt.plot(x * 1e6, cH_plot, label="H+")
plt.plot(x * 1e6, cLi_plot, label="Li+")
plt.plot(x * 1e6, cBF4_plot, label="BF4-")
plt.plot(x * 1e6, cSO4_plot, label="SO4^2-")
plt.plot(x * 1e6, cH2_plot, label="H2")
plt.plot(x * 1e6, cfix_H_plot, "--", label="SO3_fix-")
plt.plot(x * 1e6, cfix_Li_plot, "--", label="XLi_fix-")
plt.axvline(L_A * 1e6, ls="--", lw=1, color="k")
plt.axvline((L_A + L_B) * 1e6, ls="--", lw=1, color="k")
plt.xlabel("x (microns)")
plt.ylabel("Concentration (M)")
plt.title(f"Scaled PNP profiles at t={title_time} s")
plt.legend()
plt.tight_layout()
plt.savefig(f"{output_dir}/profiles_{case_tag}.png", dpi=300)
plt.close()

plt.figure(figsize=(8, 5))
plt.plot(x * 1e6, rho_dim_molar)
plt.axvline(L_A * 1e6, ls="--", lw=1, color="k")
plt.axvline((L_A + L_B) * 1e6, ls="--", lw=1, color="k")
plt.xlabel("x (microns)")
plt.ylabel("Net charge density / F (mol/m^3)")
plt.title("Local charge density")
plt.tight_layout()
plt.savefig(f"{output_dir}/rho_net_{case_tag}.png", dpi=300)
plt.close()

plt.figure(figsize=(8, 5))
plt.plot(x * 1e6, phi_dim)
plt.axvline(L_A * 1e6, ls="--", lw=1, color="k")
plt.axvline((L_A + L_B) * 1e6, ls="--", lw=1, color="k")
plt.xlabel("x (microns)")
plt.ylabel("phi (V)")
plt.title("Electrostatic potential from scaled Poisson")
plt.tight_layout()
plt.savefig(f"{output_dir}/potential_{case_tag}.png", dpi=300)
plt.close()

print("\nScaling summary:")
print(f"  L_ref   = {L_ref:.3e} m")
print(f"  D_ref   = {D_ref:.3e} m^2/s")
print(f"  t_ref   = {t_ref:.3e} s")
print(f"  Vth     = {Vth:.3e} V")
print(f"  lambda2 = {lambda2:.3e}")

print("\nSaved:")
print(f"  {output_dir}/profiles_{case_tag}.png")
print(f"  {output_dir}/rho_net_{case_tag}.png")
print(f"  {output_dir}/potential_{case_tag}.png")

# ---------- animation ----------
if len(saved_states) > 0:
    all_vals = []
    for state in saved_states:
        cHk, cLik, cBF4k, cSO4k, cH2k = unpack_state(state)
        all_vals.append((cHk * c_ref_m3 / 1000.0))
        all_vals.append((cLik * c_ref_m3 / 1000.0))
        all_vals.append((cBF4k * c_ref_m3 / 1000.0))
        all_vals.append((cSO4k * c_ref_m3 / 1000.0))
        all_vals.append((cH2k * c_ref_m3 / 1000.0))
        all_vals.append(cfix_H_plot)
        all_vals.append(cfix_Li_plot)

    all_vals = np.concatenate([arr.ravel() for arr in all_vals])
    ymin = np.min(all_vals)
    ymax = np.max(all_vals)
    ypad = 0.05 * (ymax - ymin) if ymax > ymin else 1e-6

    gif_frames = []
    for k, (tk, state) in enumerate(zip(saved_times_star, saved_states)):
        cHk, cLik, cBF4k, cSO4k, cH2k = unpack_state(state)

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(x * 1e6, cHk * c_ref_m3 / 1000.0, label="H+")
        ax.plot(x * 1e6, cLik * c_ref_m3 / 1000.0, label="Li+")
        ax.plot(x * 1e6, cBF4k * c_ref_m3 / 1000.0, label="BF4-")
        ax.plot(x * 1e6, cSO4k * c_ref_m3 / 1000.0, label="SO4^2-")
        ax.plot(x * 1e6, cH2k * c_ref_m3 / 1000.0, label="H2")
        ax.plot(x * 1e6, cfix_H_plot, "--", label="SO3_fix-")
        ax.plot(x * 1e6, cfix_Li_plot, "--", label="XLi_fix-")
        ax.axvline(L_A * 1e6, ls="--", lw=1, color="k")
        ax.axvline((L_A + L_B) * 1e6, ls="--", lw=1, color="k")
        ax.set_xlabel("x (microns)")
        ax.set_ylabel("Concentration (M)")
        ax.set_title(f"Scaled PNP run at t={tk * t_ref:.2f} s\nmode={mode}, i_req={i_app_request} A/m^2")
        ax.set_ylim(ymin - ypad, ymax + 1.15 * ypad)
        ax.legend()
        plt.tight_layout()

        frame_path = os.path.join(frames_dir, f"frame_{k:04d}.png")
        fig.savefig(frame_path, dpi=200)
        plt.close(fig)
        gif_frames.append(imageio.imread(frame_path))

    gif_path = os.path.join(output_dir, f"concentration_animation_{case_tag}.gif")
    imageio.mimsave(gif_path, gif_frames, duration=0.4)
    print(" ", gif_path)
else:
    print("No saved states available for animation.")
