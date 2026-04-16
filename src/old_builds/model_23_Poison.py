# Poisson version of 22
# Computationally more requiring than EN


# Poisson-coupled 1D dual-ion battery model
# Branch derived from the EN model, but with electrostatic potential solved from Poisson
#
# Regions:
#   A = SML-H
#   B = SML-B
#   C = SML-Li
#
# Mobile species evolved:
#   H+, Li+, BF4-, SO4^2-, H2
#
# Immobile fixed charge:
#   SO3_fix- in A
#   XLi_fix- in C
#
# Electrostatics:
#   Poisson equation is solved each RHS evaluation:
#       -d/dx(eps dphi/dx) = F * (sum z_i c_i - cfix_H - cfix_Li)
#
# Transport:
#   Nernst-Planck fluxes for charged species using phi from Poisson
#   Neutral diffusion for H2
#
# Boundaries:
#   left  boundary: H+ + e- <-> 1/2 H2   (Butler-Volmer, flux BC)
#   right boundary: Li+ + e- + MoS2 <-> LixMoS2   (Butler-Volmer, flux BC)
#   phi(0)=0, phi(L)=0 as a simple electrostatic gauge / first Poisson branch test

import numpy as np
from scipy.integrate import solve_ivp
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from scipy.sparse import lil_matrix
import matplotlib.pyplot as plt
import os
import imageio.v2 as imageio

# ---------- output directory ----------
output_dir = "PNP_mod23_poisson_branch"
frames_dir = os.path.join(output_dir, "frames")
os.makedirs(output_dir, exist_ok=True)
os.makedirs(frames_dir, exist_ok=True)
print("Saving results to:", os.path.abspath(output_dir))

# ---------- constants ----------
F = 96485.3329
R = 8.314462618
T = 298.15

eps0 = 8.854187817e-12
# Use a simple starter permittivity; can be made region-dependent later
# water-like B and somewhat lower membranes would be more realistic,
# but start simple for the first Poisson branch
_eps_r_A = 40.0
_eps_r_B = 80.0
_eps_r_C = 40.0

# ---------- operating mode ----------
mode = "charge"          # "charge" or "discharge"
i_app_request = 0.05       # A/m^2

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

c_ref = 1000.0
c_ref_H2 = 1000.0
a_solid_red = 1.0
a_solid_ox = 1.0

# ---------- geometry ----------
L_A = 70e-6
L_B = 20e-6
L_C = 20e-6
L = L_A + L_B + L_C

Nx = 220
x = np.linspace(0.0, L, Nx)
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

# ---------- helper ----------
def M_to_molm3(c_M: float) -> float:
    return 1000.0 * c_M

# ---------- numerical guards ----------
c_floor = 1.0
c_cap = 2.0e4

phi_clip = 2.0
dphi_clip = 1e5
migr_clip = 100
flux_clip = 500
rhs_clip = 5e4
rho_clip = 5e3

# ---------- material properties ----------
DH_node   = np.zeros(Nx)
DLi_node  = np.zeros(Nx)
DBF4_node = np.zeros(Nx)
DSO4_node = np.zeros(Nx)
DH2_node  = np.zeros(Nx)
eps_r_node = np.zeros(Nx)

# SML-H
DH_node[mask_A]   = 2.0e-8
DLi_node[mask_A]  = 1.0e-11
DBF4_node[mask_A] = 1.0e-15
DSO4_node[mask_A] = 1.0e-15
DH2_node[mask_A]  = 5.0e-9
eps_r_node[mask_A] = _eps_r_A

# SML-B
DH_node[mask_B]   = 5.0e-9
DLi_node[mask_B]  = 8.0e-9
DBF4_node[mask_B] = 1.0e-9
DSO4_node[mask_B] = 5.0e-10
DH2_node[mask_B]  = 1.0e-13
eps_r_node[mask_B] = _eps_r_B

# SML-Li
DH_node[mask_C]   = 3.0e-12
DLi_node[mask_C]  = 1.2e-8
DBF4_node[mask_C] = 1.0e-15
DSO4_node[mask_C] = 1.0e-15
DH2_node[mask_C]  = 1.0e-15
eps_r_node[mask_C] = _eps_r_C

eps_node = eps0 * eps_r_node

def harmonic_mean(a: np.ndarray, b: np.ndarray, floor: float = 1e-30) -> np.ndarray:
    a = np.maximum(a, floor)
    b = np.maximum(b, floor)
    return 2.0 * a * b / (a + b)

DH_face   = harmonic_mean(DH_node[:-1],   DH_node[1:])
DLi_face  = harmonic_mean(DLi_node[:-1],  DLi_node[1:])
DBF4_face = harmonic_mean(DBF4_node[:-1], DBF4_node[1:])
DSO4_face = harmonic_mean(DSO4_node[:-1], DSO4_node[1:])
DH2_face  = harmonic_mean(DH2_node[:-1],  DH2_node[1:])
eps_face  = harmonic_mean(eps_node[:-1],  eps_node[1:])

# ---------- fixed charges ----------
cfix_H_M  = 0.025
cfix_Li_M = 0.030

cfix_H = np.zeros(Nx)
cfix_Li = np.zeros(Nx)
cfix_H[mask_A] = M_to_molm3(cfix_H_M)
cfix_Li[mask_C] = M_to_molm3(cfix_Li_M)

# ---------- initial mobile concentrations ----------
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

cH0   = np.full(Nx, c_floor)
cLi0  = np.full(Nx, c_floor)
cBF40 = np.full(Nx, c_floor)
cSO40 = np.full(Nx, c_floor)
cH20  = np.full(Nx, c_floor)

cH0[mask_A]   = M_to_molm3(cH_A_M)
cLi0[mask_A]  = M_to_molm3(cLi_A_M)
cBF40[mask_A] = max(M_to_molm3(cBF4_A_M), c_floor)
cSO40[mask_A] = max(M_to_molm3(cSO4_A_M), c_floor)
cH20[mask_A]  = max(M_to_molm3(cH2_A_M), c_floor)

cH0[mask_B]   = M_to_molm3(cH_B_M)
cLi0[mask_B]  = M_to_molm3(cLi_B_M)
cBF40[mask_B] = M_to_molm3(cBF4_B_M)
cSO40[mask_B] = M_to_molm3(cSO4_B_M)
cH20[mask_B]  = max(M_to_molm3(cH2_B_M), c_floor)

cH0[mask_C]   = M_to_molm3(cH_C_M)
cLi0[mask_C]  = M_to_molm3(cLi_C_M)
cBF40[mask_C] = max(M_to_molm3(cBF4_C_M), c_floor)
cSO40[mask_C] = max(M_to_molm3(cSO4_C_M), c_floor)
cH20[mask_C]  = max(M_to_molm3(cH2_C_M), c_floor)

cH0   = gaussian_filter1d(cH0, sigma=2)
cLi0  = gaussian_filter1d(cLi0, sigma=2)
cBF40 = gaussian_filter1d(cBF40, sigma=2)
cSO40 = gaussian_filter1d(cSO40, sigma=2)
cH20  = gaussian_filter1d(cH20, sigma=1)

y0 = np.hstack([cH0, cLi0, cBF40, cSO40, cH20])
case_tag = f"{mode}_Ireq{i_app_request:.4f}".replace(".", "p")

# ---------- helpers ----------
def unpack_state(y: np.ndarray):
    cH   = np.clip(y[0:Nx],        c_floor, c_cap)
    cLi  = np.clip(y[Nx:2*Nx],     c_floor, c_cap)
    cBF4 = np.clip(y[2*Nx:3*Nx],   c_floor, c_cap)
    cSO4 = np.clip(y[3*Nx:4*Nx],   c_floor, c_cap)
    cH2  = np.clip(y[4*Nx:5*Nx],   c_floor, c_cap)
    return cH, cLi, cBF4, cSO4, cH2

def butler_volmer_current(i0, eta, alpha_a, alpha_c, a_ox=1.0, a_red=1.0):
    beta = F / (R * T)
    term_ox  = a_ox  * np.exp(np.clip(alpha_a * beta * eta, -50.0, 50.0))
    term_red = a_red * np.exp(np.clip(-alpha_c * beta * eta, -50.0, 50.0))
    return i0 * (term_ox - term_red)

def get_boundary_currents(cH_left, cH2_left, cLi_right):
    a_H_ox  = (np.maximum(cH2_left, c_floor) / c_ref_H2) ** m_H_ox
    a_H_red = (np.maximum(cH_left, c_floor) / c_ref) ** m_H_red

    a_Li_ox  = a_solid_ox ** m_Li_ox
    a_Li_red = (np.maximum(cLi_right, c_floor) / c_ref) ** m_Li_red * a_solid_red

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

    JH_left   = i_target / F
    JLi_right = -i_target / F
    JH2_left  = -0.5 * JH_left
    return i_mag, iH_lim, iLi_lim, i_target, JH_left, JLi_right, JH2_left

def grad_face(c: np.ndarray) -> np.ndarray:
    raw = c[1:] - c[:-1]
    raw = np.clip(raw, -1e4, 1e4)
    g = raw / dx
    return np.clip(g, -1e8, 1e8)

def face_average(c: np.ndarray) -> np.ndarray:
    return 0.5 * (c[1:] + c[:-1])

def build_poisson_matrix() -> tuple:
    n = Nx
    lower = np.zeros(n - 1)
    main = np.zeros(n)
    upper = np.zeros(n - 1)

    # Dirichlet phi(0)=0, phi(L)=0
    main[0] = 1.0
    main[-1] = 1.0

    for i in range(1, n - 1):
        eL = eps_face[i - 1]
        eR = eps_face[i]
        lower[i - 1] = eL / dx**2
        main[i] = -(eL + eR) / dx**2
        upper[i] = eR / dx**2

    A = diags([lower, main, upper], offsets=[-1, 0, 1], format="csc")
    return A

_POISSON_A = build_poisson_matrix()

def solve_phi(cH, cLi, cBF4, cSO4):
    rho_molar = zH * cH + zLi * cLi + zBF4 * cBF4 + zSO4 * cSO4 - cfix_H - cfix_Li
    rho_molar = np.clip(rho_molar, -rho_clip, rho_clip)
    rhs = -F * rho_molar
    b = rhs.copy()
    b[0] = 0.0
    b[-1] = 0.0
    phi = spsolve(_POISSON_A, b)
    phi = np.asarray(phi)
    phi = np.nan_to_num(phi, nan=0.0, posinf=phi_clip, neginf=-phi_clip)
    return np.clip(phi, -phi_clip, phi_clip), rho_molar

def field_from_phi(phi):
    dphi_dx_face = (phi[1:] - phi[:-1]) / dx
    dphi_dx_face = np.nan_to_num(dphi_dx_face, nan=0.0, posinf=dphi_clip, neginf=-dphi_clip)
    return np.clip(dphi_dx_face, -dphi_clip, dphi_clip)

def face_flux_from_phi(c, D_face, z, dphi_dx_face):
    c = np.clip(c, c_floor, c_cap)
    dc_dx_face = grad_face(c)
    c_face = np.clip(face_average(c), c_floor, c_cap)
    migr = (z * D_face * F / (R * T)) * c_face * dphi_dx_face
    migr = np.nan_to_num(migr, nan=0.0, posinf=migr_clip, neginf=-migr_clip)
    migr = np.clip(migr, -migr_clip, migr_clip)
    J = -D_face * dc_dx_face - migr
    J = np.nan_to_num(J, nan=0.0, posinf=flux_clip, neginf=-flux_clip)
    return np.clip(J, -flux_clip, flux_clip)

def face_flux_neutral(c, D_face):
    c = np.clip(c, c_floor, c_cap)
    dc_dx_face = grad_face(c)
    J = -D_face * dc_dx_face
    J = np.nan_to_num(J, nan=0.0, posinf=flux_clip, neginf=-flux_clip)
    return np.clip(J, -flux_clip, flux_clip)

def divergence_from_faces(J_face, J_left, J_right):
    dJdx = np.zeros(Nx)
    dJdx[0] = (J_face[0] - J_left) / dx
    dJdx[1:-1] = (J_face[1:] - J_face[:-1]) / dx
    dJdx[-1] = (J_right - J_face[-1]) / dx
    dJdx = np.nan_to_num(dJdx, nan=0.0, posinf=rhs_clip, neginf=-rhs_clip)
    return np.clip(dJdx, -rhs_clip, rhs_clip)

# ---------- RHS ----------
def rhs(t, y):
    cH, cLi, cBF4, cSO4, cH2 = unpack_state(y)

    i_mag, iH_lim, iLi_lim, i_target, JH_left, JLi_right, JH2_left = get_boundary_currents(cH[0], cH2[0], cLi[-1])

    phi, rho_molar = solve_phi(cH, cLi, cBF4, cSO4)
    dphi_dx_face = field_from_phi(phi)

    JH_right   = 0.0
    JLi_left   = 0.0
    JBF4_left  = 0.0
    JBF4_right = 0.0
    JSO4_left  = 0.0
    JSO4_right = 0.0
    JH2_right  = 0.0

    JH_face   = face_flux_from_phi(cH,   DH_face,   zH,   dphi_dx_face)
    JLi_face  = face_flux_from_phi(cLi,  DLi_face,  zLi,  dphi_dx_face)
    JBF4_face = face_flux_from_phi(cBF4, DBF4_face, zBF4, dphi_dx_face)
    JSO4_face = face_flux_from_phi(cSO4, DSO4_face, zSO4, dphi_dx_face)
    JH2_face  = face_flux_neutral(cH2, DH2_face)

    dJH_dx   = divergence_from_faces(JH_face,   JH_left,   JH_right)
    dJLi_dx  = divergence_from_faces(JLi_face,  JLi_left,  JLi_right)
    dJBF4_dx = divergence_from_faces(JBF4_face, JBF4_left, JBF4_right)
    dJSO4_dx = divergence_from_faces(JSO4_face, JSO4_left, JSO4_right)
    dJH2_dx  = divergence_from_faces(JH2_face,  JH2_left,  JH2_right)

    dcH_dt   = -dJH_dx
    dcLi_dt  = -dJLi_dx
    dcBF4_dt = -dJBF4_dx
    dcSO4_dt = -dJSO4_dx
    dcH2_dt  = -dJH2_dx

    out = np.hstack([dcH_dt, dcLi_dt, dcBF4_dt, dcSO4_dt, dcH2_dt])
    out = np.nan_to_num(out, nan=0.0, posinf=rhs_clip, neginf=-rhs_clip)
    return np.clip(out, -rhs_clip, rhs_clip)

# ---------- sparse Jacobian structure ----------
nvar = 5 * Nx
jac_sparsity = lil_matrix((nvar, nvar), dtype=int)
band = 10
for i in range(nvar):
    j0 = max(0, i - band)
    j1 = min(nvar, i + band + 1)
    jac_sparsity[i, j0:j1] = 1
jac_sparsity = jac_sparsity.tocsr()

# ---------- time stepping ----------
t_chunk = 0.05
max_time = 50.0

saved_states = []
saved_times = []

t0 = 0.0
y_current = y0.copy()

while t0 < max_time:
    sol_chunk = solve_ivp(
        rhs,
        (t0, t0 + t_chunk),
        y_current,
        method="Radau",
        t_eval=[t0 + t_chunk],
        atol=1e-7,
        rtol=1e-5,
        jac_sparsity=jac_sparsity,
        max_step=0.01,
        first_step=1e-6,
    )

    if not sol_chunk.success:
        print("Solver failed at t =", t0)
        print(sol_chunk.message)
        break

    y_current = sol_chunk.y[:, -1].copy()
    y_current = np.clip(y_current, c_floor, c_cap)
    t0 = sol_chunk.t[-1]

    saved_states.append(y_current.copy())
    saved_times.append(t0)

    cH_now, cLi_now, cBF4_now, cSO4_now, cH2_now = unpack_state(y_current)
    phi_now, rho_now = solve_phi(cH_now, cLi_now, cBF4_now, cSO4_now)
    i_mag, iH_lim, iLi_lim, _, _, _, _ = get_boundary_currents(cH_now[0], cH2_now[0], cLi_now[-1])

    print(
        f"t = {t0:.2f} s   "
        f"i_act = {i_mag:.3e} A/m^2   "
        f"iH_lim = {iH_lim:.3e}   "
        f"iLi_lim = {iLi_lim:.3e}   "
        f"max|rho| = {np.max(np.abs(rho_now)):.3e} mol/m^3"
    )

# ---------- final state ----------
cH_raw, cLi_raw, cBF4_raw, cSO4_raw, cH2_raw = unpack_state(y_current)
phi_final, rho_net = solve_phi(cH_raw, cLi_raw, cBF4_raw, cSO4_raw)

cH_left = cH_raw[0]
cH2_left = cH2_raw[0]
cLi_right = cLi_raw[-1]
i_mag, iH_lim, iLi_lim, _, _, _, _ = get_boundary_currents(cH_left, cH2_left, cLi_right)

print("\nFinal boundary kinetic limits:")
print(f"  requested current = {i_app_request:.6e} A/m^2")
print(f"  H BV limit        = {iH_lim:.6e} A/m^2")
print(f"  Li BV limit       = {iLi_lim:.6e} A/m^2")
print(f"  actual current    = {i_mag:.6e} A/m^2")

# ---------- plotting ----------
cH_plot = cH_raw / 1000.0
cLi_plot = cLi_raw / 1000.0
cBF4_plot = cBF4_raw / 1000.0
cSO4_plot = cSO4_raw / 1000.0
cH2_plot = cH2_raw / 1000.0
cfix_H_plot = cfix_H / 1000.0
cfix_Li_plot = cfix_Li / 1000.0

title_time = f"{t0:.1f}"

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
plt.title(f"Poisson-coupled BV profiles at t={title_time} s")
plt.legend()
plt.tight_layout()
plt.savefig(f"{output_dir}/profiles_{case_tag}.png", dpi=300)
plt.close()

plt.figure(figsize=(8, 5))
plt.plot(x * 1e6, rho_net)
plt.axvline(L_A * 1e6, ls="--", lw=1, color="k")
plt.axvline((L_A + L_B) * 1e6, ls="--", lw=1, color="k")
plt.xlabel("x (microns)")
plt.ylabel("Net charge density / F (mol/m^3)")
plt.title("Local charge density")
plt.tight_layout()
plt.savefig(f"{output_dir}/rho_net_{case_tag}.png", dpi=300)
plt.close()

plt.figure(figsize=(8, 5))
plt.plot(x * 1e6, phi_final)
plt.axvline(L_A * 1e6, ls="--", lw=1, color="k")
plt.axvline((L_A + L_B) * 1e6, ls="--", lw=1, color="k")
plt.xlabel("x (microns)")
plt.ylabel("phi (V)")
plt.title("Electrostatic potential from Poisson")
plt.tight_layout()
plt.savefig(f"{output_dir}/potential_{case_tag}.png", dpi=300)
plt.close()

print("\nSaved:")
print(f"  {output_dir}/profiles_{case_tag}.png")
print(f"  {output_dir}/rho_net_{case_tag}.png")
print(f"  {output_dir}/potential_{case_tag}.png")

# ---------- animation ----------
if len(saved_states) > 0:
    all_vals = []
    for state in saved_states:
        cHk, cLik, cBF4k, cSO4k, cH2k = unpack_state(state)
        all_vals.append(cHk / 1000.0)
        all_vals.append(cLik / 1000.0)
        all_vals.append(cBF4k / 1000.0)
        all_vals.append(cSO4k / 1000.0)
        all_vals.append(cH2k / 1000.0)
        all_vals.append(cfix_H_plot)
        all_vals.append(cfix_Li_plot)

    all_vals = np.concatenate([arr.ravel() for arr in all_vals])
    ymin = np.min(all_vals)
    ymax = np.max(all_vals)
    ypad = 0.05 * (ymax - ymin) if ymax > ymin else 1e-6

    gif_frames = []
    for k, (tk, state) in enumerate(zip(saved_times, saved_states)):
        cHk, cLik, cBF4k, cSO4k, cH2k = unpack_state(state)

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(x * 1e6, cHk / 1000.0, label="H+")
        ax.plot(x * 1e6, cLik / 1000.0, label="Li+")
        ax.plot(x * 1e6, cBF4k / 1000.0, label="BF4-")
        ax.plot(x * 1e6, cSO4k / 1000.0, label="SO4^2-")
        ax.plot(x * 1e6, cH2k / 1000.0, label="H2")
        ax.plot(x * 1e6, cfix_H_plot, "--", label="SO3_fix-")
        ax.plot(x * 1e6, cfix_Li_plot, "--", label="XLi_fix-")
        ax.axvline(L_A * 1e6, ls="--", lw=1, color="k")
        ax.axvline((L_A + L_B) * 1e6, ls="--", lw=1, color="k")
        ax.set_xlabel("x (microns)")
        ax.set_ylabel("Concentration (M)")
        ax.set_title(f"Poisson BV run at t={tk:.1f} s\nmode={mode}, i_req={i_app_request} A/m^2")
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
