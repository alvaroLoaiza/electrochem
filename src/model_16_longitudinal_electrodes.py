# Longitudinal electrodes

# the electrodic reactions are assumed to occur in a volume/x distance instead of at the surface

import numpy as np
from scipy.integrate import solve_ivp
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import lil_matrix
import matplotlib.pyplot as plt
import os
import imageio.v2 as imageio

# ============================================================
# 5-region dual-ion battery model
#
# | ANODE | SLM-H | SLM-B | SLM-L | CATHODE |
#
# Finite electrode depths:
#   anode   = 15 um
#   SLM-H   = 70 um
#   SLM-B   = 20 um
#   SLM-L   = 20 um
#   cathode = 40 um
#
# mobile evolved species:
#   H+, Li+, BF4-, H2
#
# algebraic species:
#   SO4^2- from local electroneutrality
#
# immobile fixed charges:
#   SO3_fix- in SLM-H
#   XLi_fix- in SLM-L
#
# reactions are volumetric in electrode regions:
#   anode region:    H+ + e- <-> 1/2 H2
#   cathode region:  Li+ + e- + MoS2 <-> LixMoS2
#
# outer edges x=0 and x=Ltot:
#   J = 0 for all mobile species
# ============================================================

# ---------- output directory ----------
output_dir = "EN_mod7_5regions_depth_electrodes_stable"
frames_dir = os.path.join(output_dir, "frames")
os.makedirs(output_dir, exist_ok=True)
os.makedirs(frames_dir, exist_ok=True)
print("Saving results to:", os.path.abspath(output_dir))

# ---------- constants ----------
F = 96485.3329
R = 8.314462618
T = 298.15

# ---------- operating mode ----------
mode = "charge"          # "charge" or "discharge"
i_app_request = 0.05     # A/m^2

# ---------- geometry ----------
L_AN = 15e-6
L_H  = 70e-6
L_B  = 20e-6
L_L  = 20e-6
L_CA = 40e-6

Ltot = L_AN + L_H + L_B + L_L + L_CA

Nx = 180
x = np.linspace(0.0, Ltot, Nx)
dx = x[1] - x[0]

x1 = L_AN
x2 = L_AN + L_H
x3 = L_AN + L_H + L_B
x4 = L_AN + L_H + L_B + L_L

mask_AN = x <= x1 + 1e-15
mask_H  = (x > x1) & (x <= x2 + 1e-15)
mask_B  = (x > x2) & (x <= x3 + 1e-15)
mask_L  = (x > x3) & (x <= x4 + 1e-15)
mask_CA = x > x4

# ---------- charges ----------
zH, zLi, zBF4, zSO4, zH2 = +1, +1, -1, -2, 0

# ---------- diffusivities ----------
DH_node   = np.zeros(Nx)
DLi_node  = np.zeros(Nx)
DBF4_node = np.zeros(Nx)
DSO4_node = np.zeros(Nx)
DH2_node  = np.zeros(Nx)

# ANODE region
DH_node[mask_AN]   = 2.0e-8
DLi_node[mask_AN]  = 1.0e-11
DBF4_node[mask_AN] = 1.0e-12
DSO4_node[mask_AN] = 1.0e-12
DH2_node[mask_AN]  = 1.0e-8

# SLM-H
DH_node[mask_H]   = 2.0e-8
DLi_node[mask_H]  = 3.0e-11
DBF4_node[mask_H] = 1.0e-12
DSO4_node[mask_H] = 1.0e-12
DH2_node[mask_H]  = 5.0e-9

# SLM-B
DH_node[mask_B]   = 5.0e-9
DLi_node[mask_B]  = 8.0e-9
DBF4_node[mask_B] = 1.0e-9
DSO4_node[mask_B] = 5.0e-10
DH2_node[mask_B]  = 1.0e-10

# SLM-L
DH_node[mask_L]   = 1.0e-11
DLi_node[mask_L]  = 1.2e-8
DBF4_node[mask_L] = 1.0e-12
DSO4_node[mask_L] = 1.0e-12
DH2_node[mask_L]  = 1.0e-12

# CATHODE region
DH_node[mask_CA]   = 1.0e-11
DLi_node[mask_CA]  = 1.0e-8
DBF4_node[mask_CA] = 1.0e-12
DSO4_node[mask_CA] = 1.0e-12
DH2_node[mask_CA]  = 1.0e-12

def harmonic_mean(a, b, floor=1e-30):
    a = np.maximum(a, floor)
    b = np.maximum(b, floor)
    return 2.0 * a * b / (a + b)

DH_face   = harmonic_mean(DH_node[:-1],   DH_node[1:])
DLi_face  = harmonic_mean(DLi_node[:-1],  DLi_node[1:])
DBF4_face = harmonic_mean(DBF4_node[:-1], DBF4_node[1:])
DSO4_face = harmonic_mean(DSO4_node[:-1], DSO4_node[1:])
DH2_face  = harmonic_mean(DH2_node[:-1],  DH2_node[1:])

# ---------- fixed charge ----------
cfix_H_M  = 0.050
cfix_L_M  = 0.060

def M_to_molm3(c_M):
    return 1000.0 * c_M

cfix_H = np.zeros(Nx)
cfix_L = np.zeros(Nx)

cfix_H[mask_H] = M_to_molm3(cfix_H_M)
cfix_L[mask_L] = M_to_molm3(cfix_L_M)

# ---------- BV parameters ----------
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
a_solid_ox  = 1.0

a_v_H  = 2.0e5
a_v_Li = 2.0e5

# ---------- numerical floors / clips ----------
c_floor = 1.0
den_floor = 1e-8

dphi_clip = 1e3
migr_clip = 1e3
flux_clip = 1e3
grad_raw_clip = 1e4
grad_clip = 1e8

# ---------- initial concentrations ----------
cH_AN_M   = 0.049118
cLi_AN_M  = 1e-4
cBF4_AN_M = 1e-5
cH2_AN_M  = 1e-3

cH_H_M   = 0.049118
cLi_H_M  = 1e-4
cBF4_H_M = 1e-5
cH2_H_M  = 1e-3

cH_B_M   = 0.049118
cLi_B_M  = 0.060987
cBF4_B_M = 0.018343
cH2_B_M  = 1e-5

cH_L_M   = 1e-4
cLi_L_M  = 0.060987
cBF4_L_M = 1e-5
cH2_L_M  = 1e-6

cH_CA_M   = 1e-4
cLi_CA_M  = 0.060987
cBF4_CA_M = 1e-5
cH2_CA_M  = 1e-6

cH0   = np.full(Nx, c_floor)
cLi0  = np.full(Nx, c_floor)
cBF40 = np.full(Nx, c_floor)
cH20  = np.full(Nx, c_floor)

cH0[mask_AN]   = M_to_molm3(cH_AN_M)
cLi0[mask_AN]  = M_to_molm3(cLi_AN_M)
cBF40[mask_AN] = max(M_to_molm3(cBF4_AN_M), c_floor)
cH20[mask_AN]  = max(M_to_molm3(cH2_AN_M), c_floor)

cH0[mask_H]   = M_to_molm3(cH_H_M)
cLi0[mask_H]  = M_to_molm3(cLi_H_M)
cBF40[mask_H] = max(M_to_molm3(cBF4_H_M), c_floor)
cH20[mask_H]  = max(M_to_molm3(cH2_H_M), c_floor)

cH0[mask_B]   = M_to_molm3(cH_B_M)
cLi0[mask_B]  = M_to_molm3(cLi_B_M)
cBF40[mask_B] = M_to_molm3(cBF4_B_M)
cH20[mask_B]  = max(M_to_molm3(cH2_B_M), c_floor)

cH0[mask_L]   = M_to_molm3(cH_L_M)
cLi0[mask_L]  = M_to_molm3(cLi_L_M)
cBF40[mask_L] = max(M_to_molm3(cBF4_L_M), c_floor)
cH20[mask_L]  = max(M_to_molm3(cH2_L_M), c_floor)

cH0[mask_CA]   = M_to_molm3(cH_CA_M)
cLi0[mask_CA]  = M_to_molm3(cLi_CA_M)
cBF40[mask_CA] = max(M_to_molm3(cBF4_CA_M), c_floor)
cH20[mask_CA]  = max(M_to_molm3(cH2_CA_M), c_floor)

# smooth only mobile species
cH0   = gaussian_filter1d(cH0, sigma=2)
cLi0  = gaussian_filter1d(cLi0, sigma=2)
cBF40 = gaussian_filter1d(cBF40, sigma=2)
cH20  = gaussian_filter1d(cH20, sigma=2)

y0 = np.hstack([cH0, cLi0, cBF40, cH20])
case_tag = f"{mode}_Ireq{i_app_request:.4f}".replace(".", "p")

# ---------- sparse Jacobian structure ----------
nvar = 4 * Nx
jac_sparsity = lil_matrix((nvar, nvar), dtype=int)

band = 10
for i in range(nvar):
    j0 = max(0, i - band)
    j1 = min(nvar, i + band + 1)
    jac_sparsity[i, j0:j1] = 1

jac_sparsity = jac_sparsity.tocsr()

# ---------- trapezoid compatibility ----------
try:
    trapz_rule = np.trapezoid
except AttributeError:
    trapz_rule = np.trapz

# ---------- helper functions ----------
def unpack_state(y):
    cH = np.maximum(y[:Nx], c_floor)
    cLi = np.maximum(y[Nx:2*Nx], c_floor)
    cBF4 = np.maximum(y[2*Nx:3*Nx], c_floor)
    cH2 = np.maximum(y[3*Nx:4*Nx], c_floor)
    return cH, cLi, cBF4, cH2

def compute_SO4_from_EN(cH, cLi, cBF4):
    cSO4 = 0.5 * (cH + cLi - cBF4 - cfix_H - cfix_L)
    cSO4 = np.nan_to_num(cSO4, nan=c_floor, posinf=c_floor, neginf=c_floor)
    return np.maximum(cSO4, c_floor)

def butler_volmer_current(i0, eta, alpha_a, alpha_c, a_ox=1.0, a_red=1.0):
    beta = F / (R * T)
    term_ox  = a_ox  * np.exp(np.clip(alpha_a * beta * eta, -50.0, 50.0))
    term_red = a_red * np.exp(np.clip(-alpha_c * beta * eta, -50.0, 50.0))
    return i0 * (term_ox - term_red)

def grad_face(c):
    raw = c[1:] - c[:-1]
    raw = np.nan_to_num(raw, nan=0.0, posinf=grad_raw_clip, neginf=-grad_raw_clip)
    raw = np.clip(raw, -grad_raw_clip, grad_raw_clip)
    g = raw / dx
    g = np.nan_to_num(g, nan=0.0, posinf=grad_clip, neginf=-grad_clip)
    return np.clip(g, -grad_clip, grad_clip)

def face_average(c):
    avg = 0.5 * (c[1:] + c[:-1])
    return np.nan_to_num(avg, nan=c_floor, posinf=c_floor, neginf=c_floor)

def build_reaction_profiles(cH, cLi, cH2):
    shape_H = np.zeros(Nx)
    shape_Li = np.zeros(Nx)

    if mode.lower() == "charge":
        eta_H = -eta_H_mag
        i_H_net = butler_volmer_current(
            i0_H, eta_H, alpha_a_H, alpha_c_H,
            a_ox=(np.maximum(cH2, c_floor) / c_ref_H2) ** m_H_ox,
            a_red=(np.maximum(cH, c_floor) / c_ref) ** m_H_red
        )
        i_H_net = np.nan_to_num(i_H_net, nan=0.0, posinf=0.0, neginf=0.0)
        shape_H[mask_AN] = a_v_H * np.maximum(0.0, -i_H_net[mask_AN])

        eta_Li = +eta_Li_mag
        i_Li_net = butler_volmer_current(
            i0_Li, eta_Li, alpha_a_Li, alpha_c_Li,
            a_ox=a_solid_ox ** m_Li_ox,
            a_red=(np.maximum(cLi, c_floor) / c_ref) ** m_Li_red * a_solid_red
        )
        i_Li_net = np.nan_to_num(i_Li_net, nan=0.0, posinf=0.0, neginf=0.0)
        shape_Li[mask_CA] = a_v_Li * np.maximum(0.0, i_Li_net[mask_CA])

        sign_H = -1.0
        sign_Li = +1.0

    else:
        eta_H = +eta_H_mag
        i_H_net = butler_volmer_current(
            i0_H, eta_H, alpha_a_H, alpha_c_H,
            a_ox=(np.maximum(cH2, c_floor) / c_ref_H2) ** m_H_ox,
            a_red=(np.maximum(cH, c_floor) / c_ref) ** m_H_red
        )
        i_H_net = np.nan_to_num(i_H_net, nan=0.0, posinf=0.0, neginf=0.0)
        shape_H[mask_AN] = a_v_H * np.maximum(0.0, i_H_net[mask_AN])

        eta_Li = -eta_Li_mag
        i_Li_net = butler_volmer_current(
            i0_Li, eta_Li, alpha_a_Li, alpha_c_Li,
            a_ox=a_solid_ox ** m_Li_ox,
            a_red=(np.maximum(cLi, c_floor) / c_ref) ** m_Li_red * a_solid_red
        )
        i_Li_net = np.nan_to_num(i_Li_net, nan=0.0, posinf=0.0, neginf=0.0)
        shape_Li[mask_CA] = a_v_Li * np.maximum(0.0, -i_Li_net[mask_CA])

        sign_H = +1.0
        sign_Li = -1.0

    shape_H = np.nan_to_num(shape_H, nan=0.0, posinf=0.0, neginf=0.0)
    shape_Li = np.nan_to_num(shape_Li, nan=0.0, posinf=0.0, neginf=0.0)

    cap_H = trapz_rule(shape_H, x)
    cap_Li = trapz_rule(shape_Li, x)

    i_cell = min(i_app_request, cap_H, cap_Li)

    jv_H = np.zeros(Nx)
    jv_Li = np.zeros(Nx)

    if cap_H > 0.0:
        jv_H = sign_H * i_cell * shape_H / cap_H

    if cap_Li > 0.0:
        jv_Li = sign_Li * i_cell * shape_Li / cap_Li

    jv_H = np.nan_to_num(jv_H, nan=0.0, posinf=0.0, neginf=0.0)
    jv_Li = np.nan_to_num(jv_Li, nan=0.0, posinf=0.0, neginf=0.0)

    return i_cell, cap_H, cap_Li, jv_H, jv_Li

def compute_i_ion_face(jv_H, jv_Li):
    src_charge = jv_H + jv_Li
    src_face = 0.5 * (src_charge[:-1] + src_charge[1:])

    i_face = np.zeros(Nx - 1)
    for k in range(1, Nx - 1):
        i_face[k] = i_face[k-1] + src_face[k-1] * dx

    return np.nan_to_num(i_face, nan=0.0, posinf=0.0, neginf=0.0)

def compute_dphi_dx_face(cH, cLi, cBF4, cSO4, i_ion_face):
    cHf   = face_average(cH)
    cLif  = face_average(cLi)
    cBF4f = face_average(cBF4)
    cSO4f = face_average(cSO4)

    dcH_dx   = grad_face(cH)
    dcLi_dx  = grad_face(cLi)
    dcBF4_dx = grad_face(cBF4)
    dcSO4_dx = grad_face(cSO4)

    num = (
        i_ion_face / F
        + zH   * DH_face   * dcH_dx
        + zLi  * DLi_face  * dcLi_dx
        + zBF4 * DBF4_face * dcBF4_dx
        + zSO4 * DSO4_face * dcSO4_dx
    )

    den = (
        (zH**2)   * DH_face   * cHf
        + (zLi**2)  * DLi_face  * cLif
        + (zBF4**2) * DBF4_face * cBF4f
        + (zSO4**2) * DSO4_face * cSO4f
    )

    num = np.nan_to_num(num, nan=0.0, posinf=0.0, neginf=0.0)
    den = np.nan_to_num(den, nan=den_floor, posinf=den_floor, neginf=den_floor)
    den = np.maximum(den, den_floor)

    dphi_dx = -(R * T / F) * num / den
    dphi_dx = np.nan_to_num(dphi_dx, nan=0.0, posinf=dphi_clip, neginf=-dphi_clip)
    dphi_dx = np.clip(dphi_dx, -dphi_clip, dphi_clip)

    bad = ~np.isfinite(dphi_dx)
    if np.any(bad):
        dphi_dx[bad] = 0.0

    return dphi_dx

def reconstruct_phi_from_field(dphi_dx_face, phi0=0.0):
    phi = np.zeros(Nx)
    phi[0] = phi0
    for i in range(Nx - 1):
        phi[i+1] = phi[i] + dphi_dx_face[i] * dx
    return np.nan_to_num(phi, nan=0.0, posinf=0.0, neginf=0.0)

def face_flux_from_field(c, D_face, z, dphi_dx_face):
    c = np.maximum(c, c_floor)
    dc_dx_face = grad_face(c)
    c_face = face_average(c)

    migr = (z * D_face * F / (R * T)) * c_face * dphi_dx_face
    migr = np.nan_to_num(migr, nan=0.0, posinf=migr_clip, neginf=-migr_clip)
    migr = np.clip(migr, -migr_clip, migr_clip)

    J = -D_face * dc_dx_face - migr
    J = np.nan_to_num(J, nan=0.0, posinf=flux_clip, neginf=-flux_clip)
    J = np.clip(J, -flux_clip, flux_clip)

    return J

def face_flux_neutral(c, D_face):
    c = np.maximum(c, c_floor)
    dc_dx_face = grad_face(c)
    J = -D_face * dc_dx_face
    J = np.nan_to_num(J, nan=0.0, posinf=flux_clip, neginf=-flux_clip)
    J = np.clip(J, -flux_clip, flux_clip)
    return J

def divergence_from_faces(J_face, J_left, J_right):
    dJdx = np.zeros(Nx)
    dJdx[0] = (J_face[0] - J_left) / dx
    dJdx[1:-1] = (J_face[1:] - J_face[:-1]) / dx
    dJdx[-1] = (J_right - J_face[-1]) / dx
    dJdx = np.nan_to_num(dJdx, nan=0.0, posinf=1e20, neginf=-1e20)
    return dJdx

# ---------- RHS ----------
def rhs(t, y):
    cH, cLi, cBF4, cH2 = unpack_state(y)
    cSO4 = compute_SO4_from_EN(cH, cLi, cBF4)

    i_cell, cap_H, cap_Li, jv_H, jv_Li = build_reaction_profiles(cH, cLi, cH2)
    i_ion_face = compute_i_ion_face(jv_H, jv_Li)
    dphi_dx_face = compute_dphi_dx_face(cH, cLi, cBF4, cSO4, i_ion_face)

    JH_face   = face_flux_from_field(cH,   DH_face,   zH,   dphi_dx_face)
    JLi_face  = face_flux_from_field(cLi,  DLi_face,  zLi,  dphi_dx_face)
    JBF4_face = face_flux_from_field(cBF4, DBF4_face, zBF4, dphi_dx_face)
    JH2_face  = face_flux_neutral(cH2, DH2_face)

    JH_left = JH_right = 0.0
    JLi_left = JLi_right = 0.0
    JBF4_left = JBF4_right = 0.0
    JH2_left = JH2_right = 0.0

    dJH_dx   = divergence_from_faces(JH_face,   JH_left,   JH_right)
    dJLi_dx  = divergence_from_faces(JLi_face,  JLi_left,  JLi_right)
    dJBF4_dx = divergence_from_faces(JBF4_face, JBF4_left, JBF4_right)
    dJH2_dx  = divergence_from_faces(JH2_face,  JH2_left,  JH2_right)

    S_H   = jv_H / F
    S_H2  = -0.5 * jv_H / F
    S_Li  = jv_Li / F
    S_BF4 = np.zeros(Nx)

    dcH_dt   = -dJH_dx   + S_H
    dcLi_dt  = -dJLi_dx  + S_Li
    dcBF4_dt = -dJBF4_dx + S_BF4
    dcH2_dt  = -dJH2_dx  + S_H2

    out = np.hstack([dcH_dt, dcLi_dt, dcBF4_dt, dcH2_dt])
    out = np.nan_to_num(out, nan=0.0, posinf=1e20, neginf=-1e20)
    return out

# ---------- time stepping ----------
t_chunk = 0.5
max_time = 200.0

saved_states = []
saved_times = []
times = []
max_rates = []
max_deltas = []
i_cells = []

t0 = 0.0
y_current = y0.copy()

while t0 < max_time:
    y_previous = y_current.copy()

    sol_chunk = solve_ivp(
        rhs,
        (t0, t0 + t_chunk),
        y_current,
        method="BDF",
        t_eval=[t0 + t_chunk],
        atol=1e-7,
        rtol=1e-5,
        jac_sparsity=jac_sparsity,
    )

    if not sol_chunk.success:
        print("Solver failed at t =", t0)
        print(sol_chunk.message)
        break

    y_current = sol_chunk.y[:, -1].copy()
    y_current = np.maximum(y_current, c_floor)
    t0 = sol_chunk.t[-1]

    saved_states.append(y_current.copy())
    saved_times.append(t0)

    dydt = rhs(t0, y_current)
    max_rate = np.max(np.abs(dydt))
    max_delta = np.max(np.abs(y_current - y_previous))

    cH_now, cLi_now, cBF4_now, cH2_now = unpack_state(y_current)
    i_cell, cap_H, cap_Li, _, _ = build_reaction_profiles(cH_now, cLi_now, cH2_now)

    times.append(t0)
    max_rates.append(max_rate)
    max_deltas.append(max_delta)
    i_cells.append(i_cell)

    print(
        f"t = {t0:.1f} s   "
        f"i_cell = {i_cell:.3e} A/m^2   "
        f"cap_H = {cap_H:.3e}   "
        f"cap_Li = {cap_Li:.3e}   "
        f"max|dc/dt| = {max_rate:.3e}"
    )

    if np.isnan(y_current).any() or np.isinf(y_current).any():
        print("Stopping: NaN or Inf detected")
        break

# ---------- final state ----------
cH_raw, cLi_raw, cBF4_raw, cH2_raw = unpack_state(y_current)
cSO4_raw = compute_SO4_from_EN(cH_raw, cLi_raw, cBF4_raw)

i_cell, cap_H, cap_Li, jv_H_final, jv_Li_final = build_reaction_profiles(cH_raw, cLi_raw, cH2_raw)
i_ion_face_final = compute_i_ion_face(jv_H_final, jv_Li_final)
dphi_dx_face_final = compute_dphi_dx_face(cH_raw, cLi_raw, cBF4_raw, cSO4_raw, i_ion_face_final)
phi_final = reconstruct_phi_from_field(dphi_dx_face_final, phi0=0.0)

en_residual = cH_raw + cLi_raw - cBF4_raw - 2.0 * cSO4_raw - cfix_H - cfix_L

print("\nFinal current summary:")
print(f"  requested current = {i_app_request:.6e} A/m^2")
print(f"  actual current    = {i_cell:.6e} A/m^2")
print(f"  H capacity        = {cap_H:.6e} A/m^2")
print(f"  Li capacity       = {cap_Li:.6e} A/m^2")

# ---------- plotting ----------
cH_plot    = cH_raw / 1000.0
cLi_plot   = cLi_raw / 1000.0
cBF4_plot  = cBF4_raw / 1000.0
cSO4_plot  = cSO4_raw / 1000.0
cH2_plot   = cH2_raw / 1000.0
cfixH_plot = cfix_H / 1000.0
cfixL_plot = cfix_L / 1000.0

title_time = f"{t0:.1f}"

plt.figure(figsize=(9, 5))
plt.plot(x * 1e6, cH_plot, label="H+")
plt.plot(x * 1e6, cLi_plot, label="Li+")
plt.plot(x * 1e6, cBF4_plot, label="BF4-")
plt.plot(x * 1e6, cSO4_plot, label="SO4^2-")
plt.plot(x * 1e6, cH2_plot, label="H2")
plt.plot(x * 1e6, cfixH_plot, "--", label="SO3_fix-")
plt.plot(x * 1e6, cfixL_plot, "--", label="XLi_fix-")

for xx in [x1, x2, x3, x4]:
    plt.axvline(xx * 1e6, ls="--", lw=1, color="k")

plt.xlabel("x (microns)")
plt.ylabel("Concentration (M)")
plt.title(f"5-region electroneutral BV profiles at t={title_time} s")
plt.legend()
plt.tight_layout()
plt.savefig(f"{output_dir}/profiles_{case_tag}.png", dpi=300)
plt.close()

plt.figure(figsize=(9, 5))
plt.plot(x * 1e6, en_residual)
for xx in [x1, x2, x3, x4]:
    plt.axvline(xx * 1e6, ls="--", lw=1, color="k")
plt.xlabel("x (microns)")
plt.ylabel("EN residual (mol/m^3)")
plt.title("Electroneutrality residual")
plt.tight_layout()
plt.savefig(f"{output_dir}/en_residual_{case_tag}.png", dpi=300)
plt.close()

plt.figure(figsize=(9, 5))
plt.plot(x * 1e6, phi_final)
for xx in [x1, x2, x3, x4]:
    plt.axvline(xx * 1e6, ls="--", lw=1, color="k")
plt.xlabel("x (microns)")
plt.ylabel("phi (V)")
plt.title("Electrolyte potential from electroneutral field")
plt.tight_layout()
plt.savefig(f"{output_dir}/potential_{case_tag}.png", dpi=300)
plt.close()

plt.figure(figsize=(9, 5))
plt.plot(x * 1e6, jv_H_final, label="jv_H")
plt.plot(x * 1e6, jv_Li_final, label="jv_Li")
for xx in [x1, x2, x3, x4]:
    plt.axvline(xx * 1e6, ls="--", lw=1, color="k")
plt.xlabel("x (microns)")
plt.ylabel("Volumetric faradaic current (A/m^3)")
plt.title("Distributed electrode reaction profiles")
plt.legend()
plt.tight_layout()
plt.savefig(f"{output_dir}/reaction_profiles_{case_tag}.png", dpi=300)
plt.close()

print("\nSaved:")
print(f"  {output_dir}/profiles_{case_tag}.png")
print(f"  {output_dir}/en_residual_{case_tag}.png")
print(f"  {output_dir}/potential_{case_tag}.png")
print(f"  {output_dir}/reaction_profiles_{case_tag}.png")

# ---------- animation ----------
if len(saved_states) > 0:
    all_vals = []
    for state in saved_states:
        cHk, cLik, cBF4k, cH2k = unpack_state(state)
        cSO4k = compute_SO4_from_EN(cHk, cLik, cBF4k)
        all_vals.extend([
            cHk / 1000.0,
            cLik / 1000.0,
            cBF4k / 1000.0,
            cSO4k / 1000.0,
            cH2k / 1000.0,
            cfixH_plot,
            cfixL_plot
        ])

    all_vals = np.concatenate([arr.ravel() for arr in all_vals])
    ymin = np.min(all_vals)
    ymax = np.max(all_vals)
    ypad = 0.05 * (ymax - ymin) if ymax > ymin else 1e-6

    gif_frames = []
    for k, (tk, state) in enumerate(zip(saved_times, saved_states)):
        cHk, cLik, cBF4k, cH2k = unpack_state(state)
        cSO4k = compute_SO4_from_EN(cHk, cLik, cBF4k)

        fig, ax = plt.subplots(figsize=(9, 5))
        ax.plot(x * 1e6, cHk / 1000.0, label="H+")
        ax.plot(x * 1e6, cLik / 1000.0, label="Li+")
        ax.plot(x * 1e6, cBF4k / 1000.0, label="BF4-")
        ax.plot(x * 1e6, cSO4k / 1000.0, label="SO4^2-")
        ax.plot(x * 1e6, cH2k / 1000.0, label="H2")
        ax.plot(x * 1e6, cfixH_plot, "--", label="SO3_fix-")
        ax.plot(x * 1e6, cfixL_plot, "--", label="XLi_fix-")

        for xx in [x1, x2, x3, x4]:
            ax.axvline(xx * 1e6, ls="--", lw=1, color="k")

        ax.set_xlabel("x (microns)")
        ax.set_ylabel("Concentration (M)")
        ax.set_title(
            f"5-region electroneutral BV run at t={tk:.1f} s\n"
            f"mode={mode}, i_req={i_app_request} A/m^2"
        )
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