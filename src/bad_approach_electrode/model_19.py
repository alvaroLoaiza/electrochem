# tried to keep SO4= away from the electrode zones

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
# | ANODE (15 um) | SLM-H (70 um) | SLM-B (20 um) |
# | SLM-L (20 um) | CATHODE (40 um) |
#
# Main design choices in this version:
# - finite electrode thickness is kept in the geometry
# - reactions are INTERFACIAL, not volumetric
#   * H/H2 BV at ANODE | SLM-H
#   * Li BV  at SLM-L | CATHODE
# - SO4^2- is algebraic ONLY in SLM-B
# - outside SLM-B, SO4^2- is a tiny background
# - BF4- is strongly disfavored outside SLM-B
# - H2 is strongly confined to ANODE + SLM-H
# - fixed charges in SLM-H and SLM-L
# - initial compensation by H+ in SLM-H and Li+ in SLM-L
# ============================================================

# ---------- output ----------
output_dir = "EN_mod10_5regions_piecewise_EN_H2confined"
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

Nx = 220
x = np.linspace(0.0, Ltot, Nx)
dx = x[1] - x[0]
x_face = 0.5 * (x[:-1] + x[1:])

x1 = L_AN
x2 = L_AN + L_H
x3 = L_AN + L_H + L_B
x4 = L_AN + L_H + L_B + L_L

mask_AN = x <= x1 + 1e-15
mask_H  = (x > x1) & (x <= x2 + 1e-15)
mask_B  = (x > x2) & (x <= x3 + 1e-15)
mask_L  = (x > x3) & (x <= x4 + 1e-15)
mask_CA = x > x4

# internal reaction faces
iface_H = np.argmin(np.abs(x_face - x1))  # ANODE | SLM-H
iface_Li = np.argmin(np.abs(x_face - x4)) # SLM-L | CATHODE

# ---------- charges ----------
zH, zLi, zBF4, zSO4, zH2 = +1, +1, -1, -2, 0

# ---------- diffusivities ----------
DH_node   = np.zeros(Nx)
DLi_node  = np.zeros(Nx)
DBF4_node = np.zeros(Nx)
DSO4_node = np.zeros(Nx)
DH2_node  = np.zeros(Nx)

# ANODE
DH_node[mask_AN]   = 2.0e-8
DLi_node[mask_AN]  = 1.0e-11
DBF4_node[mask_AN] = 1.0e-14
DSO4_node[mask_AN] = 1.0e-14
DH2_node[mask_AN]  = 1.0e-8

# SLM-H
DH_node[mask_H]   = 2.0e-8
DLi_node[mask_H]  = 3.0e-11
DBF4_node[mask_H] = 1.0e-14
DSO4_node[mask_H] = 1.0e-14
DH2_node[mask_H]  = 5.0e-9

# SLM-B
DH_node[mask_B]   = 5.0e-9
DLi_node[mask_B]  = 8.0e-9
DBF4_node[mask_B] = 1.0e-9
DSO4_node[mask_B] = 5.0e-10
DH2_node[mask_B]  = 1.0e-13

# SLM-L
DH_node[mask_L]   = 1.0e-11
DLi_node[mask_L]  = 1.2e-8
DBF4_node[mask_L] = 1.0e-14
DSO4_node[mask_L] = 1.0e-14
DH2_node[mask_L]  = 1.0e-15

# CATHODE
DH_node[mask_CA]   = 1.0e-11
DLi_node[mask_CA]  = 1.0e-8
DBF4_node[mask_CA] = 1.0e-14
DSO4_node[mask_CA] = 1.0e-14
DH2_node[mask_CA]  = 1.0e-15

def harmonic_mean(a, b, floor=1e-30):
    a = np.maximum(a, floor)
    b = np.maximum(b, floor)
    return 2.0 * a * b / (a + b)

DH_face   = harmonic_mean(DH_node[:-1],   DH_node[1:])
DLi_face  = harmonic_mean(DLi_node[:-1],  DLi_node[1:])
DBF4_face = harmonic_mean(DBF4_node[:-1], DBF4_node[1:])
DSO4_face = harmonic_mean(DSO4_node[:-1], DSO4_node[1:])
DH2_face  = harmonic_mean(DH2_node[:-1],  DH2_node[1:])

# ---------- utilities ----------
def M_to_molm3(c_M):
    return 1000.0 * c_M

# ---------- fixed charge ----------
cfix_H_M = 0.050
cfix_L_M = 0.060

cfix_H = np.zeros(Nx)
cfix_L = np.zeros(Nx)

cfix_H[mask_H] = M_to_molm3(cfix_H_M)
cfix_L[mask_L] = M_to_molm3(cfix_L_M)

# ---------- initial species ----------
# small background values outside where species "belong"
c_bg_M = 1e-5

# ANODE
cH_AN_M   = 0.0010
cLi_AN_M  = c_bg_M
cBF4_AN_M = c_bg_M
cSO4_AN_M = c_bg_M
cH2_AN_M  = 0.0020

# SLM-H
cH_H_free_M   = 0.0010
cLi_H_M       = c_bg_M
cBF4_H_M      = c_bg_M
cSO4_H_M      = c_bg_M
cH2_H_M       = 0.0010

# SLM-B
cH_B_M   = 0.049118
cLi_B_M  = 0.060987
cBF4_B_M = 0.018343
# SO4 in B will be computed from EN at runtime, but set initial seed:
cSO4_B_M = 0.045880
cH2_B_M  = c_bg_M

# SLM-L
cH_L_M        = c_bg_M
cLi_L_free_M  = 0.0010
cBF4_L_M      = c_bg_M
cSO4_L_M      = c_bg_M
cH2_L_M       = c_bg_M

# CATHODE
cH_CA_M   = c_bg_M
cLi_CA_M  = 0.0020
cBF4_CA_M = c_bg_M
cSO4_CA_M = c_bg_M
cH2_CA_M  = c_bg_M

# initial arrays
cH0   = np.full(Nx, M_to_molm3(c_bg_M))
cLi0  = np.full(Nx, M_to_molm3(c_bg_M))
cBF40 = np.full(Nx, M_to_molm3(c_bg_M))
cSO40 = np.full(Nx, M_to_molm3(c_bg_M))
cH20  = np.full(Nx, M_to_molm3(c_bg_M))

# ANODE
cH0[mask_AN]   = M_to_molm3(cH_AN_M)
cLi0[mask_AN]  = M_to_molm3(cLi_AN_M)
cBF40[mask_AN] = M_to_molm3(cBF4_AN_M)
cSO40[mask_AN] = M_to_molm3(cSO4_AN_M)
cH20[mask_AN]  = M_to_molm3(cH2_AN_M)

# SLM-H
cH0[mask_H]   = M_to_molm3(cH_H_free_M)
cLi0[mask_H]  = M_to_molm3(cLi_H_M)
cBF40[mask_H] = M_to_molm3(cBF4_H_M)
cSO40[mask_H] = M_to_molm3(cSO4_H_M)
cH20[mask_H]  = M_to_molm3(cH2_H_M)

# SLM-B
cH0[mask_B]   = M_to_molm3(cH_B_M)
cLi0[mask_B]  = M_to_molm3(cLi_B_M)
cBF40[mask_B] = M_to_molm3(cBF4_B_M)
cSO40[mask_B] = M_to_molm3(cSO4_B_M)
cH20[mask_B]  = M_to_molm3(cH2_B_M)

# SLM-L
cH0[mask_L]   = M_to_molm3(cH_L_M)
cLi0[mask_L]  = M_to_molm3(cLi_L_free_M)
cBF40[mask_L] = M_to_molm3(cBF4_L_M)
cSO40[mask_L] = M_to_molm3(cSO4_L_M)
cH20[mask_L]  = M_to_molm3(cH2_L_M)

# CATHODE
cH0[mask_CA]   = M_to_molm3(cH_CA_M)
cLi0[mask_CA]  = M_to_molm3(cLi_CA_M)
cBF40[mask_CA] = M_to_molm3(cBF4_CA_M)
cSO40[mask_CA] = M_to_molm3(cSO4_CA_M)
cH20[mask_CA]  = M_to_molm3(cH2_CA_M)

# ---------- initial compensation ----------
# add cation compensation in fixed-charge layers
comp_frac_H = 0.90
comp_frac_L = 0.90

cH0[mask_H]  += comp_frac_H * cfix_H[mask_H]
cLi0[mask_L] += comp_frac_L * cfix_L[mask_L]

# mild smoothing for mobile species only
cH0   = gaussian_filter1d(cH0, sigma=2)
cLi0  = gaussian_filter1d(cLi0, sigma=2)
cBF40 = gaussian_filter1d(cBF40, sigma=2)
cH20  = gaussian_filter1d(cH20, sigma=2)

# keep sulfate mostly piecewise/background at start
cSO40 = gaussian_filter1d(cSO40, sigma=1)

# ---------- state ----------
y0 = np.hstack([cH0, cLi0, cBF40, cH20])

# ---------- numerical guards ----------
c_floor = 1.0
c_cap = 2.0e5
den_floor = 1e-8

dphi_clip = 1e3
flux_clip = 1e3
migr_clip = 1e3
rhs_clip = 1e6

# ---------- BV parameters ----------
# H reaction at ANODE | SLM-H
i0_H = 0.05
alpha_a_H = 0.5
alpha_c_H = 0.5
eta_H_mag = 0.20

# Li reaction at SLM-L | CATHODE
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

# ---------- helpers ----------
def unpack_state(y):
    cH = np.clip(y[:Nx], c_floor, c_cap)
    cLi = np.clip(y[Nx:2*Nx], c_floor, c_cap)
    cBF4 = np.clip(y[2*Nx:3*Nx], c_floor, c_cap)
    cH2 = np.clip(y[3*Nx:4*Nx], c_floor, c_cap)
    return cH, cLi, cBF4, cH2

def compute_SO4_piecewise(cH, cLi, cBF4):
    """
    SO4 is only algebraic in SLM-B.
    Outside SLM-B it stays at a tiny background.
    """
    cSO4 = np.full(Nx, M_to_molm3(c_bg_M))

    cSO4_B = 0.5 * (
        cH[mask_B] + cLi[mask_B] - cBF4[mask_B]
    )
    cSO4_B = np.nan_to_num(cSO4_B, nan=c_floor, posinf=c_floor, neginf=c_floor)
    cSO4[mask_B] = np.clip(cSO4_B, c_floor, c_cap)

    return cSO4

def butler_volmer_current(i0, eta, alpha_a, alpha_c, a_ox=1.0, a_red=1.0):
    beta = F / (R * T)
    term_ox  = a_ox  * np.exp(np.clip(alpha_a * beta * eta, -50.0, 50.0))
    term_red = a_red * np.exp(np.clip(-alpha_c * beta * eta, -50.0, 50.0))
    return i0 * (term_ox - term_red)

def grad_face(c):
    g = (c[1:] - c[:-1]) / dx
    g = np.nan_to_num(g, nan=0.0, posinf=1e8, neginf=-1e8)
    return np.clip(g, -1e8, 1e8)

def face_average(c):
    a = 0.5 * (c[1:] + c[:-1])
    a = np.nan_to_num(a, nan=c_floor, posinf=c_cap, neginf=c_floor)
    return np.clip(a, c_floor, c_cap)

def compute_dphi_dx_face(cH, cLi, cBF4, cSO4, i_target):
    cHf   = face_average(cH)
    cLif  = face_average(cLi)
    cBF4f = face_average(cBF4)
    cSO4f = face_average(cSO4)

    dcH_dx   = grad_face(cH)
    dcLi_dx  = grad_face(cLi)
    dcBF4_dx = grad_face(cBF4)
    dcSO4_dx = grad_face(cSO4)

    num = (
        i_target / F
        + zH   * DH_face   * dcH_dx
        + zLi  * DLi_face  * dcLi_dx
        + zBF4 * DBF4_face * dcBF4_dx
        + zSO4 * DSO4_face * dcSO4_dx
    )

    den = (
        (zH**2)   * DH_face   * cHf
        + (zLi**2) * DLi_face * cLif
        + (zBF4**2) * DBF4_face * cBF4f
        + (zSO4**2) * DSO4_face * cSO4f
    )

    den = np.maximum(np.nan_to_num(den, nan=den_floor, posinf=den_floor, neginf=den_floor), den_floor)
    num = np.nan_to_num(num, nan=0.0, posinf=0.0, neginf=0.0)

    dphi_dx = -(R * T / F) * num / den
    dphi_dx = np.nan_to_num(dphi_dx, nan=0.0, posinf=dphi_clip, neginf=-dphi_clip)
    return np.clip(dphi_dx, -dphi_clip, dphi_clip)

def reconstruct_phi_from_field(dphi_dx_face, phi0=0.0):
    phi = np.zeros(Nx)
    phi[0] = phi0
    for i in range(Nx - 1):
        phi[i+1] = phi[i] + dphi_dx_face[i] * dx
    return np.nan_to_num(phi, nan=0.0, posinf=0.0, neginf=0.0)

def face_flux_from_field(c, D_face, z, dphi_dx_face):
    dc_dx_face = grad_face(c)
    c_face = face_average(c)

    migr = (z * D_face * F / (R * T)) * c_face * dphi_dx_face
    migr = np.nan_to_num(migr, nan=0.0, posinf=migr_clip, neginf=-migr_clip)
    migr = np.clip(migr, -migr_clip, migr_clip)

    J = -D_face * dc_dx_face - migr
    J = np.nan_to_num(J, nan=0.0, posinf=flux_clip, neginf=-flux_clip)
    return np.clip(J, -flux_clip, flux_clip)

def face_flux_neutral(c, D_face):
    dc_dx_face = grad_face(c)
    J = -D_face * dc_dx_face
    J = np.nan_to_num(J, nan=0.0, posinf=flux_clip, neginf=-flux_clip)
    return np.clip(J, -flux_clip, flux_clip)

def divergence_from_faces(J_face, J_left, J_right):
    out = np.zeros(Nx)
    out[0] = (J_face[0] - J_left) / dx
    out[1:-1] = (J_face[1:] - J_face[:-1]) / dx
    out[-1] = (J_right - J_face[-1]) / dx
    out = np.nan_to_num(out, nan=0.0, posinf=rhs_clip, neginf=-rhs_clip)
    return np.clip(out, -rhs_clip, rhs_clip)

def get_boundary_reaction_fluxes(cH, cLi, cH2):
    """
    Interfacial BV:
    - H/H2 at ANODE | SLM-H face
    - Li at SLM-L | CATHODE face
    """

    # evaluate near reaction interfaces
    cH_Hside = cH[iface_H + 1]
    cH2_Hside = cH2[iface_H + 1]
    cLi_Lside = cLi[iface_Li]
    # could also use cathode-side or averages; this is just a stable choice

    a_H_ox  = (np.maximum(cH2_Hside, c_floor) / c_ref_H2) ** m_H_ox
    a_H_red = (np.maximum(cH_Hside, c_floor) / c_ref) ** m_H_red

    a_Li_ox  = a_solid_ox ** m_Li_ox
    a_Li_red = (np.maximum(cLi_Lside, c_floor) / c_ref) ** m_Li_red * a_solid_red

    if mode.lower() == "charge":
        # ANODE|SLM-H : H+ + e- -> 1/2 H2
        eta_H = -eta_H_mag
        i_H_net = butler_volmer_current(
            i0_H, eta_H, alpha_a_H, alpha_c_H,
            a_ox=a_H_ox, a_red=a_H_red
        )
        iH_lim = max(0.0, -i_H_net)

        # SLM-L|CATHODE : oxidation of Li host -> Li+
        eta_Li = +eta_Li_mag
        i_Li_net = butler_volmer_current(
            i0_Li, eta_Li, alpha_a_Li, alpha_c_Li,
            a_ox=a_Li_ox, a_red=a_Li_red
        )
        iLi_lim = max(0.0, i_Li_net)

        i_mag = min(i_app_request, iH_lim, iLi_lim)
        i_target = -i_mag

    else:
        # discharge
        eta_H = +eta_H_mag
        i_H_net = butler_volmer_current(
            i0_H, eta_H, alpha_a_H, alpha_c_H,
            a_ox=a_H_ox, a_red=a_H_red
        )
        iH_lim = max(0.0, i_H_net)

        eta_Li = -eta_Li_mag
        i_Li_net = butler_volmer_current(
            i0_Li, eta_Li, alpha_a_Li, alpha_c_Li,
            a_ox=a_Li_ox, a_red=a_Li_red
        )
        iLi_lim = max(0.0, -i_Li_net)

        i_mag = min(i_app_request, iH_lim, iLi_lim)
        i_target = +i_mag

    # interfacial species fluxes
    # use sign convention: positive J = +x direction
    # H reaction at iface_H:
    JH_reac = i_target / F
    JH2_reac = -0.5 * JH_reac

    # Li reaction at iface_Li:
    JLi_reac = -i_target / F

    return i_mag, iH_lim, iLi_lim, i_target, JH_reac, JH2_reac, JLi_reac

# ---------- RHS ----------
def rhs(t, y):
    cH, cLi, cBF4, cH2 = unpack_state(y)
    cSO4 = compute_SO4_piecewise(cH, cLi, cBF4)

    i_mag, iH_lim, iLi_lim, i_target, JH_reac, JH2_reac, JLi_reac = get_boundary_reaction_fluxes(
        cH, cLi, cH2
    )

    dphi_dx_face = compute_dphi_dx_face(cH, cLi, cBF4, cSO4, i_target)

    JH_face   = face_flux_from_field(cH,   DH_face,   zH,   dphi_dx_face)
    JLi_face  = face_flux_from_field(cLi,  DLi_face,  zLi,  dphi_dx_face)
    JBF4_face = face_flux_from_field(cBF4, DBF4_face, zBF4, dphi_dx_face)
    JH2_face  = face_flux_neutral(cH2, DH2_face)

    # impose interfacial BV by overriding those specific faces
    JH_face[iface_H]  = JH_reac
    JH2_face[iface_H] = JH2_reac
    JLi_face[iface_Li] = JLi_reac

    # zero-flux at extreme ends
    dJH_dx   = divergence_from_faces(JH_face,   0.0, 0.0)
    dJLi_dx  = divergence_from_faces(JLi_face,  0.0, 0.0)
    dJBF4_dx = divergence_from_faces(JBF4_face, 0.0, 0.0)
    dJH2_dx  = divergence_from_faces(JH2_face,  0.0, 0.0)

    dcH_dt   = -dJH_dx
    dcLi_dt  = -dJLi_dx
    dcBF4_dt = -dJBF4_dx
    dcH2_dt  = -dJH2_dx

    out = np.hstack([dcH_dt, dcLi_dt, dcBF4_dt, dcH2_dt])
    out = np.nan_to_num(out, nan=0.0, posinf=rhs_clip, neginf=-rhs_clip)
    return np.clip(out, -rhs_clip, rhs_clip)

# ---------- sparse Jacobian structure ----------
nvar = 4 * Nx
jac_sparsity = lil_matrix((nvar, nvar), dtype=int)
band = 8
for i in range(nvar):
    j0 = max(0, i - band)
    j1 = min(nvar, i + band + 1)
    jac_sparsity[i, j0:j1] = 1
jac_sparsity = jac_sparsity.tocsr()

# ---------- time integration ----------
t_chunk = 0.2
max_time = 50.0

saved_states = []
saved_times = []
times = []
max_rates = []

t0 = 0.0
y_current = y0.copy()

while t0 < max_time:
    sol_chunk = solve_ivp(
        rhs,
        (t0, t0 + t_chunk),
        y_current,
        method="BDF",
        t_eval=[t0 + t_chunk],
        atol=1e-7,
        rtol=1e-5,
        jac_sparsity=jac_sparsity,
        max_step=0.05,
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

    dydt = rhs(t0, y_current)
    max_rate = np.max(np.abs(dydt))

    cH_now, cLi_now, cBF4_now, cH2_now = unpack_state(y_current)
    i_mag, iH_lim, iLi_lim, _, _, _, _ = get_boundary_reaction_fluxes(cH_now, cLi_now, cH2_now)

    times.append(t0)
    max_rates.append(max_rate)

    print(
        f"t = {t0:.1f} s   "
        f"i_act = {i_mag:.3e} A/m^2   "
        f"iH_lim = {iH_lim:.3e}   "
        f"iLi_lim = {iLi_lim:.3e}   "
        f"max|dc/dt| = {max_rate:.3e}"
    )

    if np.isnan(y_current).any() or np.isinf(y_current).any():
        print("Stopping: NaN or Inf detected")
        break

# ---------- final state ----------
cH, cLi, cBF4, cH2 = unpack_state(y_current)
cSO4 = compute_SO4_piecewise(cH, cLi, cBF4)

# piecewise residual for plotting
en_residual = np.zeros(Nx)
# in SLM-H: H should mainly neutralize fixed charge
en_residual[mask_H] = cH[mask_H] - cfix_H[mask_H]
# in SLM-B: full EN
en_residual[mask_B] = cH[mask_B] + cLi[mask_B] - cBF4[mask_B] - 2.0 * cSO4[mask_B]
# in SLM-L: Li should mainly neutralize fixed charge
en_residual[mask_L] = cLi[mask_L] - cfix_L[mask_L]
# electrodes left at 0 residual by construction for plotting simplicity

dphi_dx_face_final = compute_dphi_dx_face(cH, cLi, cBF4, cSO4, i_app_request)
phi_final = reconstruct_phi_from_field(dphi_dx_face_final, phi0=0.0)

# ---------- plots ----------
cH_plot    = cH / 1000.0
cLi_plot   = cLi / 1000.0
cBF4_plot  = cBF4 / 1000.0
cSO4_plot  = cSO4 / 1000.0
cH2_plot   = cH2 / 1000.0
cfixH_plot = cfix_H / 1000.0
cfixL_plot = cfix_L / 1000.0

plt.figure(figsize=(10, 5))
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
plt.title(f"Piecewise-EN 5-region result at t = {t0:.1f} s")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "profiles.png"), dpi=300)
plt.close()

plt.figure(figsize=(10, 5))
plt.plot(x * 1e6, en_residual)
for xx in [x1, x2, x3, x4]:
    plt.axvline(xx * 1e6, ls="--", lw=1, color="k")
plt.xlabel("x (microns)")
plt.ylabel("Residual (mol/m^3)")
plt.title("Piecewise electroneutrality residual")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "en_residual.png"), dpi=300)
plt.close()

plt.figure(figsize=(10, 5))
plt.plot(x * 1e6, phi_final)
for xx in [x1, x2, x3, x4]:
    plt.axvline(xx * 1e6, ls="--", lw=1, color="k")
plt.xlabel("x (microns)")
plt.ylabel("phi (V)")
plt.title("Electrolyte potential")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "potential.png"), dpi=300)
plt.close()

print("\nSaved:")
print(os.path.join(output_dir, "profiles.png"))
print(os.path.join(output_dir, "en_residual.png"))
print(os.path.join(output_dir, "potential.png"))

# ---------- GIF ----------
if len(saved_states) > 0:
    all_vals = []
    for state in saved_states:
        cHk, cLik, cBF4k, cH2k = unpack_state(state)
        cSO4k = compute_SO4_piecewise(cHk, cLik, cBF4k)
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
        cSO4k = compute_SO4_piecewise(cHk, cLik, cBF4k)

        fig, ax = plt.subplots(figsize=(10, 5))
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
            f"Piecewise-EN 5-region run at t={tk:.1f} s\n"
            f"mode={mode}, i_req={i_app_request} A/m^2"
        )
        ax.set_ylim(ymin - ypad, ymax + 1.15 * ypad)
        ax.legend()
        plt.tight_layout()

        frame_path = os.path.join(frames_dir, f"frame_{k:04d}.png")
        fig.savefig(frame_path, dpi=200)
        plt.close(fig)
        gif_frames.append(imageio.imread(frame_path))

    gif_path = os.path.join(output_dir, "concentration_animation.gif")
    imageio.mimsave(gif_path, gif_frames, duration=0.4)
    print(gif_path)
else:
    print("No saved states available for animation.")