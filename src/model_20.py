#follows model 15 but with counter ions for fixed charges 
# and H2 confined to SML-H via Diffusivity

# ============================================================
# Electroneutral 3-region dual-ion battery model
# STABILIZED VERSION
#
# Regions:
#   A = SML-H
#   B = SML-B
#   C = SML-Li
#
# Boundary electrodes:
#   left  boundary: H+ + e- <-> 1/2 H2   (Butler-Volmer)
#   right boundary: Li+ + e- + MoS2 <-> LixMoS2   (Butler-Volmer)
#
# Main physical / numerical choices:
# ----------------------------------
# 1) H2 is restrained mainly to SML-H by using very small diffusivity
#    in SML-B and essentially zero in SML-Li.
#
# 2) Fixed negative charges in SML-H and SML-Li are reduced, and
#    matching initial H+ / Li+ compensation is added.
#
# 3) SO4^2- is NOT a global charge accountant:
#      - in SML-B: computed from electroneutrality
#      - outside SML-B: tiny background only
#
# 4) Field reconstruction is stabilized by:
#      - larger denominator floor
#      - hard clipping of dphi/dx
#      - hard clipping of migration term
#      - hard clipping of RHS
#      - sparse Jacobian pattern
# ============================================================

import numpy as np
from scipy.integrate import solve_ivp
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import lil_matrix
import matplotlib.pyplot as plt
import os
import imageio.v2 as imageio

# ---------- output directory ----------
output_dir = "EN_mod6_SO3piece_H2restrained_stable_charged SML-h,l"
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

# ---------- Butler-Volmer parameters ----------
# left: H+ + e- <-> 1/2 H2
i0_H = 0.05
alpha_a_H = 0.5
alpha_c_H = 0.5
eta_H_mag = 0.20

# right: Li+ + e- + MoS2 <-> LixMoS2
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
zH, zLi, zBF4, zSO4, zH2 = +1, +1, -1, -2, 0

# ---------- helper conversion ----------
def M_to_molm3(c_M):
    return 1000.0 * c_M

# ---------- numerical guards ----------
c_floor = 1.0
c_cap = 2.0e4
den_floor = 1e-4

# field / flux stabilization
dphi_clip = 30.0
migr_clip = 20.0
flux_clip = 100.0
rhs_clip = 1e4

# tiny sulfate background outside SML-B
cSO4_bg_M = 1e-5
cSO4_bg = M_to_molm3(cSO4_bg_M)

# ---------- diffusivities at nodes ----------
DH_node = np.zeros(Nx)
DLi_node = np.zeros(Nx)
DBF4_node = np.zeros(Nx)
DSO4_node = np.zeros(Nx)
DH2_node = np.zeros(Nx)

# SML-H : proton-selective
DH_node[mask_A]   = 2.0e-8
DLi_node[mask_A]  = 3.0e-11
DBF4_node[mask_A] = 1.0e-12
DSO4_node[mask_A] = 1.0e-12
DH2_node[mask_A]  = 5.0e-9

# SML-B : mixed bridge
DH_node[mask_B]   = 5.0e-9
DLi_node[mask_B]  = 8.0e-9
DBF4_node[mask_B] = 1.0e-9
DSO4_node[mask_B] = 5.0e-10
DH2_node[mask_B]  = 1.0e-13

# SML-Li : lithium-selective
DH_node[mask_C]   = 1.0e-11
DLi_node[mask_C]  = 1.2e-8
DBF4_node[mask_C] = 1.0e-12
DSO4_node[mask_C] = 1.0e-12
DH2_node[mask_C]  = 1.0e-15

def harmonic_mean(a, b, floor=1e-30):
    a = np.maximum(a, floor)
    b = np.maximum(b, floor)
    return 2.0 * a * b / (a + b)

DH_face   = harmonic_mean(DH_node[:-1],   DH_node[1:])
DLi_face  = harmonic_mean(DLi_node[:-1],  DLi_node[1:])
DBF4_face = harmonic_mean(DBF4_node[:-1], DBF4_node[1:])
DSO4_face = harmonic_mean(DSO4_node[:-1], DSO4_node[1:])
DH2_face  = harmonic_mean(DH2_node[:-1],  DH2_node[1:])

# ---------- initial mobile concentrations ----------
# SML-H
cH_A_free_M   = 0.049118
cLi_A_M       = 1e-4
cBF4_A_M      = 1e-5
cH2_A_M       = 1e-5

# SML-B
cH_B_M   = 0.049118
cLi_B_M  = 0.060987
cBF4_B_M = 0.018343
cH2_B_M  = 1e-6

# SML-Li
cH_C_M       = 1e-4
cLi_C_free_M = 0.060987
cBF4_C_M     = 1e-5
cH2_C_M      = 1e-8

# ---------- fixed charges ----------
# reduced fixed negative groups

#test with 0 // change later
cfix_H_M  = 0.005
cfix_Li_M = 0.005

cfix_H = np.zeros(Nx)
cfix_Li = np.zeros(Nx)
cfix_H[mask_A] = M_to_molm3(cfix_H_M)
cfix_Li[mask_C] = M_to_molm3(cfix_Li_M)

# ---------- initial condition ----------
cH0   = np.full(Nx, c_floor)
cLi0  = np.full(Nx, c_floor)
cBF40 = np.full(Nx, c_floor)
cH20  = np.full(Nx, c_floor)

# SML-H
cH0[mask_A]   = M_to_molm3(cH_A_free_M)
cLi0[mask_A]  = M_to_molm3(cLi_A_M)
cBF40[mask_A] = max(M_to_molm3(cBF4_A_M), c_floor)
cH20[mask_A]  = max(M_to_molm3(cH2_A_M), c_floor)

# SML-B
cH0[mask_B]   = M_to_molm3(cH_B_M)
cLi0[mask_B]  = M_to_molm3(cLi_B_M)
cBF40[mask_B] = M_to_molm3(cBF4_B_M)
cH20[mask_B]  = max(M_to_molm3(cH2_B_M), c_floor)

# SML-Li
cH0[mask_C]   = M_to_molm3(cH_C_M)
cLi0[mask_C]  = M_to_molm3(cLi_C_free_M)
cBF40[mask_C] = max(M_to_molm3(cBF4_C_M), c_floor)
cH20[mask_C]  = max(M_to_molm3(cH2_C_M), c_floor)

# initial compensation of fixed membrane charges
cH0[mask_A]  += cfix_H[mask_A]
cLi0[mask_C] += cfix_Li[mask_C]

# smooth mobile species only
cH0   = gaussian_filter1d(cH0, sigma=2)
cLi0  = gaussian_filter1d(cLi0, sigma=2)
cBF40 = gaussian_filter1d(cBF40, sigma=2)
cH20  = gaussian_filter1d(cH20, sigma=1)

y0 = np.hstack([cH0, cLi0, cBF40, cH20])
case_tag = f"{mode}_Ireq{i_app_request:.4f}".replace(".", "p")

# ---------- helpers ----------
def unpack_state(y):
    cH = np.clip(y[:Nx], c_floor, c_cap)
    cLi = np.clip(y[Nx:2*Nx], c_floor, c_cap)
    cBF4 = np.clip(y[2*Nx:3*Nx], c_floor, c_cap)
    cH2 = np.clip(y[3*Nx:4*Nx], c_floor, c_cap)
    return cH, cLi, cBF4, cH2

def compute_SO4_from_EN(cH, cLi, cBF4):
    """
    Piecewise sulfate closure.

    We do NOT want SO4^2- to act as a global charge accountant.
    - In SML-B: compute SO4^2- from electrolyte EN
    - In SML-H and SML-Li: keep SO4^2- at tiny background only
    """
    cSO4 = np.clip(np.full(Nx, cSO4_bg), c_floor, c_cap)

    # In SML-B:
    # cH + cLi - cBF4 - 2*cSO4 = 0
    # => cSO4 = 0.5*(cH + cLi - cBF4)
    cSO4_B = 0.5 * (cH[mask_B] + cLi[mask_B] - cBF4[mask_B])
    cSO4[mask_B] = np.clip(cSO4_B, c_floor, c_cap)

    return cSO4

def butler_volmer_current(i0, eta, alpha_a, alpha_c, a_ox=1.0, a_red=1.0):
    beta = F / (R * T)
    term_ox = a_ox * np.exp(np.clip(alpha_a * beta * eta, -50.0, 50.0))
    term_red = a_red * np.exp(np.clip(-alpha_c * beta * eta, -50.0, 50.0))
    return i0 * (term_ox - term_red)

def get_boundary_currents(cH_left, cH2_left, cLi_right):
    a_H_ox  = (np.maximum(cH2_left, c_floor) / c_ref_H2) ** m_H_ox
    a_H_red = (np.maximum(cH_left, c_floor) / c_ref) ** m_H_red

    a_Li_ox  = a_solid_ox ** m_Li_ox
    a_Li_red = (np.maximum(cLi_right, c_floor) / c_ref) ** m_Li_red * a_solid_red

    if mode.lower() == "charge":
        eta_H = -eta_H_mag
        i_H_net = butler_volmer_current(
            i0_H, eta_H, alpha_a_H, alpha_c_H,
            a_ox=a_H_ox, a_red=a_H_red
        )
        iH_lim = max(0.0, -i_H_net)

        eta_Li = +eta_Li_mag
        i_Li_net = butler_volmer_current(
            i0_Li, eta_Li, alpha_a_Li, alpha_c_Li,
            a_ox=a_Li_ox, a_red=a_Li_red
        )
        iLi_lim = max(0.0, i_Li_net)

        i_mag = min(i_app_request, iH_lim, iLi_lim)
        i_target = -i_mag
    else:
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

    JH_left = i_target / F
    JLi_right = -i_target / F
    JH2_left = -0.5 * JH_left

    return i_mag, iH_lim, iLi_lim, i_target, JH_left, JLi_right, JH2_left

def grad_face(c):
    raw = c[1:] - c[:-1]
    raw = np.clip(raw, -1e4, 1e4)
    g = raw / dx
    return np.clip(g, -1e8, 1e8)

def face_average(c):
    return 0.5 * (c[1:] + c[:-1])

def compute_dphi_dx_face(cH, cLi, cBF4, cSO4, i_target):
    cHf = face_average(cH)
    cLif = face_average(cLi)
    cBF4f = face_average(cBF4)
    cSO4f = face_average(cSO4)

    dcH_dx = grad_face(cH)
    dcLi_dx = grad_face(cLi)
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

    den = np.maximum(den, den_floor + 1e-12)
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
    c = np.clip(c, c_floor, c_cap)
    dc_dx_face = grad_face(c)

    c_face = np.clip(face_average(c), c_floor, c_cap)
    E_face = np.clip(dphi_dx_face, -dphi_clip, dphi_clip)

    pref = z * D_face * F / (R * T)


    migr = pref * c_face * E_face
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
    cH, cLi, cBF4, cH2 = unpack_state(y)
    cSO4 = compute_SO4_from_EN(cH, cLi, cBF4)

    i_mag, iH_lim, iLi_lim, i_target, JH_left, JLi_right, JH2_left = get_boundary_currents(
        cH[0], cH2[0], cLi[-1]
    )

    JH_right = 0.0
    JLi_left = 0.0
    JBF4_left = 0.0
    JBF4_right = 0.0
    JH2_right = 0.0

    dphi_dx_face = compute_dphi_dx_face(cH, cLi, cBF4, cSO4, i_target)

    JH_face   = face_flux_from_field(cH,   DH_face,   zH,   dphi_dx_face)
    JLi_face  = face_flux_from_field(cLi,  DLi_face,  zLi,  dphi_dx_face)
    JBF4_face = face_flux_from_field(cBF4, DBF4_face, zBF4, dphi_dx_face)
    JH2_face  = face_flux_neutral(cH2, DH2_face)

    dJH_dx   = divergence_from_faces(JH_face,   JH_left,   JH_right)
    dJLi_dx  = divergence_from_faces(JLi_face,  JLi_left,  JLi_right)
    dJBF4_dx = divergence_from_faces(JBF4_face, JBF4_left, JBF4_right)
    dJH2_dx  = divergence_from_faces(JH2_face,  JH2_left,  JH2_right)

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

# ---------- time stepping ----------
t_chunk = 0.5
max_time = 200.0

saved_states = []
saved_times = []
times = []
max_rates = []
max_deltas = []

t0 = 0.0
y_current = y0.copy()

while t0 < max_time:
    y_previous = y_current.copy()

    sol_chunk = solve_ivp(
        rhs,
        (t0, t0 + t_chunk),
        y_current,
        method="Radau",
        t_eval=[t0 + t_chunk],
        atol=1e-7,
        rtol=1e-5,
        #jac_sparsity=jac+sparsity,
        max_step=0.05,
      # first_step=1e-6,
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
    max_delta = np.max(np.abs(y_current - y_previous))

    times.append(t0)
    max_rates.append(max_rate)
    max_deltas.append(max_delta)

    cH_now, cLi_now, cBF4_now, cH2_now = unpack_state(y_current)
    i_mag, iH_lim, iLi_lim, _, _, _, _ = get_boundary_currents(
        cH_now[0], cH2_now[0], cLi_now[-1]
    )

    print(
        f"t = {t0:.2f} s   "
        f"i_act = {i_mag:.3e} A/m^2   "
        f"iH_lim = {iH_lim:.3e}   "
        f"iLi_lim = {iLi_lim:.3e}   "
        f"max|dc/dt| = {max_rate:.3e}"
    )

    if np.isnan(y_current).any() or np.isinf(y_current).any():
        print("Stopping: NaN or Inf detected")
        break

# ---------- final state ----------
cH_raw, cLi_raw, cBF4_raw, cH2_raw = unpack_state(y_current)
cSO4_raw = compute_SO4_from_EN(cH_raw, cLi_raw, cBF4_raw)

# Piecewise residual:
# - In SML-H: H+ mainly compensates fixed SO3-
# - In SML-B: full electrolyte EN
# - In SML-Li: Li+ mainly compensates fixed negative sites
en_residual = np.zeros(Nx)
en_residual[mask_A] = cH_raw[mask_A] - cfix_H[mask_A]
en_residual[mask_B] = cH_raw[mask_B] + cLi_raw[mask_B] - cBF4_raw[mask_B] - 2.0 * cSO4_raw[mask_B]
en_residual[mask_C] = cLi_raw[mask_C] - cfix_Li[mask_C]

cH_left = cH_raw[0]
cH2_left = cH2_raw[0]
cLi_right = cLi_raw[-1]
i_mag, iH_lim, iLi_lim, i_target, JH_left, JLi_right, JH2_left = get_boundary_currents(
    cH_left, cH2_left, cLi_right
)

print("\nFinal boundary kinetic limits:")
print(f"  requested current = {i_app_request:.6e} A/m^2")
print(f"  H BV limit        = {iH_lim:.6e} A/m^2")
print(f"  Li BV limit       = {iLi_lim:.6e} A/m^2")
print(f"  actual current    = {i_mag:.6e} A/m^2")

x_targets_um = [35, 80, 100]
x_targets = [xi * 1e-6 for xi in x_targets_um]

print("\nConcentrations at selected positions:\n")
for xi_um, xi in zip(x_targets_um, x_targets):
    idx = np.argmin(np.abs(x - xi))
    print(f"x = {xi_um} μm (node {idx}, actual {x[idx]*1e6:.2f} μm):")
    print(f"  H+        = {cH_raw[idx]/1000:.6f} M")
    print(f"  Li+       = {cLi_raw[idx]/1000:.6f} M")
    print(f"  BF4-      = {cBF4_raw[idx]/1000:.6f} M")
    print(f"  SO4^2-    = {cSO4_raw[idx]/1000:.6f} M")
    print(f"  H2        = {cH2_raw[idx]/1000:.6f} M")
    print(f"  SO3_fix-  = {cfix_H[idx]/1000:.6f} M")
    print(f"  XLi_fix-  = {cfix_Li[idx]/1000:.6f} M")
    print(f"  residual  = {en_residual[idx]:.6e} mol/m^3")
    print("")

dphi_dx_face_final = compute_dphi_dx_face(cH_raw, cLi_raw, cBF4_raw, cSO4_raw, i_target)
phi_final = reconstruct_phi_from_field(dphi_dx_face_final, phi0=0.0)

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
plt.title(f"Electroneutral-field BV profiles at t={title_time} s")
plt.legend()
plt.tight_layout()
plt.savefig(f"{output_dir}/profiles_{case_tag}.png", dpi=300)
plt.close()

plt.figure(figsize=(8, 5))
plt.plot(x * 1e6, en_residual)
plt.axvline(L_A * 1e6, ls="--", lw=1, color="k")
plt.axvline((L_A + L_B) * 1e6, ls="--", lw=1, color="k")
plt.xlabel("x (microns)")
plt.ylabel("Residual (mol/m^3)")
plt.title("Piecewise charge-balance residual")
plt.tight_layout()
plt.savefig(f"{output_dir}/en_residual_{case_tag}.png", dpi=300)
plt.close()

plt.figure(figsize=(8, 5))
plt.plot(x * 1e6, phi_final)
plt.axvline(L_A * 1e6, ls="--", lw=1, color="k")
plt.axvline((L_A + L_B) * 1e6, ls="--", lw=1, color="k")
plt.xlabel("x (microns)")
plt.ylabel("phi (V)")
plt.title("Electrolyte potential from electroneutral field")
plt.tight_layout()
plt.savefig(f"{output_dir}/potential_{case_tag}.png", dpi=300)
plt.close()

print("\nSaved:")
print(f"  {output_dir}/profiles_{case_tag}.png")
print(f"  {output_dir}/en_residual_{case_tag}.png")
print(f"  {output_dir}/potential_{case_tag}.png")

# ---------- animation ----------
if len(saved_states) > 0:
    all_vals = []
    for state in saved_states:
        cHk, cLik, cBF4k, cH2k = unpack_state(state)
        cSO4k = compute_SO4_from_EN(cHk, cLik, cBF4k)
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
        cHk, cLik, cBF4k, cH2k = unpack_state(state)
        cSO4k = compute_SO4_from_EN(cHk, cLik, cBF4k)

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
        ax.set_title(
            f"Electroneutral-field BV run at t={tk:.1f} s\n"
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