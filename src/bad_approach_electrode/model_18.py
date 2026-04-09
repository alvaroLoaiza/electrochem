# here I try to change the solving method using the roots

import numpy as np
from scipy.optimize import root
from scipy.ndimage import gaussian_filter1d
import matplotlib.pyplot as plt
import os

# ============================================================
# Route B starter:
# Finite-volume / backward-Euler / nonlinear root solve
#
# 5 regions:
# | ANODE | SLM-H | SLM-B | SLM-L | CATHODE |
#
# unknowns evolved:
#   H+, Li+, BF4-, H2
#
# algebraic:
#   SO4^2- from electroneutrality
# ============================================================

# ---------- output ----------
output_dir = "EN_mod9_FV_backwardEuler_root"
os.makedirs(output_dir, exist_ok=True)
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

Nx = 140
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

DH_node[mask_AN]   = 2.0e-8
DLi_node[mask_AN]  = 1.0e-11
DBF4_node[mask_AN] = 1.0e-12
DSO4_node[mask_AN] = 1.0e-12
DH2_node[mask_AN]  = 1.0e-8

DH_node[mask_H]   = 2.0e-8
DLi_node[mask_H]  = 3.0e-11
DBF4_node[mask_H] = 1.0e-12
DSO4_node[mask_H] = 1.0e-12
DH2_node[mask_H]  = 5.0e-9

DH_node[mask_B]   = 5.0e-9
DLi_node[mask_B]  = 8.0e-9
DBF4_node[mask_B] = 1.0e-9
DSO4_node[mask_B] = 5.0e-10
DH2_node[mask_B]  = 1.0e-10

DH_node[mask_L]   = 1.0e-11
DLi_node[mask_L]  = 1.2e-8
DBF4_node[mask_L] = 1.0e-12
DSO4_node[mask_L] = 1.0e-12
DH2_node[mask_L]  = 1.0e-12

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
def M_to_molm3(c_M):
    return 1000.0 * c_M

cfix_H = np.zeros(Nx)
cfix_L = np.zeros(Nx)
cfix_H[mask_H] = M_to_molm3(0.050)
cfix_L[mask_L] = M_to_molm3(0.060)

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

# ---------- numerical guards ----------
c_floor = 1.0
c_cap = 2.0e5
den_floor = 1e-8
dphi_clip = 1e3
flux_clip = 1e3
rhs_clip = 1e6

# ---------- initial conditions ----------
cH0   = np.full(Nx, c_floor)
cLi0  = np.full(Nx, c_floor)
cBF40 = np.full(Nx, c_floor)
cH20  = np.full(Nx, c_floor)

cH0[mask_AN]   = M_to_molm3(0.049118)
cLi0[mask_AN]  = M_to_molm3(1e-4)
cBF40[mask_AN] = max(M_to_molm3(1e-5), c_floor)
cH20[mask_AN]  = max(M_to_molm3(1e-3), c_floor)

cH0[mask_H]   = M_to_molm3(0.049118)
cLi0[mask_H]  = M_to_molm3(1e-4)
cBF40[mask_H] = max(M_to_molm3(1e-5), c_floor)
cH20[mask_H]  = max(M_to_molm3(1e-3), c_floor)

cH0[mask_B]   = M_to_molm3(0.049118)
cLi0[mask_B]  = M_to_molm3(0.060987)
cBF40[mask_B] = M_to_molm3(0.018343)
cH20[mask_B]  = max(M_to_molm3(1e-5), c_floor)

cH0[mask_L]   = M_to_molm3(1e-4)
cLi0[mask_L]  = M_to_molm3(0.060987)
cBF40[mask_L] = max(M_to_molm3(1e-5), c_floor)
cH20[mask_L]  = max(M_to_molm3(1e-6), c_floor)

cH0[mask_CA]   = M_to_molm3(1e-4)
cLi0[mask_CA]  = M_to_molm3(0.060987)
cBF40[mask_CA] = max(M_to_molm3(1e-5), c_floor)
cH20[mask_CA]  = max(M_to_molm3(1e-6), c_floor)

cH0   = gaussian_filter1d(cH0, sigma=2)
cLi0  = gaussian_filter1d(cLi0, sigma=2)
cBF40 = gaussian_filter1d(cBF40, sigma=2)
cH20  = gaussian_filter1d(cH20, sigma=2)

y0 = np.hstack([cH0, cLi0, cBF40, cH20])

# ---------- helpers ----------
def unpack_state(y):
    cH = np.clip(y[:Nx], c_floor, c_cap)
    cLi = np.clip(y[Nx:2*Nx], c_floor, c_cap)
    cBF4 = np.clip(y[2*Nx:3*Nx], c_floor, c_cap)
    cH2 = np.clip(y[3*Nx:4*Nx], c_floor, c_cap)
    return cH, cLi, cBF4, cH2

def pack_state(cH, cLi, cBF4, cH2):
    return np.hstack([cH, cLi, cBF4, cH2])

def compute_SO4_from_EN(cH, cLi, cBF4):
    cSO4 = 0.5 * (cH + cLi - cBF4 - cfix_H - cfix_L)
    cSO4 = np.nan_to_num(cSO4, nan=c_floor, posinf=c_floor, neginf=c_floor)
    return np.clip(cSO4, c_floor, c_cap)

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
        shape_H[mask_AN] = a_v_H * np.maximum(0.0, -i_H_net[mask_AN])

        eta_Li = +eta_Li_mag
        i_Li_net = butler_volmer_current(
            i0_Li, eta_Li, alpha_a_Li, alpha_c_Li,
            a_ox=a_solid_ox ** m_Li_ox,
            a_red=(np.maximum(cLi, c_floor) / c_ref) ** m_Li_red * a_solid_red
        )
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
        shape_H[mask_AN] = a_v_H * np.maximum(0.0, i_H_net[mask_AN])

        eta_Li = -eta_Li_mag
        i_Li_net = butler_volmer_current(
            i0_Li, eta_Li, alpha_a_Li, alpha_c_Li,
            a_ox=a_solid_ox ** m_Li_ox,
            a_red=(np.maximum(cLi, c_floor) / c_ref) ** m_Li_red * a_solid_red
        )
        shape_Li[mask_CA] = a_v_Li * np.maximum(0.0, -i_Li_net[mask_CA])

        sign_H = +1.0
        sign_Li = -1.0

    cap_H = np.trapezoid(shape_H, x)
    cap_Li = np.trapezoid(shape_Li, x)
    i_cell = min(i_app_request, cap_H, cap_Li)

    jv_H = np.zeros(Nx)
    jv_Li = np.zeros(Nx)

    if cap_H > 0:
        jv_H = sign_H * i_cell * shape_H / cap_H
    if cap_Li > 0:
        jv_Li = sign_Li * i_cell * shape_Li / cap_Li

    return i_cell, cap_H, cap_Li, jv_H, jv_Li

def compute_i_ion_face(jv_H, jv_Li):
    src = jv_H + jv_Li
    src_face = 0.5 * (src[:-1] + src[1:])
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
        + (zLi**2) * DLi_face * cLif
        + (zBF4**2) * DBF4_face * cBF4f
        + (zSO4**2) * DSO4_face * cSO4f
    )

    den = np.maximum(np.nan_to_num(den, nan=den_floor, posinf=den_floor, neginf=den_floor), den_floor)
    dphi_dx = -(R * T / F) * num / den
    dphi_dx = np.nan_to_num(dphi_dx, nan=0.0, posinf=dphi_clip, neginf=-dphi_clip)
    return np.clip(dphi_dx, -dphi_clip, dphi_clip)

def face_flux_from_field(c, D_face, z, dphi_dx_face):
    dc_dx_face = grad_face(c)
    c_face = face_average(c)
    migr = (z * D_face * F / (R * T)) * c_face * dphi_dx_face
    migr = np.nan_to_num(migr, nan=0.0, posinf=flux_clip, neginf=-flux_clip)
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

def residual_backward_euler(y_new, y_old, dt):
    cH, cLi, cBF4, cH2 = unpack_state(y_new)
    cSO4 = compute_SO4_from_EN(cH, cLi, cBF4)

    i_cell, cap_H, cap_Li, jv_H, jv_Li = build_reaction_profiles(cH, cLi, cH2)
    i_ion_face = compute_i_ion_face(jv_H, jv_Li)
    dphi_dx_face = compute_dphi_dx_face(cH, cLi, cBF4, cSO4, i_ion_face)

    JH_face   = face_flux_from_field(cH,   DH_face,   zH,   dphi_dx_face)
    JLi_face  = face_flux_from_field(cLi,  DLi_face,  zLi,  dphi_dx_face)
    JBF4_face = face_flux_from_field(cBF4, DBF4_face, zBF4, dphi_dx_face)
    JH2_face  = face_flux_neutral(cH2, DH2_face)

    dJH_dx   = divergence_from_faces(JH_face,   0.0, 0.0)
    dJLi_dx  = divergence_from_faces(JLi_face,  0.0, 0.0)
    dJBF4_dx = divergence_from_faces(JBF4_face, 0.0, 0.0)
    dJH2_dx  = divergence_from_faces(JH2_face,  0.0, 0.0)

    S_H   = jv_H / F
    S_H2  = -0.5 * jv_H / F
    S_Li  = jv_Li / F

    rhs_H   = -dJH_dx   + S_H
    rhs_Li  = -dJLi_dx  + S_Li
    rhs_BF4 = -dJBF4_dx
    rhs_H2  = -dJH2_dx  + S_H2

    f_new = pack_state(rhs_H, rhs_Li, rhs_BF4, rhs_H2)
    res = y_new - y_old - dt * f_new
    res = np.nan_to_num(res, nan=0.0, posinf=rhs_clip, neginf=-rhs_clip)
    return np.clip(res, -rhs_clip, rhs_clip)

# ---------- time loop ----------
dt = 0.05
max_time = 20.0

times = [0.0]
saved_states = [y0.copy()]
y_current = y0.copy()
t = 0.0

while t < max_time:
    y_guess = y_current.copy()

    sol = root(
        lambda y: residual_backward_euler(y, y_current, dt),
        y_guess,
        method="hybr",
        options={"maxfev": 20000}
    )

    if not sol.success:
        print(f"Nonlinear solve failed at t = {t:.3f} s")
        print(sol.message)
        break

    y_current = np.clip(sol.x, c_floor, c_cap)
    t += dt

    saved_states.append(y_current.copy())
    times.append(t)

    if len(times) % 10 == 0:
        res_norm = np.linalg.norm(residual_backward_euler(y_current, saved_states[-2], dt))
        print(f"t = {t:.2f} s   residual norm = {res_norm:.3e}")

# ---------- final state ----------
cH, cLi, cBF4, cH2 = unpack_state(y_current)
cSO4 = compute_SO4_from_EN(cH, cLi, cBF4)
en_residual = cH + cLi - cBF4 - 2.0 * cSO4 - cfix_H - cfix_L

# ---------- plots ----------
plt.figure(figsize=(9, 5))
plt.plot(x * 1e6, cH / 1000.0, label="H+")
plt.plot(x * 1e6, cLi / 1000.0, label="Li+")
plt.plot(x * 1e6, cBF4 / 1000.0, label="BF4-")
plt.plot(x * 1e6, cSO4 / 1000.0, label="SO4^2-")
plt.plot(x * 1e6, cH2 / 1000.0, label="H2")
plt.plot(x * 1e6, cfix_H / 1000.0, "--", label="SO3_fix-")
plt.plot(x * 1e6, cfix_L / 1000.0, "--", label="XLi_fix-")
for xx in [x1, x2, x3, x4]:
    plt.axvline(xx * 1e6, ls="--", lw=1, color="k")
plt.xlabel("x (microns)")
plt.ylabel("Concentration (M)")
plt.title(f"FV backward-Euler result at t = {t:.2f} s")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "profiles.png"), dpi=300)
plt.close()

plt.figure(figsize=(9, 5))
plt.plot(x * 1e6, en_residual)
for xx in [x1, x2, x3, x4]:
    plt.axvline(xx * 1e6, ls="--", lw=1, color="k")
plt.xlabel("x (microns)")
plt.ylabel("EN residual (mol/m^3)")
plt.title("Electroneutrality residual")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "en_residual.png"), dpi=300)
plt.close()

print("Saved:")
print(os.path.join(output_dir, "profiles.png"))
print(os.path.join(output_dir, "en_residual.png"))