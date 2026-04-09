#more species,limitationfor BF4- and SO4-- movility
#fixed SML-H negative charges

# ============================================================
# 3-chamber dual-ion battery model
# BV kinetics + fixed membrane charge + anion confinement
#
# chambers:
#   A = SLM-H
#   B = SLM-B
#   C = SLM-Li
#
# mobile species:
#   H+, Li+, BF4-, SO4^2-, H2
#
# immobile species:
#   SO3_H_fixed-   in SLM-H
#   X_Li_fixed-    in SLM-Li
#
# key structural changes:
# 1) BF4- and SO4^2- are confined to SLM-B by blocking their flux
#    across A|B and B|C interfaces
# 2) SLM-H contains fixed sulfonate-like negative charge
# 3) SLM-Li contains fixed anionic polymer charge
# 4) BV boundary kinetics retained
#
# still approximate:
# - bulk is still current-closure based, not full PNP
# - fixed charges enter EN residual and initial compensation logic,
#   but do not directly solve a strict algebraic electroneutrality system
# ============================================================

import numpy as np
from scipy.integrate import solve_ivp
from scipy.ndimage import gaussian_filter1d
import matplotlib.pyplot as plt
import os
import imageio.v2 as imageio

# ---------- output directory ----------
output_dir = "EN_mod5_BV_fixedcharge_confined_anions"
frames_dir = os.path.join(output_dir, "frames")
os.makedirs(output_dir, exist_ok=True)
os.makedirs(frames_dir, exist_ok=True)
print("Saving results to:", os.path.abspath(output_dir))

# ---------- constants ----------
F = 96485.3329
R = 8.314462618
T = 298.15

# ---------- operating mode ----------
mode = "charge"        # "charge" or "discharge"
i_app_request = 0.05    # A/m^2

# ---------- Butler-Volmer parameters ----------
# left boundary: H+ + e- <-> 1/2 H2
i0_H = 0.05
alpha_a_H = 0.5
alpha_c_H = 0.5
eta_H_mag = 0.20

# right boundary: Li+ + e- + MoS2 <-> LixMoS2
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

# ---------- geometry ----------
L_A = 70e-6
L_B = 20e-6
L_C = 20e-6
L = L_A + L_B + L_C

Nx = 180
x = np.linspace(0.0, L, Nx)
dx = x[1] - x[0]
x_face = 0.5 * (x[:-1] + x[1:])

mask_A = x <= L_A + 1e-15
mask_B = (x > L_A) & (x <= L_A + L_B + 1e-15)
mask_C = x > (L_A + L_B)

# interface faces
iface_AB = np.argmin(np.abs(x_face - L_A))
iface_BC = np.argmin(np.abs(x_face - (L_A + L_B)))

# ---------- charges ----------
zH, zLi, zBF4, zSO4, zH2 = +1, +1, -1, -2, 0

# ---------- diffusivities ----------
DH_node = np.zeros(Nx)
DLi_node = np.zeros(Nx)
DBF4_node = np.zeros(Nx)
DSO4_node = np.zeros(Nx)
DH2_node = np.zeros(Nx)

# SLM-H
DH_node[mask_A]   = 3.0e-8
DLi_node[mask_A]  = 3.0e-11
DBF4_node[mask_A] = 2.0e-11
DSO4_node[mask_A] = 1.0e-11
DH2_node[mask_A]  = 1.0e-8

# SLM-B
DH_node[mask_B]   = 5.0e-9
DLi_node[mask_B]  = 8.0e-9
DBF4_node[mask_B] = 1.0e-9
DSO4_node[mask_B] = 5.0e-10
DH2_node[mask_B]  = 5.0e-9

# SLM-Li
DH_node[mask_C]   = 1.0e-10
DLi_node[mask_C]  = 1.2e-8
DBF4_node[mask_C] = 5.0e-11
DSO4_node[mask_C] = 2.0e-11
DH2_node[mask_C]  = 1.0e-9

def harmonic_mean(a, b, floor=1e-30):
    a = np.maximum(a, floor)
    b = np.maximum(b, floor)
    return 2.0 * a * b / (a + b)

DH_face   = harmonic_mean(DH_node[:-1],   DH_node[1:])
DLi_face  = harmonic_mean(DLi_node[:-1],  DLi_node[1:])
DBF4_face = harmonic_mean(DBF4_node[:-1], DBF4_node[1:])
DSO4_face = harmonic_mean(DSO4_node[:-1], DSO4_node[1:])
DH2_face  = harmonic_mean(DH2_node[:-1],  DH2_node[1:])

# ---------- concentration floor ----------
c_floor = 1e-2  # mol/m^3

# ---------- initial mobile concentrations ----------
# user wants BF4- and SO4^2- in SLM-B only
# H and Li can exist everywhere, but transport selectivity is controlled by D and fixed charge

# --- SLM-H (A) ---
cH_A_M   = 0.049118
cLi_A_M  = 0.001000
cBF4_A_M = 1e-4
cSO4_A_M = 1e-4

# --- SLM-B (B) ---
cH_B_M   = 0.049118
cLi_B_M  = 0.060987
cBF4_B_M = 0.018343
cSO4_B_M = 0.045880

# --- SLM-Li (C) ---
cH_C_M   = 0.001000
cLi_C_M  = 0.060987
cBF4_C_M = 1e-4
cSO4_C_M = 1e-4

# ---------- fixed membrane charges ----------
# immobile negative sites in SLM-H and SLM-Li
# tune these as needed
cfix_H_M  = 0.050   # fixed SO3- in SLM-H
cfix_Li_M = 0.060   # fixed anionic sites in SLM-Li

def M_to_molm3(c_M):
    return 1000.0 * c_M

cH_A   = M_to_molm3(cH_A_M)
cLi_A  = M_to_molm3(cLi_A_M)
cBF4_A = M_to_molm3(cBF4_A_M)
cSO4_A = M_to_molm3(cSO4_A_M)

cH_B   = M_to_molm3(cH_B_M)
cLi_B  = M_to_molm3(cLi_B_M)
cBF4_B = M_to_molm3(cBF4_B_M)
cSO4_B = M_to_molm3(cSO4_B_M)

cH_C   = M_to_molm3(cH_C_M)
cLi_C  = M_to_molm3(cLi_C_M)
cBF4_C = M_to_molm3(cBF4_C_M)
cSO4_C = M_to_molm3(cSO4_C_M)

cfix_H = np.zeros(Nx)
cfix_Li = np.zeros(Nx)

cfix_H[mask_A] = M_to_molm3(cfix_H_M)
cfix_Li[mask_C] = M_to_molm3(cfix_Li_M)

# smooth fixed-charge interfaces a bit
cfix_H  = gaussian_filter1d(cfix_H, sigma=1)
cfix_Li = gaussian_filter1d(cfix_Li, sigma=1)

# ---------- build initial condition ----------
cH0   = np.full(Nx, c_floor)
cLi0  = np.full(Nx, c_floor)
cBF40 = np.full(Nx, c_floor)
cSO40 = np.full(Nx, c_floor)
cH20  = np.full(Nx, c_floor)

cH0[mask_A]   = cH_A
cLi0[mask_A]  = cLi_A
cBF40[mask_A] = max(cBF4_A, c_floor)
cSO40[mask_A] = max(cSO4_A, c_floor)

cH0[mask_B]   = cH_B
cLi0[mask_B]  = cLi_B
cBF40[mask_B] = cBF4_B
cSO40[mask_B] = cSO4_B

cH0[mask_C]   = cH_C
cLi0[mask_C]  = cLi_C
cBF40[mask_C] = max(cBF4_C, c_floor)
cSO40[mask_C] = max(cSO4_C, c_floor)

# optional: pre-compensate fixed negative charge by local majority cation
# this helps prevent insane startup EN residuals
cH0[mask_A] += cfix_H[mask_A]
cLi0[mask_C] += cfix_Li[mask_C]

# smooth interfaces
cH0   = gaussian_filter1d(cH0, sigma=2)
cLi0  = gaussian_filter1d(cLi0, sigma=2)
cBF40 = gaussian_filter1d(cBF40, sigma=3)
cSO40 = gaussian_filter1d(cSO40, sigma=3)
cH20  = gaussian_filter1d(cH20, sigma=2)

# state vector
y0 = np.hstack([cH0, cLi0, cBF40, cSO40, cH20])

case_tag = f"{mode}_Ireq{i_app_request:.4f}".replace(".", "p")

# ---------- helpers ----------
def unpack_state(y):
    cH = np.maximum(y[:Nx], c_floor)
    cLi = np.maximum(y[Nx:2*Nx], c_floor)
    cBF4 = np.maximum(y[2*Nx:3*Nx], c_floor)
    cSO4 = np.maximum(y[3*Nx:4*Nx], c_floor)
    cH2 = np.maximum(y[4*Nx:5*Nx], c_floor)
    return cH, cLi, cBF4, cSO4, cH2

def butler_volmer_current(i0, eta, alpha_a, alpha_c, a_ox=1.0, a_red=1.0):
    beta = F / (R * T)
    term_ox = a_ox * np.exp(np.clip(alpha_a * beta * eta, -50.0, 50.0))
    term_red = a_red * np.exp(np.clip(-alpha_c * beta * eta, -50.0, 50.0))
    return i0 * (term_ox - term_red)

def get_boundary_currents(cH_left, cH2_left, cLi_right):
    a_H_ox  = (np.maximum(cH2_left, c_floor) / c_ref_H2) ** m_H_ox
    a_H_red = (np.maximum(cH_left, c_floor) / c_ref) ** m_H_red

    a_Li_ox  = a_solid_ox ** m_Li_ox
    a_Li_red = (np.maximum(cLi_right, c_floor) / c_ref) ** m_Li_red * (a_solid_red ** 1.0)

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

def compute_dphi_dx_face(cH, cLi, cBF4, cSO4, i_target):
    """
    Current closure from MOBILE ions only.
    Fixed polymer charges do not carry flux.
    """
    cHf = 0.5 * (cH[:-1] + cH[1:])
    cLif = 0.5 * (cLi[:-1] + cLi[1:])
    cBF4f = 0.5 * (cBF4[:-1] + cBF4[1:])
    cSO4f = 0.5 * (cSO4[:-1] + cSO4[1:])

    dcH_dx = (cH[1:] - cH[:-1]) / dx
    dcLi_dx = (cLi[1:] - cLi[:-1]) / dx
    dcBF4_dx = (cBF4[1:] - cBF4[:-1]) / dx
    dcSO4_dx = (cSO4[1:] - cSO4[:-1]) / dx

    dcH_dx = np.clip(dcH_dx, -1e8, 1e8)
    dcLi_dx = np.clip(dcLi_dx, -1e8, 1e8)
    dcBF4_dx = np.clip(dcBF4_dx, -1e8, 1e8)
    dcSO4_dx = np.clip(dcSO4_dx, -1e8, 1e8)

    num = (
        i_target / F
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

    num = np.clip(num, -1e6, 1e6)
    den = np.maximum(den, 1e-10)

    dphi_dx = -(R * T / F) * num / den
    dphi_dx = np.clip(dphi_dx, -1e6, 1e6)
    return np.nan_to_num(dphi_dx, nan=0.0, posinf=1e6, neginf=-1e6)

def reconstruct_phi_from_field(dphi_dx_face, phi0=0.0):
    phi = np.zeros(Nx)
    phi[0] = phi0
    for i in range(Nx - 1):
        phi[i + 1] = phi[i] + dphi_dx_face[i] * dx
    return np.nan_to_num(phi, nan=0.0, posinf=0.0, neginf=0.0)

def face_flux_from_field(c, D_face, z, dphi_dx_face):
    c = np.maximum(c, c_floor)
    dc_dx_face = (c[1:] - c[:-1]) / dx
    dc_dx_face = np.clip(dc_dx_face, -1e8, 1e8)
    c_face = 0.5 * (c[1:] + c[:-1])
    J = -D_face * dc_dx_face - (z * D_face * F / (R * T)) * c_face * dphi_dx_face
    return np.nan_to_num(J, nan=0.0, posinf=1e20, neginf=-1e20)

def face_flux_neutral(c, D_face):
    c = np.maximum(c, c_floor)
    dc_dx_face = (c[1:] - c[:-1]) / dx
    dc_dx_face = np.clip(dc_dx_face, -1e8, 1e8)
    J = -D_face * dc_dx_face
    return np.nan_to_num(J, nan=0.0, posinf=1e20, neginf=-1e20)

def divergence_from_faces(J_face, J_left, J_right):
    dJdx = np.zeros(Nx)
    dJdx[0] = (J_face[0] - J_left) / dx
    dJdx[1:-1] = (J_face[1:] - J_face[:-1]) / dx
    dJdx[-1] = (J_right - J_face[-1]) / dx
    return np.nan_to_num(dJdx, nan=0.0, posinf=1e20, neginf=-1e20)

def block_anion_crossing(J_face):
    """
    Confine BF4- and SO4^2- to SLM-B:
    zero flux across A|B and B|C interfaces.
    """
    J_face = J_face.copy()
    J_face[iface_AB] = 0.0
    J_face[iface_BC] = 0.0
    return J_face

# ---------- RHS ----------
def rhs(t, y):
    cH, cLi, cBF4, cSO4, cH2 = unpack_state(y)

    i_mag, iH_lim, iLi_lim, i_target, JH_left, JLi_right, JH2_left = get_boundary_currents(
        cH[0], cH2[0], cLi[-1]
    )

    # outer boundaries
    JH_right = 0.0
    JLi_left = 0.0
    JBF4_left = 0.0
    JBF4_right = 0.0
    JSO4_left = 0.0
    JSO4_right = 0.0
    JH2_right = 0.0

    dphi_dx_face = compute_dphi_dx_face(cH, cLi, cBF4, cSO4, i_target)

    JH_face   = face_flux_from_field(cH,   DH_face,   zH,   dphi_dx_face)
    JLi_face  = face_flux_from_field(cLi,  DLi_face,  zLi,  dphi_dx_face)
    JBF4_face = face_flux_from_field(cBF4, DBF4_face, zBF4, dphi_dx_face)
    JSO4_face = face_flux_from_field(cSO4, DSO4_face, zSO4, dphi_dx_face)
    JH2_face  = face_flux_neutral(cH2, DH2_face)

    # confine the mobile anions to SLM-B
    JBF4_face = block_anion_crossing(JBF4_face)
    JSO4_face = block_anion_crossing(JSO4_face)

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
    return np.nan_to_num(out, nan=0.0, posinf=1e20, neginf=-1e20)

# ---------- time stepping ----------
t_chunk = 0.5
max_time = 200.0

times = []
max_rates = []
max_deltas = []
saved_states = []
saved_times = []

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
        atol=1e-8,
        rtol=1e-6,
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

    times.append(t0)
    max_rates.append(max_rate)
    max_deltas.append(max_delta)

    cH_now, cLi_now, cBF4_now, cSO4_now, cH2_now = unpack_state(y_current)
    i_mag, iH_lim, iLi_lim, _, _, _, _ = get_boundary_currents(cH_now[0], cH2_now[0], cLi_now[-1])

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
cH_raw, cLi_raw, cBF4_raw, cSO4_raw, cH2_raw = unpack_state(y_current)

# EN residual now includes fixed membrane charge
# fixed negative charges are polymer-tethered and immobile
en_residual = (
    cH_raw + cLi_raw
    - cBF4_raw - 2.0 * cSO4_raw
    - cfix_H - cfix_Li
)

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

# selected positions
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
    print(f"  EN res    = {en_residual[idx]:.6e} mol/m^3")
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
plt.title(f"BV + fixed-charge profiles at t={title_time} s")
plt.legend()
plt.tight_layout()
plt.savefig(f"{output_dir}/profiles_{case_tag}.png", dpi=300)
plt.close()

plt.figure(figsize=(8, 5))
plt.plot(x * 1e6, en_residual)
plt.axvline(L_A * 1e6, ls="--", lw=1, color="k")
plt.axvline((L_A + L_B) * 1e6, ls="--", lw=1, color="k")
plt.xlabel("x (microns)")
plt.ylabel("EN residual (mol/m^3)")
plt.title("Electroneutrality residual including fixed charge")
plt.tight_layout()
plt.savefig(f"{output_dir}/en_residual_{case_tag}.png", dpi=300)
plt.close()

plt.figure(figsize=(8, 5))
plt.plot(x * 1e6, phi_final)
plt.axvline(L_A * 1e6, ls="--", lw=1, color="k")
plt.axvline((L_A + L_B) * 1e6, ls="--", lw=1, color="k")
plt.xlabel("x (microns)")
plt.ylabel("phi (V)")
plt.title("Electrolyte potential from current closure")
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
        ax.set_title(
            f"BV + fixed-charge run at t={tk:.1f} s\n"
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
