#electroneutral version of model_14.py 

#The robot is very annoying about me not wanted to use the "electroneutral" assumption, so I am making a version of model_14.py that is electroneutral.
# 
# This is just for testing and comparison purposes, and will not be used for any actual modeling work.



"""
|                 |                 |                   |
|    SML-H (A)    |    SML-B (B)    |    SML-Li (C)     |
|                 |                 |                   |

"""

"""
Region	Physics
SLM-H	fixed SO3⁻, only H⁺ mobile
SLM-B	full electrolyte (H⁺, Li⁺, BF4⁻, SO4²⁻)
SLM-Li	fixed anion, only Li⁺ mobile


"""


# electroneutral field i=F*sum(z_i*c_i) = 0, where z_i is the charge number of species i and c_i is the concentration of species i.
# ∇𝜙=-RT/F*(i/F+sum(zi*Di∇ci))/(sum(zi^2*Di))

# ============================================================
# Dual-ion battery, 3-chamber, electroneutral field version
#
# chambers:
#   A = SLM-H
#   B = SLM-B
#   C = SLM-Li
#
# mobile evolved species:
#   H+, Li+, BF4-, H2
#
# algebraic species:
#   SO4^2- from local electroneutrality
#
# immobile fixed charges:
#   SO3_fix- in SLM-H
#   XLi_fix- in SLM-Li
#
# boundary kinetics:
#   left:  H+ + e- <-> 1/2 H2   (BV)
#   right: Li+ + e- + MoS2 <-> LixMoS2   (BV)
#
# IMPORTANT:
# - fixed charges are NOT smoothed
# - no hard zero-flux blocking for anions
# - BF4- is strongly disfavored outside SLM-B by low diffusivity
# - SO4^2- is computed from electroneutrality, not independently evolved
# ============================================================

import numpy as np
from scipy.integrate import solve_ivp
from scipy.ndimage import gaussian_filter1d
import matplotlib.pyplot as plt
import os
import imageio.v2 as imageio

# ---------- output directory ----------
output_dir = "EN_mod6_electroneutral_field_BV"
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

# ---------- diffusivities at nodes ----------
DH_node = np.zeros(Nx)
DLi_node = np.zeros(Nx)
DBF4_node = np.zeros(Nx)
DSO4_node = np.zeros(Nx)
DH2_node = np.zeros(Nx)

# SLM-H : proton-selective
DH_node[mask_A]   = 2.0e-8
DLi_node[mask_A]  = 3.0e-11
DBF4_node[mask_A] = 1.0e-12
DSO4_node[mask_A] = 1.0e-12
DH2_node[mask_A]  = 1.0e-8

# SLM-B : mixed bridge
DH_node[mask_B]   = 5.0e-9
DLi_node[mask_B]  = 8.0e-9
DBF4_node[mask_B] = 1.0e-9
DSO4_node[mask_B] = 5.0e-10
DH2_node[mask_B]  = 5.0e-9

# SLM-Li : lithium-selective
DH_node[mask_C]   = 1.0e-11
DLi_node[mask_C]  = 1.2e-8
DBF4_node[mask_C] = 1.0e-12
DSO4_node[mask_C] = 1.0e-12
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

# ---------- floors ----------
c_floor = 1.0    # mol/m^3
den_floor = 1e-12

# ---------- initial mobile concentrations ----------
# SLM-H
cH_A_M   = 0.049118
cLi_A_M  = 1e-4
cBF4_A_M = 1e-5

# SLM-B
cH_B_M   = 0.049118
cLi_B_M  = 0.060987
cBF4_B_M = 0.018343

# SLM-Li
cH_C_M   = 1e-4
cLi_C_M  = 0.060987
cBF4_C_M = 1e-5

# ---------- fixed charges ----------
# immobile negative groups
cfix_H_M  = 0.050   # SLM-H fixed sulfonate
cfix_Li_M = 0.060   # SLM-Li fixed anionic sites

def M_to_molm3(c_M):
    return 1000.0 * c_M

cH_A   = M_to_molm3(cH_A_M)
cLi_A  = M_to_molm3(cLi_A_M)
cBF4_A = M_to_molm3(cBF4_A_M)

cH_B   = M_to_molm3(cH_B_M)
cLi_B  = M_to_molm3(cLi_B_M)
cBF4_B = M_to_molm3(cBF4_B_M)

cH_C   = M_to_molm3(cH_C_M)
cLi_C  = M_to_molm3(cLi_C_M)
cBF4_C = M_to_molm3(cBF4_C_M)

cfix_H = np.zeros(Nx)
cfix_Li = np.zeros(Nx)
cfix_H[mask_A] = M_to_molm3(cfix_H_M)
cfix_Li[mask_C] = M_to_molm3(cfix_Li_M)

# NOTE: no smoothing for fixed charges

# ---------- initial condition ----------
cH0   = np.full(Nx, c_floor)
cLi0  = np.full(Nx, c_floor)
cBF40 = np.full(Nx, c_floor)
cH20  = np.full(Nx, c_floor)

cH0[mask_A]   = cH_A
cLi0[mask_A]  = cLi_A
cBF40[mask_A] = max(cBF4_A, c_floor)

cH0[mask_B]   = cH_B
cLi0[mask_B]  = cLi_B
cBF40[mask_B] = cBF4_B

cH0[mask_C]   = cH_C
cLi0[mask_C]  = cLi_C
cBF40[mask_C] = max(cBF4_C, c_floor)

# mild smoothing for MOBILE species only
cH0   = gaussian_filter1d(cH0, sigma=2)
cLi0  = gaussian_filter1d(cLi0, sigma=2)
cBF40 = gaussian_filter1d(cBF40, sigma=2)
cH20  = gaussian_filter1d(cH20, sigma=2)

y0 = np.hstack([cH0, cLi0, cBF40, cH20])
case_tag = f"{mode}_Ireq{i_app_request:.4f}".replace(".", "p")

# ---------- helpers ----------
def unpack_state(y):
    cH = np.maximum(y[:Nx], c_floor)
    cLi = np.maximum(y[Nx:2*Nx], c_floor)
    cBF4 = np.maximum(y[2*Nx:3*Nx], c_floor)
    cH2 = np.maximum(y[3*Nx:4*Nx], c_floor)
    return cH, cLi, cBF4, cH2

def compute_SO4_from_EN(cH, cLi, cBF4):
    """
    Electroneutrality:
      cH + cLi - cBF4 - 2*cSO4 - cfix_H - cfix_Li = 0

    So:
      cSO4 = 0.5 * (cH + cLi - cBF4 - cfix_H - cfix_Li)
    """
    cSO4 = 0.5 * (cH + cLi - cBF4 - cfix_H - cfix_Li)
    return np.maximum(cSO4, c_floor)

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
        # left reduces H+ -> H2
        eta_H = -eta_H_mag
        i_H_net = butler_volmer_current(
            i0_H, eta_H, alpha_a_H, alpha_c_H,
            a_ox=a_H_ox, a_red=a_H_red
        )
        iH_lim = max(0.0, -i_H_net)

        # right oxidizes LixMoS2 -> Li+
        eta_Li = +eta_Li_mag
        i_Li_net = butler_volmer_current(
            i0_Li, eta_Li, alpha_a_Li, alpha_c_Li,
            a_ox=a_Li_ox, a_red=a_Li_red
        )
        iLi_lim = max(0.0, i_Li_net)

        i_mag = min(i_app_request, iH_lim, iLi_lim)
        i_target = -i_mag

    else:
        # left oxidizes H2 -> H+
        eta_H = +eta_H_mag
        i_H_net = butler_volmer_current(
            i0_H, eta_H, alpha_a_H, alpha_c_H,
            a_ox=a_H_ox, a_red=a_H_red
        )
        iH_lim = max(0.0, i_H_net)

        # right reduces Li+ -> intercalated Li
        eta_Li = -eta_Li_mag
        i_Li_net = butler_volmer_current(
            i0_Li, eta_Li, alpha_a_Li, alpha_c_Li,
            a_ox=a_Li_ox, a_red=a_Li_red
        )
        iLi_lim = max(0.0, -i_Li_net)

        i_mag = min(i_app_request, iH_lim, iLi_lim)
        i_target = +i_mag

    # Flux convention used in divergence_from_faces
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
    """
    Electroneutral field:
      dphi/dx = -(RT/F) * [ i/F + sum(z_i D_i dc_i/dx) ] / [ sum(z_i^2 D_i c_i) ]

    Here evaluated on faces.
    """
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

    den = np.maximum(den, den_floor)
    dphi_dx = -(R * T / F) * num / den
    return np.clip(np.nan_to_num(dphi_dx, nan=0.0, posinf=1e6, neginf=-1e6), -1e6, 1e6)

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
    migr = np.clip(migr, -1e6, 1e6)
    J = -D_face * dc_dx_face - migr
    return np.clip(np.nan_to_num(J, nan=0.0, posinf=1e6, neginf=-1e6), -1e6, 1e6)

def face_flux_neutral(c, D_face):
    c = np.maximum(c, c_floor)
    dc_dx_face = grad_face(c)
    J = -D_face * dc_dx_face
    return np.clip(np.nan_to_num(J, nan=0.0, posinf=1e6, neginf=-1e6), -1e6, 1e6)

def divergence_from_faces(J_face, J_left, J_right):
    dJdx = np.zeros(Nx)
    dJdx[0] = (J_face[0] - J_left) / dx
    dJdx[1:-1] = (J_face[1:] - J_face[:-1]) / dx
    dJdx[-1] = (J_right - J_face[-1]) / dx
    return np.nan_to_num(dJdx, nan=0.0, posinf=1e20, neginf=-1e20)

# ---------- RHS ----------
def rhs(t, y):
    cH, cLi, cBF4, cH2 = unpack_state(y)
    cSO4 = compute_SO4_from_EN(cH, cLi, cBF4)

    i_mag, iH_lim, iLi_lim, i_target, JH_left, JLi_right, JH2_left = get_boundary_currents(
        cH[0], cH2[0], cLi[-1]
    )

    # zero-flux outer boundaries except reaction species at electrodes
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
    return np.nan_to_num(out, nan=0.0, posinf=1e20, neginf=-1e20)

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

    cH_now, cLi_now, cBF4_now, cH2_now = unpack_state(y_current)
    i_mag, iH_lim, iLi_lim, _, _, _, _ = get_boundary_currents(
        cH_now[0], cH2_now[0], cLi_now[-1]
    )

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
cH_raw, cLi_raw, cBF4_raw, cH2_raw = unpack_state(y_current)
cSO4_raw = compute_SO4_from_EN(cH_raw, cLi_raw, cBF4_raw)

# EN residual
en_residual = (
    cH_raw + cLi_raw - cBF4_raw - 2.0 * cSO4_raw - cfix_H - cfix_Li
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
plt.ylabel("EN residual (mol/m^3)")
plt.title("Electroneutrality residual")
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
