#basically this is model 15 with Radau and bigger time steps , other consideration in SML-h,l membranes were done

# ============================================================
# Electroneutral 3-region dual-ion battery model
# Revised branch based on model 15 discussion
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
# Mobile evolved species:
#   H+, Li+, BF4-, SO4^2-, H2
#
# Immobile fixed charges:
#   SO3_fix- in A
#   XLi_fix- in C
#
# Key choices:
#   1) H2 confined mainly to A by diffusivity
#   2) BF4- and SO4^2- confined mainly to B by diffusivity
#   3) Initial H+ in A equals fixed charge in A
#   4) Initial Li+ in C equals fixed charge in C
#   5) No extra post-hoc compensation added afterward
#   6) Electroneutral-field reconstruction from mobile ions
# ============================================================

import numpy as np
from scipy.integrate import solve_ivp
from scipy.ndimage import gaussian_filter1d
import matplotlib.pyplot as plt
import os
import imageio.v2 as imageio

# ---------- output directory ----------
output_dir = "EN_mod7_dynamicSO4_fixedcharges_transport"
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
zH   = +1
zLi  = +1
zBF4 = -1
zSO4 = -2
zH2  = 0

# ---------- helper ----------
def M_to_molm3(c_M):
    return 1000.0 * c_M

# ---------- numerical guards ----------
c_floor = 1.0
c_cap = 2.0e4
den_floor = 1e-4

dphi_clip = 30.0
migr_clip = 20.0
flux_clip = 100.0
rhs_clip = 1e4

# ---------- diffusivities at nodes ----------
DH_node   = np.zeros(Nx)
DLi_node  = np.zeros(Nx)
DBF4_node = np.zeros(Nx)
DSO4_node = np.zeros(Nx)
DH2_node  = np.zeros(Nx)

# SML-H : proton-selective
DH_node[mask_A]   = 2.0e-8
DLi_node[mask_A]  = 3.0e-11
DBF4_node[mask_A] = 1.0e-14
DSO4_node[mask_A] = 1.0e-14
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
DBF4_node[mask_C] = 1.0e-14
DSO4_node[mask_C] = 1.0e-14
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

# ---------- fixed charges ----------
# Chosen to be about half of the larger earlier branch
cfix_H_M  = 0.025
cfix_Li_M = 0.030

cfix_H = np.zeros(Nx)
cfix_Li = np.zeros(Nx)
cfix_H[mask_A] = M_to_molm3(cfix_H_M)
cfix_Li[mask_C] = M_to_molm3(cfix_Li_M)

# ---------- initial mobile concentrations ----------
# A: H+ initially matches fixed negative charge there
cH_A_M   = 0.025
cLi_A_M  = 1e-4
cBF4_A_M = 1e-5
cSO4_A_M = 1e-5
cH2_A_M  = 1e-5

# B: mixed bridge
cH_B_M   = 0.049118
cLi_B_M  = 0.060987
cBF4_B_M = 0.018343
cSO4_B_M = 0.045881
cH2_B_M  = 1e-6

# C: Li+ initially matches fixed negative charge there
cH_C_M   = 1e-4
cLi_C_M  = 0.030
cBF4_C_M = 1e-5
cSO4_C_M = 1e-5
cH2_C_M  = 1e-8

# ---------- initial condition ----------
cH0   = np.full(Nx, c_floor)
cLi0  = np.full(Nx, c_floor)
cBF40 = np.full(Nx, c_floor)
cSO40 = np.full(Nx, c_floor)
cH20  = np.full(Nx, c_floor)

# A
cH0[mask_A]   = M_to_molm3(cH_A_M)
cLi0[mask_A]  = M_to_molm3(cLi_A_M)
cBF40[mask_A] = max(M_to_molm3(cBF4_A_M), c_floor)
cSO40[mask_A] = max(M_to_molm3(cSO4_A_M), c_floor)
cH20[mask_A]  = max(M_to_molm3(cH2_A_M), c_floor)

# B
cH0[mask_B]   = M_to_molm3(cH_B_M)
cLi0[mask_B]  = M_to_molm3(cLi_B_M)
cBF40[mask_B] = M_to_molm3(cBF4_B_M)
cSO40[mask_B] = M_to_molm3(cSO4_B_M)
cH20[mask_B]  = max(M_to_molm3(cH2_B_M), c_floor)

# C
cH0[mask_C]   = M_to_molm3(cH_C_M)
cLi0[mask_C]  = M_to_molm3(cLi_C_M)
cBF40[mask_C] = max(M_to_molm3(cBF4_C_M), c_floor)
cSO40[mask_C] = max(M_to_molm3(cSO4_C_M), c_floor)
cH20[mask_C]  = max(M_to_molm3(cH2_C_M), c_floor)

# mild smoothing of mobile species only
cH0   = gaussian_filter1d(cH0, sigma=2)
cLi0  = gaussian_filter1d(cLi0, sigma=2)
cBF40 = gaussian_filter1d(cBF40, sigma=2)
cSO40 = gaussian_filter1d(cSO40, sigma=2)
cH20  = gaussian_filter1d(cH20, sigma=1)

y0 = np.hstack([cH0, cLi0, cBF40, cSO40, cH20])
case_tag = f"{mode}_Ireq{i_app_request:.4f}".replace(".", "p")

# ---------- helpers ----------
def unpack_state(y):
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

    JH_left   = i_target / F
    JLi_right = -i_target / F
    JH2_left  = -0.5 * JH_left

    return i_mag, iH_lim, iLi_lim, i_target, JH_left, JLi_right, JH2_left

def grad_face(c):
    raw = c[1:] - c[:-1]
    raw = np.clip(raw, -1e4, 1e4)
    g = raw / dx
    return np.clip(g, -1e8, 1e8)

def face_average(c):
    return 0.5 * (c[1:] + c[:-1])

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

    den = np.maximum(den, den_floor)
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
    cH, cLi, cBF4, cSO4, cH2 = unpack_state(y)

    i_mag, iH_lim, iLi_lim, i_target, JH_left, JLi_right, JH2_left = get_boundary_currents(
        cH[0], cH2[0], cLi[-1]
    )

    # zero-flux external boundaries except reactive species
    JH_right   = 0.0
    JLi_left   = 0.0
    JBF4_left  = 0.0
    JBF4_right = 0.0
    JSO4_left  = 0.0
    JSO4_right = 0.0
    JH2_right  = 0.0

    dphi_dx_face = compute_dphi_dx_face(cH, cLi, cBF4, cSO4, i_target)

    JH_face   = face_flux_from_field(cH,   DH_face,   zH,   dphi_dx_face)
    JLi_face  = face_flux_from_field(cLi,  DLi_face,  zLi,  dphi_dx_face)
    JBF4_face = face_flux_from_field(cBF4, DBF4_face, zBF4, dphi_dx_face)
    JSO4_face = face_flux_from_field(cSO4, DSO4_face, zSO4, dphi_dx_face)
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

# ---------- time stepping ----------
t_chunk = 1.0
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
        max_step=0.1,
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

    cH_now, cLi_now, cBF4_now, cSO4_now, cH2_now = unpack_state(y_current)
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
cH_raw, cLi_raw, cBF4_raw, cSO4_raw, cH2_raw = unpack_state(y_current)

rho_net = cH_raw + cLi_raw - cBF4_raw - 2.0*cSO4_raw - cfix_H - cfix_Li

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
    print(f"  rho_net   = {rho_net[idx]:.6e} mol/m^3")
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
plt.plot(x * 1e6, rho_net)
plt.axvline(L_A * 1e6, ls="--", lw=1, color="k")
plt.axvline((L_A + L_B) * 1e6, ls="--", lw=1, color="k")
plt.xlabel("x (microns)")
plt.ylabel("Net charge residual (mol/m^3)")
plt.title("Local electroneutrality residual")
plt.tight_layout()
plt.savefig(f"{output_dir}/rho_net_{case_tag}.png", dpi=300)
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