#electroneutral, with H2 generation on charge

import numpy as np
from scipy.integrate import solve_ivp
from scipy.ndimage import gaussian_filter1d
import matplotlib.pyplot as plt
import os
import imageio.v2 as imageio

# ============================================================
# Transient electroneutral 3-chamber model with migration
#   chamber A = SLM-H
#   chamber B = SLM-B
#   chamber C = SLM-Li
#
# Added species:
# - H2 (neutral, diffusion only)
#
# Features:
# - electroneutral closure
# - SO4^2- reconstructed from electroneutrality
# - electric field from current closure
# - galvanostatic boundary fluxes J = +/- i_app/F
# - face-flux discretization
# - extra stabilization for dphi/dx
# ============================================================

# ---------- output directory ----------
output_dir = "EN_mod3_three_chambers_migration_H2"
frames_dir = os.path.join(output_dir, "frames")
os.makedirs(output_dir, exist_ok=True)
os.makedirs(frames_dir, exist_ok=True)
print("Saving results to:", os.path.abspath(output_dir))

# ---------- constants ----------
F = 96485.3329
R = 8.314462618
T = 298.15

# ---------- operating mode ----------
mode = "charge"   # "charge" or "discharge"
i_app = 0.5      # A/m^2

if mode.lower() == "charge":
    JH_left = -i_app / F
    JLi_right = -i_app / F
    i_target = -i_app
elif mode.lower() == "discharge":
    JH_left = +i_app / F
    JLi_right = +i_app / F
    i_target = +i_app
else:
    raise ValueError("mode must be 'charge' or 'discharge'")

# blocked boundaries
JH_right = 0.0
JLi_left = 0.0
JBF4_left = 0.0
JBF4_right = 0.0

# H2 boundary condition from 2H+ + 2e- <-> H2
JH2_left = -0.5 * JH_left
JH2_right = 0.0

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

# ---------- charges ----------
zH, zLi, zBF4, zSO4, zH2 = +1, +1, -1, -2, 0

# ---------- diffusivities ----------
DH_node = np.zeros(Nx)
DLi_node = np.zeros(Nx)
DBF4_node = np.zeros(Nx)
DSO4_node = np.zeros(Nx)
DH2_node = np.zeros(Nx)

# chamber A / SLM-H
DH_node[mask_A]   = 3.0e-8
DLi_node[mask_A]  = 3.0e-11
DBF4_node[mask_A] = 2.0e-11
DSO4_node[mask_A] = 1.0e-11
DH2_node[mask_A]  = 1.0e-8

# chamber B / SLM-B
DH_node[mask_B]   = 5.0e-9
DLi_node[mask_B]  = 8.0e-9
DBF4_node[mask_B] = 1.0e-9
DSO4_node[mask_B] = 5.0e-10
DH2_node[mask_B]  = 5.0e-9

# chamber C / SLM-Li
DH_node[mask_C]   = 1.0e-10
DLi_node[mask_C]  = 1.2e-8
DBF4_node[mask_C] = 5.0e-11
DSO4_node[mask_C] = 2.0e-11
DH2_node[mask_C]  = 1.0e-9

def harmonic_mean(a, b, floor=1e-30):
    a = np.maximum(a, floor)
    b = np.maximum(b, floor)
    return 2.0 * a * b / (a + b)

DH_face = harmonic_mean(DH_node[:-1], DH_node[1:])
DLi_face = harmonic_mean(DLi_node[:-1], DLi_node[1:])
DBF4_face = harmonic_mean(DBF4_node[:-1], DBF4_node[1:])
DSO4_face = harmonic_mean(DSO4_node[:-1], DSO4_node[1:])
DH2_face = harmonic_mean(DH2_node[:-1], DH2_node[1:])

# ---------- initial conditions ----------
c_floor = 1e-2   # mol/m^3

# Chamber A concentrations (M)
cH_A_M   = 0.055000
cLi_A_M  = 0.055000
cBF4_A_M = 0.018334

# Chamber B concentrations (M)
cH_B_M   = 0.055000
cLi_B_M  = 0.055000
cBF4_B_M = 0.018334

# Chamber C concentrations (M)
cH_C_M   = 0.055000
cLi_C_M  = 0.055000
cBF4_C_M = 0.018334

# convert M -> mol/m^3
cH_A   = 1000.0 * cH_A_M
cLi_A  = 1000.0 * cLi_A_M
cBF4_A = 1000.0 * cBF4_A_M

cH_B   = 1000.0 * cH_B_M
cLi_B  = 1000.0 * cLi_B_M
cBF4_B = 1000.0 * cBF4_B_M

cH_C   = 1000.0 * cH_C_M
cLi_C  = 1000.0 * cLi_C_M
cBF4_C = 1000.0 * cBF4_C_M

# piecewise initial profiles
cH0 = np.full(Nx, c_floor)
cLi0 = np.full(Nx, c_floor)
cBF40 = np.full(Nx, c_floor)
cH20 = np.full(Nx, c_floor)   # H2 starts at floor everywhere

cH0[mask_A]   = cH_A
cLi0[mask_A]  = cLi_A
cBF40[mask_A] = cBF4_A

cH0[mask_B]   = cH_B
cLi0[mask_B]  = cLi_B
cBF40[mask_B] = cBF4_B

cH0[mask_C]   = cH_C
cLi0[mask_C]  = cLi_C
cBF40[mask_C] = cBF4_C

# smoother interfaces
cH0 = gaussian_filter1d(cH0, sigma=2)
cLi0 = gaussian_filter1d(cLi0, sigma=2)
cBF40 = gaussian_filter1d(cBF40, sigma=2)
cH20 = gaussian_filter1d(cH20, sigma=2)

# state vector: H+, Li+, BF4-, H2
y0 = np.hstack([cH0, cLi0, cBF40, cH20])

case_tag = f"{mode}_I{i_app:.4f}".replace(".", "p")

# ---------- helpers ----------
def reconstruct_so4(cH, cLi, cBF4):
    """
    Electroneutrality:
        cH + cLi - cBF4 - 2*cSO4 = 0
    """
    cSO4 = 0.5 * (cH + cLi - cBF4)
    return np.maximum(cSO4, c_floor)

def unpack_state(y):
    cH = np.maximum(y[:Nx], c_floor)
    cLi = np.maximum(y[Nx:2*Nx], c_floor)
    cBF4 = np.maximum(y[2*Nx:3*Nx], c_floor)
    cH2 = np.maximum(y[3*Nx:4*Nx], c_floor)
    return cH, cLi, cBF4, cH2

def grad_node(f):
    df = np.zeros_like(f)
    df[1:-1] = (f[2:] - f[:-2]) / (2.0 * dx)
    df[0] = (f[1] - f[0]) / dx
    df[-1] = (f[-1] - f[-2]) / dx
    return df

def compute_dphi_dx_face(cH, cLi, cBF4, cSO4):
    """
    From current closure:
      i/F = -sum(z_i D_i dc_i/dx) - (F/RT) * sum(z_i^2 D_i c_i) * dphi/dx

    H2 is neutral, so it does not enter this equation.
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
    dphi_dx = np.nan_to_num(dphi_dx, nan=0.0, posinf=1e6, neginf=-1e6)

    return dphi_dx

def reconstruct_phi_from_field(dphi_dx_face, phi0=0.0):
    phi = np.zeros(Nx)
    phi[0] = phi0
    for i in range(Nx - 1):
        phi[i + 1] = phi[i] + dphi_dx_face[i] * dx
    phi = np.nan_to_num(phi, nan=0.0, posinf=0.0, neginf=0.0)
    return phi

def face_flux_from_field(c, D_face, z, dphi_dx_face):
    c = np.maximum(c, c_floor)
    dc_dx_face = (c[1:] - c[:-1]) / dx
    dc_dx_face = np.clip(dc_dx_face, -1e8, 1e8)
    c_face = 0.5 * (c[1:] + c[:-1])

    J = -D_face * dc_dx_face - (z * D_face * F / (R * T)) * c_face * dphi_dx_face
    J = np.nan_to_num(J, nan=0.0, posinf=1e20, neginf=-1e20)
    return J

def face_flux_neutral(c, D_face):
    c = np.maximum(c, c_floor)
    dc_dx_face = (c[1:] - c[:-1]) / dx
    dc_dx_face = np.clip(dc_dx_face, -1e8, 1e8)
    J = -D_face * dc_dx_face
    J = np.nan_to_num(J, nan=0.0, posinf=1e20, neginf=-1e20)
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
    cSO4 = reconstruct_so4(cH, cLi, cBF4)

    dphi_dx_face = compute_dphi_dx_face(cH, cLi, cBF4, cSO4)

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
    out = np.nan_to_num(out, nan=0.0, posinf=1e20, neginf=-1e20)
    return out

# ---------- time stepping ----------
t_chunk = 5
max_time = 1250
min_time = 750

tol_rate_rel = 1e-4
tol_delta_rel = 1e-4
tol_rate_abs = 1e-8
tol_delta_abs = 1e-8

t0 = 0.0
y_current = y0.copy()

times = []
max_rates = []
max_deltas = []
rel_rates = []
rel_deltas = []

saved_states = []
saved_times = []

converged = False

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
    scale_c = max(np.max(np.abs(y_current)), 1.0)

    rel_rate = max_rate / scale_c
    rel_delta = max_delta / scale_c

    times.append(t0)
    max_rates.append(max_rate)
    max_deltas.append(max_delta)
    rel_rates.append(rel_rate)
    rel_deltas.append(rel_delta)

    print(
        f"t = {t0:.2f} s   "
        f"max|dc/dt| = {max_rate:.3e} mol/m^3/s   "
        f"max|Δc| = {max_delta:.3e} mol/m^3   "
        f"rel|dc/dt| = {rel_rate:.3e} 1/s   "
        f"rel|Δc| = {rel_delta:.3e}"
    )

    if np.isnan(y_current).any() or np.isinf(y_current).any():
        print("Stopping: NaN or Inf detected")
        break

    if (t0 >= min_time) and (
        ((rel_rate < tol_rate_rel) and (rel_delta < tol_delta_rel)) or
        ((max_rate < tol_rate_abs) and (max_delta < tol_delta_abs))
    ):
        converged = True
        print("\nOperational convergence reached.")
        break

if not converged:
    print("\nWarning: operational convergence not reached within max_time.")

# ---------- final state ----------
cH_raw, cLi_raw, cBF4_raw, cH2_raw = unpack_state(y_current)
cSO4_raw = reconstruct_so4(cH_raw, cLi_raw, cBF4_raw)

# ---------- sample concentrations ----------
x_targets_um = [35, 80, 100]
x_targets = [xi * 1e-6 for xi in x_targets_um]

print("\nConcentrations at selected positions:\n")
for xi_um, xi in zip(x_targets_um, x_targets):
    idx = np.argmin(np.abs(x - xi))

    print(f"x = {xi_um} μm (node {idx}, actual {x[idx]*1e6:.2f} μm):")
    print(f"  H+     = {cH_raw[idx]/1000:.6f} M")
    print(f"  Li+    = {cLi_raw[idx]/1000:.6f} M")
    print(f"  BF4-   = {cBF4_raw[idx]/1000:.6f} M")
    print(f"  SO4^2- = {cSO4_raw[idx]/1000:.6f} M")
    print(f"  H2     = {cH2_raw[idx]/1000:.6f} M")
    print("")

dphi_dx_face_final = compute_dphi_dx_face(cH_raw, cLi_raw, cBF4_raw, cSO4_raw)
phi_final = reconstruct_phi_from_field(dphi_dx_face_final, phi0=0.0)

JH_face_final   = face_flux_from_field(cH_raw,   DH_face,   zH,   dphi_dx_face_final)
JLi_face_final  = face_flux_from_field(cLi_raw,  DLi_face,  zLi,  dphi_dx_face_final)
JBF4_face_final = face_flux_from_field(cBF4_raw, DBF4_face, zBF4, dphi_dx_face_final)
JSO4_face_final = face_flux_from_field(cSO4_raw, DSO4_face, zSO4, dphi_dx_face_final)
JH2_face_final  = face_flux_neutral(cH2_raw, DH2_face)

i_face_final = F * (
    zH * JH_face_final
    + zLi * JLi_face_final
    + zBF4 * JBF4_face_final
    + zSO4 * JSO4_face_final
)

E_node = np.zeros(Nx)
E_node[1:-1] = -0.5 * (dphi_dx_face_final[:-1] + dphi_dx_face_final[1:])
E_node[0] = -dphi_dx_face_final[0]
E_node[-1] = -dphi_dx_face_final[-1]

# ---------- plotting ----------
cH = cH_raw / 1000.0
cLi = cLi_raw / 1000.0
cBF4 = cBF4_raw / 1000.0
cSO4 = cSO4_raw / 1000.0
cH2 = cH2_raw / 1000.0

title_time = f"{t0:.1f}"
state_label = "Operationally Converged" if converged else "Final"

plt.figure(figsize=(8, 5))
plt.plot(x * 1e6, cH, label="H+")
plt.plot(x * 1e6, cLi, label="Li+")
plt.plot(x * 1e6, cBF4, label="BF4-")
plt.plot(x * 1e6, cSO4, label="SO4^2-")
plt.plot(x * 1e6, cH2, label="H2")
plt.axvline(L_A * 1e6, ls="--", lw=1, color="k")
plt.axvline((L_A + L_B) * 1e6, ls="--", lw=1, color="k")
plt.xlabel("x (microns)")
plt.ylabel("Concentration (M)")
plt.title(f"{state_label} electroneutral profiles at t={title_time} s")
plt.legend()
plt.tight_layout()
plt.savefig(f"{output_dir}/profiles_{case_tag}.png", dpi=300)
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

plt.figure(figsize=(8, 5))
plt.plot(x * 1e6, E_node)
plt.axvline(L_A * 1e6, ls="--", lw=1, color="k")
plt.axvline((L_A + L_B) * 1e6, ls="--", lw=1, color="k")
plt.xlabel("x (microns)")
plt.ylabel("Electric field (V/m)")
plt.title("Electric field from current closure")
plt.tight_layout()
plt.savefig(f"{output_dir}/field_{case_tag}.png", dpi=300)
plt.close()

plt.figure(figsize=(8, 5))
plt.plot(x_face * 1e6, i_face_final)
plt.axhline(i_target, ls="--", lw=1, color="k", label="target current")
plt.axvline(L_A * 1e6, ls="--", lw=1, color="k")
plt.axvline((L_A + L_B) * 1e6, ls="--", lw=1, color="k")
plt.xlabel("x_face (microns)")
plt.ylabel("Current density (A/m^2)")
plt.title("Total ionic current")
plt.legend()
plt.tight_layout()
plt.savefig(f"{output_dir}/current_{case_tag}.png", dpi=300)
plt.close()

print("\nSaved:")
print(f"  {output_dir}/profiles_{case_tag}.png")
print(f"  {output_dir}/potential_{case_tag}.png")
print(f"  {output_dir}/field_{case_tag}.png")
print(f"  {output_dir}/current_{case_tag}.png")

# ---------- animation ----------
if len(saved_states) > 0:
    all_cH, all_cLi, all_cBF4, all_cSO4, all_cH2 = [], [], [], [], []
    for state in saved_states:
        cHk, cLik, cBF4k, cH2k = unpack_state(state)
        cSO4k = reconstruct_so4(cHk, cLik, cBF4k)

        all_cH.append(cHk / 1000.0)
        all_cLi.append(cLik / 1000.0)
        all_cBF4.append(cBF4k / 1000.0)
        all_cSO4.append(cSO4k / 1000.0)
        all_cH2.append(cH2k / 1000.0)

    all_vals = np.concatenate([
        np.array(all_cH).ravel(),
        np.array(all_cLi).ravel(),
        np.array(all_cBF4).ravel(),
        np.array(all_cSO4).ravel(),
        np.array(all_cH2).ravel()
    ])

    ymin = np.min(all_vals)
    ymax = np.max(all_vals)
    ypad = 0.05 * (ymax - ymin) if ymax > ymin else 1e-6

    gif_frames = []
    for k, (tk, state) in enumerate(zip(saved_times, saved_states)):
        cHk, cLik, cBF4k, cH2k = unpack_state(state)
        cSO4k = reconstruct_so4(cHk, cLik, cBF4k)

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(x * 1e6, cHk / 1000.0, label="H+")
        ax.plot(x * 1e6, cLik / 1000.0, label="Li+")
        ax.plot(x * 1e6, cBF4k / 1000.0, label="BF4-")
        ax.plot(x * 1e6, cSO4k / 1000.0, label="SO4^2-")
        ax.plot(x * 1e6, cH2k / 1000.0, label="H2")

        ax.axvline(L_A * 1e6, ls="--", lw=1, color="k")
        ax.axvline((L_A + L_B) * 1e6, ls="--", lw=1, color="k")

        ax.set_xlabel("x (microns)")
        ax.set_ylabel("Concentration (M)")
        ax.set_title(
            f"Electroneutral migration run with H2 at t={tk:.1f} s\n"
            f"mode={mode}, i_app={i_app} A/m^2"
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