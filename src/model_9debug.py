import numpy as np
from scipy.integrate import solve_ivp
from scipy.ndimage import gaussian_filter1d
import matplotlib.pyplot as plt
import os
import imageio.v2 as imageio

# ============================================================
# Transient 3-chamber model: A | B | C
# Debug/stable version with BOTH fixes:
#
# 1) solve_ivp failure check
# 2) no electric field: solve_poisson() returns zeros
#
# So this version is diffusion-only transport with boundary fluxes.
# ============================================================

# ---------- output directory ----------
output_dir = "PNP_mod3_three_chambers_noE"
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
i_app = 0.02      # A/m^2

"""
if mode.lower() == "charge":
    JH_left = -i_app / F
    JLi_right = -i_app / F
elif mode.lower() == "discharge":
    JH_left = +i_app / F
    JLi_right = +i_app / F
else:
    raise ValueError("mode must be 'charge' or 'discharge'")

"""
JLi_right = 0.0
JH_left = 0.0
JH_right = 0.0
JLi_left = 0.0
JBF4_left = 0.0
JBF4_right = 0.0
JSO4_left = 0.0
JSO4_right = 0.0

# ---------- geometry ----------
L_A = 70e-6   # SLM-H
L_B = 20e-6   # SLM-B
L_C = 20e-6   # SLM-Li
L = L_A + L_B + L_C

Nx = 180
x = np.linspace(0.0, L, Nx)
dx = x[1] - x[0]
x_face = 0.5 * (x[:-1] + x[1:])

mask_A = x <= L_A + 1e-15
mask_B = (x > L_A) & (x <= L_A + L_B + 1e-15)
mask_C = x > (L_A + L_B)

# ---------- species ----------
zH, zLi, zBF4, zSO4 = +1, +1, -1, -2

# ---------- diffusivities ----------
DH_node = np.zeros(Nx)
DLi_node = np.zeros(Nx)
DBF4_node = np.zeros(Nx)
DSO4_node = np.zeros(Nx)

# chamber A / SLM-H
DH_node[mask_A]   = 3.0e-8
DLi_node[mask_A]  = 3.0e-11
DBF4_node[mask_A] = 2.0e-11
DSO4_node[mask_A] = 1.0e-11

# chamber B / SLM-B
DH_node[mask_B]   = 5.0e-9
DLi_node[mask_B]  = 8.0e-9
DBF4_node[mask_B] = 1.0e-9
DSO4_node[mask_B] = 5.0e-10

# chamber C / SLM-Li
DH_node[mask_C]   = 1.0e-10
DLi_node[mask_C]  = 1.2e-8
DBF4_node[mask_C] = 5.0e-11
DSO4_node[mask_C] = 2.0e-11

def harmonic_mean(a, b, floor=1e-30):
    a = np.maximum(a, floor)
    b = np.maximum(b, floor)
    return 2.0 * a * b / (a + b)

DH_face = harmonic_mean(DH_node[:-1], DH_node[1:])
DLi_face = harmonic_mean(DLi_node[:-1], DLi_node[1:])
DBF4_face = harmonic_mean(DBF4_node[:-1], DBF4_node[1:])
DSO4_face = harmonic_mean(DSO4_node[:-1], DSO4_node[1:])

# ---------- initial conditions ----------
c_floor = 1e-9

cH0 = np.full(Nx, c_floor)
cLi0 = np.full(Nx, c_floor)
cBF40 = np.full(Nx, c_floor)
cSO40 = np.full(Nx, c_floor)

# chamber B only
cH_B0 = 300.0
cLi_B0 = 300.0
cBF4_B0 = 100.0
cSO4_B0 = 0.5 * (cH_B0 + cLi_B0 - cBF4_B0)

if cSO4_B0 <= 0:
    raise ValueError("Need cH_B0 + cLi_B0 > cBF4_B0 for electroneutral B chamber.")

cH0[mask_B] = cH_B0
cLi0[mask_B] = cLi_B0
cBF40[mask_B] = cBF4_B0
cSO40[mask_B] = cSO4_B0

# smooth the sharp interfaces
cH0 = gaussian_filter1d(cH0, sigma=2)
cLi0 = gaussian_filter1d(cLi0, sigma=2)
cBF40 = gaussian_filter1d(cBF40, sigma=2)
cSO40 = gaussian_filter1d(cSO40, sigma=2)

y0 = np.hstack([cH0, cLi0, cBF40, cSO40])

case_tag = f"{mode}_I{i_app:.3f}".replace(".", "p")

# ---------- helpers ----------
def grad_node(f):
    df = np.zeros_like(f)
    df[1:-1] = (f[2:] - f[:-2]) / (2.0 * dx)
    df[0] = (f[1] - f[0]) / dx
    df[-1] = (f[-1] - f[-2]) / dx
    return df

def solve_poisson(cH, cLi, cBF4, cSO4):
    # TEMPORARY DEBUG VERSION:
    # no electric field, no migration
    return np.zeros(Nx)

def face_flux(c, D_face, z, phi):
    c = np.maximum(c, c_floor)
    dc_dx_face = (c[1:] - c[:-1]) / dx
    dphi_dx_face = (phi[1:] - phi[:-1]) / dx
    c_face = 0.5 * (c[1:] + c[:-1])

    J = -D_face * dc_dx_face - (z * D_face * F / (R * T)) * c_face * dphi_dx_face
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
    cH   = np.maximum(y[:Nx], c_floor)
    cLi  = np.maximum(y[Nx:2*Nx], c_floor)
    cBF4 = np.maximum(y[2*Nx:3*Nx], c_floor)
    cSO4 = np.maximum(y[3*Nx:], c_floor)

    phi = solve_poisson(cH, cLi, cBF4, cSO4)

    JH_face   = face_flux(cH,   DH_face,   zH,   phi)
    JLi_face  = face_flux(cLi,  DLi_face,  zLi,  phi)
    JBF4_face = face_flux(cBF4, DBF4_face, zBF4, phi)
    JSO4_face = face_flux(cSO4, DSO4_face, zSO4, phi)

    dJH_dx   = divergence_from_faces(JH_face,   JH_left,   JH_right)
    dJLi_dx  = divergence_from_faces(JLi_face,  JLi_left,  JLi_right)
    dJBF4_dx = divergence_from_faces(JBF4_face, JBF4_left, JBF4_right)
    dJSO4_dx = divergence_from_faces(JSO4_face, JSO4_left, JSO4_right)

    dcH_dt   = -dJH_dx
    dcLi_dt  = -dJLi_dx
    dcBF4_dt = -dJBF4_dx
    dcSO4_dt = -dJSO4_dx

    out = np.hstack([dcH_dt, dcLi_dt, dcBF4_dt, dcSO4_dt])
    out = np.nan_to_num(out, nan=0.0, posinf=1e20, neginf=-1e20)
    return out

# ---------- pseudo-transient march ----------
t_chunk = 1
max_time = 500.0
min_time = 5.0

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
        atol=1e-9,
        rtol=1e-7,
    )

    # FIX 1: solver failure guard
    if not sol_chunk.success:
        print("Solver failed at t =", t0)
        print(sol_chunk.message)
        break

    y_current = sol_chunk.y[:, -1].copy()
    y_current = np.maximum(y_current, c_floor)
    t0 = sol_chunk.t[-1]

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

    saved_states.append(y_current.copy())
    saved_times.append(t0)

    print(
        f"t = {t0:.2f} s   "
        f"max|dc/dt| = {max_rate:.3e} mol/m^3/s   "
        f"max|Δc| = {max_delta:.3e} mol/m^3   "
        f"rel|dc/dt| = {rel_rate:.3e} 1/s   "
        f"rel|Δc| = {rel_delta:.3e}"
    )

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
cH_raw   = np.maximum(y_current[:Nx], c_floor)
cLi_raw  = np.maximum(y_current[Nx:2*Nx], c_floor)
cBF4_raw = np.maximum(y_current[2*Nx:3*Nx], c_floor)
cSO4_raw = np.maximum(y_current[3*Nx:], c_floor)

# ---------- sample concentrations at specific positions ----------
x_targets_um = [35, 80, 100]
x_targets = [xi * 1e-6 for xi in x_targets_um]

print("\nConcentrations at selected positions:\n")

for xi_um, xi in zip(x_targets_um, x_targets):
    idx = np.argmin(np.abs(x - xi))

    print(f"x = {xi_um} μm (node {idx}, actual {x[idx]*1e6:.2f} μm):")

    print(f"  H+   = {cH_raw[idx]/1000:.6f} M")
    print(f"  Li+  = {cLi_raw[idx]/1000:.6f} M")
    print(f"  BF4- = {cBF4_raw[idx]/1000:.6f} M")
    print(f"  SO4^2- = {cSO4_raw[idx]/1000:.6f} M")
    print("")


phi_final = solve_poisson(cH_raw, cLi_raw, cBF4_raw, cSO4_raw)
dphidx_final = grad_node(phi_final)

JH_face_final   = face_flux(cH_raw,   DH_face,   zH,   phi_final)
JLi_face_final  = face_flux(cLi_raw,  DLi_face,  zLi,  phi_final)
JBF4_face_final = face_flux(cBF4_raw, DBF4_face, zBF4, phi_final)
JSO4_face_final = face_flux(cSO4_raw, DSO4_face, zSO4, phi_final)

# convert to M for plotting
cH   = cH_raw / 1000.0
cLi  = cLi_raw / 1000.0
cBF4 = cBF4_raw / 1000.0
cSO4 = cSO4_raw / 1000.0

title_time = f"{t0:.1f}"
state_label = "Operationally Converged" if converged else "Final"

# ---------- animation limits ----------
all_cH, all_cLi, all_cBF4, all_cSO4 = [], [], [], []
for state in saved_states:
    all_cH.append(np.maximum(state[:Nx], c_floor) / 1000.0)
    all_cLi.append(np.maximum(state[Nx:2*Nx], c_floor) / 1000.0)
    all_cBF4.append(np.maximum(state[2*Nx:3*Nx], c_floor) / 1000.0)
    all_cSO4.append(np.maximum(state[3*Nx:], c_floor) / 1000.0)

all_vals = np.concatenate([
    np.array(all_cH).ravel(),
    np.array(all_cLi).ravel(),
    np.array(all_cBF4).ravel(),
    np.array(all_cSO4).ravel()
])

ymin = np.min(all_vals)
ymax = np.max(all_vals)
ypad = 0.05 * (ymax - ymin) if ymax > ymin else 1e-6

# ---------- GIF ----------
gif_frames = []
for k, (tk, state) in enumerate(zip(saved_times, saved_states)):
    cHk   = np.maximum(state[:Nx], c_floor) / 1000.0
    cLik  = np.maximum(state[Nx:2*Nx], c_floor) / 1000.0
    cBF4k = np.maximum(state[2*Nx:3*Nx], c_floor) / 1000.0
    cSO4k = np.maximum(state[3*Nx:], c_floor) / 1000.0

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(x * 1e6, cHk, label="H+")
    ax.plot(x * 1e6, cLik, label="Li+")
    ax.plot(x * 1e6, cBF4k, label="BF4-")
    ax.plot(x * 1e6, cSO4k, label="SO4^2-")

    ax.axvline(L_A * 1e6, ls="--", lw=1, color="k")
    ax.axvline((L_A + L_B) * 1e6, ls="--", lw=1, color="k")

    ax.set_xlabel("x (microns)")
    ax.set_ylabel("Concentration (M)")
    ax.set_title(f"No-electric-field debug run at t={tk:.1f} s\nmode={mode}, i_app={i_app} A/m^2")
    ax.set_ylim(ymin - ypad, ymax + 1.15 * ypad)
    ax.legend()
    plt.tight_layout()

    frame_path = os.path.join(frames_dir, f"frame_{k:04d}.png")
    fig.savefig(frame_path, dpi=200)
    plt.close(fig)

    gif_frames.append(imageio.imread(frame_path))

gif_path = os.path.join(output_dir, f"concentration_animation_{case_tag}.gif")
imageio.mimsave(gif_path, gif_frames, duration=0.4)

# ---------- plots ----------
plt.figure(figsize=(8, 5))
plt.plot(x * 1e6, cH, label="H+")
plt.plot(x * 1e6, cLi, label="Li+")
plt.plot(x * 1e6, cBF4, label="BF4-")
plt.plot(x * 1e6, cSO4, label="SO4^2-")
plt.axvline(L_A * 1e6, ls="--", lw=1, color="k")
plt.axvline((L_A + L_B) * 1e6, ls="--", lw=1, color="k")
plt.xlabel("x (microns)")
plt.ylabel("Concentration (M)")
plt.title(f"{state_label} three-chamber profiles at t={title_time} s\nno electric field")
plt.legend()
plt.tight_layout()
plt.savefig(f"{output_dir}/profiles_{case_tag}.png", dpi=300)
plt.close()

plt.figure(figsize=(8, 5))
plt.plot(x * 1e6, phi_final)
plt.xlabel("x (microns)")
plt.ylabel("phi (V)")
plt.title("Potential profile (should be zero everywhere)")
plt.tight_layout()
plt.savefig(f"{output_dir}/potential_{case_tag}.png", dpi=300)
plt.close()

plt.figure(figsize=(8, 5))
plt.plot(x * 1e6, dphidx_final)
plt.xlabel("x (microns)")
plt.ylabel("dphi/dx (V/m)")
plt.title("Electric field (should be zero everywhere)")
plt.tight_layout()
plt.savefig(f"{output_dir}/field_{case_tag}.png", dpi=300)
plt.close()

print("\nSaved:")
print(f"  {output_dir}/profiles_{case_tag}.png")
print(f"  {output_dir}/potential_{case_tag}.png")
print(f"  {output_dir}/field_{case_tag}.png")
print(f"  {gif_path}")