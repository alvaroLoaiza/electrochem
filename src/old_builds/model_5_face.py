
#face discretization of model 5

import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import os
import imageio.v2 as imageio

# ---------- output directory ----------
output_dir = "PNP_mod2_face"
frames_dir = os.path.join(output_dir, "frames")
os.makedirs(output_dir, exist_ok=True)
os.makedirs(frames_dir, exist_ok=True)
print("Saving results to:", os.path.abspath(output_dir))

# ---------- constants ----------
F = 96485.3329       # C/mol
R = 8.314462618      # J/mol/K
T = 298.15           # K

# ---------- permittivity ----------
eps0 = 8.854187817e-12   # F/m
eps_r = 80.0
eps = eps_r * eps0

# ---------- domain ----------
L = 250e-6
Nx = 300
x = np.linspace(0.0, L, Nx)          # node positions
dx = x[1] - x[0]
x_face = 0.5 * (x[:-1] + x[1:])      # face positions

# ---------- species ----------
zH, zLi, zBF4, zSO4 = +1, +1, -1, -2

DH   = 5e-9
DLi  = 5e-11
DBF4 = 1e-9
DSO4 = 8e-10

# ---------- applied voltage ----------
Vapp = 0.01
phi_left = 0.0
phi_right = Vapp

# ---------- boundary fluxes ----------
# blocking boundaries in this first face-flux PNP test
JH_left = JH_right = 0.0
JLi_left = JLi_right = 0.0
JBF4_left = JBF4_right = 0.0
JSO4_left = JSO4_right = 0.0

# ---------- initial conditions ----------
# mol/m^3
cH0   = 1.0
cLi0  = 1.0
cBF40 = 1.0
cSO40 = 0.5

y0 = np.hstack([
    np.full(Nx, cH0),
    np.full(Nx, cLi0),
    np.full(Nx, cBF40),
    np.full(Nx, cSO40),
])

case_tag = f"V{Vapp:.3f}".replace(".", "p")

# ---------- helpers ----------
def grad_node(f):
    df = np.zeros_like(f)
    df[1:-1] = (f[2:] - f[:-2]) / (2.0 * dx)
    df[0] = (f[1] - f[0]) / dx
    df[-1] = (f[-1] - f[-2]) / dx
    return df

def solve_poisson(cH, cLi, cBF4, cSO4):
    """
    Solve:
        -eps d2phi/dx2 = rho
    with Dirichlet BC:
        phi(0)=phi_left, phi(L)=phi_right
    """
    rho = F * (zH * cH + zLi * cLi + zBF4 * cBF4 + zSO4 * cSO4)

    A = np.zeros((Nx, Nx))
    b = np.zeros(Nx)

    # Dirichlet boundaries
    A[0, 0] = 1.0
    b[0] = phi_left
    A[-1, -1] = 1.0
    b[-1] = phi_right

    # interior
    for i in range(1, Nx - 1):
        A[i, i - 1] = 1.0
        A[i, i] = -2.0
        A[i, i + 1] = 1.0
        b[i] = -(dx**2 / eps) * rho[i]

    phi = np.linalg.solve(A, b)
    return phi

def face_flux(c, D, z, phi):
    """
    Conservative face flux:
        J_{i+1/2} = -D (c[i+1]-c[i])/dx
                    - (z D F / RT) c_face (phi[i+1]-phi[i])/dx
    Returns array of length Nx-1
    """
    dc_dx_face = (c[1:] - c[:-1]) / dx
    dphi_dx_face = (phi[1:] - phi[:-1]) / dx
    c_face = 0.5 * (c[1:] + c[:-1])

    J_face = -D * dc_dx_face - (z * D * F / (R * T)) * c_face * dphi_dx_face
    return J_face

def divergence_from_faces(J_face, J_left, J_right):
    """
    Build nodal divergence from face fluxes.
    J_face has length Nx-1:
        face 0   = between nodes 0 and 1
        face -1  = between nodes Nx-2 and Nx-1

    For node i:
        dJ/dx ~ (J_{i+1/2} - J_{i-1/2}) / dx
    """
    dJdx = np.zeros(Nx)

    # left boundary node
    dJdx[0] = (J_face[0] - J_left) / dx

    # interior nodes
    dJdx[1:-1] = (J_face[1:] - J_face[:-1]) / dx

    # right boundary node
    dJdx[-1] = (J_right - J_face[-1]) / dx

    return dJdx

# ---------- RHS ----------
def rhs(t, y):
    cH   = np.maximum(y[:Nx], 1e-12)
    cLi  = np.maximum(y[Nx:2*Nx], 1e-12)
    cBF4 = np.maximum(y[2*Nx:3*Nx], 1e-12)
    cSO4 = np.maximum(y[3*Nx:], 1e-12)

    # Poisson solve
    phi = solve_poisson(cH, cLi, cBF4, cSO4)

    # face fluxes
    JH_face   = face_flux(cH,   DH,   zH,   phi)
    JLi_face  = face_flux(cLi,  DLi,  zLi,  phi)
    JBF4_face = face_flux(cBF4, DBF4, zBF4, phi)
    JSO4_face = face_flux(cSO4, DSO4, zSO4, phi)

    # conservative divergence
    dJH_dx   = divergence_from_faces(JH_face,   JH_left,   JH_right)
    dJLi_dx  = divergence_from_faces(JLi_face,  JLi_left,  JLi_right)
    dJBF4_dx = divergence_from_faces(JBF4_face, JBF4_left, JBF4_right)
    dJSO4_dx = divergence_from_faces(JSO4_face, JSO4_left, JSO4_right)

    dcH_dt   = -dJH_dx
    dcLi_dt  = -dJLi_dx
    dcBF4_dt = -dJBF4_dx
    dcSO4_dt = -dJSO4_dx

    return np.hstack([dcH_dt, dcLi_dt, dcBF4_dt, dcSO4_dt])

# ---------- pseudo-transient march ----------
t_chunk = 0.5
max_time = 20.0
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
        rtol=1e-7
    )

    y_current = sol_chunk.y[:, -1]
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
cH_raw   = np.maximum(y_current[:Nx], 1e-12)
cLi_raw  = np.maximum(y_current[Nx:2*Nx], 1e-12)
cBF4_raw = np.maximum(y_current[2*Nx:3*Nx], 1e-12)
cSO4_raw = np.maximum(y_current[3*Nx:], 1e-12)

phi_final = solve_poisson(cH_raw, cLi_raw, cBF4_raw, cSO4_raw)
dphidx_final = grad_node(phi_final)

JH_face_final   = face_flux(cH_raw,   DH,   zH,   phi_final)
JLi_face_final  = face_flux(cLi_raw,  DLi,  zLi,  phi_final)
JBF4_face_final = face_flux(cBF4_raw, DBF4, zBF4, phi_final)
JSO4_face_final = face_flux(cSO4_raw, DSO4, zSO4, phi_final)

rho_final = F * (zH * cH_raw + zLi * cLi_raw + zBF4 * cBF4_raw + zSO4 * cSO4_raw)

# convert to M for plotting
cH   = cH_raw / 1000.0
cLi  = cLi_raw / 1000.0
cBF4 = cBF4_raw / 1000.0
cSO4 = cSO4_raw / 1000.0

title_time = f"{t0:.1f}"
state_label = "Operationally Converged" if converged else "Final"

# ---------- concentration animation limits ----------
all_cH = []
all_cLi = []
all_cBF4 = []
all_cSO4 = []

for state in saved_states:
    all_cH.append(np.maximum(state[:Nx], 1e-12) / 1000.0)
    all_cLi.append(np.maximum(state[Nx:2*Nx], 1e-12) / 1000.0)
    all_cBF4.append(np.maximum(state[2*Nx:3*Nx], 1e-12) / 1000.0)
    all_cSO4.append(np.maximum(state[3*Nx:], 1e-12) / 1000.0)

all_vals = np.concatenate([
    np.array(all_cH).ravel(),
    np.array(all_cLi).ravel(),
    np.array(all_cBF4).ravel(),
    np.array(all_cSO4).ravel()
])

ymin = np.min(all_vals)
ymax = np.max(all_vals)
ypad = 0.05 * (ymax - ymin) if ymax > ymin else 1e-6

# ---------- GIF animation ----------
gif_frames = []

for k, (tk, state) in enumerate(zip(saved_times, saved_states)):
    cHk   = np.maximum(state[:Nx], 1e-12) / 1000.0
    cLik  = np.maximum(state[Nx:2*Nx], 1e-12) / 1000.0
    cBF4k = np.maximum(state[2*Nx:3*Nx], 1e-12) / 1000.0
    cSO4k = np.maximum(state[3*Nx:], 1e-12) / 1000.0

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(x * 1e6, cHk, label="H+")
    ax.plot(x * 1e6, cLik, label="Li+")
    ax.plot(x * 1e6, cBF4k, label="BF4-")
    ax.plot(x * 1e6, cSO4k, label="SO4^2-")
    ax.set_xlabel("x (microns)")
    ax.set_ylabel("Concentration (M)")
    ax.set_title(f"PNP Face-Flux Concentrations at t={tk:.1f} s\nV={Vapp} V")
    ax.set_ylim(ymin - ypad, ymax + ypad)
    ax.legend()
    plt.tight_layout()

    frame_path = os.path.join(frames_dir, f"frame_{k:04d}.png")
    fig.savefig(frame_path, dpi=200)
    plt.close(fig)

    gif_frames.append(imageio.imread(frame_path))

gif_path = os.path.join(output_dir, f"concentration_animation_{case_tag}.gif")
imageio.mimsave(gif_path, gif_frames, duration=0.4)

# ---------- plots ----------
# concentrations
plt.figure(figsize=(8, 5))
plt.plot(x * 1e6, cH,   label="H+")
plt.plot(x * 1e6, cLi,  label="Li+")
plt.plot(x * 1e6, cBF4, label="BF4-")
plt.plot(x * 1e6, cSO4, label="SO4^2-")
plt.xlabel("x (microns)")
plt.ylabel("Concentration (M)")
plt.title(f"{state_label} PNP Profiles at t={title_time} s\nV={Vapp} V")
plt.legend()
plt.tight_layout()
plt.savefig(f"{output_dir}/profiles_{case_tag}.png", dpi=300)
plt.close()

# potential
plt.figure(figsize=(8, 5))
plt.plot(x * 1e6, phi_final)
plt.xlabel("x (microns)")
plt.ylabel("phi (V)")
plt.title(f"Potential Profile at t={title_time} s\nVapp={Vapp} V")
plt.tight_layout()
plt.savefig(f"{output_dir}/potential_{case_tag}.png", dpi=300)
plt.close()

# electric field
plt.figure(figsize=(8, 5))
plt.plot(x * 1e6, dphidx_final)
plt.xlabel("x (microns)")
plt.ylabel("dphi/dx (V/m)")
plt.title(f"Electric Field at t={title_time} s\nVapp={Vapp} V")
plt.tight_layout()
plt.savefig(f"{output_dir}/field_{case_tag}.png", dpi=300)
plt.close()

# charge density
plt.figure(figsize=(8, 5))
plt.plot(x * 1e6, rho_final)
plt.xlabel("x (microns)")
plt.ylabel("Charge density (C/m^3)")
plt.title(f"Charge Density at t={title_time} s\nVapp={Vapp} V")
plt.tight_layout()
plt.savefig(f"{output_dir}/charge_density_{case_tag}.png", dpi=300)
plt.close()

# face fluxes
plt.figure(figsize=(8, 5))
plt.plot(x_face * 1e6, JH_face_final,   label="J_H+")
plt.plot(x_face * 1e6, JLi_face_final,  label="J_Li+")
plt.plot(x_face * 1e6, JBF4_face_final, label="J_BF4-")
plt.plot(x_face * 1e6, JSO4_face_final, label="J_SO4^2-")
plt.xlabel("x_face (microns)")
plt.ylabel("Flux (mol/m^2/s)")
plt.title(f"Face Flux Profiles at t={title_time} s\nVapp={Vapp} V")
plt.legend()
plt.tight_layout()
plt.savefig(f"{output_dir}/fluxes_face_{case_tag}.png", dpi=300)
plt.close()

# absolute metric 1
plt.figure(figsize=(8, 5))
plt.semilogy(times, max_rates, 'o-')
plt.xlabel("Time (s)")
plt.ylabel("max |dc/dt| (mol/m^3/s)")
plt.title(f"Absolute Metric 1\nVapp={Vapp} V")
plt.tight_layout()
plt.savefig(f"{output_dir}/conv_rate_abs_{case_tag}.png", dpi=300)
plt.close()

# absolute metric 2
plt.figure(figsize=(8, 5))
plt.semilogy(times, max_deltas, 'o-')
plt.xlabel("Time (s)")
plt.ylabel("max |Δc| (mol/m^3)")
plt.title(f"Absolute Metric 2\nVapp={Vapp} V")
plt.tight_layout()
plt.savefig(f"{output_dir}/conv_delta_abs_{case_tag}.png", dpi=300)
plt.close()

# relative metric 1
plt.figure(figsize=(8, 5))
plt.semilogy(times, rel_rates, 'o-')
plt.xlabel("Time (s)")
plt.ylabel("rel |dc/dt| (1/s)")
plt.title(f"Relative Metric 1\nVapp={Vapp} V")
plt.tight_layout()
plt.savefig(f"{output_dir}/conv_rate_rel_{case_tag}.png", dpi=300)
plt.close()

# relative metric 2
plt.figure(figsize=(8, 5))
plt.semilogy(times, rel_deltas, 'o-')
plt.xlabel("Time (s)")
plt.ylabel("rel |Δc|")
plt.title(f"Relative Metric 2\nVapp={Vapp} V")
plt.tight_layout()
plt.savefig(f"{output_dir}/conv_delta_rel_{case_tag}.png", dpi=300)
plt.close()

print("\nSaved:")
print(f"  {output_dir}/profiles_{case_tag}.png")
print(f"  {output_dir}/potential_{case_tag}.png")
print(f"  {output_dir}/field_{case_tag}.png")
print(f"  {output_dir}/charge_density_{case_tag}.png")
print(f"  {output_dir}/fluxes_face_{case_tag}.png")
print(f"  {output_dir}/conv_rate_abs_{case_tag}.png")
print(f"  {output_dir}/conv_delta_abs_{case_tag}.png")
print(f"  {output_dir}/conv_rate_rel_{case_tag}.png")
print(f"  {output_dir}/conv_delta_rel_{case_tag}.png")
print(f"  {gif_path}")