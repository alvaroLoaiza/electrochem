import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import os
import imageio.v2 as imageio

# ============================================================
# Transient PNP face-flux model with three chambers/layers:
#   SLM-H | SLM-B | SLM-Li
#
# Same spirit as the user's PNP_mod2_face code, but now:
# - region-dependent diffusivities
# - galvanostatic boundary fluxes J = +/- i_app/F
# - charge/discharge mode
# ============================================================

# ---------- output directory ----------
output_dir = "PNP_mod3_three_chambers"
frames_dir = os.path.join(output_dir, "frames")
os.makedirs(output_dir, exist_ok=True)
os.makedirs(frames_dir, exist_ok=True)
print("Saving results to:", os.path.abspath(output_dir))

# ---------- constants ----------
F = 96485.3329
R = 8.314462618
T = 298.15

# ---------- permittivity ----------
eps0 = 8.854187817e-12
eps_r = 80.0
eps = eps_r * eps0

# ---------- operating mode ----------
mode = "charge"   # "charge" or "discharge"
i_app = 1.0       # A/m^2

# positive x: left -> right
# using the sign convention you asked for:
#   charge:    JH_left = -i/F , JLi_right = -i/F
#   discharge: JH_left = +i/F , JLi_right = +i/F
if mode.lower() == "charge":
    JH_left = -i_app / F
    JLi_right = -i_app / F
elif mode.lower() == "discharge":
    JH_left = +i_app / F
    JLi_right = +i_app / F
else:
    raise ValueError("mode must be 'charge' or 'discharge'")

# blocked boundaries for the other species/ends
JH_right = 0.0
JLi_left = 0.0
JBF4_left = 0.0
JBF4_right = 0.0
JSO4_left = 0.0
JSO4_right = 0.0

# ---------- three-layer domain ----------
L_H = 70e-6
L_B = 20e-6
L_Li = 20e-6
L = L_H + L_B + L_Li

Nx = 300
x = np.linspace(0.0, L, Nx)
dx = x[1] - x[0]
x_face = 0.5 * (x[:-1] + x[1:])

# node masks
mask_H = x <= L_H + 1e-15
mask_B = (x > L_H) & (x <= L_H + L_B + 1e-15)
mask_Li = x > (L_H + L_B)

# face masks
maskf_H = x_face <= L_H + 1e-15
maskf_B = (x_face > L_H) & (x_face <= L_H + L_B + 1e-15)
maskf_Li = x_face > (L_H + L_B)

# ---------- species ----------
zH, zLi, zBF4, zSO4 = +1, +1, -1, -2

# ---------- region-dependent diffusivities ----------
# node values
DH_node = np.zeros(Nx)
DLi_node = np.zeros(Nx)
DBF4_node = np.zeros(Nx)
DSO4_node = np.zeros(Nx)

# SLM-H: proton selective
DH_node[mask_H]   = 3.0e-8
DLi_node[mask_H]  = 3.0e-11
DBF4_node[mask_H] = 2.0e-11
DSO4_node[mask_H] = 1.0e-11

# SLM-B: mixed transport
DH_node[mask_B]   = 5.0e-9
DLi_node[mask_B]  = 8.0e-9
DBF4_node[mask_B] = 1.0e-9
DSO4_node[mask_B] = 5.0e-10

# SLM-Li: lithium selective
DH_node[mask_Li]   = 1.0e-10
DLi_node[mask_Li]  = 1.2e-8
DBF4_node[mask_Li] = 5.0e-11
DSO4_node[mask_Li] = 2.0e-11

def harmonic_mean(a, b, floor=1e-30):
    a = np.maximum(a, floor)
    b = np.maximum(b, floor)
    return 2.0 * a * b / (a + b)

# face diffusivities
DH_face = harmonic_mean(DH_node[:-1], DH_node[1:])
DLi_face = harmonic_mean(DLi_node[:-1], DLi_node[1:])
DBF4_face = harmonic_mean(DBF4_node[:-1], DBF4_node[1:])
DSO4_face = harmonic_mean(DSO4_node[:-1], DSO4_node[1:])

# ---------- applied voltage ----------
# Keep Dirichlet Poisson BCs like your original code.
Vapp = 0.01
phi_left = 0.0
phi_right = Vapp

# ---------- initial conditions ----------
# You can tune these later by region if you want.
cH0 = np.full(Nx, 50.0)
cLi0 = np.full(Nx, 50.0)
cBF40 = np.full(Nx, 25.0)
cSO40 = np.full(Nx, 25.0)

# bias the initial state a bit by region
cH0[mask_H] = 1000.0
cLi0[mask_Li] = 1000.0

cH0[mask_B] = 300.0
cLi0[mask_B] = 300.0
cBF40[mask_B] = 200.0
cSO40[mask_B] = 150.0

y0 = np.hstack([cH0, cLi0, cBF40, cSO40])

case_tag = f"{mode}_I{i_app:.3f}_V{Vapp:.3f}".replace(".", "p")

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

    A[0, 0] = 1.0
    b[0] = phi_left
    A[-1, -1] = 1.0
    b[-1] = phi_right

    for i in range(1, Nx - 1):
        A[i, i - 1] = 1.0
        A[i, i] = -2.0
        A[i, i + 1] = 1.0
        b[i] = -(dx**2 / eps) * rho[i]

    return np.linalg.solve(A, b)

def face_flux(c, D_face, z, phi):
    dc_dx_face = (c[1:] - c[:-1]) / dx
    dphi_dx_face = (phi[1:] - phi[:-1]) / dx
    c_face = 0.5 * (c[1:] + c[:-1])
    return -D_face * dc_dx_face - (z * D_face * F / (R * T)) * c_face * dphi_dx_face

def divergence_from_faces(J_face, J_left, J_right):
    dJdx = np.zeros(Nx)
    dJdx[0] = (J_face[0] - J_left) / dx
    dJdx[1:-1] = (J_face[1:] - J_face[:-1]) / dx
    dJdx[-1] = (J_right - J_face[-1]) / dx
    return dJdx

# ---------- RHS ----------
def rhs(t, y):
    cH   = np.maximum(y[:Nx], 1e-12)
    cLi  = np.maximum(y[Nx:2*Nx], 1e-12)
    cBF4 = np.maximum(y[2*Nx:3*Nx], 1e-12)
    cSO4 = np.maximum(y[3*Nx:], 1e-12)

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

JH_face_final   = face_flux(cH_raw,   DH_face,   zH,   phi_final)
JLi_face_final  = face_flux(cLi_raw,  DLi_face,  zLi,  phi_final)
JBF4_face_final = face_flux(cBF4_raw, DBF4_face, zBF4, phi_final)
JSO4_face_final = face_flux(cSO4_raw, DSO4_face, zSO4, phi_final)

rho_final = F * (zH * cH_raw + zLi * cLi_raw + zBF4 * cBF4_raw + zSO4 * cSO4_raw)

# convert to M for plotting
cH   = cH_raw / 1000.0
cLi  = cLi_raw / 1000.0
cBF4 = cBF4_raw / 1000.0
cSO4 = cSO4_raw / 1000.0

title_time = f"{t0:.1f}"
state_label = "Operationally Converged" if converged else "Final"

# ---------- concentration animation limits ----------
all_cH, all_cLi, all_cBF4, all_cSO4 = [], [], [], []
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

    ax.axvline(L_H * 1e6, ls="--", lw=1, color="k")
    ax.axvline((L_H + L_B) * 1e6, ls="--", lw=1, color="k")

    ax.text(0.15 * L_H * 1e6, ymax + 0.02*(ymax-ymin+1e-9), "SLM-H", ha="center")
    ax.text((L_H + 0.5*L_B) * 1e6, ymax + 0.02*(ymax-ymin+1e-9), "SLM-B", ha="center")
    ax.text((L_H + L_B + 0.5*L_Li) * 1e6, ymax + 0.02*(ymax-ymin+1e-9), "SLM-Li", ha="center")

    ax.set_xlabel("x (microns)")
    ax.set_ylabel("Concentration (M)")
    ax.set_title(f"Three-chamber PNP concentrations at t={tk:.1f} s\nmode={mode}, i_app={i_app} A/m^2, V={Vapp} V")
    ax.set_ylim(ymin - ypad, ymax + 1.15*ypad)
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
plt.axvline(L_H * 1e6, ls="--", lw=1, color="k")
plt.axvline((L_H + L_B) * 1e6, ls="--", lw=1, color="k")
plt.xlabel("x (microns)")
plt.ylabel("Concentration (M)")
plt.title(f"{state_label} three-chamber PNP profiles at t={title_time} s\nmode={mode}, i={i_app} A/m^2, V={Vapp} V")
plt.legend()
plt.tight_layout()
plt.savefig(f"{output_dir}/profiles_{case_tag}.png", dpi=300)
plt.close()

plt.figure(figsize=(8, 5))
plt.plot(x * 1e6, phi_final)
plt.axvline(L_H * 1e6, ls="--", lw=1, color="k")
plt.axvline((L_H + L_B) * 1e6, ls="--", lw=1, color="k")
plt.xlabel("x (microns)")
plt.ylabel("phi (V)")
plt.title(f"Potential profile at t={title_time} s\nmode={mode}, Vapp={Vapp} V")
plt.tight_layout()
plt.savefig(f"{output_dir}/potential_{case_tag}.png", dpi=300)
plt.close()

plt.figure(figsize=(8, 5))
plt.plot(x * 1e6, dphidx_final)
plt.axvline(L_H * 1e6, ls="--", lw=1, color="k")
plt.axvline((L_H + L_B) * 1e6, ls="--", lw=1, color="k")
plt.xlabel("x (microns)")
plt.ylabel("dphi/dx (V/m)")
plt.title(f"Electric field at t={title_time} s\nmode={mode}, Vapp={Vapp} V")
plt.tight_layout()
plt.savefig(f"{output_dir}/field_{case_tag}.png", dpi=300)
plt.close()

plt.figure(figsize=(8, 5))
plt.plot(x * 1e6, rho_final)
plt.axvline(L_H * 1e6, ls="--", lw=1, color="k")
plt.axvline((L_H + L_B) * 1e6, ls="--", lw=1, color="k")
plt.xlabel("x (microns)")
plt.ylabel("Charge density (C/m^3)")
plt.title(f"Charge density at t={title_time} s\nmode={mode}, Vapp={Vapp} V")
plt.tight_layout()
plt.savefig(f"{output_dir}/charge_density_{case_tag}.png", dpi=300)
plt.close()

plt.figure(figsize=(8, 5))
plt.plot(x_face * 1e6, JH_face_final, label="J_H+")
plt.plot(x_face * 1e6, JLi_face_final, label="J_Li+")
plt.plot(x_face * 1e6, JBF4_face_final, label="J_BF4-")
plt.plot(x_face * 1e6, JSO4_face_final, label="J_SO4^2-")
plt.axvline(L_H * 1e6, ls="--", lw=1, color="k")
plt.axvline((L_H + L_B) * 1e6, ls="--", lw=1, color="k")
plt.xlabel("x_face (microns)")
plt.ylabel("Flux (mol/m^2/s)")
plt.title(f"Face flux profiles at t={title_time} s\nmode={mode}, Vapp={Vapp} V")
plt.legend()
plt.tight_layout()
plt.savefig(f"{output_dir}/fluxes_face_{case_tag}.png", dpi=300)
plt.close()

plt.figure(figsize=(8, 5))
plt.semilogy(times, max_rates, 'o-')
plt.xlabel("Time (s)")
plt.ylabel("max |dc/dt| (mol/m^3/s)")
plt.title(f"Absolute metric 1\nmode={mode}, Vapp={Vapp} V")
plt.tight_layout()
plt.savefig(f"{output_dir}/conv_rate_abs_{case_tag}.png", dpi=300)
plt.close()

plt.figure(figsize=(8, 5))
plt.semilogy(times, max_deltas, 'o-')
plt.xlabel("Time (s)")
plt.ylabel("max |Δc| (mol/m^3)")
plt.title(f"Absolute metric 2\nmode={mode}, Vapp={Vapp} V")
plt.tight_layout()
plt.savefig(f"{output_dir}/conv_delta_abs_{case_tag}.png", dpi=300)
plt.close()

plt.figure(figsize=(8, 5))
plt.semilogy(times, rel_rates, 'o-')
plt.xlabel("Time (s)")
plt.ylabel("rel |dc/dt| (1/s)")
plt.title(f"Relative metric 1\nmode={mode}, Vapp={Vapp} V")
plt.tight_layout()
plt.savefig(f"{output_dir}/conv_rate_rel_{case_tag}.png", dpi=300)
plt.close()

plt.figure(figsize=(8, 5))
plt.semilogy(times, rel_deltas, 'o-')
plt.xlabel("Time (s)")
plt.ylabel("rel |Δc|")
plt.title(f"Relative metric 2\nmode={mode}, Vapp={Vapp} V")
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