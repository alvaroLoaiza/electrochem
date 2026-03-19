#Poisson included in the model

import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import os

# ---------- output directory ----------
output_dir = "PNP_mod1"
os.makedirs(output_dir, exist_ok=True)
print("Saving results to:", os.path.abspath(output_dir))

# ---------- constants ----------
F = 96485.3329       # C/mol
R = 8.314462618      # J/mol/K
T = 298.15           # K

# ---------- permittivity ----------
eps0 = 8.854187817e-12   # F/m
eps_r = 80.0             # starter value: water-like
eps = eps_r * eps0

# ---------- domain ----------
L = 250e-6
Nx = 1000
x = np.linspace(0.0, L, Nx)
dx = x[1] - x[0]

# ---------- species ----------
zH, zLi, zBF4, zSO4 = +1, +1, -1, -2

DH   = 5e-9
DLi  = 5e-11
DBF4 = 1e-9
DSO4 = 8e-10

# ---------- applied voltage ----------
Vapp = 0.01   # volts; starter value
phi_left = 0.0
phi_right = Vapp

# ---------- boundary fluxes ----------
# blocking boundaries for all ions in this first PNP test
JH_left = JH_right = 0.0
JLi_left = JLi_right = 0.0
JBF4_left = JBF4_right = 0.0
JSO4_left = JSO4_right = 0.0

# ---------- initial conditions ----------
# 1 M H+, 1 M Li+, 1 M BF4-, 0.5 M SO4^2-
cH0   = 1000.0
cLi0  = 1000.0
cBF40 = 1000.0
cSO40 = 500.0

y0 = np.hstack([
    np.full(Nx, cH0),
    np.full(Nx, cLi0),
    np.full(Nx, cBF40),
    np.full(Nx, cSO40),
])

case_tag = f"V{Vapp:.3f}".replace(".", "p")

# ---------- helpers ----------
def grad_centered(c):
    dc_dx = np.zeros_like(c)
    dc_dx[1:-1] = (c[2:] - c[:-2]) / (2 * dx)
    dc_dx[0]    = (c[1] - c[0]) / dx
    dc_dx[-1]   = (c[-1] - c[-2]) / dx
    return dc_dx

def laplacian_centered(phi):
    d2phi = np.zeros_like(phi)
    d2phi[1:-1] = (phi[2:] - 2.0 * phi[1:-1] + phi[:-2]) / dx**2
    return d2phi

def solve_poisson(cH, cLi, cBF4, cSO4):
    """
    Solve:
        -eps * d2phi/dx2 = rho
    with Dirichlet BC:
        phi(0) = phi_left
        phi(L) = phi_right
    """
    rho = F * (zH * cH + zLi * cLi + zBF4 * cBF4 + zSO4 * cSO4)

    A = np.zeros((Nx, Nx))
    b = np.zeros(Nx)

    # Dirichlet boundaries
    A[0, 0] = 1.0
    b[0] = phi_left

    A[-1, -1] = 1.0
    b[-1] = phi_right

    # interior points
    for i in range(1, Nx - 1):
        A[i, i - 1] = 1.0
        A[i, i]     = -2.0
        A[i, i + 1] = 1.0
        b[i] = -(dx**2 / eps) * rho[i]

    phi = np.linalg.solve(A, b)
    return phi

def flux(c, D, z, dphidx):
    dc_dx = grad_centered(c)
    return -D * dc_dx - (z * D * F / (R * T)) * c * dphidx

# ---------- RHS ----------
def rhs(t, y):
    cH   = y[:Nx].copy()
    cLi  = y[Nx:2*Nx].copy()
    cBF4 = y[2*Nx:3*Nx].copy()
    cSO4 = y[3*Nx:].copy()

    # positivity floor for robustness
    cH   = np.maximum(cH,   1e-12)
    cLi  = np.maximum(cLi,  1e-12)
    cBF4 = np.maximum(cBF4, 1e-12)
    cSO4 = np.maximum(cSO4, 1e-12)

    # solve Poisson from instantaneous charge density
    phi = solve_poisson(cH, cLi, cBF4, cSO4)
    dphidx = grad_centered(phi)

    # fluxes
    JH   = flux(cH,   DH,   zH,   dphidx)
    JLi  = flux(cLi,  DLi,  zLi,  dphidx)
    JBF4 = flux(cBF4, DBF4, zBF4, dphidx)
    JSO4 = flux(cSO4, DSO4, zSO4, dphidx)

    # impose blocking boundary fluxes
    JH[0] = JH_left
    JH[-1] = JH_right

    JLi[0] = JLi_left
    JLi[-1] = JLi_right

    JBF4[0] = JBF4_left
    JBF4[-1] = JBF4_right

    JSO4[0] = JSO4_left
    JSO4[-1] = JSO4_right

    # divergence
    dJH_dx   = np.zeros_like(cH)
    dJLi_dx  = np.zeros_like(cLi)
    dJBF4_dx = np.zeros_like(cBF4)
    dJSO4_dx = np.zeros_like(cSO4)

    dJH_dx[1:-1]   = (JH[2:]   - JH[:-2])   / (2 * dx)
    dJLi_dx[1:-1]  = (JLi[2:]  - JLi[:-2])  / (2 * dx)
    dJBF4_dx[1:-1] = (JBF4[2:] - JBF4[:-2]) / (2 * dx)
    dJSO4_dx[1:-1] = (JSO4[2:] - JSO4[:-2]) / (2 * dx)

    dJH_dx[0]   = (JH[1]   - JH[0])   / dx
    dJH_dx[-1]  = (JH[-1]  - JH[-2])  / dx

    dJLi_dx[0]  = (JLi[1]  - JLi[0])  / dx
    dJLi_dx[-1] = (JLi[-1] - JLi[-2]) / dx

    dJBF4_dx[0]  = (JBF4[1]  - JBF4[0])  / dx
    dJBF4_dx[-1] = (JBF4[-1] - JBF4[-2]) / dx

    dJSO4_dx[0]  = (JSO4[1]  - JSO4[0])  / dx
    dJSO4_dx[-1] = (JSO4[-1] - JSO4[-2]) / dx

    dcH_dt   = -dJH_dx
    dcLi_dt  = -dJLi_dx
    dcBF4_dt = -dJBF4_dx
    dcSO4_dt = -dJSO4_dx

    return np.hstack([dcH_dt, dcLi_dt, dcBF4_dt, dcSO4_dt])

# ---------- pseudo-transient march ----------
t_chunk = 0.5
max_time = 50.0

tol_rate_rel = 1e-4
tol_delta_rel = 1e-4
tol_rate_abs = 1e-8
tol_delta_abs = 1e-8
min_time = 5.0

t0 = 0.0
y_current = y0.copy()

times = []
max_rates = []
max_deltas = []
rel_rates = []
rel_deltas = []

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
dphidx_final = grad_centered(phi_final)

JH_final   = flux(cH_raw,   DH,   zH,   dphidx_final)
JLi_final  = flux(cLi_raw,  DLi,  zLi,  dphidx_final)
JBF4_final = flux(cBF4_raw, DBF4, zBF4, dphidx_final)
JSO4_final = flux(cSO4_raw, DSO4, zSO4, dphidx_final)

rho_final = F * (zH * cH_raw + zLi * cLi_raw + zBF4 * cBF4_raw + zSO4 * cSO4_raw)

# convert to M for plotting
cH   = cH_raw / 1000.0
cLi  = cLi_raw / 1000.0
cBF4 = cBF4_raw / 1000.0
cSO4 = cSO4_raw / 1000.0

# ---------- plots ----------
title_time = f"{t0:.1f}"
state_label = "Operationally Converged" if converged else "Final"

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

# fluxes
plt.figure(figsize=(8, 5))
plt.plot(x * 1e6, JH_final,   label="J_H+")
plt.plot(x * 1e6, JLi_final,  label="J_Li+")
plt.plot(x * 1e6, JBF4_final, label="J_BF4-")
plt.plot(x * 1e6, JSO4_final, label="J_SO4^2-")
plt.xlabel("x (microns)")
plt.ylabel("Flux (mol/m^2/s)")
plt.title(f"Flux Profiles at t={title_time} s\nVapp={Vapp} V")
plt.legend()
plt.tight_layout()
plt.savefig(f"{output_dir}/fluxes_{case_tag}.png", dpi=300)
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
print(f"  {output_dir}/fluxes_{case_tag}.png")
print(f"  {output_dir}/conv_rate_abs_{case_tag}.png")
print(f"  {output_dir}/conv_delta_abs_{case_tag}.png")
print(f"  {output_dir}/conv_rate_rel_{case_tag}.png")
print(f"  {output_dir}/conv_delta_rel_{case_tag}.png")