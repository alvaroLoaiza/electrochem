#this is going to be the same as model_3 but with the electro neutrality constraint added in, and the resulting algebraic variable solved for at each time step.

import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import os

# ---------- output directory ----------
output_dir = "EN_oldJ_mod4"
os.makedirs(output_dir, exist_ok=True)
print("Saving results to:", os.path.abspath(output_dir))

# ---------- constants ----------
F = 96485.3329
R = 8.314462618
T = 298.15

# ---------- domain ----------
L = 250e-6
Nx = 301
x = np.linspace(0, L, Nx)
dx = x[1] - x[0]

# ---------- species ----------
zH, zLi, zBF4, zSO4 = +1, +1, -1, -2

DH   = 5e-9
DLi  = 5e-11
DBF4 = 1e-9
DSO4 = 8e-10

# ---------- galvanostatic mode ----------
i_app = 1.0   # A/m^2

# ---------- boundary fluxes ----------
# Starter assumption: H+ carries the Faradaic flux
JH_left   = -(i_app / F)
JH_right  = +(i_app / F)

JLi_left   = 0.0
JLi_right  = 0.0

JBF4_left  = 0.0
JBF4_right = 0.0

# ---------- initial conditions ----------
# 1 M H+, 1 M Li+, 1 M BF4-, 0.5 M SO4^2-
# Neutrality: 1 + 1 - 1 - 2*0.5 = 0
cH0   = 1000.0
cLi0  = 1000.0
cBF40 = 1000.0

# evolve only H+, Li+, BF4-
y0 = np.hstack([
    np.full(Nx, cH0),
    np.full(Nx, cLi0),
    np.full(Nx, cBF40),
])

case_tag = f"I{i_app:.3f}".replace(".", "p")

# ---------- helpers ----------
def grad_centered(c):
    dc_dx = np.zeros_like(c)
    dc_dx[1:-1] = (c[2:] - c[:-2]) / (2 * dx)
    dc_dx[0]    = (c[1] - c[0]) / dx
    dc_dx[-1]   = (c[-1] - c[-2]) / dx
    return dc_dx

def reconstruct_so4(cH, cLi, cBF4):
    # cH + cLi - cBF4 - 2*cSO4 = 0
    return 0.5 * (cH + cLi - cBF4)

def electric_field_en(cH, cLi, cBF4, cSO4):
    """
    Electroneutral current closure:
    dphi/dx = -(RT/F) * [ sum(z_i D_i dc_i/dx) + i_app/F ] / [ sum(z_i^2 D_i c_i) ]
    """
    dcH_dx   = grad_centered(cH)
    dcLi_dx  = grad_centered(cLi)
    dcBF4_dx = grad_centered(cBF4)
    dcSO4_dx = grad_centered(cSO4)

    num = (
        zH   * DH   * dcH_dx +
        zLi  * DLi  * dcLi_dx +
        zBF4 * DBF4 * dcBF4_dx +
        zSO4 * DSO4 * dcSO4_dx +
        i_app / F
    )

    den = (
        (zH**2)   * DH   * cH +
        (zLi**2)  * DLi  * cLi +
        (zBF4**2) * DBF4 * cBF4 +
        (zSO4**2) * DSO4 * cSO4
    )

    den = np.maximum(den, 1e-30)
    return -(R * T / F) * num / den

def flux(c, D, z, dphidx):
    dc_dx = grad_centered(c)
    return -D * dc_dx - (z * D * F / (R * T)) * c * dphidx

# ---------- RHS ----------
def rhs(t, y):
    cH   = y[:Nx].copy()
    cLi  = y[Nx:2*Nx].copy()
    cBF4 = y[2*Nx:].copy()

    cSO4 = reconstruct_so4(cH, cLi, cBF4)
    cSO4 = np.maximum(cSO4, 1e-12)

    dphidx = electric_field_en(cH, cLi, cBF4, cSO4)

    JH   = flux(cH,   DH,   zH,   dphidx)
    JLi  = flux(cLi,  DLi,  zLi,  dphidx)
    JBF4 = flux(cBF4, DBF4, zBF4, dphidx)

    # impose boundary fluxes directly
    JH[0]   = JH_left
    JH[-1]  = JH_right

    JLi[0]  = JLi_left
    JLi[-1] = JLi_right

    JBF4[0]  = JBF4_left
    JBF4[-1] = JBF4_right

    dJH_dx   = np.zeros_like(cH)
    dJLi_dx  = np.zeros_like(cLi)
    dJBF4_dx = np.zeros_like(cBF4)

    dJH_dx[1:-1]   = (JH[2:]   - JH[:-2])   / (2 * dx)
    dJLi_dx[1:-1]  = (JLi[2:]  - JLi[:-2])  / (2 * dx)
    dJBF4_dx[1:-1] = (JBF4[2:] - JBF4[:-2]) / (2 * dx)

    dJH_dx[0]   = (JH[1]   - JH[0])   / dx
    dJH_dx[-1]  = (JH[-1]  - JH[-2])  / dx

    dJLi_dx[0]  = (JLi[1]  - JLi[0])  / dx
    dJLi_dx[-1] = (JLi[-1] - JLi[-2]) / dx

    dJBF4_dx[0]  = (JBF4[1]  - JBF4[0])  / dx
    dJBF4_dx[-1] = (JBF4[-1] - JBF4[-2]) / dx

    dcH_dt   = -dJH_dx
    dcLi_dt  = -dJLi_dx
    dcBF4_dt = -dJBF4_dx

    return np.hstack([dcH_dt, dcLi_dt, dcBF4_dt])

# ---------- steady-state march ----------
t_chunk = 1.0
max_time = 500.0

tol_rate_rel = 1e-4
tol_delta_rel = 1e-4

tol_rate_abs = 1e-8
tol_delta_abs = 1e-8

min_time = 20.0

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
        t_eval=[t0 + t_chunk]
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

print(f"Final max|dc/dt|  = {max_rate:.3e} mol/m^3/s")
print(f"Final max|Δc|     = {max_delta:.3e} mol/m^3")
print(f"Final rel|dc/dt|  = {rel_rate:.3e} 1/s")
print(f"Final rel|Δc|     = {rel_delta:.3e}")

# ---------- final state ----------
cH_raw   = y_current[:Nx]
cLi_raw  = y_current[Nx:2*Nx]
cBF4_raw = y_current[2*Nx:]
cSO4_raw = reconstruct_so4(cH_raw, cLi_raw, cBF4_raw)

cSO4_raw = np.maximum(cSO4_raw, 1e-12)

cH   = cH_raw / 1000.0
cLi  = cLi_raw / 1000.0
cBF4 = cBF4_raw / 1000.0
cSO4 = cSO4_raw / 1000.0

dphidx_final = electric_field_en(cH_raw, cLi_raw, cBF4_raw, cSO4_raw)

JH_final   = flux(cH_raw,   DH,   zH,   dphidx_final)
JLi_final  = flux(cLi_raw,  DLi,  zLi,  dphidx_final)
JBF4_final = flux(cBF4_raw, DBF4, zBF4, dphidx_final)
JSO4_final = flux(cSO4_raw, DSO4, zSO4, dphidx_final)

# ---------- titles ----------
if converged:
    prof_title = f"Electroneutral Operationally Converged Profiles at t={t0:.1f} s\n i={i_app} A/m^2"
else:
    prof_title = f"Electroneutral Profiles at t={t0:.1f} s\n i={i_app} A/m^2"

# ---------- plots ----------
# concentrations
plt.figure(figsize=(8, 5))
plt.plot(x * 1e6, cH,   label="H+")
plt.plot(x * 1e6, cLi,  label="Li+")
plt.plot(x * 1e6, cBF4, label="BF4-")
plt.plot(x * 1e6, cSO4, label="SO4^2-")
plt.xlabel("x (microns)")
plt.ylabel("Concentration (M)")
plt.title(prof_title)
plt.legend()
plt.tight_layout()
plt.savefig(f"{output_dir}/profiles_{case_tag}.png", dpi=300)
plt.close()

# charge density check
rho = F * (zH * cH_raw + zLi * cLi_raw + zBF4 * cBF4_raw + zSO4 * cSO4_raw)

plt.figure(figsize=(8, 5))
plt.plot(x * 1e6, rho)
plt.xlabel("x (microns)")
plt.ylabel("Charge density (C/m^3)")
plt.title(f"Charge Density Check at t={t0:.1f} s\n i={i_app} A/m^2")
plt.tight_layout()
plt.savefig(f"{output_dir}/charge_density_{case_tag}.png", dpi=300)
plt.close()

# electric field
plt.figure(figsize=(8, 5))
plt.plot(x * 1e6, dphidx_final)
plt.xlabel("x (microns)")
plt.ylabel("dphi/dx (V/m)")
plt.title(f"Electric Field from Electroneutral Closure at t={t0:.1f} s\n i={i_app} A/m^2")
plt.tight_layout()
plt.savefig(f"{output_dir}/field_{case_tag}.png", dpi=300)
plt.close()

# fluxes
plt.figure(figsize=(8, 5))
plt.plot(x * 1e6, JH_final,   label="J_H+")
plt.plot(x * 1e6, JLi_final,  label="J_Li+")
plt.plot(x * 1e6, JBF4_final, label="J_BF4-")
plt.plot(x * 1e6, JSO4_final, label="J_SO4^2-")
plt.xlabel("x (microns)")
plt.ylabel("Flux (mol/m^2/s)")
plt.title(f"Flux Profiles at t={t0:.1f} s\n i={i_app} A/m^2")
plt.legend()
plt.tight_layout()
plt.savefig(f"{output_dir}/fluxes_{case_tag}.png", dpi=300)
plt.close()

# absolute metric 1
plt.figure(figsize=(8, 5))
if np.all(np.array(max_rates) > 0):
    plt.semilogy(times, max_rates, 'o-')
else:
    plt.plot(times, max_rates, 'o-')
plt.xlabel("Time (s)")
plt.ylabel("max |dc/dt| (mol/m^3/s)")
plt.title(f"Absolute Metric 1\n i={i_app} A/m^2")
plt.tight_layout()
plt.savefig(f"{output_dir}/conv_rate_abs_{case_tag}.png", dpi=300)
plt.close()

# absolute metric 2
plt.figure(figsize=(8, 5))
if np.all(np.array(max_deltas) > 0):
    plt.semilogy(times, max_deltas, 'o-')
else:
    plt.plot(times, max_deltas, 'o-')
plt.xlabel("Time (s)")
plt.ylabel("max |Δc| (mol/m^3)")
plt.title(f"Absolute Metric 2\n i={i_app} A/m^2")
plt.tight_layout()
plt.savefig(f"{output_dir}/conv_delta_abs_{case_tag}.png", dpi=300)
plt.close()

# relative metric 1
plt.figure(figsize=(8, 5))
if np.all(np.array(rel_rates) > 0):
    plt.semilogy(times, rel_rates, 'o-')
else:
    plt.plot(times, rel_rates, 'o-')
plt.xlabel("Time (s)")
plt.ylabel("rel |dc/dt| (1/s)")
plt.title(f"Relative Metric 1\n i={i_app} A/m^2")
plt.tight_layout()
plt.savefig(f"{output_dir}/conv_rate_rel_{case_tag}.png", dpi=300)
plt.close()

# relative metric 2
plt.figure(figsize=(8, 5))
if np.all(np.array(rel_deltas) > 0):
    plt.semilogy(times, rel_deltas, 'o-')
else:
    plt.plot(times, rel_deltas, 'o-')
plt.xlabel("Time (s)")
plt.ylabel("rel |Δc|")
plt.title(f"Relative Metric 2\n i={i_app} A/m^2")
plt.tight_layout()
plt.savefig(f"{output_dir}/conv_delta_rel_{case_tag}.png", dpi=300)
plt.close()

print("\nSaved:")
print(f"  {output_dir}/profiles_{case_tag}.png")
print(f"  {output_dir}/charge_density_{case_tag}.png")
print(f"  {output_dir}/field_{case_tag}.png")
print(f"  {output_dir}/fluxes_{case_tag}.png")
print(f"  {output_dir}/conv_rate_abs_{case_tag}.png")
print(f"  {output_dir}/conv_delta_abs_{case_tag}.png")
print(f"  {output_dir}/conv_rate_rel_{case_tag}.png")
print(f"  {output_dir}/conv_delta_rel_{case_tag}.png")