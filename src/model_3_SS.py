import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import os

# ---------- output directory ----------
output_dir = "SS_plots"
os.makedirs(output_dir, exist_ok=True)

# ---------- constants ----------
F = 96485.3329       # C/mol
R = 8.314462618      # J/mol/K
T = 298.15           # K

# ---------- domain ----------
L = 250e-6           # m
Nx = 301
x = np.linspace(0, L, Nx)
dx = x[1] - x[0]

# ---------- species params ----------
zH, zLi, zBF4 = +1, +1, -1

DH   = 5e-9          # m^2/s
DLi  = 5e-11         # m^2/s
DBF4 = 1e-9          # m^2/s

# ---------- electric field ----------
Vapp = 0.1           # V
dphidx = -Vapp / L   # imposed uniform field

# ---------- applied current ----------
i_app = 0.0          # A/m^2

# Boundary fluxes (mol/m^2/s)
# H+ carries the Faradaic boundary flux in this starter model
JH_left   = -(i_app / F)
JH_right  = +(i_app / F)

# Li+ and BF4- are blocking at both electrodes
JLi_left  = 0.0
JLi_right = 0.0

JBF4_left  = 0.0
JBF4_right = 0.0

# ---------- initial conditions ----------
# 1 M H+, 1 M Li+, 2 M BF4-
cH0   = 1000.0       # mol/m^3
cLi0  = 1000.0       # mol/m^3
cBF40 = 2000.0       # mol/m^3

y0 = np.hstack([
    np.full(Nx, cH0),
    np.full(Nx, cLi0),
    np.full(Nx, cBF40)
])

# ---------- case label ----------
case_tag = f"V{Vapp:.3f}_I{i_app:.3f}"
case_tag = case_tag.replace(".", "p")

# ---------- Nernst-Planck flux ----------
def flux(c, D, z):
    """
    J = -D dc/dx - (z D F / RT) c dphi/dx
    """
    dc_dx = np.zeros_like(c)
    dc_dx[1:-1] = (c[2:] - c[:-2]) / (2 * dx)

    migr = (z * D * F / (R * T)) * c * dphidx
    return -D * dc_dx - migr

# ---------- RHS ----------
def rhs(t, y):

    cH   = y[:Nx].copy()
    cLi  = y[Nx:2*Nx].copy()
    cBF4 = y[2*Nx:].copy()

    # compute fluxes
    JH   = flux(cH,   DH,   zH)
    JLi  = flux(cLi,  DLi,  zLi)
    JBF4 = flux(cBF4, DBF4, zBF4)

    # impose boundary fluxes directly
    JH[0]    = JH_left
    JH[-1]   = JH_right

    JLi[0]   = JLi_left
    JLi[-1]  = JLi_right

    JBF4[0]  = JBF4_left
    JBF4[-1] = JBF4_right

    # divergence dJ/dx
    dJH_dx   = np.zeros_like(cH)
    dJLi_dx  = np.zeros_like(cLi)
    dJBF4_dx = np.zeros_like(cBF4)

    dJH_dx[1:-1]   = (JH[2:]   - JH[:-2])   / (2 * dx)
    dJLi_dx[1:-1]  = (JLi[2:]  - JLi[:-2])  / (2 * dx)
    dJBF4_dx[1:-1] = (JBF4[2:] - JBF4[:-2]) / (2 * dx)

    # one-sided boundary treatment
    dJH_dx[0]    = (JH[1]   - JH[0])   / dx
    dJH_dx[-1]   = (JH[-1]  - JH[-2])  / dx

    dJLi_dx[0]   = (JLi[1]  - JLi[0])  / dx
    dJLi_dx[-1]  = (JLi[-1] - JLi[-2]) / dx

    dJBF4_dx[0]  = (JBF4[1]  - JBF4[0])  / dx
    dJBF4_dx[-1] = (JBF4[-1] - JBF4[-2]) / dx

    # continuity equation: dc/dt = -dJ/dx
    dcH_dt   = -dJH_dx
    dcLi_dt  = -dJLi_dx
    dcBF4_dt = -dJBF4_dx

    return np.hstack([dcH_dt, dcLi_dt, dcBF4_dt])

# ---------- pseudo-transient march to steady state ----------
t_chunk = 1.0        # s
max_time = 500.0     # s
tol = 1e-8

t0 = 0.0
y_current = y0.copy()

times = []
max_rates = []

while t0 < max_time:

    sol = solve_ivp(
        rhs,
        (t0, t0 + t_chunk),
        y_current,
        method="BDF",
        t_eval=[t0 + t_chunk]
    )

    y_current = sol.y[:, -1]
    t0 = sol.t[-1]

    dydt = rhs(t0, y_current)
    max_rate = np.max(np.abs(dydt))

    times.append(t0)
    max_rates.append(max_rate)

    print(f"t = {t0:.2f} s   max|dc/dt| = {max_rate:.3e}")

    if max_rate < tol:
        print("\nSteady state reached.")
        break
else:
    print("\nWarning: steady state not reached within max_time.")

# ---------- extract steady state ----------
cH_raw   = y_current[:Nx]
cLi_raw  = y_current[Nx:2*Nx]
cBF4_raw = y_current[2*Nx:]

cH   = cH_raw / 1000.0
cLi  = cLi_raw / 1000.0
cBF4 = cBF4_raw / 1000.0

# ---------- concentration profiles ----------
plt.figure(figsize=(8, 5))

plt.plot(x * 1e6, cH,   label="H+")
plt.plot(x * 1e6, cLi,  label="Li+")
plt.plot(x * 1e6, cBF4, label="BF4-")

plt.xlabel("x (microns)")
plt.ylabel("Concentration (M)")
plt.title(f"Steady State Concentration Profiles\nV={Vapp} V, i={i_app} A/m^2")

plt.legend()
plt.tight_layout()
plt.savefig(f"{output_dir}/SS_profiles_{case_tag}.png", dpi=300)
plt.close()

# ---------- total concentration ----------
c_total = cH + cLi + cBF4

plt.figure(figsize=(8, 5))
plt.plot(x * 1e6, c_total)

plt.xlabel("x (microns)")
plt.ylabel("Total concentration (M)")
plt.title(f"Total Concentration\nV={Vapp} V, i={i_app} A/m^2")

plt.tight_layout()
plt.savefig(f"{output_dir}/total_concentration_{case_tag}.png", dpi=300)
plt.close()

# ---------- charge density ----------
# cH, cLi, cBF4 are in M here, so convert back to mol/m^3 for rho
rho = F * (zH * cH_raw + zLi * cLi_raw + zBF4 * cBF4_raw)

plt.figure(figsize=(8, 5))
plt.plot(x * 1e6, rho)

plt.xlabel("x (microns)")
plt.ylabel("Charge density (C/m^3)")
plt.title(f"Charge Density\nV={Vapp} V, i={i_app} A/m^2")

plt.tight_layout()
plt.savefig(f"{output_dir}/charge_density_{case_tag}.png", dpi=300)
plt.close()

# ---------- steady-state fluxes ----------
JH_ss   = flux(cH_raw,   DH,   zH)
JLi_ss  = flux(cLi_raw,  DLi,  zLi)
JBF4_ss = flux(cBF4_raw, DBF4, zBF4)

plt.figure(figsize=(8, 5))

plt.plot(x * 1e6, JH_ss,   label="J_H+")
plt.plot(x * 1e6, JLi_ss,  label="J_Li+")
plt.plot(x * 1e6, JBF4_ss, label="J_BF4-")

plt.xlabel("x (microns)")
plt.ylabel("Flux (mol/m^2/s)")
plt.title(f"Steady State Flux Profiles\nV={Vapp} V, i={i_app} A/m^2")

plt.legend()
plt.tight_layout()
plt.savefig(f"{output_dir}/flux_profiles_{case_tag}.png", dpi=300)
plt.close()

# ---------- convergence ----------
plt.figure(figsize=(8, 5))
plt.semilogy(times, max_rates, 'o-')

plt.xlabel("Time (s)")
plt.ylabel("max |dc/dt|")
plt.title(f"Convergence to Steady State\nV={Vapp} V, i={i_app} A/m^2")

plt.tight_layout()
plt.savefig(f"{output_dir}/convergence_{case_tag}.png", dpi=300)
plt.close()

print("\nSaved files:")
print(f"  {output_dir}/SS_profiles_{case_tag}.png")
print(f"  {output_dir}/total_concentration_{case_tag}.png")
print(f"  {output_dir}/charge_density_{case_tag}.png")
print(f"  {output_dir}/flux_profiles_{case_tag}.png")
print(f"  {output_dir}/convergence_{case_tag}.png")