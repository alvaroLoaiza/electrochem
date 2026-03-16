import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import os

# ---------- constants ----------
F = 96485.3329
R = 8.314462618
T = 298.15

# ---------- domain ----------
L = 80e-6          # 80 microns
Nx = 301
x = np.linspace(0, L, Nx)
dx = x[1] - x[0]

# ---------- species params ----------
zH, zLi, zBF4 = +1, +1, -1

DH   = 1e-10        # m^2/s
DLi  = 1e-12       # m^2/s
DBF4 = 5e-11        # m^2/s (not sure))

# ---------- electric field (starter) ----------
Vapp = 0.01
dphidx = -Vapp / L   # uniform imposed field

# ---------- applied current (galvanostatic starter) ----------
i_app = 0.0          # A/m^2

# Boundary fluxes (mol/m^2/s)
# H+ carries the Faradaic boundary flux in this starter model
#JH_left   = -(i_app / F)
#JH_right  = +(i_app / F)

JH_left   = 0
JH_right  = 0

# Li+ and BF4- are blocking at both electrodes
JLi_left  = 0.0
JLi_right = 0.0
JBF4_left  = 0.0
JBF4_right = 0.0

# ---------- initial conditions ----------
# 1 M H+, 1 M Li+, 2 M BF4-  -> initially electroneutral
cH0   = 100.0     # mol/m^3
cLi0  = 10.0     # mol/m^3
cBF40 = 110.0     # mol/m^3

y0 = np.hstack([
    np.full(Nx, cH0),
    np.full(Nx, cLi0),
    np.full(Nx, cBF40)
])

def flux(c, D, z):
    """
    Nernst-Planck flux:
        J = -D dc/dx - (z D F / RT) c dphi/dx
    """
    dc_dx = np.zeros_like(c)
    dc_dx[1:-1] = (c[2:] - c[:-2]) / (2 * dx)

    migr = (z * D * F / (R * T)) * c * dphidx
    return -D * dc_dx - migr

def rhs(t, y):
    # unpack state vector
    cH   = y[:Nx].copy()
    cLi  = y[Nx:2*Nx].copy()
    cBF4 = y[2*Nx:].copy()

    # compute fluxes in the interior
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

    # simple positivity safeguard
    dcH_dt   = np.where(cH   <= 0, np.maximum(dcH_dt,   0), dcH_dt)
    dcLi_dt  = np.where(cLi  <= 0, np.maximum(dcLi_dt,  0), dcLi_dt)
    dcBF4_dt = np.where(cBF4 <= 0, np.maximum(dcBF4_dt, 0), dcBF4_dt)

    return np.hstack([dcH_dt, dcLi_dt, dcBF4_dt])

# ---------- integrate ----------
t_end = 10.0
t_eval = np.arange(0, t_end + 1, 1.0)   # 0,1,2,...,10
sol = solve_ivp(rhs, (0, t_end), y0, method="BDF", t_eval=t_eval)

# ---------- save frames with fixed axis scale ----------
os.makedirs("frames2", exist_ok=True)

cH_all   = sol.y[:Nx, :] / 1000.0   # convert to M
cLi_all  = sol.y[Nx:2*Nx, :] / 1000.0
cBF4_all = sol.y[2*Nx:, :] / 1000.0

ymin = min(cH_all.min(), cLi_all.min(), cBF4_all.min())
ymax = max(cH_all.max(), cLi_all.max(), cBF4_all.max())

pad = 0.05 * (ymax - ymin) if ymax > ymin else 1.0
ymin -= pad
ymax += pad





#try to get this as animated gif

for k, tk in enumerate(sol.t):
    fig, ax = plt.subplots()

    cH   = sol.y[:Nx, k] / 1000.0   # convert to M
    cLi  = sol.y[Nx:2*Nx, k] / 1000.0
    cBF4 = sol.y[2*Nx:, k]  / 1000.0

    ax.plot(x * 1e6, cH,   label="c_H+")
    ax.plot(x * 1e6, cLi,  label="c_Li+")
    ax.plot(x * 1e6, cBF4, label="c_BF4-")

    ax.set_xlabel("x (microns)")
    ax.set_ylabel("Concentration (M)")
    ax.set_title(f"t = {tk:.2f} s")
    ax.set_xlim(0, L * 1e6)
    ax.set_ylim(ymin, ymax)
    ax.legend()

    fig.savefig(f"frames2/frame_{k:03d}.png", dpi=300)
    plt.close(fig)

# end of file