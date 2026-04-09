import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import imageio
import os

# ---------- constants ----------
F = 96485.3329
R = 8.314462618
T = 298.15

# ---------- domain ----------
L = 250e-6          # 50 microns
Nx = 301
x = np.linspace(0, L, Nx)
dx = x[1] - x[0]

# ---------- species params ----------
zH, zLi = +1, +1
DH  = 5e-9         # m^2/s (example)
DLi = 5e-11        # m^2/s (example: much slower)

# ---------- electric field (starter) ----------
Vapp = 0.1         # set to 0 first; later try e.g. 0.1
dphidx = -Vapp / L # uniform field

# ---------- applied current (galvanostatic starter) ----------
i_app = 0        # A/m^2; start with 0, then try e.g. 50

# Boundary fluxes (mol/m^2/s)
JH_left  = -(i_app / F)
JH_right = +(i_app / F)
JLi_left = 0.0
JLi_right= 0.0

# ---------- initial conditions ----------
cH0  = 1000.0      # mol/m^3 (1 M)
cLi0 = 1000.0
y0 = np.hstack([np.full(Nx, cH0), np.full(Nx, cLi0)])

def flux(c, D, z):
    # J = -D dc/dx - (z D F / RT) c dphi/dx
    # dc/dx via centered difference for interior
    dc_dx = np.zeros_like(c)
    dc_dx[1:-1] = (c[2:] - c[:-2]) / (2*dx)
    # boundary dc/dx unused because we impose flux at boundaries directly
    migr = (z * D * F / (R*T)) * c * dphidx
    return -D * dc_dx - migr

def rhs(t, y):
    cH = y[:Nx].copy()
    cLi = y[Nx:].copy()

    # compute interior fluxes
    JH  = flux(cH, DH, zH)
    JLi = flux(cLi, DLi, zLi)

    # impose boundary fluxes directly
    JH[0]  = JH_left
    JH[-1] = JH_right
    JLi[0]  = JLi_left
    JLi[-1] = JLi_right

    # divergence dJ/dx
    dJH_dx = np.zeros_like(cH)
    dJLi_dx = np.zeros_like(cLi)
    dJH_dx[1:-1]  = (JH[2:]  - JH[:-2])  / (2*dx)
    dJLi_dx[1:-1] = (JLi[2:] - JLi[:-2]) / (2*dx)

    # boundary treatment: one-sided
    dJH_dx[0]   = (JH[1]  - JH[0]) / dx
    dJH_dx[-1]  = (JH[-1] - JH[-2]) / dx
    dJLi_dx[0]  = (JLi[1]  - JLi[0]) / dx
    dJLi_dx[-1] = (JLi[-1] - JLi[-2]) / dx

    dcH_dt  = -dJH_dx
    dcLi_dt = -dJLi_dx

    # keep concentrations from drifting slightly negative due to numerics (starter safety)
    # (Later you’ll want a better scheme; this is just to prevent instant blow-ups.)
    dcH_dt  = np.where(cH  <= 0, np.maximum(dcH_dt, 0), dcH_dt)
    dcLi_dt = np.where(cLi <= 0, np.maximum(dcLi_dt,0), dcLi_dt)

    return np.hstack([dcH_dt, dcLi_dt])

# ---------- integrate ----------



t_end = 10.0

# sol = solve_ivp(rhs, (0, t_end), y0, method="BDF", t_eval=np.linspace(0, t_end, 10))

t_eval = np.arange(0, t_end + 1, 1.0)   # 0 to 10 inclusive
sol = solve_ivp(rhs, (0, t_end), y0, method="BDF", t_eval=t_eval)

# ---------- plot snapshots ----------

"""""
plt.ion()
fig, ax = plt.subplots()

for k, tk in enumerate(sol.t):
    ax.clear()
    cH  = sol.y[:Nx, k]
    cLi = sol.y[Nx:, k]
    ax.plot(x*1e6, cH, label="c_H+")
    ax.plot(x*1e6, cLi, label="c_Li+")
    ax.set_xlabel("x (microns)")
    ax.set_ylabel("Concentration (mol/m^3)")
    ax.set_title(f"t = {tk:.2f} s")
    ax.legend()
    plt.pause(0.5)

plt.ioff()
plt.show()

"""


"""
fig, ax = plt.subplots()

for k, tk in enumerate(sol.t):
    cH = sol.y[:Nx, k]
    ax.plot(x*1e6, cH, label=f"t={tk:.1f}s")

ax.set_xlabel("x (microns)")
ax.set_ylabel("c_H+ (mol/m^3)")
ax.legend()
fig.savefig("all_times_H.png", dpi=300)
"""

"""
os.makedirs("frames", exist_ok=True)
images = []

for k, tk in enumerate(sol.t):
    fig, ax = plt.subplots()
    cH  = sol.y[:Nx, k]
    cLi = sol.y[Nx:, k]

    ax.plot(x*1e6, cH, label="c_H+")
    ax.plot(x*1e6, cLi, label="c_Li+")
    ax.set_xlabel("x (microns)")
    ax.set_ylabel("Concentration (mol/m^3)")
    ax.set_title(f"t = {tk:.2f} s")
    ax.legend()

    fname = f"frames/frame_{k:03d}.png"
    fig.savefig(fname, dpi=200)
    plt.close(fig)
    images.append(imageio.imread(fname))

imageio.mimsave("evolution.gif", images, duration=0.5)
"""

os.makedirs("frames", exist_ok=True)

"""""
for k, tk in enumerate(sol.t):
    fig, ax = plt.subplots()
    cH  = sol.y[:Nx, k]
    cLi = sol.y[Nx:, k]

    ax.plot(x*1e6, cH, label="c_H+")
    ax.plot(x*1e6, cLi, label="c_Li+")
    ax.set_xlabel("x (microns)")
    ax.set_ylabel("Concentration (mol/m^3)")
    ax.set_title(f"t = {tk:.2f} s")
    ax.legend()

    fig.savefig(f"frames/frame_{k:03d}.png", dpi=300)
    plt.close(fig)

    """

# --- compute global limits first ---
cH_all  = sol.y[:Nx, :]
cLi_all = sol.y[Nx:, :]

ymin = min(cH_all.min(), cLi_all.min())
ymax = max(cH_all.max(), cLi_all.max())

# optional padding so curves don't touch borders
pad = 0.05 * (ymax - ymin)
ymin -= pad
ymax += pad


# --- plotting loop ---
for k, tk in enumerate(sol.t):

    fig, ax = plt.subplots()

    cH  = sol.y[:Nx, k]
    cLi = sol.y[Nx:, k]

    ax.plot(x*1e6, cH, label="c_H+")
    ax.plot(x*1e6, cLi, label="c_Li+")

    ax.set_xlabel("x (m^-6)")
    ax.set_ylabel("Concentration (mol/m^3)")
    ax.set_title(f"t = {tk:.2f} s")

    # fixed axis scale
    ax.set_ylim(ymin, ymax)

    ax.legend()

    fig.savefig(f"frames/frame_{k:03d}.png", dpi=300)
    plt.close(fig)