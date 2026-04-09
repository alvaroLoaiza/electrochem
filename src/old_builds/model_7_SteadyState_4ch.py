import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import root
import os

# ============================================================
# Steady-state electroneutral multilayer SLM model
#   SLM-H | SLM-B | SLM-Li
#
# Version 1 assumptions:
# - quasi-steady membrane transport (not full cycle history)
# - electroneutral closure (no Poisson)
# - mobile species: H+, Li+, BF4-
# - SO4^2- reconstructed from electroneutrality
# - Faradaic boundary fluxes for H+ at left electrode and Li+ at right electrode
# - anions blocked at both electrodes
# - one operating mode at a time: charge or discharge
# - effective boundary concentrations are provided as operating-state inputs
#
# Notes:
# - Because a truly closed finite-inventory cell under sustained current is not
#   strictly time-independent forever, this script should be interpreted as a
#   quasi-steady operating-state model.
# - This is meant to bridge toward COMSOL-style steady solves while staying close
#   to the user's previous electroneutral / face-flux formulations.
# ============================================================

# ---------- output directory ----------
output_dir = "SS_EN_multilayer_SLM"
os.makedirs(output_dir, exist_ok=True)
print("Saving results to:", os.path.abspath(output_dir))

# ---------- constants ----------
F = 96485.3329       # C/mol
R = 8.314462618      # J/mol/K
T = 253.15           # K  (-20 C, closer to collaborator targets)

# ---------- operating mode ----------
mode = "charge"     # "charge" or "discharge"
i_mag = 20.0         # A/m^2  magnitude of applied current density

# Sign convention used here:
# positive x is left -> right across SLM-H | SLM-B | SLM-Li
# charging:  H+ consumed at left, Li+ released at right
#            JH_left = -i/F,   JLi_right = -i/F
# discharging: H+ produced at left, Li+ consumed at right
#              JH_left = +i/F, JLi_right = +i/F
#
# These choices make positive source flux point from the electrode into the membrane.
if mode.lower() == "charge":
    JH_left_target = -i_mag / F
    JLi_right_target = -i_mag / F
elif mode.lower() == "discharge":
    JH_left_target = +i_mag / F
    JLi_right_target = +i_mag / F
else:
    raise ValueError("mode must be 'charge' or 'discharge'")

# blocked species / boundaries
JLi_left_target = 0.0
JH_right_target = 0.0
JBF4_left_target = 0.0
JBF4_right_target = 0.0
JSO4_left_target = 0.0
JSO4_right_target = 0.0

# ---------- domain: SLM-H | SLM-B | SLM-Li ----------
L_H = 70e-6
L_B = 20e-6
L_Li = 20e-6
L = L_H + L_B + L_Li

Nx = 141
x = np.linspace(0.0, L, Nx)
dx = x[1] - x[0]
x_face = 0.5 * (x[:-1] + x[1:])
Nf = Nx - 1

# ---------- region masks ----------
mask_H = x <= L_H + 1e-15
mask_B = (x > L_H) & (x <= L_H + L_B + 1e-15)
mask_Li = x > (L_H + L_B)

# For faces, classify by face center
maskf_H = x_face <= L_H + 1e-15
maskf_B = (x_face > L_H) & (x_face <= L_H + L_B + 1e-15)
maskf_Li = x_face > (L_H + L_B)

# ---------- species charges ----------
zH = +1
zLi = +1
zBF4 = -1
zSO4 = -2

# ---------- effective diffusivities by region ----------
# These are starter values only. They should be tuned to match conductivity /
# transference targets from the collaborator document and MD-derived selectivity.
DH_node = np.zeros(Nx)
DLi_node = np.zeros(Nx)
DBF4_node = np.zeros(Nx)
DSO4_node = np.zeros(Nx)

# SLM-H: strong H+ selectivity
DH_node[mask_H]   = 3.0e-8
DLi_node[mask_H]  = 3.0e-11
DBF4_node[mask_H] = 2.0e-11
DSO4_node[mask_H] = 1.0e-11

# SLM-B: mixed transport
DH_node[mask_B]   = 5.0e-9
DLi_node[mask_B]  = 8.0e-9
DBF4_node[mask_B] = 1.0e-9
DSO4_node[mask_B] = 5.0e-10

# SLM-Li: strong Li+ selectivity
DH_node[mask_Li]   = 1.0e-10
DLi_node[mask_Li]  = 1.2e-8
DBF4_node[mask_Li] = 5.0e-11
DSO4_node[mask_Li] = 2.0e-11

# face diffusivities: harmonic average to handle jumps more robustly
def harmonic_mean(a, b, floor=1e-30):
    a = np.maximum(a, floor)
    b = np.maximum(b, floor)
    return 2.0 * a * b / (a + b)

DH_face = harmonic_mean(DH_node[:-1], DH_node[1:])
DLi_face = harmonic_mean(DLi_node[:-1], DLi_node[1:])
DBF4_face = harmonic_mean(DBF4_node[:-1], DBF4_node[1:])
DSO4_face = harmonic_mean(DSO4_node[:-1], DSO4_node[1:])

# ---------- effective fixed charge (mol/m^3 of charge) ----------
# Negative fixed charge promotes cation selectivity.
# Here kept modest and optional. Set to zero if you want a cleaner first pass.
cf_node = np.zeros(Nx)
cf_node[mask_H] = -100.0
cf_node[mask_B] = -20.0
cf_node[mask_Li] = -120.0

# ---------- operating-state boundary concentrations (mol/m^3) ----------
# These are effective concentrations at the membrane/electrode interfaces.
# They play the role of operating-state anchors, since a strictly closed cell
# under sustained current does not admit a universal time-independent state.
# You can later replace these by inventory constraints or Butler-Volmer kinetics.

# left boundary near H electrode / SLM-H side
cH_left_bc = 1200.0
cLi_left_bc = 20.0
cBF4_left_bc = 40.0

# right boundary near Li electrode / SLM-Li side
cH_right_bc = 20.0
cLi_right_bc = 1200.0
cBF4_right_bc = 40.0

c_floor = 1e-12


def reconstruct_so4(cH, cLi, cBF4, cf):
    """
    Electroneutrality with fixed charge:
        cH + cLi - cBF4 - 2*cSO4 + cf = 0
    ->  cSO4 = 0.5 * (cH + cLi - cBF4 + cf)

    cf is the fixed-charge density in mol/m^3 of charge.
    Negative cf means fixed negative charge.
    """
    return 0.5 * (cH + cLi - cBF4 + cf)


def face_flux(c, D_face, z, phi):
    dc_dx = (c[1:] - c[:-1]) / dx
    dphi_dx = (phi[1:] - phi[:-1]) / dx
    c_face = 0.5 * (c[1:] + c[:-1])
    return -D_face * dc_dx - (z * D_face * F / (R * T)) * c_face * dphi_dx


def face_current(JH, JLi, JBF4, JSO4):
    return F * (zH * JH + zLi * JLi + zBF4 * JBF4 + zSO4 * JSO4)


def unpack_unknowns(u):
    cH = np.exp(u[:Nx])
    cLi = np.exp(u[Nx:2 * Nx])
    cBF4 = np.exp(u[2 * Nx:3 * Nx])
    phi = u[3 * Nx:]
    return cH, cLi, cBF4, phi


def make_initial_guess():
    cH0 = np.linspace(cH_left_bc, cH_right_bc, Nx)
    cLi0 = np.linspace(cLi_left_bc, cLi_right_bc, Nx)
    cBF40 = np.linspace(cBF4_left_bc, cBF4_right_bc, Nx)

    # Use a small linear potential drop as starter; sign from mode.
    phi_drop = np.sign(i_mag if mode == "charge" else -i_mag) * 0.05
    phi0 = np.linspace(0.0, phi_drop, Nx)

    return np.hstack([
        np.log(np.maximum(cH0, c_floor)),
        np.log(np.maximum(cLi0, c_floor)),
        np.log(np.maximum(cBF40, c_floor)),
        phi0,
    ])


def residual(u):
    cH, cLi, cBF4, phi = unpack_unknowns(u)
    cSO4 = reconstruct_so4(cH, cLi, cBF4, cf_node)

    # Keep sulfate physically nonnegative.
    # Since root() cannot enforce bounds, penalize invalid states strongly.
    if np.any(cSO4 <= c_floor):
        bad = np.zeros_like(u)
        bad[:Nx] = 1e6
        return bad

    # face fluxes
    JH = face_flux(cH, DH_face, zH, phi)
    JLi = face_flux(cLi, DLi_face, zLi, phi)
    JBF4 = face_flux(cBF4, DBF4_face, zBF4, phi)
    JSO4 = face_flux(cSO4, DSO4_face, zSO4, phi)
    i_face = face_current(JH, JLi, JBF4, JSO4)

    res = np.zeros_like(u)

    # ---- interior steady-state balances: dN_i/dx = 0 for H, Li, BF4 ----
    # using face flux difference on nodes 1..Nx-2
    res[1:Nx-1] = (JH[1:] - JH[:-1]) / dx
    res[Nx + 1:2 * Nx - 1] = (JLi[1:] - JLi[:-1]) / dx
    res[2 * Nx + 1:3 * Nx - 1] = (JBF4[1:] - JBF4[:-1]) / dx

    # ---- interior current conservation: di/dx = 0 ----
    res[3 * Nx + 1:4 * Nx - 1] = (i_face[1:] - i_face[:-1]) / dx

    # ---- boundary conditions for concentrations (effective operating state) ----
    res[0] = cH[0] - cH_left_bc
    res[Nx - 1] = JH[-1] - JH_right_target

    res[Nx] = JLi[0] - JLi_left_target
    res[2 * Nx - 1] = cLi[-1] - cLi_right_bc

    res[2 * Nx] = cBF4[0] - cBF4_left_bc
    res[3 * Nx - 1] = cBF4[-1] - cBF4_right_bc

    # ---- boundary conditions for potential/current ----
    # potential gauge on left, current target on right
    res[3 * Nx] = phi[0] - 0.0
    res[4 * Nx - 1] = i_face[-1] - (np.sign(JLi_right_target) * i_mag)

    return res


# ---------- solve ----------
u0 = make_initial_guess()
sol = root(residual, u0, method="hybr", options={"maxfev": 40000})

if not sol.success:
    print("\nWARNING: nonlinear solve did not fully converge.")
    print("Message:", sol.message)
else:
    print("\nSteady solve converged.")
    print(sol.message)

cH, cLi, cBF4, phi = unpack_unknowns(sol.x)
cSO4 = reconstruct_so4(cH, cLi, cBF4, cf_node)

JH_face = face_flux(cH, DH_face, zH, phi)
JLi_face = face_flux(cLi, DLi_face, zLi, phi)
JBF4_face = face_flux(cBF4, DBF4_face, zBF4, phi)
JSO4_face = face_flux(cSO4, DSO4_face, zSO4, phi)
i_face = face_current(JH_face, JLi_face, JBF4_face, JSO4_face)

# nodal electric field from phi
E_node = np.zeros(Nx)
E_node[1:-1] = -(phi[2:] - phi[:-2]) / (2.0 * dx)
E_node[0] = -(phi[1] - phi[0]) / dx
E_node[-1] = -(phi[-1] - phi[-2]) / dx

# nodal current contributions (average adjacent faces)
def face_to_node(qface):
    qnode = np.zeros(Nx)
    qnode[1:-1] = 0.5 * (qface[:-1] + qface[1:])
    qnode[0] = qface[0]
    qnode[-1] = qface[-1]
    return qnode

JH_node = face_to_node(JH_face)
JLi_node = face_to_node(JLi_face)
JBF4_node = face_to_node(JBF4_face)
JSO4_node = face_to_node(JSO4_face)

iH_node = F * zH * JH_node
iLi_node = F * zLi * JLi_node
iBF4_node = F * zBF4 * JBF4_node
iSO4_node = F * zSO4 * JSO4_node
itot_node = iH_node + iLi_node + iBF4_node + iSO4_node

# ---------- diagnostics ----------
print("\n=== Diagnostics ===")
print(f"mode = {mode}")
print(f"target |i| = {i_mag:.6g} A/m^2")
print(f"left H+ boundary target flux      = {JH_left_target:.6e} mol/m^2/s")
print(f"right Li+ boundary target flux    = {JLi_right_target:.6e} mol/m^2/s")
print(f"computed right-face current       = {i_face[-1]:.6e} A/m^2")
print(f"computed left-face current        = {i_face[0]:.6e} A/m^2")
print(f"min cSO4                          = {np.min(cSO4):.6e} mol/m^3")
print(f"max residual norm                 = {np.max(np.abs(residual(sol.x))):.6e}")

# layer voltage drops
idx_H_end = np.searchsorted(x, L_H)
idx_B_end = np.searchsorted(x, L_H + L_B)

phi_H_drop = phi[idx_H_end] - phi[0]
phi_B_drop = phi[idx_B_end] - phi[idx_H_end]
phi_Li_drop = phi[-1] - phi[idx_B_end]
phi_total = phi[-1] - phi[0]

print(f"Voltage drop across SLM-H  = {phi_H_drop:.6e} V")
print(f"Voltage drop across SLM-B  = {phi_B_drop:.6e} V")
print(f"Voltage drop across SLM-Li = {phi_Li_drop:.6e} V")
print(f"Total membrane drop        = {phi_total:.6e} V")

# approximate transference fractions by layer using mean absolute ionic current share
def region_slice(mask):
    return np.where(mask)[0]

for name, mask in [("SLM-H", mask_H), ("SLM-B", mask_B), ("SLM-Li", mask_Li)]:
    idx = region_slice(mask)
    denom = np.mean(np.abs(itot_node[idx])) + 1e-30
    tH_eff = np.mean(np.abs(iH_node[idx])) / denom
    tLi_eff = np.mean(np.abs(iLi_node[idx])) / denom
    tAn_eff = np.mean(np.abs(iBF4_node[idx] + iSO4_node[idx])) / denom
    print(f"{name}: tH~{tH_eff:.3f}, tLi~{tLi_eff:.3f}, t_anions~{tAn_eff:.3f}")

# ---------- save data ----------
np.savez(
    os.path.join(output_dir, f"steady_{mode}.npz"),
    x=x,
    cH=cH,
    cLi=cLi,
    cBF4=cBF4,
    cSO4=cSO4,
    phi=phi,
    E=E_node,
    JH=JH_node,
    JLi=JLi_node,
    JBF4=JBF4_node,
    JSO4=JSO4_node,
    iH=iH_node,
    iLi=iLi_node,
    iBF4=iBF4_node,
    iSO4=iSO4_node,
    itot=itot_node,
)

# ---------- plots ----------
# concentrations in M
plt.figure(figsize=(8, 5))
plt.plot(x * 1e6, cH / 1000.0, label="H+")
plt.plot(x * 1e6, cLi / 1000.0, label="Li+")
plt.plot(x * 1e6, cBF4 / 1000.0, label="BF4-")
plt.plot(x * 1e6, cSO4 / 1000.0, label="SO4^2-")
plt.axvline(L_H * 1e6, ls="--", lw=1)
plt.axvline((L_H + L_B) * 1e6, ls="--", lw=1)
plt.xlabel("x (microns)")
plt.ylabel("Concentration (M)")
plt.title(f"Steady multilayer electroneutral profiles ({mode})")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(output_dir, f"profiles_{mode}.png"), dpi=300)
plt.close()

plt.figure(figsize=(8, 5))
plt.plot(x * 1e6, phi)
plt.axvline(L_H * 1e6, ls="--", lw=1)
plt.axvline((L_H + L_B) * 1e6, ls="--", lw=1)
plt.xlabel("x (microns)")
plt.ylabel("phi (V)")
plt.title(f"Potential profile ({mode})")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, f"potential_{mode}.png"), dpi=300)
plt.close()

plt.figure(figsize=(8, 5))
plt.plot(x * 1e6, E_node)
plt.axvline(L_H * 1e6, ls="--", lw=1)
plt.axvline((L_H + L_B) * 1e6, ls="--", lw=1)
plt.xlabel("x (microns)")
plt.ylabel("Electric field (V/m)")
plt.title(f"Electric field ({mode})")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, f"field_{mode}.png"), dpi=300)
plt.close()

plt.figure(figsize=(8, 5))
plt.plot(x * 1e6, iH_node, label="i_H")
plt.plot(x * 1e6, iLi_node, label="i_Li")
plt.plot(x * 1e6, iBF4_node, label="i_BF4")
plt.plot(x * 1e6, iSO4_node, label="i_SO4")
plt.plot(x * 1e6, itot_node, label="i_total", linewidth=2)
plt.axvline(L_H * 1e6, ls="--", lw=1)
plt.axvline((L_H + L_B) * 1e6, ls="--", lw=1)
plt.xlabel("x (microns)")
plt.ylabel("Current density contribution (A/m^2)")
plt.title(f"Ionic current contributions ({mode})")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(output_dir, f"currents_{mode}.png"), dpi=300)
plt.close()

print("\nSaved outputs:")
for fname in [
    f"steady_{mode}.npz",
    f"profiles_{mode}.png",
    f"potential_{mode}.png",
    f"field_{mode}.png",
    f"currents_{mode}.png",
]:
    print(" -", os.path.join(output_dir, fname))