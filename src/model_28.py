#model 28

# model_25_SOC.py
#
# Adds finite solid-phase inventories to model_24_IMEX_v2:
#
# CATHODE (LixMoS2):
#   Tracks x_Li (mol Li per mol MoS2) as a scalar SOC variable.
#   Capacity: Q_Li [mol/m^2] = rho_cat * L_cat * x_max / M_MoS2
#   dx_Li/dt = -iLi / (F * Q_Li / x_max)  =>  dQ_Li_remain/dt = -iLi/F
#   BV activity: a_solid_red = (x_Li/x_max)^0.5  (Li available to release)
#                a_solid_ox  = ((x_max-x_Li)/x_max)^0.5  (vacancy available)
#   When x_Li -> 0: cathode is fully charged, iLi -> 0.
#
# ANODE (H2 storage / Pd catalyst):
#   H2 can dissolve in Pd or be stored as compressed gas.
#   Track H2 areal inventory Q_H2 [mol/m^2].
#   dQ_H2/dt = +iH/(2F)  (H2 produced during charge, consumed during discharge)
#   BV activity for H2: a_H2 = (Q_H2 / Q_H2_max)^0.5
#   When Q_H2 -> 0 (discharge, no H2 left): anode reaction stops.
#
# Capacity estimates (from SLMX_cell_configuration.pdf):
#   MoS2 cathode: ~260 mAh/g target, areal loading 15-18 mg/cm^2
#   => Q_Li = 0.016 g/cm^2 * 260 mAh/g / (96485 C/mol) * 3600 s/h
#           = 0.016e-1 kg/m^2 * 260e-3 Ah/g * 3.6e3 s/h / 96485
#   Let's compute properly below.

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.linalg import solve_banded
import matplotlib.pyplot as plt
import os
import imageio.v2 as imageio
import time

output_dir = "EN_25_SOC"
frames_dir = os.path.join(output_dir, "frames")
os.makedirs(output_dir, exist_ok=True)
os.makedirs(frames_dir, exist_ok=True)
print("Output:", os.path.abspath(output_dir))

F  = 96485.3329; R = 8.314462618; T = 298.15; VT = R*T/F

mode          = "charge"
i_app_request = 1.0   # A/m^2

# ---- BV kinetics ----
i0_H=0.5; alpha_H=0.5; eta_H_mag=0.35
i0_Li=0.5; alpha_Li=0.5; eta_Li_mag=0.35
m_H_ox=0.5; m_H_red=0.5; m_Li_ox=0.5; m_Li_red=0.5
c_ref=1000.0; c_ref_H2=1000.0

# ---- Finite solid inventories ----
# Cathode: MoS2 + x Li+ + x e- <-> LixMoS2
# Areal loading: 16 mg/cm^2 = 0.16 kg/m^2
# MoS2 molar mass: 160 g/mol
# x_max = 1.0 (one Li per MoS2 formula unit, ~260 mAh/g theoretical)
# Q_Li_max = loading / M_MoS2 * x_max [mol Li / m^2]
loading_cat   = 0.16        # kg/m^2  (16 mg/cm^2)
M_MoS2        = 0.160       # kg/mol
x_max         = 1.0         # max Li stoichiometry
Q_Li_max      = loading_cat / M_MoS2 * x_max   # mol Li / m^2
print(f"Cathode Li capacity: Q_Li_max = {Q_Li_max:.4f} mol/m^2  "
      f"= {Q_Li_max*F/3600*1000:.1f} mAh/m^2  "
      f"= {Q_Li_max*F/3600*10:.1f} mAh/cm^2")

# Initial SOC:
# charge mode starts with cathode FULL of Li (x_Li = x_max, ready to discharge Li)
# discharge mode starts with cathode EMPTY (x_Li = 0, ready to accept Li)
if mode == "charge":
    x_Li_init = x_max      # fully lithiated -> will release Li during charge
else:
    x_Li_init = 0.01       # nearly empty -> will accept Li during discharge

Q_Li_remain = x_Li_init * Q_Li_max / x_max   # mol Li remaining in cathode [mol/m^2]

# Anode: H2 storage (Pd/C can absorb ~0.5-1 wt% H2; activated carbon ~1-2 wt%)
# Areal loading: 16 mg/cm^2 = 0.16 kg/m^2
# H2 storage capacity: ~1 wt% of Pd/C = 0.001 * 0.16 kg/m^2 / 0.002 kg/mol
loading_an    = 0.16        # kg/m^2
H2_wt_frac    = 0.005       # 0.5 wt% H2 storage in Pd/C
M_H2          = 0.002       # kg/mol
Q_H2_max      = loading_an * H2_wt_frac / M_H2   # mol H2 / m^2
print(f"Anode H2 capacity:  Q_H2_max  = {Q_H2_max:.4f} mol/m^2  "
      f"= {Q_H2_max*2*F/3600*10:.1f} mAh/cm^2 (2e- per H2)")

if mode == "charge":
    Q_H2_stored = 0.0       # start empty, H2 produced during charge
else:
    Q_H2_stored = Q_H2_max  # start full for discharge

# ---- Geometry ----
L_A=70e-6; L_B=20e-6; L_C=20e-6; L=L_A+L_B+L_C
Nx=110; x=np.linspace(0,L,Nx); dx=x[1]-x[0]
mask_A=x<=L_A+1e-15; mask_B=(x>L_A)&(x<=L_A+L_B+1e-15); mask_C=x>(L_A+L_B)
zH=+1; zLi=+1; zBF4=-1; zSO4=-2

c_floor=1.0; c_cap=2e4; flux_clip=500.0; dphi_hard_max=150.0
def M(c): return 1000.0*c

# ---- Diffusivities ----
DH_n=np.zeros(Nx); DLi_n=np.zeros(Nx); DBF4_n=np.zeros(Nx)
DSO4_n=np.zeros(Nx); DH2_n=np.zeros(Nx)
DH_n[mask_A]=2e-8;  DLi_n[mask_A]=1e-11; DBF4_n[mask_A]=1e-15; DSO4_n[mask_A]=1e-15; DH2_n[mask_A]=5e-9
DH_n[mask_B]=5e-9;  DLi_n[mask_B]=8e-9;  DBF4_n[mask_B]=1e-9;  DSO4_n[mask_B]=5e-10; DH2_n[mask_B]=1e-13
DH_n[mask_C]=3e-12; DLi_n[mask_C]=1.2e-8;DBF4_n[mask_C]=1e-15; DSO4_n[mask_C]=1e-15; DH2_n[mask_C]=1e-15
def hm(a,b): a=np.maximum(a,1e-30); b=np.maximum(b,1e-30); return 2*a*b/(a+b)
DH_f=hm(DH_n[:-1],DH_n[1:]); DLi_f=hm(DLi_n[:-1],DLi_n[1:])
DBF4_f=hm(DBF4_n[:-1],DBF4_n[1:]); DSO4_f=hm(DSO4_n[:-1],DSO4_n[1:])
DH2_f=hm(DH2_n[:-1],DH2_n[1:])

cfix_H=np.zeros(Nx); cfix_H[mask_A]=M(0.025)
cfix_Li=np.zeros(Nx); cfix_Li[mask_C]=M(0.030)

# ---- Initial concentrations ----
cH0=np.full(Nx,c_floor); cLi0=np.full(Nx,c_floor)
cBF40=np.full(Nx,c_floor); cSO40=np.full(Nx,c_floor); cH20=np.full(Nx,c_floor)
cH0[mask_A]=M(0.015); cLi0[mask_A]=M(1e-4); cBF40[mask_A]=M(1e-5); cSO40[mask_A]=M(1e-5); cH20[mask_A]=M(1e-5)
cH0[mask_B]=M(0.049118); cLi0[mask_B]=M(0.060987); cBF40[mask_B]=M(0.018343); cSO40[mask_B]=M(0.045881); cH20[mask_B]=M(1e-6)
cH0[mask_C]=M(1e-4); cLi0[mask_C]=M(0.020); cBF40[mask_C]=M(1e-5); cSO40[mask_C]=M(1e-5); cH20[mask_C]=M(1e-8)
for arr in [cH0,cLi0,cBF40,cSO40,cH20]:
    arr[:]=gaussian_filter1d(arr,sigma=2); arr[:]=np.maximum(arr,c_floor)

case_tag=f"{mode}_i{i_app_request:.2f}".replace(".","p")

# ---- Helpers ----
def face2node(dphi_f):
    d=np.zeros(Nx); d[0]=dphi_f[0]; d[1:-1]=0.5*(dphi_f[:-1]+dphi_f[1:]); d[-1]=dphi_f[-1]
    return d

def bv(i0,eta,alpha,a_ox,a_red):
    """BV with pre-computed activities (not concentration-based directly)."""
    beta=F/(R*T)
    return i0*(a_ox*np.exp(np.clip(alpha*beta*eta,-50,50))
               - a_red*np.exp(np.clip(-(1-alpha)*beta*eta,-50,50)))

def get_currents(cH_l, cH2_l, cLi_r, Q_Li_rem, Q_H2_stor):
    """
    BV currents with SOC-dependent solid activities.

    Cathode (LixMoS2 -> Li+ + MoS2 + e-, charge mode):
      a_Li_red = (x_Li/x_max)^0.5  [solid Li available to release]
      a_Li_ox  = ((x_max-x_Li)/x_max)^0.5  [vacancy to return Li, discharge]
      x_Li = Q_Li_rem / Q_Li_max * x_max

    Anode (H+ + e- -> 1/2 H2, charge mode):
      a_H_red = (cH_l/c_ref)^0.5   [H+ in electrolyte]
      a_H2_ox = (Q_H2_stor/Q_H2_max)^0.5  [H2 available for discharge]
      During charge: H2 is being PRODUCED, so a_H2_ox is NOT the limiting term.
      The cathodic (reduction) term uses a_H_red; the anodic (oxidation) uses a_H2_ox.
    """
    cH_l=max(float(cH_l),c_floor); cH2_l=max(float(cH2_l),c_floor)
    cLi_r=max(float(cLi_r),c_floor)

    # SOC fractions (clipped to [0,1])
    x_Li_frac = np.clip(Q_Li_rem / Q_Li_max, 0.0, 1.0)
    H2_frac   = np.clip(Q_H2_stor / Q_H2_max, 0.0, 1.0)

    # Solid activities
    a_Li_red = max(x_Li_frac, 1e-6)**m_Li_red          # Li in solid (for oxidation = charge)
    a_Li_ox  = max(1.0 - x_Li_frac, 1e-6)**m_Li_ox     # vacancy in solid (for reduction = discharge)

    a_H2_ox  = max(H2_frac, 1e-6)**m_H_ox              # H2 for oxidation (discharge anode)
    a_H_red  = max(cH_l/c_ref, 1e-8)**m_H_red          # H+ for reduction (charge anode)

    if mode=="charge":
        # Anode: reduce H+ to H2  (cathodic, eta < 0)
        i_H  = bv(i0_H, -eta_H_mag, alpha_H,
                  a_ox=a_H2_ox, a_red=a_H_red)   # ox=H2 reverse, red=H+ forward
        iH   = min(i_app_request, max(0.0, -i_H))

        # Cathode: oxidize LixMoS2 -> Li+ + MoS2 + e-  (anodic, eta > 0)
        i_Li = bv(i0_Li, +eta_Li_mag, alpha_Li,
                  a_ox=a_Li_red, a_red=a_Li_ox)   # ox=release Li, red=accept Li
        iLi  = min(i_app_request, max(0.0, i_Li))

        i_cell = -(iH + iLi) / 2.0
    else:
        # Anode: oxidize H2 -> H+  (anodic, eta > 0)
        i_H  = bv(i0_H, +eta_H_mag, alpha_H,
                  a_ox=a_H2_ox, a_red=a_H_red)
        iH   = min(i_app_request, max(0.0, i_H))

        # Cathode: reduce Li+ + MoS2 -> LixMoS2  (cathodic, eta < 0)
        i_Li = bv(i0_Li, -eta_Li_mag, alpha_Li,
                  a_ox=a_Li_red, a_red=a_Li_ox)
        iLi  = min(i_app_request, max(0.0, -i_Li))

        i_cell = +(iH + iLi) / 2.0

    JH_l   = -iH  / F
    JLi_r  = -iLi / F
    JH2_l  = +iH  / (2*F)
    return iH, iLi, i_cell, JH_l, JLi_r, JH2_l

def compute_dphi(cH, cLi, cBF4, cSO4, i_cell):
    cHf  =np.maximum(0.5*(cH[:-1] +cH[1:]),  c_floor)
    cLif =np.maximum(0.5*(cLi[:-1]+cLi[1:]), c_floor)
    cBF4f=np.maximum(0.5*(cBF4[:-1]+cBF4[1:]),c_floor)
    cSO4f=np.maximum(0.5*(cSO4[:-1]+cSO4[1:]),c_floor)
    num=(i_cell/F
         +zH*DH_f*(cH[1:]-cH[:-1])/dx+zLi*DLi_f*(cLi[1:]-cLi[:-1])/dx
         +zBF4*DBF4_f*(cBF4[1:]-cBF4[:-1])/dx+zSO4*DSO4_f*(cSO4[1:]-cSO4[:-1])/dx)
    den=np.maximum(DH_f*cHf+DLi_f*cLif+DBF4_f*cBF4f+4.0*DSO4_f*cSO4f, 1e-30)
    raw=-VT*num/den
    return np.nan_to_num(dphi_hard_max*np.tanh(raw/dphi_hard_max), nan=0.0)

def imex_step(c_old, D_f, z, dphi_f, dt, JL_bc, JR_bc):
    c=np.clip(c_old,c_floor,c_cap)
    v_f=-(z*D_f*F/R/T)*dphi_f
    c_up=np.where(v_f>=0,c[:-1],c[1:])
    J_m=np.clip(v_f*c_up,-flux_clip,flux_clip)
    S=np.zeros(Nx)
    S[0]   =-(J_m[0])/dx; S[1:-1]=-(J_m[1:]-J_m[:-1])/dx; S[-1]=(J_m[-1])/dx
    r=dt/(2.0*dx**2)
    DL=np.empty(Nx); DL[0]=D_f[0]; DL[1:-1]=D_f[:-1]+D_f[1:]; DL[-1]=D_f[-1]
    ab=np.zeros((3,Nx)); ab[1,:]=1.0+r*DL; ab[0,1:]=-r*D_f; ab[2,:-1]=-r*D_f
    rhs=c.copy()
    rhs[0]   +=r*D_f[0]*(c[1]-c[0])
    rhs[1:-1]+=r*(D_f[:-1]*(c[:-2]-c[1:-1])-D_f[1:]*(c[1:-1]-c[2:]))
    rhs[-1]  +=r*D_f[-1]*(c[-2]-c[-1])
    rhs+=dt*S; rhs[0]+=dt*JL_bc/dx; rhs[-1]-=dt*JR_bc/dx
    return np.clip(solve_banded((1,1),ab,rhs),c_floor,c_cap)

def imex_neutral(c_old, D_f, dt, JL_bc, JR_bc):
    c=np.clip(c_old,c_floor,c_cap)
    r=dt/(2.0*dx**2)
    DL=np.empty(Nx); DL[0]=D_f[0]; DL[1:-1]=D_f[:-1]+D_f[1:]; DL[-1]=D_f[-1]
    ab=np.zeros((3,Nx)); ab[1,:]=1.0+r*DL; ab[0,1:]=-r*D_f; ab[2,:-1]=-r*D_f
    rhs=c.copy()
    rhs[0]   +=r*D_f[0]*(c[1]-c[0])
    rhs[1:-1]+=r*(D_f[:-1]*(c[:-2]-c[1:-1])-D_f[1:]*(c[1:-1]-c[2:]))
    rhs[-1]  +=r*D_f[-1]*(c[-2]-c[-1])
    rhs[0]+=dt*JL_bc/dx; rhs[-1]-=dt*JR_bc/dx
    return np.clip(solve_banded((1,1),ab,rhs),c_floor,c_cap)

# ---- stable dt ----
v_max=np.max(DH_f)*F/(R*T)*dphi_hard_max
dt_cfl=0.45*dx/max(v_max,1e-20)
dt=max(min(dt_cfl,0.05),1e-5)
print(f"dt = {dt:.5f} s")

# ---- run ----
max_time=3600.0   # run up to 1 hour or until depleted
save_every=max(1,int(10.0/dt))   # save every ~10 s

cH=cH0.copy(); cLi=cLi0.copy(); cBF4=cBF40.copy(); cSO4=cSO40.copy(); cH2=cH20.copy()

saved_states=[]; saved_times=[]
times=[]; iH_hist=[]; iLi_hist=[]; SOC_Li_hist=[]; SOC_H2_hist=[]
mol_H=0.0; mol_Li=0.0; step=0; t=0.0; wall_start=time.time()

print(f"\nmode={mode}  i_app={i_app_request} A/m²  Nx={Nx}  dx={dx*1e6:.2f}μm  dt={dt:.5f}s")
print(f"Q_Li_max={Q_Li_max:.4f} mol/m²  Q_H2_max={Q_H2_max:.4f} mol/m²")
print(f"Initial SOC: Li={Q_Li_remain/Q_Li_max*100:.1f}%  H2={Q_H2_stored/Q_H2_max*100:.1f}%\n")

hdr=(f"{'t(s)':>7}  {'iH':>7}  {'iLi':>7}  {'SOC_Li%':>8}  {'SOC_H2%':>8}  "
     f"{'cH_L(mM)':>10}  {'cLi_R(mM)':>11}")
print(hdr); print("-"*len(hdr))

while t < max_time:
    iH,iLi,i_cell,JH_l,JLi_r,JH2_l = get_currents(
        cH[0], cH2[0], cLi[-1], Q_Li_remain, Q_H2_stored)

    dphi=compute_dphi(cH,cLi,cBF4,cSO4,i_cell)
    cH  =imex_step(cH,  DH_f,  zH,  dphi,dt,JH_l, 0.0  )
    cLi =imex_step(cLi, DLi_f, zLi, dphi,dt,0.0,  JLi_r)
    cBF4=imex_step(cBF4,DBF4_f,zBF4,dphi,dt,0.0,  0.0  )
    cSO4=imex_step(cSO4,DSO4_f,zSO4,dphi,dt,0.0,  0.0  )
    cH2 =imex_neutral(cH2,DH2_f,dt,JH2_l,0.0)

    # Update solid inventories
    if mode == "charge":
        Q_Li_remain -= iLi * dt / F   # cathode loses Li (released to electrolyte)
        Q_H2_stored += iH  * dt / (2*F)  # anode gains H2
    else:
        Q_Li_remain += iLi * dt / F   # cathode gains Li
        Q_H2_stored -= iH  * dt / (2*F)  # anode loses H2

    Q_Li_remain = np.clip(Q_Li_remain, 0.0, Q_Li_max)
    Q_H2_stored = np.clip(Q_H2_stored, 0.0, Q_H2_max)

    t+=dt; step+=1; mol_H+=iH*dt/F; mol_Li+=iLi*dt/F

    if step%save_every==0 or t>=max_time:
        SOC_Li = Q_Li_remain/Q_Li_max*100
        SOC_H2 = Q_H2_stored/Q_H2_max*100
        saved_states.append(np.hstack([cH,cLi,cBF4,cSO4,cH2,
                                        [Q_Li_remain],[Q_H2_stored]]))
        saved_times.append(t)
        times.append(t); iH_hist.append(iH); iLi_hist.append(iLi)
        SOC_Li_hist.append(SOC_Li); SOC_H2_hist.append(SOC_H2)

        w=time.time()-wall_start
        print(f"{t:7.1f}  {iH:7.4f}  {iLi:7.4f}  {SOC_Li:8.2f}  {SOC_H2:8.2f}  "
              f"{cH[0]:10.3f}  {cLi[-1]:11.3f}   [{w:.0f}s wall]")

        if np.isnan(cH).any(): print("NaN -- stopping"); break

    # Stop when both currents drop to <1% AND at least one solid is depleted
    SOC_Li_frac = Q_Li_remain/Q_Li_max
    if SOC_Li_frac < 0.001 and mode=="charge":
        print(f"\nCathode fully charged (Li depleted) at t={t:.1f}s"); break
    if Q_H2_stored >= Q_H2_max*0.999 and mode=="charge":
        print(f"\nAnode H2 storage full at t={t:.1f}s"); break

# ---- final ----
rho_net=cH+cLi-cBF4-2*cSO4-cfix_H-cfix_Li
_,_,icf,*_=get_currents(cH[0],cH2[0],cLi[-1],Q_Li_remain,Q_H2_stored)
dphi_fin=compute_dphi(cH,cLi,cBF4,cSO4,icf)
dphi_node=face2node(dphi_fin)
phi_fin=np.zeros(Nx)
for k in range(Nx-1): phi_fin[k+1]=phi_fin[k]+dphi_fin[k]*dx

print(f"\nFinal SOC: Li={Q_Li_remain/Q_Li_max*100:.2f}%  H2={Q_H2_stored/Q_H2_max*100:.2f}%")
print(f"Total H+ consumed: {mol_H:.4e} mol/m²  Li+: {mol_Li:.4e} mol/m²")
print(f"Charge passed: {mol_Li*F:.2f} C/m^2 = {mol_Li*F/3600*10:.3f} mAh/cm^2")

x_um=x*1e6

# Profile plot
fig,ax=plt.subplots(figsize=(9,5))
ax.plot(x_um,cH/1000,lw=2,label="H+"); ax.plot(x_um,cLi/1000,lw=2,label="Li+")
ax.plot(x_um,cBF4/1000,lw=1.5,label="BF4-"); ax.plot(x_um,cSO4/1000,lw=1.5,label="SO4²-")
ax.plot(x_um,cH2/1000,lw=1.5,label="H2")
ax.plot(x_um,cfix_H/1000,"--",lw=1,color="gray",label="SO3_fix-")
ax.plot(x_um,cfix_Li/1000,"--",lw=1,color="saddlebrown",label="XLi_fix+")
ax.axvline(L_A*1e6,ls=":",lw=1.5,color="k"); ax.axvline((L_A+L_B)*1e6,ls=":",lw=1.5,color="k")
ax.set_xlabel("x (μm)"); ax.set_ylabel("Concentration (M)")
ax.set_title(f"EN_25_SOC  t={t:.0f}s  {mode}  i={i_app_request}A/m²\n"
             f"SOC_Li={Q_Li_remain/Q_Li_max*100:.1f}%  SOC_H2={Q_H2_stored/Q_H2_max*100:.1f}%")
ax.legend(fontsize=8); fig.tight_layout()
fig.savefig(f"{output_dir}/profiles_{case_tag}.png",dpi=300); plt.close(fig)

# SOC history
fig,axes=plt.subplots(2,1,figsize=(9,7),sharex=True)
axes[0].plot(times,iH_hist,lw=2,label="i_H (anode)")
axes[0].plot(times,iLi_hist,lw=2,label="i_Li (cathode)")
axes[0].axhline(i_app_request,ls="--",color="k",lw=1,label="i_app")
axes[0].set_ylabel("Current (A/m²)"); axes[0].legend(); axes[0].set_title("Electrode currents")
axes[1].plot(times,SOC_Li_hist,lw=2,label="SOC Li (cathode %)")
axes[1].plot(times,SOC_H2_hist,lw=2,label="SOC H2 (anode %)")
axes[1].set_xlabel("t (s)"); axes[1].set_ylabel("SOC (%)"); axes[1].legend()
axes[1].set_title("Solid-phase state of charge")
fig.tight_layout(); fig.savefig(f"{output_dir}/SOC_{case_tag}.png",dpi=300); plt.close(fig)

# Potential
fig,ax=plt.subplots(figsize=(9,4)); ax.plot(x_um,phi_fin*1000)
ax.axvline(L_A*1e6,ls=":",lw=1.5,color="k"); ax.axvline((L_A+L_B)*1e6,ls=":",lw=1.5,color="k")
ax.set_xlabel("x (μm)"); ax.set_ylabel("φ (mV)"); ax.set_title("Electrolyte potential")
fig.tight_layout(); fig.savefig(f"{output_dir}/potential_{case_tag}.png",dpi=300); plt.close(fig)

print(f"Plots saved to {output_dir}/")

# Animation
if len(saved_states)>1:
    ymax=min(max(np.max(s[:5*Nx])/1000 for s in saved_states)*1.1,0.12)
    gif_frames=[]
    for k,(tk,s) in enumerate(zip(saved_times,saved_states)):
        ch=s[:Nx]/1000; cl=s[Nx:2*Nx]/1000; cb=s[2*Nx:3*Nx]/1000
        cs=s[3*Nx:4*Nx]/1000; ch2=s[4*Nx:5*Nx]/1000
        QLi=s[5*Nx]; QH2=s[5*Nx+1]
        SOCLi=QLi/Q_Li_max*100; SOCH2=QH2/Q_H2_max*100

        fig,ax=plt.subplots(figsize=(9,5))
        ax.plot(x_um,ch,lw=1.5,label="H+"); ax.plot(x_um,cl,lw=1.5,label="Li+")
        ax.plot(x_um,cb,lw=1,label="BF4-"); ax.plot(x_um,cs,lw=1,label="SO4²-")
        ax.plot(x_um,ch2,lw=1,label="H2")
        ax.plot(x_um,cfix_H/1000,"--",lw=0.8,color="gray")
        ax.plot(x_um,cfix_Li/1000,"--",lw=0.8,color="saddlebrown")
        ax.axvline(L_A*1e6,ls=":",lw=1,color="k"); ax.axvline((L_A+L_B)*1e6,ls=":",lw=1,color="k")
        ax.set_xlim(0,L*1e6); ax.set_ylim(0,ymax)
        ax.set_xlabel("x (μm)"); ax.set_ylabel("c (M)")
        ax.set_title(f"EN_25  t={tk:.0f}s  {mode}  i={i_app_request}A/m²  "
                     f"SOC_Li={SOCLi:.1f}%  SOC_H2={SOCH2:.1f}%")
        ax.legend(fontsize=7); fig.tight_layout()
        fp=os.path.join(frames_dir,f"frame_{k:04d}.png")
        fig.savefig(fp,dpi=120); plt.close(fig)
        gif_frames.append(imageio.imread(fp))
    gif_path=os.path.join(output_dir,f"animation_{case_tag}.gif")
    imageio.mimsave(gif_path,gif_frames,duration=0.4)
    print(f"Animation → {gif_path}")

print("\nDone.")