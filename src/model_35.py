# model_26_SOC_fixed.py
#
# Fixes vs model_25:
#
# 1. SOC_Li init = 10% (small Li inventory, depletes on observable timescale)
#    At 1 A/m^2: t_deplete = Q_Li_max * 0.10 * F / 1.0 ~ 9650 s (~2.7 hrs)
#    More interesting to watch than 27 hrs.
#
# 2. BV properly gated by electrolyte concentration AT THE ELECTRODE FACE:
#    - iH is limited by cH[0]: when H+ at anode face depletes, reaction stops.
#      Previously a_H_red = (cH_l/c_ref)^0.5 but cH_l was hitting c_floor=1 mol/m3
#      and still allowing some current. Now we hard-gate: if cH[0] <= 2*c_floor, iH=0.
#    - iLi is limited by cLi[-1]: Li+ must exist in electrolyte at cathode face
#      to sustain the reverse reaction (discharge). During charge this matters less
#      but the concentration couples to electroneutrality.
#
# 3. H2 treated as a dissolved gas with a saturation limit and a first-order
#    escape/degassing sink in SLM-A:
#      R_H2 = -k_degas * max(cH2 - cH2_sat, 0)
#    This prevents H2 from accumulating unphysically to 0.22 M.
#    Physically: H2 has low solubility in aqueous/ammonia systems (~1-2 mM at 1 atm).
#
# 4. Charge balance check: print sum of all ionic species * z at each save step
#    to verify electroneutrality is being maintained.

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.linalg import solve_banded
import matplotlib.pyplot as plt
import os
import imageio.v2 as imageio
import time

output_dir = "EN_27_discharge"
frames_dir = os.path.join(output_dir, "frames")
os.makedirs(output_dir, exist_ok=True)
os.makedirs(frames_dir, exist_ok=True)
print("Output:", os.path.abspath(output_dir))

F  = 96485.3329; R = 8.314462618; T = 298.15; VT = R*T/F

mode          = "discharge"
i_app_request = 1.0   # A/m^2

# ---- BV kinetics ----
i0_H=0.5; alpha_H=0.5; eta_H_mag=0.35
i0_Li=0.5; alpha_Li=0.5; eta_Li_mag=0.35
m_H_ox=0.5; m_H_red=0.5; m_Li_ox=0.5; m_Li_red=0.5
c_ref=1000.0; c_ref_H2=1000.0

# ---- Solid inventories ----
loading_cat = 0.16      # kg/m^2
M_MoS2      = 0.160     # kg/mol
x_max       = 1.0
Q_Li_max    = loading_cat / M_MoS2 * x_max   # ~1.0 mol/m^2

loading_an  = 0.16
H2_wt_frac  = 0.005
M_H2        = 0.002
Q_H2_max    = loading_an * H2_wt_frac / M_H2  # ~0.4 mol/m^2

# FIX 1: start at 10% SOC (cathode mostly discharged, small Li inventory)
SOC_Li_init = 0.002
SOC_H2_init = 0.0 if mode == "charge" else 1.0

Q_Li_remain = SOC_Li_init * Q_Li_max
Q_H2_stored = SOC_H2_init * Q_H2_max

print(f"Q_Li_max = {Q_Li_max:.4f} mol/m^2  ({Q_Li_max*F/3600*10:.1f} mAh/cm^2)")
print(f"Q_H2_max = {Q_H2_max:.4f} mol/m^2")
print(f"Starting SOC: Li={SOC_Li_init*100:.2f}%  H2={SOC_H2_init*100:.0f}%")
t_deplete_est = Q_Li_remain * F / i_app_request
print(f"Estimated depletion time at {i_app_request} A/m^2: {t_deplete_est:.0f} s "
      f"({t_deplete_est/3600:.2f} hr)\n")

# ---- H2 degassing (FIX 3) ----
# (cH2_sat and k_degas removed -- closed sealed cell, no degassing)

# ---- Geometry ----
L_A=70e-6; L_B=20e-6; L_C=20e-6; L=L_A+L_B+L_C
Nx=110; x=np.linspace(0,L,Nx); dx=x[1]-x[0]
mask_A=x<=L_A+1e-15; mask_B=(x>L_A)&(x<=L_A+L_B+1e-15); mask_C=x>(L_A+L_B)
zH=+1; zLi=+1; zBF4=-1; zSO4=-2

c_floor=1.0; c_cap=2e4; flux_clip=500.0; dphi_hard_max=150.0
cH2_cap = 100.0         # mol/m^3 -- hard cap on dissolved H2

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

case_tag=f"{mode}_SOCLi{int(SOC_Li_init*100)}_i{i_app_request:.2f}".replace(".","p")

# ---- Helpers ----
def face2node(dphi_f):
    d=np.zeros(Nx); d[0]=dphi_f[0]; d[1:-1]=0.5*(dphi_f[:-1]+dphi_f[1:]); d[-1]=dphi_f[-1]
    return d

def bv_raw(i0, eta, alpha, a_ox, a_red):
    beta=F/(R*T)
    return i0*(a_ox*np.exp(np.clip(alpha*beta*eta,-50,50))
               - a_red*np.exp(np.clip(-(1-alpha)*beta*eta,-50,50)))

def get_currents(cH_l, cH2_l, cLi_r, Q_Li_rem, Q_H2_stor):
    """
    FIX 2: Hard gate on electrolyte concentrations.
    If H+ at anode face is near floor -> iH = 0 (no phantom current).
    If Li+ at cathode face is near floor -> suppress iLi proportionally.
    """
    cH_l  = max(float(cH_l),  c_floor)
    cLi_r = max(float(cLi_r), c_floor)

    # SOC fractions
    x_Li_frac = np.clip(Q_Li_rem  / Q_Li_max, 0.0, 1.0)
    H2_frac   = np.clip(Q_H2_stor / Q_H2_max, 0.0, 1.0)

    # Solid activities
    a_Li_red = max(x_Li_frac,       1e-8)**m_Li_red   # Li available in solid
    a_Li_ox  = max(1.0-x_Li_frac,   1e-8)**m_Li_ox    # vacancy in solid
    a_H2_ox  = max(H2_frac,         1e-8)**m_H_ox     # H2 stored at anode
    a_H_red  = max(cH_l/c_ref,      1e-8)**m_H_red    # H+ in electrolyte at anode

    if mode=="charge":
        i_H  = bv_raw(i0_H, -eta_H_mag, alpha_H, a_ox=a_H2_ox, a_red=a_H_red)
        iH   = min(i_app_request, max(0.0, -i_H))

        # Hard gate: if H+ nearly gone, no anode reaction
        # (prevents phantom current when cH_l is at c_floor)
        if cH_l <= 3.0 * c_floor:
            iH = 0.0

        i_Li = bv_raw(i0_Li, +eta_Li_mag, alpha_Li, a_ox=a_Li_red, a_red=a_Li_ox)
        iLi  = min(i_app_request, max(0.0, i_Li))

        # Gate iLi on solid inventory -- if cathode empty, no Li to release
        if x_Li_frac <= 1e-4:
            iLi = 0.0

        i_cell = -(iH + iLi) / 2.0

    else:  # discharge
        i_H  = bv_raw(i0_H, +eta_H_mag, alpha_H, a_ox=a_H2_ox, a_red=a_H_red)
        iH   = min(i_app_request, max(0.0, i_H))
        if H2_frac <= 1e-4:
            iH = 0.0

        i_Li = bv_raw(i0_Li, -eta_Li_mag, alpha_Li, a_ox=a_Li_red, a_red=a_Li_ox)
        iLi  = min(i_app_request, max(0.0, -i_Li))
        if cLi_r <= 3.0 * c_floor:
            iLi = 0.0

        i_cell = +(iH + iLi) / 2.0

    JH_l  = -iH  / F
    JLi_r = -iLi / F
    # Charge:    H+ + e- -> ½H2  => H2 produced at left, enters domain  (+)
    # Discharge: ½H2 -> H+ + e-  => H2 consumed at left, exits domain   (-)
    JH2_l = +iH / (2*F) if mode == "charge" else -iH / (2*F)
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

def imex_step(c_old, D_f, z, dphi_f, dt, JL_bc, JR_bc, source=None):
    """IMEX: explicit upwind migration + implicit CN diffusion + optional source."""
    c=np.clip(c_old,c_floor,c_cap)
    v_f=-(z*D_f*F/R/T)*dphi_f
    c_up=np.where(v_f>=0,c[:-1],c[1:])
    J_m=np.clip(v_f*c_up,-flux_clip,flux_clip)
    S=np.zeros(Nx)
    S[0]   =-(J_m[0])/dx; S[1:-1]=-(J_m[1:]-J_m[:-1])/dx; S[-1]=(J_m[-1])/dx
    if source is not None:
        S += source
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
    """Plain CN diffusion, no sink. For H2 in closed sealed cell."""
    c=np.clip(c_old,c_floor,cH2_cap)
    r=dt/(2.0*dx**2)
    DL=np.empty(Nx); DL[0]=D_f[0]; DL[1:-1]=D_f[:-1]+D_f[1:]; DL[-1]=D_f[-1]
    ab=np.zeros((3,Nx)); ab[1,:]=1.0+r*DL; ab[0,1:]=-r*D_f; ab[2,:-1]=-r*D_f
    rhs=c.copy()
    rhs[0]   +=r*D_f[0]*(c[1]-c[0])
    rhs[1:-1]+=r*(D_f[:-1]*(c[:-2]-c[1:-1])-D_f[1:]*(c[1:-1]-c[2:]))
    rhs[-1]  +=r*D_f[-1]*(c[-2]-c[-1])
    rhs[0]+=dt*JL_bc/dx; rhs[-1]-=dt*JR_bc/dx
    return np.clip(solve_banded((1,1),ab,rhs),c_floor,cH2_cap)

def imex_neutral_with_sink(c_old, D_f, dt, JL_bc, JR_bc, k_sink, c_sat):
    """
    CN diffusion + first-order degassing sink for H2:
      R = -k_sink * max(c - c_sat, 0)
    Applied explicitly (small correction each step).
    """
    c=np.clip(c_old, c_floor, cH2_cap)
    r=dt/(2.0*dx**2)
    DL=np.empty(Nx); DL[0]=D_f[0]; DL[1:-1]=D_f[:-1]+D_f[1:]; DL[-1]=D_f[-1]
    ab=np.zeros((3,Nx)); ab[1,:]=1.0+r*DL; ab[0,1:]=-r*D_f; ab[2,:-1]=-r*D_f
    rhs=c.copy()
    rhs[0]   +=r*D_f[0]*(c[1]-c[0])
    rhs[1:-1]+=r*(D_f[:-1]*(c[:-2]-c[1:-1])-D_f[1:]*(c[1:-1]-c[2:]))
    rhs[-1]  +=r*D_f[-1]*(c[-2]-c[-1])
    # Degassing sink (explicit): only remove excess above saturation
    sink = -k_sink * np.maximum(c - c_sat, 0.0)
    rhs += dt * sink
    rhs[0]+=dt*JL_bc/dx; rhs[-1]-=dt*JR_bc/dx
    result = solve_banded((1,1),ab,rhs)
    return np.clip(result, c_floor, cH2_cap)

# ---- stable dt ----
v_max=np.max(DH_f)*F/(R*T)*dphi_hard_max
dt_cfl=0.45*dx/max(v_max,1e-20)
dt=max(min(dt_cfl,0.05),1e-5)
print(f"dt = {dt:.5f} s")

# ---- run ----
max_time = 7200.0  # run up to 2 hrs, stop on H+ depletion   # run a bit past estimated depletion
save_every = max(1, int(0.5/dt))   # save every ~0.5 s

cH=cH0.copy(); cLi=cLi0.copy(); cBF4=cBF40.copy(); cSO4=cSO40.copy(); cH2=cH20.copy()

saved_states=[]; saved_times=[]
times=[]; iH_hist=[]; iLi_hist=[]; SOC_Li_hist=[]; SOC_H2_hist=[]; cH_left_hist=[]; cLi_right_hist=[]
mol_H=0.0; mol_Li=0.0; step=0; t=0.0; wall_start=time.time()

print(f"\nmode={mode}  i_app={i_app_request} A/m²  dt={dt:.5f}s  max_time={max_time:.0f}s")
hdr=(f"{'t(s)':>8}  {'iH':>7}  {'iLi':>7}  {'SOC_Li%':>8}  {'SOC_H2%':>8}  "
     f"{'cH_L(mM)':>10}  {'cH_frac%':>10}  {'EN_res':>10}")
print(hdr); print("-"*len(hdr))

cathode_msg_printed = False  # print cathode depletion message only once
while t < max_time:
    iH,iLi,i_cell,JH_l,JLi_r,JH2_l = get_currents(
        cH[0], cH2[0], cLi[-1], Q_Li_remain, Q_H2_stored)

    dphi=compute_dphi(cH,cLi,cBF4,cSO4,i_cell)

    cH  =imex_step(cH,  DH_f,  zH,  dphi,dt,JH_l, 0.0  )
    cLi =imex_step(cLi, DLi_f, zLi, dphi,dt,0.0,  JLi_r)
    cBF4=imex_step(cBF4,DBF4_f,zBF4,dphi,dt,0.0,  0.0  )
    cSO4=imex_step(cSO4,DSO4_f,zSO4,dphi,dt,0.0,  0.0  )
    cH2 =imex_neutral(cH2,DH2_f,dt,JH2_l,0.0)   # closed cell: zero-flux right BC, production at left

    # Update solid inventories
    if mode=="charge":
        Q_Li_remain -= iLi*dt/F
        Q_H2_stored += iH*dt/(2*F)
    else:
        Q_Li_remain += iLi*dt/F
        Q_H2_stored -= iH*dt/(2*F)
    Q_Li_remain=np.clip(Q_Li_remain,0.0,Q_Li_max)
    Q_H2_stored=np.clip(Q_H2_stored,0.0,Q_H2_max)

    t+=dt; step+=1; mol_H+=iH*dt/F; mol_Li+=iLi*dt/F

    if step%save_every==0 or t>=max_time:
        SOC_Li=Q_Li_remain/Q_Li_max*100
        SOC_H2=Q_H2_stored/Q_H2_max*100
        # FIX 4: electroneutrality residual (mean absolute, mol/m^3)
        rho=cH+cLi-cBF4-2*cSO4-cfix_H-cfix_Li
        EN_res=np.mean(np.abs(rho))

        saved_states.append(np.hstack([cH,cLi,cBF4,cSO4,cH2,[Q_Li_remain],[Q_H2_stored]]))
        saved_times.append(t)
        times.append(t); iH_hist.append(iH); iLi_hist.append(iLi)
        SOC_Li_hist.append(SOC_Li); SOC_H2_hist.append(SOC_H2)
        cH_left_hist.append(cH[0]/1000)
        cLi_right_hist.append(cLi[-1]/1000)

        w=time.time()-wall_start
        cH_frac = cH[0] / M(0.015) * 100
        print(f"{t:8.1f}  {iH:7.4f}  {iLi:7.4f}  {SOC_Li:8.2f}  {SOC_H2:8.2f}  "
              f"{cH[0]:10.3f}  {cH_frac:10.2f}  {EN_res:10.3e}   [{w:.0f}s]")

        if np.isnan(cH).any(): print("NaN -- stopping"); break


    # Wall-time hard stop (checked every step)
    if time.time() - wall_start > 2000:
        print(f"\nWall-time limit (2000s) reached at t={t:.1f}s"); break

    # Stop conditions
    # Primary: stop when H+ at anode face falls to 5% of initial value
    cH_left_frac = cH[0] / M(0.015)   # fraction of initial cH in SLM-A
    if cH_left_frac < 0.05 and t > 50:
        print(f"\nH+ at anode depleted to <5% of initial at t={t:.1f}s"); break
    # Secondary: solid SOC depleted (Li exhausted before H+)
    if Q_Li_remain/Q_Li_max < 0.0001 and mode=="charge" and not cathode_msg_printed:
        print(f"\nCathode solid fully depleted at t={t:.1f}s -- continuing to watch H+ drain")
        cathode_msg_printed = True
    if Q_H2_stored/Q_H2_max > 0.999 and mode=="charge":
        print(f"\nH2 storage full at t={t:.1f}s"); break
    if iH < 0.001 and t > 200:
        print(f"\niH essentially zero at t={t:.1f}s"); break
    # Discharge: stop when Li+ at SLM-Li face (cLi[-1]) drops to 5% of initial
    # cLi_C_init = 0.020 M = 20 mol/m3
    if mode == "discharge" and cLi[-1] <= 0.05 * M(0.020) and t > 10:
        print(f"\nLi+ at SLM-Li face depleted to <5% of initial at t={t:.1f}s"); break
    # Discharge: also stop if H2 at anode face nearly gone
    if mode == "discharge" and Q_H2_stored <= 0.001 * Q_H2_max and t > 10:
        print(f"\nH2 storage empty at t={t:.1f}s"); break

# ---- final ----
rho_net=cH+cLi-cBF4-2*cSO4-cfix_H-cfix_Li
_,_,icf,*_=get_currents(cH[0],cH2[0],cLi[-1],Q_Li_remain,Q_H2_stored)
dphi_fin=compute_dphi(cH,cLi,cBF4,cSO4,icf)
dphi_node=face2node(dphi_fin)
phi_fin=np.zeros(Nx)
for k in range(Nx-1): phi_fin[k+1]=phi_fin[k]+dphi_fin[k]*dx

print(f"\nFinal SOC: Li={Q_Li_remain/Q_Li_max*100:.2f}%  H2={Q_H2_stored/Q_H2_max*100:.2f}%")
print(f"Charge passed: {mol_Li*F/3600*10:.4f} mAh/cm^2 (Li)  {mol_H*F/3600*10:.4f} mAh/cm^2 (H)")

x_um=x*1e6

# Profiles
fig,ax=plt.subplots(figsize=(9,5))
ax.plot(x_um,cH/1000,lw=2,label="H+"); ax.plot(x_um,cLi/1000,lw=2,label="Li+")
ax.plot(x_um,cBF4/1000,lw=1.5,label="BF4-"); ax.plot(x_um,cSO4/1000,lw=1.5,label="SO4²-")
ax.plot(x_um,cH2/1000,lw=1.5,label="H2 (closed cell)")
ax.plot(x_um,cfix_H/1000,"--",lw=1,color="gray",label="SO3_fix-")
ax.plot(x_um,cfix_Li/1000,"--",lw=1,color="saddlebrown",label="XLi_fix+")
ax.axvline(L_A*1e6,ls=":",lw=1.5,color="k"); ax.axvline((L_A+L_B)*1e6,ls=":",lw=1.5,color="k")
ax.set_xlabel("x (μm)"); ax.set_ylabel("Concentration (M)")
ax.set_title(f"EN_26  t={t:.0f}s  {mode}  i={i_app_request}A/m²\n"
             f"SOC_Li={Q_Li_remain/Q_Li_max*100:.1f}%  SOC_H2={Q_H2_stored/Q_H2_max*100:.1f}%")
ax.legend(fontsize=8); fig.tight_layout()
fig.savefig(f"{output_dir}/profiles_{case_tag}.png",dpi=300); plt.close(fig)

# SOC + currents
fig,axes=plt.subplots(2,1,figsize=(9,7),sharex=True)
axes[0].plot(times,iH_hist,lw=2,label="i_H (anode)")
axes[0].plot(times,iLi_hist,lw=2,label="i_Li (cathode)")
axes[0].axhline(i_app_request,ls="--",color="k",lw=1,label="i_app")
axes[0].set_ylabel("Current (A/m²)"); axes[0].legend()
axes[0].set_title("Electrode currents and state of charge")
axes[1].plot(times,SOC_Li_hist,lw=2,label="SOC_Li (cathode %)")
axes[1].plot(times,SOC_H2_hist,lw=2,label="SOC_H2 (anode %)")
axes[1].set_xlabel("t (s)"); axes[1].set_ylabel("SOC (%)"); axes[1].legend()

# Extra panel: cH at anode face vs time
fig2,ax2=plt.subplots(figsize=(9,4))
ax2.plot(times,[c*1000 for c in cH_left_hist],lw=2,color="steelblue",label="cH at anode face")
ax2.axhline(0.015*M(0.015)/1000*1000*0.05,ls="--",color="red",lw=1,label="5% depletion threshold")
ax2.set_xlabel("t (s)"); ax2.set_ylabel("cH at x=0 (mM)")
ax2.set_title("H+ concentration at anode face vs time")
ax2.legend(); fig2.tight_layout()
fig2.savefig(f"{output_dir}/cH_anode_{case_tag}.png",dpi=300); plt.close(fig2)

fig.tight_layout(); fig.savefig(f"{output_dir}/SOC_{case_tag}.png",dpi=300); plt.close(fig)

# EN residual final
fig,ax=plt.subplots(figsize=(9,4))
ax.semilogy(x_um,np.abs(rho_net)+0.01)
ax.axvline(L_A*1e6,ls=":",lw=1.5,color="k"); ax.axvline((L_A+L_B)*1e6,ls=":",lw=1.5,color="k")
ax.set_xlabel("x (μm)"); ax.set_ylabel("|ρ_net| (mol/m³)")
ax.set_title("Final electroneutrality residual")
fig.tight_layout(); fig.savefig(f"{output_dir}/rho_net_{case_tag}.png",dpi=300); plt.close(fig)

# Potential
fig,ax=plt.subplots(figsize=(9,4))
ax.plot(x_um,phi_fin*1000)
ax.axvline(L_A*1e6,ls=":",lw=1.5,color="k"); ax.axvline((L_A+L_B)*1e6,ls=":",lw=1.5,color="k")
ax.set_xlabel("x (μm)"); ax.set_ylabel("φ (mV)")
ax.set_title("Electrolyte potential (final)")
fig.tight_layout(); fig.savefig(f"{output_dir}/potential_{case_tag}.png",dpi=300); plt.close(fig)

print(f"Plots saved to {output_dir}/")

# Animation
if len(saved_states)>1:
    # Auto-scale y from actual data (exclude H2 from ymax since it's capped)
    ymax=0.0
    for s in saved_states:
        for blk in [0,1,2,3]:  # H+, Li+, BF4-, SO4 -- not H2
            ymax=max(ymax, np.max(s[blk*Nx:(blk+1)*Nx])/1000)
    ymax=min(ymax*1.15, 0.5)

    # Subsample: target ~200 frames max
    n_frames_target = 200
    n_saved = len(saved_states)
    stride = max(1, n_saved // n_frames_target)
    print(f"Subsampling {n_saved} saved states -> every {stride}th = {n_saved//stride} frames")
    gif_frames=[]
    for k,(tk,s) in enumerate(zip(saved_times[::stride], saved_states[::stride])):
        ch=s[:Nx]/1000; cl=s[Nx:2*Nx]/1000; cb=s[2*Nx:3*Nx]/1000
        cs=s[3*Nx:4*Nx]/1000; ch2=s[4*Nx:5*Nx]/1000
        QLi=s[5*Nx]; QH2=s[5*Nx+1]
        SOCLi=QLi/Q_Li_max*100; SOCH2=QH2/Q_H2_max*100

        fig,axes=plt.subplots(1,2,figsize=(14,5))

        # Left panel: full domain overview
        ax=axes[0]
        ax.plot(x_um,ch,lw=1.5,label="H+"); ax.plot(x_um,cl,lw=1.5,label="Li+")
        ax.plot(x_um,cb,lw=1,label="BF4-"); ax.plot(x_um,cs,lw=1,label="SO4²-")
        ax.plot(x_um,ch2,lw=1,label="H2")
        ax.plot(x_um,cfix_H/1000,"--",lw=0.8,color="gray")
        ax.plot(x_um,cfix_Li/1000,"--",lw=0.8,color="saddlebrown")
        ax.axvline(L_A*1e6,ls=":",lw=1,color="k"); ax.axvline((L_A+L_B)*1e6,ls=":",lw=1,color="k")
        ax.set_xlim(0,L*1e6); ax.set_ylim(0,ymax)
        ax.set_xlabel("x (μm)"); ax.set_ylabel("c (M)")
        ax.set_title("Full domain")
        ax.legend(fontsize=7)

        # Right panel: mode-dependent zoom
        ax2=axes[1]
        if mode == "charge":
            # Charge: watch H+ deplete and H2 build in SLM-A
            slm_a_mask = x_um <= L_A*1e6+2
            ax2.plot(x_um[slm_a_mask], ch[slm_a_mask],  lw=2, color="steelblue", label="H+")
            ax2.plot(x_um[slm_a_mask], ch2[slm_a_mask], lw=2, color="purple",    label="H2")
            ax2.set_xlim(0, L_A*1e6+2)
            ax2.set_title("SLM-A zoom: H+ depletion & H2 buildup")
        else:
            # Discharge: watch Li+ deplete in SLM-C and H+ build in SLM-A
            slm_c_mask = x_um >= L_A*1e6+L_B*1e6-2
            ax2.plot(x_um[slm_c_mask], cl[slm_c_mask],  lw=2, color="orange",    label="Li+")
            ax2.plot(x_um[slm_c_mask], ch[slm_c_mask],  lw=2, color="steelblue", label="H+")
            ax2.plot(x_um[slm_c_mask], ch2[slm_c_mask], lw=2, color="purple",    label="H2 (consumed)")
            ax2.set_xlim(L_A*1e6+L_B*1e6-2, L*1e6)
            ax2.set_title("SLM-Li zoom: Li+ depletion into cathode")
        ax2.set_xlabel("x (μm)"); ax2.set_ylabel("c (M)")
        ax2.legend(fontsize=9)

        fig.suptitle(f"EN_27  t={tk:.1f}s  {mode}  i={i_app_request}A/m²  "
                     f"SOC_Li={SOCLi:.2f}%  SOC_H2={SOCH2:.2f}%", fontsize=11)
        fig.tight_layout()
        fp=os.path.join(frames_dir,f"frame_{k:04d}.png")
        fig.savefig(fp,dpi=100); plt.close(fig)
        gif_frames.append(imageio.imread(fp))

    gif_path=os.path.join(output_dir,f"animation_{case_tag}.gif")
    imageio.mimsave(gif_path,gif_frames,duration=0.4)
    print(f"Animation → {gif_path}")

print("\nDone.")
