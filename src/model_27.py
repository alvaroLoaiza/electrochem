# model_24_IMEX_v2.py  -- clean corrected version
#
# Fixes vs v1:
# 1. H+ blowup: i_cell sign was wrong AND the BC double-counted the flux.
#    Full sign derivation in get_currents() docstring below.
# 2. dphi plot: dphi_fin is shape (Nx-1); interpolate to nodes before plotting.
# 3. Helper functions defined at top (before first use).
# 4. Upwind migration scheme to prevent oscillations at sharp interfaces.

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.linalg import solve_banded
import matplotlib.pyplot as plt
import os
import imageio.v2 as imageio
import time

output_dir = "EN_24_v2"
frames_dir = os.path.join(output_dir, "frames")
os.makedirs(output_dir, exist_ok=True)
os.makedirs(frames_dir, exist_ok=True)
print("Output:", os.path.abspath(output_dir))

F  = 96485.3329; R = 8.314462618; T = 298.15; VT = R*T/F

mode          = "charge"
i_app_request = 1.0   # A/m^2

i0_H=0.5; alpha_H=0.5; eta_H_mag=0.35
i0_Li=0.5; alpha_Li=0.5; eta_Li_mag=0.35
m_H_ox=0.5; m_H_red=0.5; m_Li_ox=0.5; m_Li_red=0.5
c_ref=1000.0; c_ref_H2=1000.0

L_A=70e-6; L_B=20e-6; L_C=20e-6; L=L_A+L_B+L_C
Nx=110; x=np.linspace(0,L,Nx); dx=x[1]-x[0]
mask_A=x<=L_A+1e-15; mask_B=(x>L_A)&(x<=L_A+L_B+1e-15); mask_C=x>(L_A+L_B)
zH=+1; zLi=+1; zBF4=-1; zSO4=-2

c_floor=1.0; c_cap=2e4; flux_clip=500.0; dphi_hard_max=150.0

def M(c): return 1000.0*c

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

cH0=np.full(Nx,c_floor); cLi0=np.full(Nx,c_floor)
cBF40=np.full(Nx,c_floor); cSO40=np.full(Nx,c_floor); cH20=np.full(Nx,c_floor)
cH0[mask_A]=M(0.015); cLi0[mask_A]=M(1e-4); cBF40[mask_A]=M(1e-5); cSO40[mask_A]=M(1e-5); cH20[mask_A]=M(1e-5)
cH0[mask_B]=M(0.049118); cLi0[mask_B]=M(0.060987); cBF40[mask_B]=M(0.018343); cSO40[mask_B]=M(0.045881); cH20[mask_B]=M(1e-6)
cH0[mask_C]=M(1e-4); cLi0[mask_C]=M(0.020); cBF40[mask_C]=M(1e-5); cSO40[mask_C]=M(1e-5); cH20[mask_C]=M(1e-8)
for arr in [cH0,cLi0,cBF40,cSO40,cH20]:
    arr[:]=gaussian_filter1d(arr,sigma=2); arr[:]=np.maximum(arr,c_floor)

case_tag=f"{mode}_i{i_app_request:.2f}".replace(".","p")

# ---- helpers ----
def face2node(dphi_f):
    """Interpolate face array (Nx-1) to node array (Nx)."""
    d=np.zeros(Nx)
    d[0]=dphi_f[0]; d[1:-1]=0.5*(dphi_f[:-1]+dphi_f[1:]); d[-1]=dphi_f[-1]
    return d

def bv(i0,eta,alpha,c_ox,c_red,m_ox,m_red,cref=c_ref):
    beta=F/(R*T)
    ao=max(c_ox/cref,1e-8)**m_ox; ar=max(c_red/cref,1e-8)**m_red
    return i0*(ao*np.exp(np.clip(alpha*beta*eta,-50,50))-ar*np.exp(np.clip(-(1-alpha)*beta*eta,-50,50)))

def get_currents(cH_l, cH2_l, cLi_r):
    """
    Sign convention for charge mode (verified step by step):

    Physical picture:
      Anode (x=0): H+ + e- -> 1/2 H2.  H+ is REMOVED from the electrolyte left boundary.
      Cathode (x=L): LixMoS2 -> Li+ + MoS2 + e-.  Li+ is ADDED to the electrolyte right boundary.
      To maintain electroneutrality: net cation current flows from RIGHT to LEFT inside the
      electrolyte (Li+ produced at right, H+ consumed at left). That is a NEGATIVE ionic current
      (convention: positive = rightward/+x).

    So: i_cell < 0 in charge mode.

    EN field with i_cell < 0:
      dphi/dx = -VT*(i_cell/F + diffusion_terms) / conductivity_den
      With i_cell/F < 0 and ignoring diffusion: dphi/dx = -VT*(negative)/(positive) > 0
      Positive dphi/dx -> field points in +x direction.
      Force on H+ (z=+1): F_elec = -z*(F/RT)*dphi/dx < 0 -> H+ pushed LEFT. CORRECT.
      Force on Li+ (z=+1): same, pushed LEFT toward anode... 
      
      Wait -- but Li+ should flow LEFT too (from cathode where it's produced toward anode)?
      Actually yes: Li+ produced at right cathode migrates left through the electrolyte
      to maintain charge balance. The net cation current IS leftward. Both H+ and Li+
      migrate left. H+ gets consumed at the left electrode; Li+ accumulates in SLM-B.
      This is consistent with the battery chemistry.

    Boundary fluxes (positive = rightward = +x):
      Left face: H+ exits left  -> J_H_left = -iH/F  (negative, exits left boundary)
                 H2 enters left -> J_H2_left = +iH/(2F) (produced, enters domain)
      Right face: Li+ exits right -> J_Li_right = +iLi/F (positive, exits right boundary)
                  NOTE: Li+ is released FROM the cathode INTO the electrolyte right boundary.
                  "exits right" means leaves the domain through the right face.
                  But Li+ is being ADDED at the right face (cathode releases it into solution).
                  So J_Li_right is actually ENTERING from the right = -iLi/F in our convention.

    Correction for Li+ at right boundary:
      Li+ is produced at cathode and enters the electrolyte domain at x=L.
      That means flux enters from the right: J entering from right.
      In our convention: dc[-1]/dt = -(J_right_BC - J_face[-1])/dx
      If Li+ enters from right (positive = rightward into domain from right = negative x-direction):
        J entering from right boundary is in -x direction = negative value.
        dc[-1]/dt from BC = -(J_Li_right_BC - J_face[-1])/dx
        For it to increase c[-1], we need J_Li_right_BC to be negative (entering from right).
        So J_Li_right_BC = -iLi/F  (negative = entering from right into domain).

    Applying in imex_step with convention rhs[-1] -= dt*JR_bc/dx:
      JR_bc = -iLi/F < 0  ->  rhs[-1] -= dt*(-iLi/F)/dx = rhs[-1] += dt*iLi/(F*dx) > 0. Correct.
    """
    cH_l=max(float(cH_l),c_floor); cH2_l=max(float(cH2_l),c_floor); cLi_r=max(float(cLi_r),c_floor)

    if mode=="charge":
        iH  = min(i_app_request, max(0.0, -bv(i0_H, -eta_H_mag, alpha_H, cH2_l, cH_l, m_H_ox, m_H_red, c_ref_H2)))
        iLi = min(i_app_request, max(0.0,  bv(i0_Li,+eta_Li_mag,alpha_Li, 1.0,  cLi_r,m_Li_ox,m_Li_red)))
        i_cell = -(iH+iLi)/2.0   # negative: cations flow left
    else:
        iH  = min(i_app_request, max(0.0,  bv(i0_H, +eta_H_mag, alpha_H, cH2_l, cH_l, m_H_ox, m_H_red, c_ref_H2)))
        iLi = min(i_app_request, max(0.0, -bv(i0_Li,-eta_Li_mag,alpha_Li, 1.0,  cLi_r,m_Li_ox,m_Li_red)))
        i_cell = +(iH+iLi)/2.0

    JH_l   = -iH  / F      # H+ exits left   (negative)
    JLi_r  = -iLi / F      # Li+ enters from right (negative in our rightward convention)
    JH2_l  = +iH  / (2*F)  # H2 enters domain from left (positive)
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
    """
    IMEX: explicit upwind migration + implicit CN diffusion.
    JL_bc > 0: flux enters domain from left (increases c[0])
    JR_bc < 0: flux enters domain from right (increases c[-1]) [our convention for Li+]
    JR_bc > 0: flux exits domain to right (decreases c[-1])
    Applied as: rhs[0] += dt*JL_bc/dx;  rhs[-1] -= dt*JR_bc/dx
    """
    c=np.clip(c_old,c_floor,c_cap)
    # upwind migration
    v_f=-(z*D_f*F/R/T)*dphi_f
    c_up=np.where(v_f>=0,c[:-1],c[1:])
    J_m=np.clip(v_f*c_up,-flux_clip,flux_clip)
    S=np.zeros(Nx)
    S[0]   =-(J_m[0])/dx
    S[1:-1]=-(J_m[1:]-J_m[:-1])/dx
    S[-1]  = (J_m[-1])/dx
    # CN diffusion matrix
    r=dt/(2.0*dx**2)
    DL=np.empty(Nx); DL[0]=D_f[0]; DL[1:-1]=D_f[:-1]+D_f[1:]; DL[-1]=D_f[-1]
    ab=np.zeros((3,Nx)); ab[1,:]=1.0+r*DL; ab[0,1:]=-r*D_f; ab[2,:-1]=-r*D_f
    rhs=c.copy()
    rhs[0]   +=r*D_f[0]*(c[1]-c[0])
    rhs[1:-1]+=r*(D_f[:-1]*(c[:-2]-c[1:-1])-D_f[1:]*(c[1:-1]-c[2:]))
    rhs[-1]  +=r*D_f[-1]*(c[-2]-c[-1])
    rhs+=dt*S
    rhs[0] +=dt*JL_bc/dx
    rhs[-1]-=dt*JR_bc/dx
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

# stable dt
v_max=np.max(DH_f)*F/(R*T)*dphi_hard_max
dt_cfl=0.45*dx/max(v_max,1e-20)
dt=max(min(dt_cfl,0.05),1e-5)
print(f"v_migr_max={v_max:.3e} m/s  dt_cfl={dt_cfl:.5f}s  using dt={dt:.5f}s")

max_time=300.0; save_every=max(1,int(2.0/dt))
cH=cH0.copy(); cLi=cLi0.copy(); cBF4=cBF40.copy(); cSO4=cSO40.copy(); cH2=cH20.copy()
saved_states=[]; saved_times=[]; times=[]; iH_hist=[]; iLi_hist=[]
mol_H=0.0; mol_Li=0.0; step=0; t=0.0; wall_start=time.time()

print(f"\nmode={mode}  i_app={i_app_request} A/m²  Nx={Nx}  dx={dx*1e6:.2f}μm  dt={dt:.5f}s")
hdr=f"{'t(s)':>7}  {'iH':>7}  {'iLi':>7}  {'cH_L(mM)':>10}  {'cLi_R(mM)':>11}  {'molH':>11}  {'molLi':>11}"
print(hdr); print("-"*len(hdr))

while t<max_time:
    iH,iLi,i_cell,JH_l,JLi_r,JH2_l=get_currents(cH[0],cH2[0],cLi[-1])
    dphi=compute_dphi(cH,cLi,cBF4,cSO4,i_cell)
    cH  =imex_step(cH,  DH_f,  zH,  dphi,dt,JH_l, 0.0  )
    cLi =imex_step(cLi, DLi_f, zLi, dphi,dt,0.0,  JLi_r)
    cBF4=imex_step(cBF4,DBF4_f,zBF4,dphi,dt,0.0,  0.0  )
    cSO4=imex_step(cSO4,DSO4_f,zSO4,dphi,dt,0.0,  0.0  )
    cH2 =imex_neutral(cH2,DH2_f,dt,JH2_l,0.0)
    t+=dt; step+=1; mol_H+=iH*dt/F; mol_Li+=iLi*dt/F

    if step%save_every==0 or t>=max_time:
        saved_states.append(np.hstack([cH,cLi,cBF4,cSO4,cH2])); saved_times.append(t)
        times.append(t); iH_hist.append(iH); iLi_hist.append(iLi)
        w=time.time()-wall_start
        print(f"{t:7.1f}  {iH:7.4f}  {iLi:7.4f}  {cH[0]:10.3f}  {cLi[-1]:11.3f}  "
              f"{mol_H:11.4e}  {mol_Li:11.4e}   [{w:.0f}s wall]")
        if np.isnan(cH).any(): print("NaN -- stopping"); break
        if iH<0.01*i_app_request and iLi<0.01*i_app_request and t>20:
            print(f"Depleted at t={t:.1f}s"); break

# final
rho_net=cH+cLi-cBF4-2*cSO4-cfix_H-cfix_Li
_,_,icf,*_=get_currents(cH[0],cH2[0],cLi[-1])
dphi_fin=compute_dphi(cH,cLi,cBF4,cSO4,icf)
dphi_node=face2node(dphi_fin)  # shape (Nx,) for plotting
phi_fin=np.zeros(Nx)
for k in range(Nx-1): phi_fin[k+1]=phi_fin[k]+dphi_fin[k]*dx

print(f"\nTotal H+ consumed: {mol_H:.4e} mol/m²  Li+: {mol_Li:.4e} mol/m²")
for xi_um in [35,80,100]:
    idx=np.argmin(np.abs(x-xi_um*1e-6))
    print(f"  x={xi_um}μm: H+={cH[idx]/1000:.5f}M  Li+={cLi[idx]/1000:.5f}M  ρ={rho_net[idx]:.2e}")

x_um=x*1e6
fig,ax=plt.subplots(figsize=(9,5))
ax.plot(x_um,cH/1000,lw=2,label="H+"); ax.plot(x_um,cLi/1000,lw=2,label="Li+")
ax.plot(x_um,cBF4/1000,lw=1.5,label="BF4-"); ax.plot(x_um,cSO4/1000,lw=1.5,label="SO4²-")
ax.plot(x_um,cH2/1000,lw=1.5,label="H2")
ax.plot(x_um,cfix_H/1000,"--",lw=1,color="gray",label="SO3_fix-")
ax.plot(x_um,cfix_Li/1000,"--",lw=1,color="saddlebrown",label="XLi_fix+")
ax.axvline(L_A*1e6,ls=":",lw=1.5,color="k"); ax.axvline((L_A+L_B)*1e6,ls=":",lw=1.5,color="k")
ax.set_xlabel("x (μm)"); ax.set_ylabel("Concentration (M)")
ax.set_title(f"EN_24_v2  t={t:.0f}s  {mode}  i={i_app_request} A/m²")
ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(f"{output_dir}/profiles_{case_tag}.png",dpi=300); plt.close(fig)

fig,ax=plt.subplots(figsize=(9,4))
ax.semilogy(x_um,np.abs(rho_net)+0.01)
ax.axvline(L_A*1e6,ls=":",lw=1.5,color="k"); ax.axvline((L_A+L_B)*1e6,ls=":",lw=1.5,color="k")
ax.set_xlabel("x (μm)"); ax.set_ylabel("|ρ_net| (mol/m³)"); ax.set_title("Electroneutrality residual")
fig.tight_layout(); fig.savefig(f"{output_dir}/rho_net_{case_tag}.png",dpi=300); plt.close(fig)

fig,ax=plt.subplots(figsize=(9,4)); ax.plot(x_um,phi_fin*1000)
ax.axvline(L_A*1e6,ls=":",lw=1.5,color="k"); ax.axvline((L_A+L_B)*1e6,ls=":",lw=1.5,color="k")
ax.set_xlabel("x (μm)"); ax.set_ylabel("φ (mV)"); ax.set_title("Electrolyte potential")
fig.tight_layout(); fig.savefig(f"{output_dir}/potential_{case_tag}.png",dpi=300); plt.close(fig)

fig,ax=plt.subplots(figsize=(9,4)); ax.plot(x_um,dphi_node)  # Nx nodes -- matches x_um
ax.axvline(L_A*1e6,ls=":",lw=1.5,color="k"); ax.axvline((L_A+L_B)*1e6,ls=":",lw=1.5,color="k")
ax.set_xlabel("x (μm)"); ax.set_ylabel("dφ/dx (V/m)"); ax.set_title(f"Electric field (tanh-capped ±{dphi_hard_max}V/m)")
fig.tight_layout(); fig.savefig(f"{output_dir}/efield_{case_tag}.png",dpi=300); plt.close(fig)

fig,ax=plt.subplots(figsize=(9,4))
ax.plot(times,iH_hist,lw=2,label="i_H (anode)"); ax.plot(times,iLi_hist,lw=2,label="i_Li (cathode)")
ax.axhline(i_app_request,ls="--",color="k",lw=1,label="i_app")
ax.set_xlabel("t (s)"); ax.set_ylabel("Current (A/m²)"); ax.set_title("Electrode currents vs time")
ax.legend(); fig.tight_layout(); fig.savefig(f"{output_dir}/currents_{case_tag}.png",dpi=300); plt.close(fig)
print(f"Plots saved to {output_dir}/")

if len(saved_states)>1:
    ymax=min(max(np.max(s[b*Nx:(b+1)*Nx])/1000 for s in saved_states for b in range(5))*1.1,0.12)
    gif_frames=[]
    for k,(tk,s) in enumerate(zip(saved_times,saved_states)):
        ch=s[:Nx]/1000; cl=s[Nx:2*Nx]/1000; cb=s[2*Nx:3*Nx]/1000
        cs=s[3*Nx:4*Nx]/1000; ch2=s[4*Nx:]/1000
        fig,ax=plt.subplots(figsize=(9,5))
        ax.plot(x_um,ch,lw=1.5,label="H+"); ax.plot(x_um,cl,lw=1.5,label="Li+")
        ax.plot(x_um,cb,lw=1,label="BF4-"); ax.plot(x_um,cs,lw=1,label="SO4²-"); ax.plot(x_um,ch2,lw=1,label="H2")
        ax.plot(x_um,cfix_H/1000,"--",lw=0.8,color="gray"); ax.plot(x_um,cfix_Li/1000,"--",lw=0.8,color="saddlebrown")
        ax.axvline(L_A*1e6,ls=":",lw=1,color="k"); ax.axvline((L_A+L_B)*1e6,ls=":",lw=1,color="k")
        ax.set_xlim(0,L*1e6); ax.set_ylim(0,ymax); ax.set_xlabel("x (μm)"); ax.set_ylabel("c (M)")
        ax.set_title(f"EN_24_v2  t={tk:.1f}s  {mode}  i={i_app_request}A/m²"); ax.legend(fontsize=7); fig.tight_layout()
        fp=os.path.join(frames_dir,f"frame_{k:04d}.png"); fig.savefig(fp,dpi=120); plt.close(fig)
        gif_frames.append(imageio.imread(fp))
    gif_path=os.path.join(output_dir,f"animation_{case_tag}.gif")
    imageio.mimsave(gif_path,gif_frames,duration=0.4); print(f"Animation → {gif_path}")

print("\nDone.")