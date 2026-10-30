# model_57.py
# Changes from model_56:
#   - UPDATE: Butler-Volmer exchange current densities updated to values
#     from the SLMX product specification (Engler proposal):
#       i0_H  = 1e-2 A/cm² = 100.0 A/m²  (Pd/Pt anode, H+/H2, exceptional activity)
#       i0_Li = 1e-5 A/cm² =   0.1 A/m²  (MoS2 cathode, facile intercalation kinetics)
#     Previously both were set to 0.5 A/m² (arbitrary placeholder).
#     Note: values from PP doc are in A/cm² — multiply by 1e4 for A/m².
#     With i0_Li=0.1 A/m² the cathode BV current is still meaningful at
#     i_app=1.0 A/m² but the asymmetry between anode and cathode kinetics
#     is now physically representative.
# Changes inherited from model_56:
#   - reconstruct_phi guard against unphysical rescaling (MAX_SCALE=50)
#   - eta_valid flag in snapshots
#   - phi(x) in actual volts vs Li/Li+
#   - shared y-axis on snapshot eta panels
#     At very low current densities (e.g. i=0.1 A/m²) the simulation runs
#     for ~1000s, the concentration gradients build up extreme non-equilibrium
#     patterns, dphi_hard_max=150V clamp is hit repeatedly, and the integrated
#     phi_raw range becomes near-zero or wildly large. The old rescaling
#     scale = (E_cat - E_an) / phi_range then blows up to 166,000+ mV.
#     Fix: if phi_range is near-zero OR the scale factor exceeds a physical
#     bound (abs(scale) > 100), fall back to the linear equilibrium profile
#     (phi = linspace(E_an, E_cat)) and set eta(x) = 0 for that snapshot.
#     This is physically correct: if the gradient is unresolvable, the
#     electrolyte potential is indistinguishable from equilibrium.
#   - ADD: eta validity flag stored in snapshots ('eta_valid': True/False)
#     so downstream report code can annotate or skip invalid snapshots.
# Changes inherited from model_55:
#   - phi(x) in actual volts vs Li/Li+
#   - shared y-axis on snapshot eta panels
#   - reconstruct_phi anchored to E_an/E_cat
#   - eta(x) in physically meaningful mV range
# Can be used standalone or imported by cycle_runner_51.py.
#
# Usage (standalone):  python model_57.py
# Usage (from cycler): from model_57 import run_simulation, generate_report

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.linalg import solve_banded
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import os, time, json
import imageio.v2 as imageio

# =============================================================================
# PHYSICAL CONSTANTS
# =============================================================================
F  = 96485.3329
R  = 8.314462618
T  = 298.15
VT = R * T / F

# =============================================================================
# ELECTRODE STANDARD POTENTIALS
# =============================================================================
E0_CATHODE         =  3.50
E0_ANODE           = -0.06
V_CUTOFF_CHARGE    =  4.5
V_CUTOFF_DISCHARGE =  2.5

# =============================================================================
# GEOMETRY
# =============================================================================
L_A = 70e-6 #SML-H
L_B = 20e-6 #SLM-B
L_C = 20e-6 #SML-Li
L   = L_A + L_B + L_C
Nx  = 110
x    = np.linspace(0.0, L, Nx)
dx   = x[1] - x[0]
x_um = x * 1e6

mask_A = x <= L_A + 1e-15
mask_B = (x > L_A) & (x <= L_A + L_B + 1e-15)
mask_C = x > (L_A + L_B)

zH   = +1;  zLi  = +1;  zBF4 = -1;  zSO4 = -2

def _hm(a, b):
    a = np.maximum(a, 1e-30); b = np.maximum(b, 1e-30)
    return 2*a*b/(a+b)

def _build_D():
    DH_n=np.zeros(Nx); DLi_n=np.zeros(Nx); DBF4_n=np.zeros(Nx)
    DSO4_n=np.zeros(Nx); DH2_n=np.zeros(Nx)
    DH_n[mask_A]=2e-8;  DLi_n[mask_A]=1e-11; DBF4_n[mask_A]=1e-15
    DSO4_n[mask_A]=1e-15; DH2_n[mask_A]=5e-9
    DH_n[mask_B]=5e-9;  DLi_n[mask_B]=8e-9;  DBF4_n[mask_B]=1e-9
    DSO4_n[mask_B]=5e-10; DH2_n[mask_B]=1e-13
    DH_n[mask_C]=3e-12; DLi_n[mask_C]=1.2e-8; DBF4_n[mask_C]=1e-15
    DSO4_n[mask_C]=1e-15; DH2_n[mask_C]=1e-15
    return (_hm(DH_n[:-1],DH_n[1:]), _hm(DLi_n[:-1],DLi_n[1:]),
            _hm(DBF4_n[:-1],DBF4_n[1:]), _hm(DSO4_n[:-1],DSO4_n[1:]),
            _hm(DH2_n[:-1],DH2_n[1:]))

DH_f, DLi_f, DBF4_f, DSO4_f, DH2_f = _build_D()

cfix_H  = np.zeros(Nx); cfix_H[mask_A]  = 25.0
cfix_Li = np.zeros(Nx); cfix_Li[mask_C] = 30.0

# =============================================================================
# STATE SAVE / LOAD
# =============================================================================
def save_end_state(directory, cH, cLi, cBF4, cSO4, cH2,
                   Q_Li_remain, Q_H2_stored, t_end):
    path = os.path.join(directory, "end_state")
    np.savez(path, cH=cH, cLi=cLi, cBF4=cBF4, cSO4=cSO4, cH2=cH2)
    with open(path+"_meta.json","w") as f:
        json.dump({"Q_Li_remain":float(Q_Li_remain),
                   "Q_H2_stored":float(Q_H2_stored),
                   "t_end":float(t_end),"Nx":Nx,"L":float(L)},f,indent=2)
    print(f"  End state saved -> {path}.npz")

def load_end_state(path):
    if os.path.isdir(path): path = os.path.join(path,"end_state")
    data = np.load(path+".npz")
    with open(path+"_meta.json") as f: meta=json.load(f)
    print(f"  Loaded state from {path}  (t_end={meta['t_end']:.1f}s)")
    return (data["cH"],data["cLi"],data["cBF4"],data["cSO4"],data["cH2"],
            meta["Q_Li_remain"],meta["Q_H2_stored"])

# =============================================================================
# ANIMATION HELPER
# =============================================================================
def _make_frames(saved_states, saved_times, Q_Li_max, Q_H2_max,
                 mode, i_app, frames_dir, cycle_label=""):
    ymax = 0.0
    for s in saved_states:
        for blk in range(4):
            ymax = max(ymax, np.max(s[blk*Nx:(blk+1)*Nx])/1000)
    ymax = min(ymax*1.15, 0.5)
    n = len(saved_states); stride = max(1, n//200)
    print(f"  Frames: {n} states, stride {stride} -> {n//stride} frames")
    frames = []
    for k,(tk,s) in enumerate(zip(saved_times[::stride],saved_states[::stride])):
        ch=s[0*Nx:1*Nx]/1000; cl=s[1*Nx:2*Nx]/1000
        cb=s[2*Nx:3*Nx]/1000; cs=s[3*Nx:4*Nx]/1000
        ch2=s[4*Nx:5*Nx]/1000
        QLi=s[5*Nx]; QH2=s[5*Nx+1]
        SOCLi=QLi/Q_Li_max*100; SOCH2=QH2/Q_H2_max*100
        fig,axes=plt.subplots(1,2,figsize=(14,5))
        ax=axes[0]
        ax.plot(x_um,ch,lw=1.5,label="H+"); ax.plot(x_um,cl,lw=1.5,label="Li+")
        ax.plot(x_um,cb,lw=1,label="BF4-"); ax.plot(x_um,cs,lw=1,label="SO4^2-")
        ax.plot(x_um,ch2,lw=1,label="H2")
        ax.plot(x_um,cfix_H/1000,"--",lw=0.8,color="gray")
        ax.plot(x_um,cfix_Li/1000,"--",lw=0.8,color="saddlebrown")
        ax.axvline(L_A*1e6,ls=":",lw=1,color="k")
        ax.axvline((L_A+L_B)*1e6,ls=":",lw=1,color="k")
        ax.set_xlim(0,L*1e6); ax.set_ylim(0,ymax)
        ax.set_xlabel("x (um)"); ax.set_ylabel("c (M)")
        ax.set_title("Full domain"); ax.legend(fontsize=7)
        ax2=axes[1]
        if mode=="charge":
            msk=x_um<=L_A*1e6+2
            ax2.plot(x_um[msk],ch[msk],lw=2,color="steelblue",label="H+")
            ax2.plot(x_um[msk],ch2[msk],lw=2,color="purple",label="H2")
            ax2.set_xlim(0,L_A*1e6+2); ax2.set_title("SLM-H (anode): H+ & H2")
        else:
            msk=x_um>=(L_A+L_B)*1e6-2
            ax2.plot(x_um[msk],ch[msk],lw=2,color="steelblue",label="H+")
            ax2.plot(x_um[msk],cl[msk],lw=2,color="orange",label="Li+")
            ax2.set_xlim((L_A+L_B)*1e6-2,L*1e6); ax2.set_title("SLM-Li (cathode): H+ & Li+")
        ax2.set_xlabel("x (um)"); ax2.set_ylabel("c (M)"); ax2.legend(fontsize=9)
        cyc_str=f"  [{cycle_label}]" if cycle_label else ""
        title=(f"EN_57{cyc_str}  t={tk:.1f}s  {mode}  i={i_app} A/m^2"
               f"  SOC_Li={SOCLi:.2f}%  SOC_H2={SOCH2:.2f}%")
        fig.suptitle(title,fontsize=11); fig.tight_layout()
        fp=os.path.join(frames_dir,f"frame_{k:04d}.png")
        fig.savefig(fp,dpi=100); plt.close(fig)
        frames.append(imageio.imread(fp))
    print(f"  Frames generated: {len(frames)}")
    return frames

# =============================================================================
# MAIN SIMULATION
# =============================================================================
def run_simulation(
    mode="charge", i_app=1.0, x_max=0.001, SOC_Li_init=1.0,
    max_sim_time=2000.0, output_dir=None, load_file=None,
    save_frames=True, verbose=True, cycle_label="",
    snapshot_times=None,   # list of t values to save concentration snapshots
):
    _script_dir = os.path.dirname(os.path.abspath(__file__))
    _project_root = (os.path.dirname(_script_dir)
                     if os.path.basename(_script_dir)=="src" else _script_dir)
    if output_dir is None:
        output_dir = os.path.join(_project_root, f"EN_57_{mode}")
    elif not os.path.isabs(output_dir):
        output_dir = os.path.join(_project_root, output_dir)
    frames_dir = os.path.join(output_dir,"frames")
    os.makedirs(output_dir,exist_ok=True); os.makedirs(frames_dir,exist_ok=True)
    print(f"  output_dir -> {output_dir}")

    Q_Li_max=0.16/0.160*x_max; Q_H2_max=Q_Li_max/2
    # Exchange current densities from PP doc (Engler proposal)
    # i0_H  = 1e-2 A/cm² × 1e4 = 100.0 A/m²  (Pd/Pt, H+/H2)
    # i0_Li = 1e-5 A/cm² × 1e4 =   0.1 A/m²  (MoS2, intercalation)
    i0_H=100.0; alpha_H=0.5; eta_H_mag=0.35
    i0_Li=0.1;  alpha_Li=0.5; eta_Li_mag=0.35
    m_H_ox=0.5; m_H_red=0.5; m_Li_ox=0.5; m_Li_red=0.5; c_ref=1000.0
    sigma_A=F**2/(R*T)*1**2*2e-8*15.0
    sigma_B=F**2/(R*T)*(5e-9*50+8e-9*20)
    sigma_C=F**2/(R*T)*1**2*1.2e-8*30.0
    R_ohmic=L_A/sigma_A+L_B/sigma_B+L_C/sigma_C
    c_floor=1.0; c_cap=2e4; cH2_cap=100.0
    flux_clip=500.0; dphi_hard_max=150.0
    c_floor_H_anode=5.0; c_floor_Li_cath=5.0
    def M(c): return 1000.0*c

    if load_file is not None:
        cH0,cLi0,cBF40,cSO40,cH20,Q_Li_remain,Q_H2_stored=load_end_state(load_file)
        cH0=np.clip(cH0,c_floor,c_cap); cLi0=np.clip(cLi0,c_floor,c_cap)
        cBF40=np.clip(cBF40,c_floor,c_cap); cSO40=np.clip(cSO40,c_floor,c_cap)
        cH20=np.clip(cH20,c_floor,cH2_cap)
    else:
        Q_Li_remain=SOC_Li_init*Q_Li_max
        Q_H2_stored=(0.0 if mode=="charge" else 1.0)*Q_H2_max
        frac=1.0-SOC_Li_init; cLi_B=1e-4+frac*(0.060987-1e-4)
        cH0=np.full(Nx,c_floor); cLi0=np.full(Nx,c_floor)
        cBF40=np.full(Nx,c_floor); cSO40=np.full(Nx,c_floor); cH20=np.full(Nx,c_floor)
        cH0[mask_A]=M(0.015); cLi0[mask_A]=M(1e-4)
        cBF40[mask_A]=M(1e-5); cSO40[mask_A]=M(1e-5); cH20[mask_A]=M(1e-5)
        cH0[mask_B]=M(0.049118); cLi0[mask_B]=M(cLi_B)
        cBF40[mask_B]=M(0.018343); cSO40[mask_B]=M(0.045881); cH20[mask_B]=M(1e-6)
        cH0[mask_C]=M(1e-4); cLi0[mask_C]=M(0.030)
        cBF40[mask_C]=M(1e-5); cSO40[mask_C]=M(1e-5); cH20[mask_C]=M(1e-8)
        if mode=="discharge": cH20[x<=L_A*0.20]=M(0.050)
        for arr in [cH0,cLi0,cBF40,cSO40,cH20]:
            arr[:]=gaussian_filter1d(arr,sigma=2); arr[:]=np.maximum(arr,c_floor)

    def bv(i0,eta,alpha,a_ox,a_red):
        b=F/(R*T)
        return i0*(a_ox*np.exp(np.clip(alpha*b*eta,-50,50))
                  -a_red*np.exp(np.clip(-(1-alpha)*b*eta,-50,50)))

    def get_currents(cH_l,cH2_l,cLi_r,QLi,QH2):
        cH_l=max(float(cH_l),c_floor); cLi_r=max(float(cLi_r),c_floor)
        xf=np.clip(QLi/Q_Li_max,0,1); hf=np.clip(QH2/Q_H2_max,0,1)
        aLr=max(xf,1e-8)**m_Li_red; aLo=max(1-xf,1e-8)**m_Li_ox
        aHo=max(hf,1e-8)**m_H_ox;   aHr=max(cH_l/c_ref,1e-8)**m_H_red
        if mode=="charge":
            iH=min(i_app,max(0.0,-bv(i0_H,-eta_H_mag,alpha_H,aHo,aHr)))
            if cH_l<=3*c_floor: iH=0.0
            iLi=min(i_app,max(0.0,bv(i0_Li,+eta_Li_mag,alpha_Li,aLr,aLo)))
            if xf<=1e-4: iLi=0.0
            ic=-(iH+iLi)/2
            return iH,iLi,ic,-iH/F,-iLi/F,+iH/(2*F)
        else:
            iH=min(i_app,max(0.0,bv(i0_H,+eta_H_mag,alpha_H,aHo,aHr)))
            if hf<=1e-4: iH=0.0
            iLi=min(i_app,max(0.0,-bv(i0_Li,-eta_Li_mag,alpha_Li,aLr,aLo)))
            if cLi_r<=3*c_floor: iLi=0.0
            ic=+(iH+iLi)/2
            return iH,iLi,ic,+iH/F,+iLi/F,-iH/(2*F)

    def compute_voltage(cH_l,cLi_r,Q_Li_rem,Q_H2_stor,mode):
        x_Li=np.clip(Q_Li_rem/Q_Li_max,1e-4,1-1e-4)
        H2_f=np.clip(Q_H2_stor/Q_H2_max,1e-4,1-1e-4)
        cH_n=max(float(cH_l),c_floor)/c_ref
        E_cat=E0_CATHODE-(R*T/F)*np.log(x_Li/(1-x_Li))
        E_an=E0_ANODE-(R*T/F)*np.log(H2_f**0.5/cH_n)
        OCV=E_cat-E_an
        V=(OCV+eta_H_mag+eta_Li_mag+i_app*R_ohmic if mode=="charge"
           else OCV-eta_H_mag-eta_Li_mag-i_app*R_ohmic)
        return V,OCV,E_cat,E_an

    def dphi(cH,cLi,cBF4,cSO4,ic):
        def fa(a): return np.maximum(0.5*(a[:-1]+a[1:]),c_floor)
        num=(ic/F+zH*DH_f*(cH[1:]-cH[:-1])/dx+zLi*DLi_f*(cLi[1:]-cLi[:-1])/dx
             +zBF4*DBF4_f*(cBF4[1:]-cBF4[:-1])/dx+zSO4*DSO4_f*(cSO4[1:]-cSO4[:-1])/dx)
        den=np.maximum(DH_f*fa(cH)+DLi_f*fa(cLi)+DBF4_f*fa(cBF4)+4*DSO4_f*fa(cSO4),1e-30)
        raw=-VT*num/den
        return np.nan_to_num(dphi_hard_max*np.tanh(raw/dphi_hard_max),nan=0.0)

    def reconstruct_phi(dp, E_an=0.0, E_cat=1.0):
        """
        Integrate face-centred dphi (Nx-1) into node potentials phi (Nx),
        rescaled so that phi(x=0) = E_an and phi(x=L) = E_cat in actual
        volts (V vs Li/Li+).

        v56 fix: guards against unphysical rescaling at very low current.
        At low i_app the simulation runs long, dphi_hard_max clamp is hit
        repeatedly, and phi_raw can become near-flat or wildly large.
        The old scale = (E_cat-E_an)/phi_range then blows up (e.g. 166 kV).

        Guard: if abs(scale) > MAX_SCALE, the gradient is unresolvable and
        we fall back to the linear equilibrium phi = linspace(E_an, E_cat).
        This is physically correct — if the potential gradient is numerically
        indistinguishable, the electrolyte behaves as an ideal conductor and
        eta(x) ~ 0. Callers can detect this via the returned 'valid' flag.

        Returns: (phi_array, valid_bool)
        """
        MAX_SCALE = 50.0   # if |scale| > this, gradient is unresolvable
        phi_raw = np.zeros(Nx)
        for i in range(1, Nx):
            phi_raw[i] = phi_raw[i-1] + dp[i-1]
        phi_range = phi_raw[-1] - phi_raw[0]
        target    = E_cat - E_an   # ~3.56 V physically

        if abs(phi_range) < 1e-10:
            # flat gradient — return linear fallback
            return np.linspace(E_an, E_cat, Nx), False

        scale = target / phi_range
        if abs(scale) > MAX_SCALE:
            # rescaling would be unphysical — return linear fallback
            return np.linspace(E_an, E_cat, Nx), False

        return E_an + (phi_raw - phi_raw[0]) * scale, True

    def equilibrium_phi(E_cat, E_an):
        """
        Linear equilibrium potential profile across the cell.
        phi_eq[0]  = E_an  (anode reference)
        phi_eq[-1] = E_cat (cathode reference)
        Linearly interpolated in between — a neutral electrolyte baseline.
        """
        return np.linspace(E_an, E_cat, Nx)

    def compute_eta(dp, E_cat, E_an):
        """
        η(x) = φ(x) - φ_eq(x)
        Positive η → local potential above equilibrium (anodic tendency)
        Negative η → local potential below equilibrium (cathodic tendency)

        v56: reconstruct_phi now returns (phi, valid). If valid=False the
        gradient was unresolvable (low current, dphi clamp saturated) and
        phi falls back to linear — so eta(x) = 0 everywhere. The valid
        flag is stored in the snapshot dict as 'eta_valid'.
        """
        phi, valid = reconstruct_phi(dp, E_an, E_cat)
        phi_eq     = equilibrium_phi(E_cat, E_an)
        return phi - phi_eq, phi, valid

    def step(c,Df,z,dp,dt,JL,JR):
        c=np.clip(c,c_floor,c_cap)
        vf=-(z*Df*F/R/T)*dp
        Jm=np.clip(np.where(vf>=0,c[:-1],c[1:])*vf,-flux_clip,flux_clip)
        S=np.zeros(Nx)
        S[0]=-(Jm[0])/dx; S[1:-1]=-(Jm[1:]-Jm[:-1])/dx; S[-1]=(Jm[-1])/dx
        r=dt/(2*dx**2)
        DL=np.empty(Nx); DL[0]=Df[0]; DL[1:-1]=Df[:-1]+Df[1:]; DL[-1]=Df[-1]
        ab=np.zeros((3,Nx)); ab[1,:]=1+r*DL; ab[0,1:]=-r*Df; ab[2,:-1]=-r*Df
        rhs=c.copy()
        rhs[0]+=r*Df[0]*(c[1]-c[0])
        rhs[1:-1]+=r*(Df[:-1]*(c[:-2]-c[1:-1])-Df[1:]*(c[1:-1]-c[2:]))
        rhs[-1]+=r*Df[-1]*(c[-2]-c[-1])
        rhs+=dt*S; rhs[0]+=dt*JL/dx; rhs[-1]-=dt*JR/dx
        return np.clip(solve_banded((1,1),ab,rhs),c_floor,c_cap)

    def step_n(c,Df,dt,JL,JR):
        c=np.clip(c,c_floor,cH2_cap)
        r=dt/(2*dx**2)
        DL=np.empty(Nx); DL[0]=Df[0]; DL[1:-1]=Df[:-1]+Df[1:]; DL[-1]=Df[-1]
        ab=np.zeros((3,Nx)); ab[1,:]=1+r*DL; ab[0,1:]=-r*Df; ab[2,:-1]=-r*Df
        rhs=c.copy()
        rhs[0]+=r*Df[0]*(c[1]-c[0])
        rhs[1:-1]+=r*(Df[:-1]*(c[:-2]-c[1:-1])-Df[1:]*(c[1:-1]-c[2:]))
        rhs[-1]+=r*Df[-1]*(c[-2]-c[-1])
        rhs[0]+=dt*JL/dx; rhs[-1]-=dt*JR/dx
        return np.clip(solve_banded((1,1),ab,rhs),c_floor,cH2_cap)

    v_max=np.max(DH_f)*F/(R*T)*dphi_hard_max
    dt=max(min(0.45*dx/max(v_max,1e-20),0.05),1e-5)
    save_every=max(1,int(0.5/dt))

    # default snapshot times: 5 evenly spaced through the run
    if snapshot_times is None:
        snap_fracs = [0.1, 0.25, 0.5, 0.75, 1.0]
        snapshot_times = [f * max_sim_time for f in snap_fracs]
    snap_set = sorted(snapshot_times)
    snap_idx = 0

    cH=cH0.copy(); cLi=cLi0.copy(); cBF4=cBF40.copy()
    cSO4=cSO40.copy(); cH2=cH20.copy()
    saved_states=[]; saved_times=[]
    times=[]; iH_h=[]; iLi_h=[]; SLi_h=[]; SH2_h=[]
    cHL_h=[]; cLiR_h=[]; V_h=[]; OCV_h=[]; Ecat_h=[]; Ean_h=[]
    snapshots=[]   # list of dicts with full concentration profiles

    mol_H=0.0; mol_Li=0.0; mol_charge=0.0
    step_n_count=0; t=0.0; wall0=time.time()
    cathode_printed=False; stop_reason="max_sim_time reached"

    if verbose:
        hdr=(f"  {'t(s)':>7}  {'iH':>7}  {'iLi':>7}  {'SOC_Li%':>9}  "
             f"{'SOC_H2%':>9}  {'cH_L':>8}  {'cLi_R':>8}  {'V(V)':>7}  {'wall':>6}")
        print(hdr); print("  "+"-"*(len(hdr)-2))

    while t<max_sim_time:
        iH,iLi,ic,JHl,JLir,JH2l=get_currents(cH[0],cH2[0],cLi[-1],Q_Li_remain,Q_H2_stored)
        dp=dphi(cH,cLi,cBF4,cSO4,ic)
        cH=step(cH,DH_f,zH,dp,dt,JHl,0.0)
        cLi=step(cLi,DLi_f,zLi,dp,dt,0.0,JLir)
        cBF4=step(cBF4,DBF4_f,zBF4,dp,dt,0.0,0.0)
        cSO4=step(cSO4,DSO4_f,zSO4,dp,dt,0.0,0.0)
        cH2=step_n(cH2,DH2_f,dt,JH2l,0.0)

        if mode=="charge":
            Q_Li_remain-=iLi*dt/F; Q_H2_stored+=iH*dt/(2*F)
        else:
            Q_Li_remain+=iLi*dt/F; Q_H2_stored-=iH*dt/(2*F)
        Q_Li_remain=np.clip(Q_Li_remain,0,Q_Li_max)
        Q_H2_stored=np.clip(Q_H2_stored,0,Q_H2_max)
        t+=dt; step_n_count+=1
        mol_H+=iH*dt/F; mol_Li+=iLi*dt/F; mol_charge+=abs(ic)*dt/F

        # capture snapshots
        if snap_idx<len(snap_set) and t>=snap_set[snap_idx]:
            _,_,Ecat_snap,Ean_snap = compute_voltage(
                cH[0],cLi[-1],Q_Li_remain,Q_H2_stored,mode)
            eta_snap, phi_snap, eta_valid = compute_eta(dp, Ecat_snap, Ean_snap)
            snapshots.append(dict(
                t=t, mode=mode,
                cH=cH.copy(), cLi=cLi.copy(), cBF4=cBF4.copy(),
                cSO4=cSO4.copy(), cH2=cH2.copy(),
                SOC_Li=Q_Li_remain/Q_Li_max*100,
                SOC_H2=Q_H2_stored/Q_H2_max*100,
                eta=eta_snap.copy(),
                phi=phi_snap.copy(),
                Ecat=Ecat_snap, Ean=Ean_snap,
                eta_valid=eta_valid,
            ))
            snap_idx+=1

        if step_n_count%save_every==0 or t>=max_sim_time:
            SLi=Q_Li_remain/Q_Li_max*100; SH2=Q_H2_stored/Q_H2_max*100
            V_now,OCV_now,Ecat,Ean=compute_voltage(cH[0],cLi[-1],Q_Li_remain,Q_H2_stored,mode)
            saved_states.append(np.hstack([cH,cLi,cBF4,cSO4,cH2,[Q_Li_remain],[Q_H2_stored]]))
            saved_times.append(t)
            times.append(t); iH_h.append(iH); iLi_h.append(iLi)
            SLi_h.append(SLi); SH2_h.append(SH2)
            cHL_h.append(cH[0]/1000); cLiR_h.append(cLi[-1]/1000)
            V_h.append(V_now); OCV_h.append(OCV_now)
            Ecat_h.append(Ecat); Ean_h.append(Ean)
            if verbose:
                w=time.time()-wall0
                print(f"  {t:7.1f}  {iH:7.4f}  {iLi:7.4f}  {SLi:9.3f}  "
                      f"{SH2:9.3f}  {cH[0]:8.3f}  {cLi[-1]:8.3f}  {V_now:7.3f}  {w:5.0f}s")
            if np.isnan(cH).any(): stop_reason="NaN"; break

        V_now,_,_,_=compute_voltage(cH[0],cLi[-1],Q_Li_remain,Q_H2_stored,mode)
        if mode=="charge":
            if V_now>V_CUTOFF_CHARGE and t>10:
                stop_reason=f"V_charge > {V_CUTOFF_CHARGE}V (V={V_now:.3f}V)"; break
            if cH[0]<c_floor_H_anode and t>10:
                stop_reason="H+ at anode depleted"; break
            if Q_H2_stored>=0.999*Q_H2_max and t>10:
                stop_reason="H2 storage full"; break
            if Q_Li_remain/Q_Li_max<1e-4 and not cathode_printed:
                if verbose: print(f"  [INFO] Cathode solid depleted at t={t:.1f}s")
                cathode_printed=True
            if iH<0.001 and iLi<0.001 and t>50:
                stop_reason="currents zero"; break
        else:
            if V_now<V_CUTOFF_DISCHARGE and t>10:
                stop_reason=f"V_discharge < {V_CUTOFF_DISCHARGE}V (V={V_now:.3f}V)"; break
            if cLi[-1]<c_floor_Li_cath and t>10:
                stop_reason="Li+ at cathode depleted"; break
            if Q_H2_stored<=0.001*Q_H2_max and t>10:
                stop_reason="H2 storage empty"; break
            if Q_Li_remain>=0.999*Q_Li_max and t>10:
                stop_reason="cathode solid full"; break
            if iH<0.001 and iLi<0.001 and t>50:
                stop_reason="currents zero"; break

    save_end_state(output_dir,cH,cLi,cBF4,cSO4,cH2,Q_Li_remain,Q_H2_stored,t)
    mAh_Li=mol_Li*F/36000; mAh_H=mol_H*F/36000; mAh_total=mol_charge*F/36000

    if verbose:
        print(f"\n  Stop: {stop_reason}")
        print(f"  Final SOC: Li={Q_Li_remain/Q_Li_max*100:.2f}%  H2={Q_H2_stored/Q_H2_max*100:.2f}%")
        print(f"  Capacity:  total={mAh_total:.4f}  Li={mAh_Li:.4f}  H={mAh_H:.4f}  mAh/cm^2")

    _make_plots(cH,cLi,cBF4,cSO4,cH2,
                Q_Li_remain/Q_Li_max*100,Q_H2_stored/Q_H2_max*100,
                times,iH_h,iLi_h,SLi_h,SH2_h,cHL_h,cLiR_h,
                mode,t,output_dir,V_h=V_h,OCV_h=OCV_h,mAh_total=mAh_total,i_app=i_app)

    gif_frames=[]
    if save_frames and len(saved_states)>1:
        gif_frames=_make_frames(saved_states,saved_times,Q_Li_max,Q_H2_max,
                                mode,i_app,frames_dir,cycle_label=cycle_label)

    return dict(
        mode=mode, t_end=t, stop_reason=stop_reason,
        mAh_Li=mAh_Li, mAh_H=mAh_H, mAh_total=mAh_total,
        SOC_Li_final=Q_Li_remain/Q_Li_max*100,
        SOC_H2_final=Q_H2_stored/Q_H2_max*100,
        output_dir=output_dir,
        times=times, iH_hist=iH_h, iLi_hist=iLi_h,
        SOC_Li_hist=SLi_h, SOC_H2_hist=SH2_h,
        cH_left_hist=cHL_h, cLi_right_hist=cLiR_h,
        V_hist=V_h, OCV_hist=OCV_h,
        Ecat_hist=Ecat_h, Ean_hist=Ean_h,
        Q_Li_max=Q_Li_max, Q_H2_max=Q_H2_max,
        gif_frames=gif_frames,
        snapshots=snapshots,
        i_app=i_app,
    )

# =============================================================================
# PLOT HELPER
# =============================================================================
def _make_plots(cH,cLi,cBF4,cSO4,cH2,SOC_Li,SOC_H2,
                times,iH_h,iLi_h,SLi_h,SH2_h,cHL_h,cLiR_h,
                mode,t,output_dir,V_h=None,OCV_h=None,mAh_total=0.0,i_app=1.0):
    tag=f"{mode}_t{t:.0f}s"
    fig,ax=plt.subplots(figsize=(9,5))
    ax.plot(x_um,cH/1000,lw=2,label="H+"); ax.plot(x_um,cLi/1000,lw=2,label="Li+")
    ax.plot(x_um,cBF4/1000,lw=1.5,label="BF4-"); ax.plot(x_um,cSO4/1000,lw=1.5,label="SO4^2-")
    ax.plot(x_um,cH2/1000,lw=1.5,label="H2")
    ax.plot(x_um,cfix_H/1000,"--",lw=1,color="gray",label="SO3_fix (SLM-H)")
    ax.plot(x_um,cfix_Li/1000,"--",lw=1,color="saddlebrown",label="SO3_fix (SLM-Li)")
    ax.axvline(L_A*1e6,ls=":",lw=1.5,color="k"); ax.axvline((L_A+L_B)*1e6,ls=":",lw=1.5,color="k")
    ax.set_xlabel("x (um)"); ax.set_ylabel("c (M)")
    ax.set_title(f"EN_57  t={t:.0f}s  {mode}  SOC_Li={SOC_Li:.2f}%  SOC_H2={SOC_H2:.2f}%")
    ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(os.path.join(output_dir,f"profiles_{tag}.png"),dpi=300); plt.close(fig)

    fig,axes=plt.subplots(2,1,figsize=(9,7),sharex=True)
    axes[0].plot(times,iH_h,lw=2,label="i_H (anode)"); axes[0].plot(times,iLi_h,lw=2,label="i_Li (cathode)")
    axes[0].set_ylabel("Current (A/m^2)"); axes[0].legend()
    axes[1].plot(times,SLi_h,lw=2,label="SOC_Li %"); axes[1].plot(times,SH2_h,lw=2,label="SOC_H2 %")
    axes[1].set_xlabel("t (s)"); axes[1].set_ylabel("SOC (%)"); axes[1].legend()
    fig.suptitle(f"EN_57  {mode}"); fig.tight_layout()
    fig.savefig(os.path.join(output_dir,f"SOC_{tag}.png"),dpi=300); plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(12,4))
    axes[0].plot(times,[c*1000 for c in cHL_h],lw=2,color="steelblue")
    axes[0].set_xlabel("t (s)"); axes[0].set_ylabel("cH at x=0 (mM)"); axes[0].set_title("H+ at anode face")
    axes[1].plot(times,[c*1000 for c in cLiR_h],lw=2,color="orange")
    axes[1].set_xlabel("t (s)"); axes[1].set_ylabel("cLi at x=L (mM)"); axes[1].set_title("Li+ at cathode face")
    fig.tight_layout(); fig.savefig(os.path.join(output_dir,f"face_conc_{tag}.png"),dpi=300); plt.close(fig)

    if V_h is not None and len(V_h)>1:
        Q_cum=[i_app*tt/3600/10 for tt in times]
        fig,ax=plt.subplots(figsize=(9,5))
        color="steelblue" if mode=="charge" else "orange"
        ax.plot(Q_cum,V_h,lw=2,color=color,label=f"{mode} V(t)")
        ax.plot(Q_cum,OCV_h,lw=1.5,ls="--",color="gray",label="OCV (Nernst)")
        ax.axhline(V_CUTOFF_CHARGE,ls=":",color="red",lw=1,label=f"V_cutoff_charge={V_CUTOFF_CHARGE}V")
        ax.axhline(V_CUTOFF_DISCHARGE,ls=":",color="blue",lw=1,label=f"V_cutoff_discharge={V_CUTOFF_DISCHARGE}V")
        ax.set_xlabel("Cumulative capacity (mAh/cm^2)"); ax.set_ylabel("Cell voltage (V)")
        ax.set_title(f"EN_57  V-Q  {mode}  SOC_Li={SOC_Li:.1f}%  SOC_H2={SOC_H2:.1f}%")
        ax.legend(fontsize=8); ax.grid(True,alpha=0.3); fig.tight_layout()
        fig.savefig(os.path.join(output_dir,f"VQ_{tag}.png"),dpi=300); plt.close(fig)
    print(f"  Plots saved -> {output_dir}/")

# =============================================================================
# COMPREHENSIVE PDF REPORT GENERATOR
# =============================================================================
def generate_report(cycle_data, all_results, report_path, i_app=1.0, x_max=0.001):
    """
    Generate a multi-page PDF report summarizing all cycles.
    cycle_data : list of dicts from cycle_runner
    all_results: list of (charge_result, discharge_result) tuples
    report_path: output .pdf path
    """
    try:
        from reportlab.lib.pagesizes import letter, landscape
        from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer,
                                        Image as RLImage, Table, TableStyle,
                                        PageBreak, HRFlowable)
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib import colors
        from reportlab.lib.units import inch
    except ImportError:
        print("  reportlab not found — skipping PDF report. pip install reportlab")
        return

    import tempfile, shutil

    tmp_dir = tempfile.mkdtemp()
    story   = []
    styles  = getSampleStyleSheet()

    title_style = ParagraphStyle("MyTitle", parent=styles["Title"],
                                 fontSize=20, spaceAfter=12)
    h1_style    = ParagraphStyle("H1", parent=styles["Heading1"],
                                 fontSize=14, spaceBefore=14, spaceAfter=6)
    h2_style    = ParagraphStyle("H2", parent=styles["Heading2"],
                                 fontSize=11, spaceBefore=8, spaceAfter=4)
    body_style  = ParagraphStyle("Body", parent=styles["Normal"],
                                 fontSize=9, spaceAfter=4)
    small_style = ParagraphStyle("Small", parent=styles["Normal"], fontSize=8)

    def img(path, width=6.5*inch, height=None, max_height=4.2*inch):
        if not os.path.exists(path):
            return Paragraph(f"[Image not found: {os.path.basename(path)}]", small_style)
        from PIL import Image as PILImage
        try:
            with PILImage.open(path) as pil_img:
                pw, ph = pil_img.size
            aspect = ph / pw
            computed_h = height if height else width * aspect
            if computed_h > max_height:
                width = max_height / aspect
                computed_h = max_height
            return RLImage(path, width=width, height=computed_h)
        except Exception:
            return RLImage(path, width=width, height=height or 3*inch)

    def section(title):
        story.append(HRFlowable(width="100%", thickness=1, color=colors.grey))
        story.append(Spacer(1, 4))
        story.append(Paragraph(title, h1_style))

    # ── COVER PAGE ────────────────────────────────────────────────────────
    story.append(Spacer(1, 1.5*inch))
    story.append(Paragraph("SLMX Cell Simulation Report", title_style))
    story.append(Paragraph("EN_57 — Nernst-Planck Galvanostatic Model", styles["Heading2"]))
    story.append(Spacer(1, 0.2*inch))
    from datetime import datetime
    story.append(Paragraph(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}", body_style))
    story.append(Paragraph(f"Applied current: {i_app} A/m<super>2</super>  |  "
                            f"x_max: {x_max}  |  Cycles: {len(cycle_data)}", body_style))
    story.append(Spacer(1, 0.3*inch))

    # Parameters table
    params = [
        ["Parameter", "Value", "Notes"],
        ["E0_CATHODE", f"{E0_CATHODE} V vs Li/Li+", "MoS2 intercalation midpoint"],
        ["E0_ANODE",   f"{E0_ANODE} V vs Li/Li+",   "Pd/C H+/H2 in NH3 electrolyte"],
        ["V_cutoff charge",    f"{V_CUTOFF_CHARGE} V",    "Upper voltage limit"],
        ["V_cutoff discharge", f"{V_CUTOFF_DISCHARGE} V", "Lower voltage limit"],
        ["SLM-H thickness",  f"{L_A*1e6:.0f} um", "H+ selective layer"],
        ["SLM-B thickness",  f"{L_B*1e6:.0f} um", "Buffer layer"],
        ["SLM-Li thickness", f"{L_C*1e6:.0f} um", "Li+ selective layer"],
        ["OCV nominal", "~3.56 V", "E0_CATHODE - E0_ANODE"],
        ["eta overpotential", "0.35 V each electrode", "Fixed BV approximation"],
        ["i0_H (anode)",  "100.0 A/m² (1e-2 A/cm²)", "Pd/Pt H+/H2, PP spec"],
        ["i0_Li (cathode)", "0.1 A/m² (1e-5 A/cm²)", "MoS2 intercalation, PP spec"],
    ]
    t_style = TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#2c3e50")),
        ("TEXTCOLOR",  (0,0), (-1,0), colors.white),
        ("FONTSIZE",   (0,0), (-1,-1), 8),
        ("GRID",       (0,0), (-1,-1), 0.5, colors.grey),
        ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#f2f2f2")]),
        ("ALIGN", (1,1), (-1,-1), "CENTER"),
    ])
    tbl = Table(params, colWidths=[2.2*inch, 1.8*inch, 3.0*inch])
    tbl.setStyle(t_style)
    story.append(tbl)
    story.append(PageBreak())

    # ── SECTION 1: CYCLING OVERVIEW ───────────────────────────────────────
    section("1. Cycling Overview")

    # Summary table
    rows = [["Cycle", "Charge (mAh/cm2)", "Discharge (mAh/cm2)", "CE (%)",
             "Charge stop", "t_chg (s)", "t_dis (s)"]]
    for d in cycle_data:
        rows.append([
            str(d["cycle"]),
            f"{d['charge_mAh']:.4f}",
            f"{d['discharge_mAh']:.4f}",
            f"{d['coulombic_eff']:.1f}",
            d["charge_stop"][:35],
            f"{d['charge_t']:.1f}",
            f"{d['discharge_t']:.1f}",
        ])
    tbl2 = Table(rows, colWidths=[0.5*inch,1.3*inch,1.4*inch,0.7*inch,2.5*inch,0.9*inch,0.9*inch])
    tbl2.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#2980b9")),
        ("TEXTCOLOR",  (0,0), (-1,0), colors.white),
        ("FONTSIZE",   (0,0), (-1,-1), 8),
        ("GRID",       (0,0), (-1,-1), 0.4, colors.grey),
        ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#eaf4fb")]),
        ("ALIGN", (1,1), (-1,-1), "CENTER"),
    ]))
    story.append(tbl2)
    story.append(Spacer(1, 0.15*inch))

    # Cycling performance plot (generated here)
    _make_cycling_plot(cycle_data, tmp_dir, i_app, x_max)
    story.append(img(os.path.join(tmp_dir,"cycling_overview.png"), width=6.5*inch))
    story.append(PageBreak())

    # ── SECTION 2: V-Q CURVES ─────────────────────────────────────────────
    section("2. Voltage-Capacity (V-Q) Curves")
    story.append(Paragraph(
        "V-Q curves show cell voltage vs cumulative capacity delivered per half-cycle. "
        "Charge curves (blue) rise toward the 4.5V cutoff driven by Nernst and ohmic terms. "
        "Discharge curves (orange) start near OCV minus overpotentials (~3.1V) and fall "
        "as Li+ depletes at the cathode.", body_style))
    story.append(Spacer(1, 0.1*inch))

    for cyc_idx, (cr, dr) in enumerate(all_results):
        cyc = cyc_idx + 1
        story.append(Paragraph(f"Cycle {cyc}", h2_style))
        charge_vq  = os.path.join(cr["output_dir"], _find_vq(cr["output_dir"], "charge"))
        disch_vq   = os.path.join(dr["output_dir"], _find_vq(dr["output_dir"], "discharge"))
        row_imgs = []
        if os.path.exists(charge_vq):  row_imgs.append(charge_vq)
        if os.path.exists(disch_vq):   row_imgs.append(disch_vq)
        for rp in row_imgs:
            story.append(img(rp, width=6.0*inch))
        story.append(Spacer(1, 0.1*inch))
    story.append(PageBreak())

    # ── SECTION 3: SOC HISTORIES ──────────────────────────────────────────
    section("3. State of Charge Histories")
    story.append(Paragraph(
        "SOC_Li tracks the lithium inventory remaining in the cathode solid phase. "
        "SOC_H2 tracks hydrogen stored at the anode. Both are shown per half-cycle.", body_style))
    _make_soc_overlay(all_results, tmp_dir)
    story.append(img(os.path.join(tmp_dir,"soc_overlay.png"), width=6.5*inch))
    story.append(PageBreak())

    # ── SECTION 4: ELECTRODE FACE CONCENTRATIONS ──────────────────────────
    section("4. Electrode Face Concentrations")
    story.append(Paragraph(
        "H<super>+</super> at the anode face (x=0) controls H2 evolution current. "
        "Li<super>+</super> at the cathode face (x=L) controls intercalation current. "
        "Depletion of either terminates the half-cycle.", body_style))
    _make_face_overlay(all_results, tmp_dir)
    story.append(img(os.path.join(tmp_dir,"face_overlay.png"), width=6.5*inch))
    story.append(PageBreak())

    # ── SECTION 5: CONCENTRATION PROFILES (SNAPSHOTS) ────────────────────
    section("5. Concentration Profiles at Key Time Steps")
    story.append(Paragraph(
        "Each panel shows the full spatial concentration profile across SLM-H | SLM-B | SLM-Li "
        "at a specific simulation time. Dotted vertical lines mark region boundaries.", body_style))

    for cyc_idx, (cr, dr) in enumerate(all_results):
        cyc = cyc_idx + 1
        story.append(Paragraph(f"Cycle {cyc} — Charge snapshots", h2_style))
        snap_path = _make_snapshot_grid(cr["snapshots"], tmp_dir,
                                        f"c{cyc}_charge", "charge")
        if snap_path: story.append(img(snap_path, width=6.5*inch))

        story.append(Paragraph(f"Cycle {cyc} — Discharge snapshots", h2_style))
        snap_path = _make_snapshot_grid(dr["snapshots"], tmp_dir,
                                        f"c{cyc}_discharge", "discharge")
        if snap_path: story.append(img(snap_path, width=6.5*inch))
        story.append(Spacer(1, 0.1*inch))
    story.append(PageBreak())

    # ── SECTION 6: ELECTRODE POTENTIAL ANALYSIS ───────────────────────────
    section("6. Electrode Potential Analysis")
    story.append(Paragraph(
        "Cathode (E_cat) and anode (E_an) potentials computed from Nernst equation "
        "as a function of time. The gap E_cat - E_an = OCV narrows during discharge "
        "as Li SOC increases and H2 SOC decreases.", body_style))
    _make_potential_overlay(all_results, tmp_dir)
    story.append(img(os.path.join(tmp_dir,"potential_overlay.png"), width=6.5*inch))
    story.append(PageBreak())

    # ── SECTION 6b: OVERPOTENTIAL DISTRIBUTION η(x) ──────────────────────
    section("6b. Spatial Overpotential Distribution η(x)")
    story.append(Paragraph(
        "The electrolyte overpotential η(x) = φ(x) - φ<sub>eq</sub>(x) shows where voltage "
        "is lost spatially inside the membrane stack. "
        "Peaks near SLM-H indicate proton transport resistance; "
        "peaks near SLM-Li indicate lithium transport resistance; "
        "sharp steps at interfaces indicate junction resistance. "
        "This is distinct from the Butler-Volmer surface overpotentials (fixed at 0.35V each electrode) "
        "which only act at x=0 and x=L.", body_style))
    story.append(Spacer(1, 0.1*inch))
    eta_path = _make_eta_overlay(all_results, tmp_dir)
    if eta_path:
        story.append(img(eta_path, width=6.5*inch, max_height=3.5*inch))
    story.append(Spacer(1, 0.1*inch))
    story.append(Paragraph(
        "Note on interpretation: φ(x) is reconstructed by integrating the computed "
        "face-centred potential gradient Δφ from the Nernst-Planck equation. "
        "φ<sub>eq</sub>(x) is a linear baseline from E_an to E_cat (Nernst potentials). "
        "The difference η(x) captures ohmic + diffusion losses in the electrolyte only — "
        "electrode kinetic losses are accounted for separately via η_BV = 0.35V.", body_style))
    story.append(PageBreak())

    # ── SECTION 7: CAPACITY BALANCE ───────────────────────────────────────
    section("7. Capacity Balance: Li vs H Contributions")
    story.append(Paragraph(
        "Because both Li<super>+</super> intercalation and H<super>+</super>/H2 reactions "
        "contribute to total charge, this section tracks each independently. "
        "In this model the two are symmetric (both react at i_app), so Li = H; "
        "future versions will decouple them.", body_style))
    _make_capacity_breakdown(cycle_data, tmp_dir)
    story.append(img(os.path.join(tmp_dir,"capacity_breakdown.png"), width=6.5*inch))

    # ── BUILD PDF ─────────────────────────────────────────────────────────
    doc = SimpleDocTemplate(
        report_path,
        pagesize=letter,
        rightMargin=0.6*inch, leftMargin=0.6*inch,
        topMargin=0.7*inch,   bottomMargin=0.7*inch,
    )
    doc.build(story)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"  PDF report -> {report_path}")


# ── helpers for report ────────────────────────────────────────────────────────

def _find_vq(output_dir, mode):
    """Return filename of V-Q plot in output_dir."""
    for fn in os.listdir(output_dir):
        if fn.startswith("VQ_") and mode in fn and fn.endswith(".png"):
            return fn
    return ""

def _make_cycling_plot(cycle_data, tmp_dir, i_app, x_max):
    cycs    = [d["cycle"]          for d in cycle_data]
    q_chg   = [d["charge_mAh"]    for d in cycle_data]
    q_dis   = [d["discharge_mAh"] for d in cycle_data]
    CE_list = [d["coulombic_eff"]  for d in cycle_data]

    fig, axes = plt.subplots(2,1,figsize=(9,7),sharex=True)
    axes[0].plot(cycs,q_chg,"o-",lw=2.5,color="steelblue",label="Charge (total)")
    axes[0].plot(cycs,q_dis,"s-",lw=2.5,color="orange",label="Discharge (total)")
    for c,q in zip(cycs,q_chg): axes[0].annotate(f"{q:.4f}",(c,q),textcoords="offset points",xytext=(0,6),ha="center",fontsize=7)
    for c,q in zip(cycs,q_dis): axes[0].annotate(f"{q:.4f}",(c,q),textcoords="offset points",xytext=(0,-12),ha="center",fontsize=7)
    axes[0].set_ylabel("Capacity (mAh/cm^2)"); axes[0].legend(); axes[0].grid(True,alpha=0.3)
    axes[0].set_title(f"EN_57 Cycling  |  i={i_app} A/m^2  x_max={x_max}")

    axes[1].plot(cycs,CE_list,"D-",lw=2,color="green",label="Coulombic efficiency")
    axes[1].axhline(100,ls="--",color="k",lw=1,alpha=0.5)
    for c,ce in zip(cycs,CE_list):
        axes[1].annotate(f"{ce:.1f}%",(c,ce),textcoords="offset points",xytext=(0,8),ha="center",fontsize=9)
    axes[1].set_xlabel("Cycle number"); axes[1].set_ylabel("CE (%)"); axes[1].set_ylim(0,115)
    axes[1].set_xticks(cycs); axes[1].legend(); axes[1].grid(True,alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(tmp_dir,"cycling_overview.png"),dpi=150); plt.close(fig)

def _make_soc_overlay(all_results, tmp_dir):
    fig, axes = plt.subplots(2,1,figsize=(10,7),sharex=False)
    colors_chg = plt.cm.Blues(np.linspace(0.4,0.9,len(all_results)))
    colors_dis = plt.cm.Oranges(np.linspace(0.4,0.9,len(all_results)))
    offset = 0.0
    for idx,(cr,dr) in enumerate(all_results):
        t_c = [tt+offset for tt in cr["times"]]
        offset_d = offset+cr["t_end"]
        t_d = [tt+offset_d for tt in dr["times"]]
        axes[0].plot(t_c, cr["SOC_Li_hist"], color=colors_chg[idx], lw=1.5, label=f"C{idx+1} chg")
        axes[0].plot(t_d, dr["SOC_Li_hist"], color=colors_dis[idx], lw=1.5, ls="--", label=f"C{idx+1} dis")
        axes[1].plot(t_c, cr["SOC_H2_hist"], color=colors_chg[idx], lw=1.5, label=f"C{idx+1} chg")
        axes[1].plot(t_d, dr["SOC_H2_hist"], color=colors_dis[idx], lw=1.5, ls="--", label=f"C{idx+1} dis")
        offset += cr["t_end"]+dr["t_end"]
    axes[0].set_ylabel("SOC_Li (%)"); axes[0].legend(fontsize=7,ncol=4); axes[0].grid(True,alpha=0.3)
    axes[0].set_title("Lithium SOC across all cycles")
    axes[1].set_ylabel("SOC_H2 (%)"); axes[1].legend(fontsize=7,ncol=4); axes[1].grid(True,alpha=0.3)
    axes[1].set_title("Hydrogen SOC across all cycles")
    axes[1].set_xlabel("Cumulative simulation time (s)")
    fig.tight_layout(); fig.savefig(os.path.join(tmp_dir,"soc_overlay.png"),dpi=150); plt.close(fig)

def _make_face_overlay(all_results, tmp_dir):
    fig, axes = plt.subplots(2,1,figsize=(10,7))
    colors_chg = plt.cm.Blues(np.linspace(0.4,0.9,len(all_results)))
    colors_dis = plt.cm.Oranges(np.linspace(0.4,0.9,len(all_results)))
    for idx,(cr,dr) in enumerate(all_results):
        axes[0].plot(cr["times"],[c*1000 for c in cr["cH_left_hist"]],
                     color=colors_chg[idx],lw=1.5,label=f"C{idx+1} chg")
        axes[0].plot(dr["times"],[c*1000 for c in dr["cH_left_hist"]],
                     color=colors_dis[idx],lw=1.5,ls="--",label=f"C{idx+1} dis")
        axes[1].plot(cr["times"],[c*1000 for c in cr["cLi_right_hist"]],
                     color=colors_chg[idx],lw=1.5,label=f"C{idx+1} chg")
        axes[1].plot(dr["times"],[c*1000 for c in dr["cLi_right_hist"]],
                     color=colors_dis[idx],lw=1.5,ls="--",label=f"C{idx+1} dis")
    axes[0].set_ylabel("cH+ at anode (mM)"); axes[0].legend(fontsize=7,ncol=4)
    axes[0].grid(True,alpha=0.3); axes[0].set_title("H+ concentration at anode face (x=0)")
    axes[1].set_ylabel("cLi+ at cathode (mM)"); axes[1].legend(fontsize=7,ncol=4)
    axes[1].grid(True,alpha=0.3); axes[1].set_title("Li+ concentration at cathode face (x=L)")
    axes[1].set_xlabel("Time in half-cycle (s)")
    fig.tight_layout(); fig.savefig(os.path.join(tmp_dir,"face_overlay.png"),dpi=150); plt.close(fig)

def _make_snapshot_grid(snapshots, tmp_dir, tag, mode):
    """
    Two-row grid per snapshot: top=concentrations, bottom=eta(x).
    v55: eta panels share a common y-axis across all snapshots in the
    same half-cycle, so temporal evolution is directly comparable.
    phi(x) is now in actual volts (V vs Li/Li+).
    """
    if not snapshots: return None
    n = len(snapshots)
    cols = min(n, 3)

    # pre-compute shared eta y-axis range across all snapshots
    eta_all = []
    for snap in snapshots[:cols]:
        if "eta" in snap:
            eta_all.extend((snap["eta"] * 1000).tolist())
    if eta_all:
        eta_min = min(eta_all) * 1.15
        eta_max = max(eta_all) * 1.15
        # ensure zero is visible
        eta_min = min(eta_min, -10)
        eta_max = max(eta_max,  10)
    else:
        eta_min, eta_max = -300, 200

    fig = plt.figure(figsize=(5*cols, 7))
    import matplotlib.gridspec as gridspec
    outer = gridspec.GridSpec(2, 1, figure=fig, hspace=0.45,
                              height_ratios=[1, 0.6])
    gs_top = gridspec.GridSpecFromSubplotSpec(1, cols, subplot_spec=outer[0], wspace=0.4)
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, cols, subplot_spec=outer[1], wspace=0.4)

    for i, snap in enumerate(snapshots[:cols]):
        # ── concentration panel ──
        ax = fig.add_subplot(gs_top[i])
        ax.plot(x_um, snap["cH"]/1000,   lw=1.2, label="H+")
        ax.plot(x_um, snap["cLi"]/1000,  lw=1.2, label="Li+")
        ax.plot(x_um, snap["cBF4"]/1000, lw=0.9, label="BF4-")
        ax.plot(x_um, snap["cSO4"]/1000, lw=0.9, label="SO4^2-")
        ax.plot(x_um, snap["cH2"]/1000,  lw=0.9, label="H2")
        ax.axvline(L_A*1e6,         ls=":", lw=0.8, color="k")
        ax.axvline((L_A+L_B)*1e6,   ls=":", lw=0.8, color="k")
        ax.set_title(f"t={snap['t']:.1f}s  SOC_Li={snap['SOC_Li']:.1f}%", fontsize=8)
        ax.set_xlabel("x (um)", fontsize=7); ax.set_ylabel("c (M)", fontsize=7)
        ax.tick_params(labelsize=6)
        if i == 0: ax.legend(fontsize=5, ncol=2)

        # ── eta(x) panel — shared y-axis ──
        ax2 = fig.add_subplot(gs_bot[i])
        if "eta" in snap:
            eta = snap["eta"] * 1000   # mV
            phi = snap["phi"]          # now in actual V vs Li/Li+
            ax2.plot(x_um, eta, lw=1.5, color="crimson", label="η(x)")
            ax2.axhline(0, ls="--", lw=0.8, color="k", alpha=0.5)
            ax2.axvline(L_A*1e6,       ls=":", lw=0.8, color="k")
            ax2.axvline((L_A+L_B)*1e6, ls=":", lw=0.8, color="k")
            ax2.axvspan(0,             L_A*1e6,        alpha=0.06, color="steelblue")
            ax2.axvspan(L_A*1e6,       (L_A+L_B)*1e6, alpha=0.06, color="green")
            ax2.axvspan((L_A+L_B)*1e6, L*1e6,         alpha=0.06, color="orange")
            # shared y-axis (key fix)
            ax2.set_ylim(eta_min, eta_max)
            ax2.set_xlabel("x (um)", fontsize=7)
            ax2.set_ylabel("η (mV)", fontsize=7)
            ax2.tick_params(labelsize=6)
            # phi secondary annotation in title
            phi_an  = phi[0]
            phi_cat = phi[-1]
            valid = snap.get("eta_valid", True)
            valid_str = "" if valid else "  [LOW-i: η≈0, fallback]"
            ax2.set_title(f"φ(0)={phi_an:.3f}V  φ(L)={phi_cat:.3f}V{valid_str}",
                          fontsize=6, color="gray" if valid else "red")
            # region labels at bottom
            y_label = eta_min + (eta_max - eta_min) * 0.05
            ax2.text(L_A*1e6*0.5,          y_label, "SLM-H",  fontsize=5,
                     ha="center", color="steelblue")
            ax2.text((L_A+L_B/2)*1e6,      y_label, "SLM-B",  fontsize=5,
                     ha="center", color="green")
            ax2.text((L_A+L_B+L_C/2)*1e6, y_label, "SLM-Li", fontsize=5,
                     ha="center", color="darkorange")
        else:
            ax2.text(0.5, 0.5, "η not available", transform=ax2.transAxes,
                     ha="center", va="center", fontsize=8, color="gray")

    fig.suptitle(
        f"{mode.capitalize()} snapshots: concentration (top) & η(x) (bottom, shared scale)",
        fontsize=10)
    path = os.path.join(tmp_dir, f"snapshots_{tag}.png")
    fig.savefig(path, dpi=130, bbox_inches="tight"); plt.close(fig)
    return path

def _make_potential_overlay(all_results, tmp_dir):
    fig, axes = plt.subplots(2,1,figsize=(10,7))
    for idx,(cr,dr) in enumerate(all_results):
        lbl = f"C{idx+1}"
        if cr.get("Ecat_hist"):
            axes[0].plot(cr["times"],cr["Ecat_hist"],lw=1.5,label=f"{lbl} chg E_cat")
            axes[1].plot(cr["times"],cr["Ean_hist"], lw=1.5,label=f"{lbl} chg E_an")
        if dr.get("Ecat_hist"):
            axes[0].plot(dr["times"],dr["Ecat_hist"],lw=1.5,ls="--",label=f"{lbl} dis E_cat")
            axes[1].plot(dr["times"],dr["Ean_hist"], lw=1.5,ls="--",label=f"{lbl} dis E_an")
    axes[0].set_ylabel("E_cathode (V vs Li/Li+)"); axes[0].legend(fontsize=7,ncol=4)
    axes[0].grid(True,alpha=0.3); axes[0].set_title("Cathode Nernst potential")
    axes[1].set_ylabel("E_anode (V vs Li/Li+)"); axes[1].legend(fontsize=7,ncol=4)
    axes[1].grid(True,alpha=0.3); axes[1].set_title("Anode Nernst potential")
    axes[1].set_xlabel("Time in half-cycle (s)")
    fig.tight_layout(); fig.savefig(os.path.join(tmp_dir,"potential_overlay.png"),dpi=150); plt.close(fig)

def _make_eta_overlay(all_results, tmp_dir):
    """
    Plot η(x) from the LAST snapshot of each charge and discharge half-cycle.
    Shows how overpotential distribution evolves across cycles.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=False)
    colors_chg = plt.cm.Blues(np.linspace(0.4, 0.9, len(all_results)))
    colors_dis = plt.cm.Oranges(np.linspace(0.4, 0.9, len(all_results)))

    for idx, (cr, dr) in enumerate(all_results):
        lbl = f"Cycle {idx+1}"
        # last charge snapshot
        if cr["snapshots"] and "eta" in cr["snapshots"][-1]:
            last_snap = cr["snapshots"][-1]
            if last_snap.get("eta_valid", True):
                eta = last_snap["eta"] * 1000
                axes[0].plot(x_um, eta, color=colors_chg[idx], lw=1.8, label=lbl)
            else:
                axes[0].plot([], [], color=colors_chg[idx], lw=1.8,
                             label=f"{lbl} [invalid η]", ls=":")
        # last discharge snapshot
        if dr["snapshots"] and "eta" in dr["snapshots"][-1]:
            last_snap = dr["snapshots"][-1]
            if last_snap.get("eta_valid", True):
                eta = last_snap["eta"] * 1000
                axes[1].plot(x_um, eta, color=colors_dis[idx], lw=1.8, ls="--", label=f"{lbl} dis")
            else:
                axes[1].plot([], [], color=colors_dis[idx], lw=1.8, ls=":", label=f"{lbl} dis [invalid η]")
    for ax, title in zip(axes, ["Charge (end of half-cycle)", "Discharge (end of half-cycle)"]):
        ax.axhline(0, ls="--", lw=0.8, color="k", alpha=0.5)
        ax.axvline(L_A*1e6,       ls=":", lw=1, color="k")
        ax.axvline((L_A+L_B)*1e6, ls=":", lw=1, color="k")
        ax.axvspan(0,              L_A*1e6,        alpha=0.07, color="steelblue")
        ax.axvspan(L_A*1e6,       (L_A+L_B)*1e6,  alpha=0.07, color="green")
        ax.axvspan((L_A+L_B)*1e6,  L*1e6,          alpha=0.07, color="orange")
        ax.set_xlabel("x (um)"); ax.set_ylabel("η (mV)")
        ax.set_title(f"η(x) — {title}")
        ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
        ylo, yhi = ax.get_ylim()
        mid_y = ylo + (yhi-ylo)*0.05
        ax.text(L_A*1e6*0.5,           mid_y, "SLM-H",  ha="center", fontsize=7, color="steelblue")
        ax.text((L_A+L_B/2)*1e6,       mid_y, "SLM-B",  ha="center", fontsize=7, color="green")
        ax.text((L_A+L_B+L_C/2)*1e6,  mid_y, "SLM-Li", ha="center", fontsize=7, color="darkorange")

    fig.suptitle("Spatial overpotential distribution η(x) across cycles", fontsize=11)
    fig.tight_layout()
    path = os.path.join(tmp_dir, "eta_overlay.png")
    fig.savefig(path, dpi=150); plt.close(fig)
    return path


def _make_capacity_breakdown(cycle_data, tmp_dir):
    cycs   = [d["cycle"] for d in cycle_data]
    chg_Li = [d["charge_mAh_Li"]    for d in cycle_data]
    chg_H  = [d["charge_mAh_H"]     for d in cycle_data]
    dis_Li = [d["discharge_mAh_Li"] for d in cycle_data]
    dis_H  = [d["discharge_mAh_H"]  for d in cycle_data]
    x = np.arange(len(cycs)); w=0.35
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    axes[0].bar(x-w/2,chg_Li,w,label="Li contrib",color="steelblue")
    axes[0].bar(x+w/2,chg_H, w,label="H contrib", color="skyblue")
    axes[0].set_xticks(x); axes[0].set_xticklabels([f"C{c}" for c in cycs])
    axes[0].set_ylabel("Capacity (mAh/cm^2)"); axes[0].legend(); axes[0].set_title("Charge contributions")
    axes[0].grid(True,alpha=0.3,axis="y")
    axes[1].bar(x-w/2,dis_Li,w,label="Li contrib",color="orange")
    axes[1].bar(x+w/2,dis_H, w,label="H contrib", color="moccasin")
    axes[1].set_xticks(x); axes[1].set_xticklabels([f"C{c}" for c in cycs])
    axes[1].set_ylabel("Capacity (mAh/cm^2)"); axes[1].legend(); axes[1].set_title("Discharge contributions")
    axes[1].grid(True,alpha=0.3,axis="y")
    fig.tight_layout(); fig.savefig(os.path.join(tmp_dir,"capacity_breakdown.png"),dpi=150); plt.close(fig)


# =============================================================================
# TEXT REPORT GENERATOR
# =============================================================================
def generate_text_reports(cycle_data, all_results, output_dir,
                          verbose=True):
    """
    Generate two text report files:
    - EN_57_report_human.txt   : readable summary for humans
    - EN_57_report_machine.txt : dense structured data for programmatic use / LLM context
    verbose : if False, skip generating the files entirely
    """
    if not verbose:
        print("  Text reports skipped (verbose=False)")
        return

    import datetime
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")

    # ── HUMAN REPORT ──────────────────────────────────────────────────────
    human_path = os.path.join(output_dir, "EN_57_report_human.txt")
    with open(human_path, "w") as f:
        w = f.write

        w("=" * 72 + "\n")
        w("  SLMX CELL SIMULATION REPORT — EN_57\n")
        w(f"  Generated : {now}\n")
        w(f"  Cycles    : {len(cycle_data)}\n")
        w("=" * 72 + "\n\n")

        # Model parameters
        w("MODEL PARAMETERS\n")
        w("-" * 40 + "\n")
        w(f"  E0_CATHODE          : {E0_CATHODE} V vs Li/Li+  (MoS2 intercalation)\n")
        w(f"  E0_ANODE            : {E0_ANODE} V vs Li/Li+  (Pd/C H+/H2 in NH3)\n")
        w(f"  OCV nominal         : ~{E0_CATHODE - E0_ANODE:.3f} V\n")
        w(f"  V_cutoff_charge     : {V_CUTOFF_CHARGE} V\n")
        w(f"  V_cutoff_discharge  : {V_CUTOFF_DISCHARGE} V\n")
        w(f"  eta_BV (each elec.) : 0.35 V  (fixed Butler-Volmer approximation)\n")
        w(f"  SLM-H thickness     : {L_A*1e6:.0f} um  (H+ selective)\n")
        w(f"  SLM-B thickness     : {L_B*1e6:.0f} um  (buffer)\n")
        w(f"  SLM-Li thickness    : {L_C*1e6:.0f} um  (Li+ selective)\n")
        w(f"  Grid points (Nx)    : {Nx}\n")
        w(f"  Domain length       : {L*1e6:.0f} um\n")
        w("\n")

        # Diffusivities
        w("DIFFUSION COEFFICIENTS  [m^2/s]\n")
        w("-" * 40 + "\n")
        w(f"  {'Species':<10} {'SLM-H':>12} {'SLM-B':>12} {'SLM-Li':>12}\n")
        w(f"  {'H+':<10} {'2e-8':>12} {'5e-9':>12} {'3e-12':>12}\n")
        w(f"  {'Li+':<10} {'1e-11':>12} {'8e-9':>12} {'1.2e-8':>12}\n")
        w(f"  {'BF4-':<10} {'1e-15':>12} {'1e-9':>12} {'1e-15':>12}\n")
        w(f"  {'SO4^2-':<10} {'1e-15':>12} {'5e-10':>12} {'1e-15':>12}\n")
        w(f"  {'H2':<10} {'5e-9':>12} {'1e-13':>12} {'1e-15':>12}\n")
        w("\n")

        # Cycle summary table
        w("CYCLING SUMMARY\n")
        w("-" * 72 + "\n")
        hdr = (f"  {'Cyc':>4}  {'Q_chg':>10}  {'Q_dis':>10}  {'CE%':>7}  "
               f"{'t_chg(s)':>9}  {'t_dis(s)':>9}  Charge stop\n")
        w(hdr)
        w("  " + "-" * 68 + "\n")
        for d in cycle_data:
            w(f"  {d['cycle']:>4}  {d['charge_mAh']:>10.4f}  {d['discharge_mAh']:>10.4f}  "
              f"{d['coulombic_eff']:>6.1f}%  {d['charge_t']:>9.1f}  "
              f"{d['discharge_t']:>9.1f}  {d['charge_stop']}\n")
        w("\n")

        # Per-cycle detail
        w("PER-CYCLE DETAIL\n")
        w("-" * 72 + "\n")
        for idx, (d, (cr, dr)) in enumerate(zip(cycle_data, all_results)):
            cyc = d["cycle"]
            w(f"\nCYCLE {cyc}\n")
            w(f"  Charge   : {d['charge_mAh']:.5f} mAh/cm^2  "
              f"(Li={d['charge_mAh_Li']:.5f}  H={d['charge_mAh_H']:.5f})\n")
            w(f"  Discharge: {d['discharge_mAh']:.5f} mAh/cm^2  "
              f"(Li={d['discharge_mAh_Li']:.5f}  H={d['discharge_mAh_H']:.5f})\n")
            w(f"  CE       : {d['coulombic_eff']:.2f}%\n")
            w(f"  Duration : charge={d['charge_t']:.1f}s  discharge={d['discharge_t']:.1f}s\n")
            w(f"  Stop     : charge=[{d['charge_stop']}]  "
              f"discharge=[{d['discharge_stop']}]\n")
            w(f"  SOC_Li   : end-of-charge={d['SOC_Li_end_charge']:.2f}%  "
              f"end-of-discharge={d['SOC_Li_end_discharge']:.2f}%\n")

            # Voltage stats from histories
            if cr.get("V_hist"):
                vch = cr["V_hist"]
                w(f"  V_charge : min={min(vch):.3f}V  max={max(vch):.3f}V  "
                  f"mean={sum(vch)/len(vch):.3f}V\n")
            if dr.get("V_hist"):
                vdi = dr["V_hist"]
                w(f"  V_disch  : min={min(vdi):.3f}V  max={max(vdi):.3f}V  "
                  f"mean={sum(vdi)/len(vdi):.3f}V\n")

            # Face concentrations at end
            if cr.get("cH_left_hist"):
                w(f"  cH+(x=0) end-of-charge  : {cr['cH_left_hist'][-1]*1000:.2f} mM\n")
            if dr.get("cLi_right_hist"):
                w(f"  cLi+(x=L) end-of-disch  : {dr['cLi_right_hist'][-1]*1000:.2f} mM\n")

            # eta snapshots
            for snap in (cr.get("snapshots", []) + dr.get("snapshots", [])):
                if "eta" not in snap: continue
                eta = snap["eta"]
                mode_str = snap["mode"]
                w(f"  eta(x) snapshot  t={snap['t']:.1f}s [{mode_str}]  "
                  f"SOC_Li={snap['SOC_Li']:.1f}%\n")
                w(f"    SLM-H  (0-{L_A*1e6:.0f}um): "
                  f"min={eta[mask_A].min()*1000:.3f}mV  "
                  f"max={eta[mask_A].max()*1000:.3f}mV  "
                  f"mean={eta[mask_A].mean()*1000:.3f}mV\n")
                w(f"    SLM-B  ({L_A*1e6:.0f}-{(L_A+L_B)*1e6:.0f}um): "
                  f"min={eta[mask_B].min()*1000:.3f}mV  "
                  f"max={eta[mask_B].max()*1000:.3f}mV  "
                  f"mean={eta[mask_B].mean()*1000:.3f}mV\n")
                w(f"    SLM-Li ({(L_A+L_B)*1e6:.0f}-{L*1e6:.0f}um): "
                  f"min={eta[mask_C].min()*1000:.3f}mV  "
                  f"max={eta[mask_C].max()*1000:.3f}mV  "
                  f"mean={eta[mask_C].mean()*1000:.3f}mV\n")

        w("\n" + "=" * 72 + "\n")
        w("END OF HUMAN REPORT\n")

    print(f"  Human report  -> {human_path}")

    # ── MACHINE REPORT ────────────────────────────────────────────────────
    machine_path = os.path.join(output_dir, "EN_57_report_machine.txt")
    with open(machine_path, "w") as f:
        w = f.write

        w("# EN_57 MACHINE-READABLE SIMULATION REPORT\n")
        w("# phi_V column: electric potential in actual V vs Li/Li+ (v55 fix)\n")
        w("# eta_V column: electrolyte overpotential in V (multiply by 1000 for mV)\n")
        w("# eta interpretation: negative in SLM-H = H+ depletion overpotential\n")
        w("#   (actual phi < equilibrium phi_eq, transport resistance wasting voltage)\n")
        w(f"# generated={now}\n")
        w(f"# n_cycles={len(cycle_data)}\n")
        w(f"# E0_CATHODE={E0_CATHODE}|E0_ANODE={E0_ANODE}|"
          f"V_cut_chg={V_CUTOFF_CHARGE}|V_cut_dis={V_CUTOFF_DISCHARGE}\n")
        w(f"# L_A_um={L_A*1e6:.0f}|L_B_um={L_B*1e6:.0f}|"
          f"L_C_um={L_C*1e6:.0f}|Nx={Nx}\n")
        w(f"# D_H_A=2e-8|D_H_B=5e-9|D_H_C=3e-12 [m^2/s]\n")
        w(f"# D_Li_A=1e-11|D_Li_B=8e-9|D_Li_C=1.2e-8 [m^2/s]\n")
        w("\n")

        # Cycle summary CSV block
        w("## CYCLE_SUMMARY\n")
        w("cycle,charge_mAh,discharge_mAh,CE_pct,charge_t_s,discharge_t_s,"
          "charge_mAh_Li,charge_mAh_H,discharge_mAh_Li,discharge_mAh_H,"
          "SOC_Li_end_charge_pct,SOC_Li_end_discharge_pct,"
          "charge_stop,discharge_stop\n")
        for d in cycle_data:
            w(f"{d['cycle']},{d['charge_mAh']:.6f},{d['discharge_mAh']:.6f},"
              f"{d['coulombic_eff']:.4f},{d['charge_t']:.3f},{d['discharge_t']:.3f},"
              f"{d['charge_mAh_Li']:.6f},{d['charge_mAh_H']:.6f},"
              f"{d['discharge_mAh_Li']:.6f},{d['discharge_mAh_H']:.6f},"
              f"{d['SOC_Li_end_charge']:.4f},{d['SOC_Li_end_discharge']:.4f},"
              f"{d['charge_stop']},{d['discharge_stop']}\n")
        w("\n")

        # Per-cycle time series
        for idx, (d, (cr, dr)) in enumerate(zip(cycle_data, all_results)):
            cyc = d["cycle"]

            for half, res in [("charge", cr), ("discharge", dr)]:
                w(f"## TIMESERIES cycle={cyc} mode={half}\n")
                w("t_s,iH,iLi,SOC_Li_pct,SOC_H2_pct,"
                  "cH_left_mM,cLi_right_mM,V_V,OCV_V,Ecat_V,Ean_V\n")
                times  = res.get("times", [])
                iH_h   = res.get("iH_hist", [])
                iLi_h  = res.get("iLi_hist", [])
                SLi_h  = res.get("SOC_Li_hist", [])
                SH2_h  = res.get("SOC_H2_hist", [])
                cHL    = res.get("cH_left_hist", [])
                cLiR   = res.get("cLi_right_hist", [])
                V_h    = res.get("V_hist", [])
                OCV_h  = res.get("OCV_hist", [])
                Ecat_h = res.get("Ecat_hist", [])
                Ean_h  = res.get("Ean_hist", [])
                n = len(times)
                for i in range(n):
                    ecat = Ecat_h[i] if i < len(Ecat_h) else float("nan")
                    ean  = Ean_h[i]  if i < len(Ean_h)  else float("nan")
                    w(f"{times[i]:.3f},{iH_h[i]:.5f},{iLi_h[i]:.5f},"
                      f"{SLi_h[i]:.4f},{SH2_h[i]:.4f},"
                      f"{cHL[i]*1000:.4f},{cLiR[i]*1000:.4f},"
                      f"{V_h[i]:.5f},{OCV_h[i]:.5f},{ecat:.5f},{ean:.5f}\n")
                w("\n")

            # Snapshots with full spatial profiles
            for half, res in [("charge", cr), ("discharge", dr)]:
                for snap in res.get("snapshots", []):
                    w(f"## SNAPSHOT cycle={cyc} mode={half} "
                      f"t={snap['t']:.2f} SOC_Li={snap['SOC_Li']:.3f} "
                      f"SOC_H2={snap['SOC_H2']:.3f}\n")
                    w("x_um,cH_M,cLi_M,cBF4_M,cSO4_M,cH2_M")
                    if "eta" in snap: w(",eta_V,phi_V,eta_valid")
                    w("\n")
                    for i in range(Nx):
                        line = (f"{x_um[i]:.3f},"
                                f"{snap['cH'][i]/1000:.6f},"
                                f"{snap['cLi'][i]/1000:.6f},"
                                f"{snap['cBF4'][i]/1000:.6f},"
                                f"{snap['cSO4'][i]/1000:.6f},"
                                f"{snap['cH2'][i]/1000:.6f}")
                        if "eta" in snap:
                            line += (f",{snap['eta'][i]:.8f}"
                                     f",{snap['phi'][i]:.8f}"
                                     f",{'1' if snap.get('eta_valid', True) else '0'}")
                        w(line + "\n")
                    w("\n")

        w("# END\n")

    print(f"  Machine report -> {machine_path}")


# =============================================================================
# STANDALONE ENTRY POINT
# =============================================================================
if __name__ == "__main__":
    result = run_simulation(
        mode="discharge", i_app=1.0, x_max=0.001, SOC_Li_init=0.05,
        max_sim_time=2000.0, output_dir=None, load_file=None,
        save_frames=True, verbose=True, cycle_label="standalone",
    )
    if result["gif_frames"]:
        gif_path = os.path.join(result["output_dir"],"animation_discharge.gif")
        imageio.mimsave(gif_path,result["gif_frames"],duration=0.4)
        print(f"Animation -> {gif_path}")
