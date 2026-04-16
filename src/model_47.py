# model_47.py
# Refactored model_46 — all physics wrapped in run_simulation().
# Can be used standalone (run directly) or imported by cycle_runner.py.
#
# Usage as standalone:
#   python model_47.py
#
# Usage from cycle_runner:
#   from model_47 import run_simulation
#   result = run_simulation(mode="charge", output_dir="cycle_0_charge")

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.linalg import solve_banded
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")   # non-interactive backend (safe for loops)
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
# GEOMETRY & DIFFUSIVITIES (module-level constants, shared across all calls)
# =============================================================================
L_A = 70e-6;  L_B = 20e-6;  L_C = 20e-6
L   = L_A + L_B + L_C
Nx  = 110
x   = np.linspace(0.0, L, Nx)
dx  = x[1] - x[0]
x_um = x * 1e6

mask_A = x <= L_A + 1e-15
mask_B = (x > L_A) & (x <= L_A + L_B + 1e-15)
mask_C = x > (L_A + L_B)

zH = +1;  zLi = +1;  zBF4 = -1;  zSO4 = -2

def _hm(a, b):
    a = np.maximum(a, 1e-30); b = np.maximum(b, 1e-30)
    return 2*a*b/(a+b)

def _build_diffusivities():
    DH_n=np.zeros(Nx); DLi_n=np.zeros(Nx); DBF4_n=np.zeros(Nx)
    DSO4_n=np.zeros(Nx); DH2_n=np.zeros(Nx)
    DH_n[mask_A]=2e-8;  DLi_n[mask_A]=1e-11; DBF4_n[mask_A]=1e-15
    DSO4_n[mask_A]=1e-15; DH2_n[mask_A]=5e-9
    DH_n[mask_B]=5e-9;  DLi_n[mask_B]=8e-9;  DBF4_n[mask_B]=1e-9
    DSO4_n[mask_B]=5e-10; DH2_n[mask_B]=1e-13
    DH_n[mask_C]=3e-12; DLi_n[mask_C]=1.2e-8; DBF4_n[mask_C]=1e-15
    DSO4_n[mask_C]=1e-15; DH2_n[mask_C]=1e-15
    return (_hm(DH_n[:-1],DH_n[1:]),   _hm(DLi_n[:-1],DLi_n[1:]),
            _hm(DBF4_n[:-1],DBF4_n[1:]),_hm(DSO4_n[:-1],DSO4_n[1:]),
            _hm(DH2_n[:-1],DH2_n[1:]))

DH_f, DLi_f, DBF4_f, DSO4_f, DH2_f = _build_diffusivities()

cfix_H  = np.zeros(Nx); cfix_H[mask_A]  = 25.0    # mol/m^3
cfix_Li = np.zeros(Nx); cfix_Li[mask_C] = 30.0    # mol/m^3

# =============================================================================
# STATE I/O
# =============================================================================
def save_end_state(directory, cH, cLi, cBF4, cSO4, cH2,
                   Q_Li_remain, Q_H2_stored, t_end):
    path = os.path.join(directory, "end_state")
    np.savez(path, cH=cH, cLi=cLi, cBF4=cBF4, cSO4=cSO4, cH2=cH2)
    with open(path + "_meta.json", "w") as f:
        json.dump(dict(Q_Li_remain=float(Q_Li_remain),
                       Q_H2_stored=float(Q_H2_stored),
                       t_end=float(t_end), Nx=Nx, L=float(L)), f, indent=2)
    print(f"  End state saved → {path}.npz")

def load_end_state(path):
    """path = directory containing end_state.npz, or full prefix without extension."""
    if os.path.isdir(path):
        path = os.path.join(path, "end_state")
    data = np.load(path + ".npz")
    with open(path + "_meta.json") as f:
        meta = json.load(f)
    print(f"  Loaded state from {path}  (t_end={meta['t_end']:.1f}s)")
    return (data["cH"], data["cLi"], data["cBF4"], data["cSO4"], data["cH2"],
            meta["Q_Li_remain"], meta["Q_H2_stored"])

# =============================================================================
# MAIN SIMULATION FUNCTION
# =============================================================================
def run_simulation(
    mode           = "charge",     # "charge" or "discharge"
    i_app          = 1.0,          # A/m^2
    x_max          = 0.001,        # max Li stoichiometry in LixMoS2
    SOC_Li_init    = 1.0,          # starting solid Li fraction (ignored if load_file set)
    max_sim_time   = 2000.0,       # simulation seconds
    output_dir     = None,         # auto-named if None
    load_file      = None,         # path to end_state dir/prefix to load IC from
    save_frames    = True,         # generate GIF animation
    verbose        = True,         # print progress table
):
    """
    Run one charge or discharge half-cycle.

    Returns a dict with:
        mode, t_end, mAh_Li, mAh_H, coulombic_efficiency (vs load_file capacity),
        SOC_Li_final, SOC_H2_final, output_dir,
        times, iH_hist, iLi_hist, SOC_Li_hist, SOC_H2_hist,
        cH_left_hist, cLi_right_hist
    """
    # ── Output directory ───────────────────────────────────────────────────
    if output_dir is None:
        output_dir = f"EN_47_{mode}"
    frames_dir = os.path.join(output_dir, "frames")
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(frames_dir, exist_ok=True)

    # ── Solid capacities ──────────────────────────────────────────────────
    M_MoS2    = 0.160           # kg/mol
    loading   = 0.16            # kg/m^2
    Q_Li_max  = loading / M_MoS2 * x_max
    Q_H2_max  = Q_Li_max / 2   # stoichiometric match

    # ── BV parameters ─────────────────────────────────────────────────────
    i0_H=0.5; alpha_H=0.5; eta_H_mag=0.35
    i0_Li=0.5; alpha_Li=0.5; eta_Li_mag=0.35
    m_H_ox=0.5; m_H_red=0.5; m_Li_ox=0.5; m_Li_red=0.5
    c_ref=1000.0; c_ref_H2=1000.0

    # ── Numerical parameters ──────────────────────────────────────────────
    c_floor       = 1.0
    c_cap         = 2.0e4
    cH2_cap       = 100.0
    flux_clip     = 500.0
    dphi_hard_max = 150.0
    def M(c): return 1000.0 * c

    # ── Initial conditions ─────────────────────────────────────────────────
    if load_file is not None:
        cH0,cLi0,cBF40,cSO40,cH20,Q_Li_remain,Q_H2_stored = load_end_state(load_file)
        cH0=np.clip(cH0,c_floor,c_cap); cLi0=np.clip(cLi0,c_floor,c_cap)
        cBF40=np.clip(cBF40,c_floor,c_cap); cSO40=np.clip(cSO40,c_floor,c_cap)
        cH20=np.clip(cH20,c_floor,cH2_cap)
    else:
        SOC_H2_init = 0.0 if mode=="charge" else 1.0
        Q_Li_remain = SOC_Li_init * Q_Li_max
        Q_H2_stored = SOC_H2_init * Q_H2_max

        _Li_elec_frac = 1.0 - SOC_Li_init
        _cLi_B = 1e-4 + _Li_elec_frac*(0.060987-1e-4)
        _cLi_C_Donnan = 0.030
        _cH_A_Donnan  = 0.015

        cH0=np.full(Nx,c_floor); cLi0=np.full(Nx,c_floor)
        cBF40=np.full(Nx,c_floor); cSO40=np.full(Nx,c_floor); cH20=np.full(Nx,c_floor)

        cH0[mask_A]=M(_cH_A_Donnan); cLi0[mask_A]=M(1e-4)
        cBF40[mask_A]=M(1e-5); cSO40[mask_A]=M(1e-5); cH20[mask_A]=M(1e-5)

        cH0[mask_B]=M(0.049118); cLi0[mask_B]=M(_cLi_B)
        cBF40[mask_B]=M(0.018343); cSO40[mask_B]=M(0.045881); cH20[mask_B]=M(1e-6)

        cH0[mask_C]=M(1e-4); cLi0[mask_C]=M(_cLi_C_Donnan)
        cBF40[mask_C]=M(1e-5); cSO40[mask_C]=M(1e-5); cH20[mask_C]=M(1e-8)

        if mode=="discharge":
            cH20[x <= L_A*0.20] = M(0.050)

        for arr in [cH0,cLi0,cBF40,cSO40,cH20]:
            arr[:]=gaussian_filter1d(arr,sigma=2); arr[:]=np.maximum(arr,c_floor)

    # ── Physics helpers ────────────────────────────────────────────────────
    def bv_raw(i0, eta, alpha, a_ox, a_red):
        beta=F/(R*T)
        return i0*(a_ox*np.exp(np.clip(alpha*beta*eta,-50,50))
                  -a_red*np.exp(np.clip(-(1-alpha)*beta*eta,-50,50)))

    def get_currents(cH_l, cH2_l, cLi_r, Q_Li_rem, Q_H2_stor):
        cH_l=max(float(cH_l),c_floor); cLi_r=max(float(cLi_r),c_floor)
        x_Li_frac=np.clip(Q_Li_rem/Q_Li_max,0,1)
        H2_frac  =np.clip(Q_H2_stor/Q_H2_max,0,1)
        a_Li_red=max(x_Li_frac,1e-8)**m_Li_red
        a_Li_ox =max(1-x_Li_frac,1e-8)**m_Li_ox
        a_H2_ox =max(H2_frac,1e-8)**m_H_ox
        a_H_red =max(cH_l/c_ref,1e-8)**m_H_red
        if mode=="charge":
            i_H =bv_raw(i0_H, -eta_H_mag, alpha_H, a_ox=a_H2_ox,a_red=a_H_red)
            iH  =min(i_app,max(0.0,-i_H));
            if cH_l<=3*c_floor: iH=0.0
            i_Li=bv_raw(i0_Li,+eta_Li_mag,alpha_Li,a_ox=a_Li_red,a_red=a_Li_ox)
            iLi =min(i_app,max(0.0,i_Li))
            if x_Li_frac<=1e-4: iLi=0.0
            i_cell=-(iH+iLi)/2
            JH_l=- iH/F;  JLi_r=-iLi/F;  JH2_l=+iH/(2*F)
        else:
            i_H =bv_raw(i0_H, +eta_H_mag, alpha_H, a_ox=a_H2_ox,a_red=a_H_red)
            iH  =min(i_app,max(0.0,i_H))
            if H2_frac<=1e-4: iH=0.0
            i_Li=bv_raw(i0_Li,-eta_Li_mag,alpha_Li,a_ox=a_Li_red,a_red=a_Li_ox)
            iLi =min(i_app,max(0.0,-i_Li))
            if cLi_r<=3*c_floor: iLi=0.0
            i_cell=+(iH+iLi)/2
            JH_l=+iH/F;  JLi_r=+iLi/F;  JH2_l=-iH/(2*F)
        return iH,iLi,i_cell,JH_l,JLi_r,JH2_l

    def compute_dphi(cH,cLi,cBF4,cSO4,i_cell):
        cHf  =np.maximum(0.5*(cH[:-1] +cH[1:]), c_floor)
        cLif =np.maximum(0.5*(cLi[:-1]+cLi[1:]),c_floor)
        cBF4f=np.maximum(0.5*(cBF4[:-1]+cBF4[1:]),c_floor)
        cSO4f=np.maximum(0.5*(cSO4[:-1]+cSO4[1:]),c_floor)
        num=(i_cell/F
             +zH*DH_f*(cH[1:]-cH[:-1])/dx+zLi*DLi_f*(cLi[1:]-cLi[:-1])/dx
             +zBF4*DBF4_f*(cBF4[1:]-cBF4[:-1])/dx+zSO4*DSO4_f*(cSO4[1:]-cSO4[:-1])/dx)
        den=np.maximum(DH_f*cHf+DLi_f*cLif+DBF4_f*cBF4f+4*DSO4_f*cSO4f,1e-30)
        raw=-VT*num/den
        return np.nan_to_num(dphi_hard_max*np.tanh(raw/dphi_hard_max),nan=0.0)

    def imex_step(c_old,D_f,z,dphi_f,dt,JL_bc,JR_bc):
        c=np.clip(c_old,c_floor,c_cap)
        v_f=-(z*D_f*F/R/T)*dphi_f
        c_up=np.where(v_f>=0,c[:-1],c[1:])
        J_m=np.clip(v_f*c_up,-flux_clip,flux_clip)
        S=np.zeros(Nx)
        S[0]=-(J_m[0])/dx; S[1:-1]=-(J_m[1:]-J_m[:-1])/dx; S[-1]=(J_m[-1])/dx
        r=dt/(2*dx**2)
        DL=np.empty(Nx); DL[0]=D_f[0]; DL[1:-1]=D_f[:-1]+D_f[1:]; DL[-1]=D_f[-1]
        ab=np.zeros((3,Nx)); ab[1,:]=1+r*DL; ab[0,1:]=-r*D_f; ab[2,:-1]=-r*D_f
        rhs=c.copy()
        rhs[0]  +=r*D_f[0]*(c[1]-c[0])
        rhs[1:-1]+=r*(D_f[:-1]*(c[:-2]-c[1:-1])-D_f[1:]*(c[1:-1]-c[2:]))
        rhs[-1] +=r*D_f[-1]*(c[-2]-c[-1])
        rhs+=dt*S; rhs[0]+=dt*JL_bc/dx; rhs[-1]-=dt*JR_bc/dx
        return np.clip(solve_banded((1,1),ab,rhs),c_floor,c_cap)

    def imex_neutral(c_old,D_f,dt,JL_bc,JR_bc):
        c=np.clip(c_old,c_floor,cH2_cap)
        r=dt/(2*dx**2)
        DL=np.empty(Nx); DL[0]=D_f[0]; DL[1:-1]=D_f[:-1]+D_f[1:]; DL[-1]=D_f[-1]
        ab=np.zeros((3,Nx)); ab[1,:]=1+r*DL; ab[0,1:]=-r*D_f; ab[2,:-1]=-r*D_f
        rhs=c.copy()
        rhs[0]  +=r*D_f[0]*(c[1]-c[0])
        rhs[1:-1]+=r*(D_f[:-1]*(c[:-2]-c[1:-1])-D_f[1:]*(c[1:-1]-c[2:]))
        rhs[-1] +=r*D_f[-1]*(c[-2]-c[-1])
        rhs[0]+=dt*JL_bc/dx; rhs[-1]-=dt*JR_bc/dx
        return np.clip(solve_banded((1,1),ab,rhs),c_floor,cH2_cap)

    def face2node(dphi_f):
        d=np.zeros(Nx); d[0]=dphi_f[0]
        d[1:-1]=0.5*(dphi_f[:-1]+dphi_f[1:]); d[-1]=dphi_f[-1]
        return d

    # ── Timestep ───────────────────────────────────────────────────────────
    v_max  = np.max(DH_f)*F/(R*T)*dphi_hard_max
    dt_cfl = 0.45*dx/max(v_max,1e-20)
    dt     = max(min(dt_cfl,0.05),1e-5)

    # ── Cutoff thresholds ──────────────────────────────────────────────────
    c_floor_H_anode  = 5.0   # mol/m^3
    c_floor_Li_cath  = 5.0   # mol/m^3

    # ── Run ───────────────────────────────────────────────────────────────
    save_every = max(1, int(0.5/dt))
    cH=cH0.copy(); cLi=cLi0.copy(); cBF4=cBF40.copy()
    cSO4=cSO40.copy(); cH2=cH20.copy()

    saved_states=[]; saved_times=[]
    times=[]; iH_hist=[]; iLi_hist=[]
    SOC_Li_hist=[]; SOC_H2_hist=[]
    cH_left_hist=[]; cLi_right_hist=[]
    mol_H=0.0; mol_Li=0.0; step=0; t=0.0
    wall_start=time.time()
    cathode_printed=False

    if verbose:
        hdr=(f"  {'t(s)':>7}  {'iH':>7}  {'iLi':>7}  {'SOC_Li%':>9}  {'SOC_H2%':>9}  "
             f"{'cH_L(mM)':>10}  {'cLi_R(mM)':>11}  {'wall':>6}")
        print(hdr); print("  "+"-"*(len(hdr)-2))

    stop_reason = "max_sim_time reached"

    while t < max_sim_time:
        iH,iLi,i_cell,JH_l,JLi_r,JH2_l = get_currents(
            cH[0],cH2[0],cLi[-1],Q_Li_remain,Q_H2_stored)
        dphi=compute_dphi(cH,cLi,cBF4,cSO4,i_cell)
        cH  =imex_step(cH,  DH_f,  zH,  dphi,dt,JH_l, 0.0  )
        cLi =imex_step(cLi, DLi_f, zLi, dphi,dt,0.0,  JLi_r)
        cBF4=imex_step(cBF4,DBF4_f,zBF4,dphi,dt,0.0,  0.0  )
        cSO4=imex_step(cSO4,DSO4_f,zSO4,dphi,dt,0.0,  0.0  )
        cH2 =imex_neutral(cH2,DH2_f,dt,JH2_l,0.0)

        if mode=="charge":
            Q_Li_remain-=iLi*dt/F; Q_H2_stored+=iH*dt/(2*F)
        else:
            Q_Li_remain+=iLi*dt/F; Q_H2_stored-=iH*dt/(2*F)
        Q_Li_remain=np.clip(Q_Li_remain,0,Q_Li_max)
        Q_H2_stored=np.clip(Q_H2_stored,0,Q_H2_max)

        t+=dt; step+=1; mol_H+=iH*dt/F; mol_Li+=iLi*dt/F

        if step%save_every==0 or t>=max_sim_time:
            SOC_Li=Q_Li_remain/Q_Li_max*100
            SOC_H2=Q_H2_stored/Q_H2_max*100
            saved_states.append(np.hstack([cH,cLi,cBF4,cSO4,cH2,
                                            [Q_Li_remain],[Q_H2_stored]]))
            saved_times.append(t)
            times.append(t); iH_hist.append(iH); iLi_hist.append(iLi)
            SOC_Li_hist.append(SOC_Li); SOC_H2_hist.append(SOC_H2)
            cH_left_hist.append(cH[0]/1000); cLi_right_hist.append(cLi[-1]/1000)
            if verbose:
                w=time.time()-wall_start
                print(f"  {t:7.1f}  {iH:7.4f}  {iLi:7.4f}  {SOC_Li:9.3f}  "
                      f"{SOC_H2:9.3f}  {cH[0]:10.3f}  {cLi[-1]:11.3f}  {w:5.0f}s")
            if np.isnan(cH).any():
                stop_reason="NaN detected"; break

        # Stop conditions
        if mode=="charge":
            if cH[0]<c_floor_H_anode and t>10:
                stop_reason=f"H+ at anode < {c_floor_H_anode} mol/m3"; break
            if Q_H2_stored>=0.999*Q_H2_max and t>10:
                stop_reason="H2 storage full"; break
            if Q_Li_remain/Q_Li_max<1e-4 and not cathode_printed:
                if verbose: print(f"  [INFO] Cathode solid depleted at t={t:.1f}s")
                cathode_printed=True
            if iH<0.001 and iLi<0.001 and t>50:
                stop_reason="both currents zero"; break
        else:
            if cLi[-1]<c_floor_Li_cath and t>10:
                stop_reason=f"Li+ at cathode < {c_floor_Li_cath} mol/m3"; break
            if Q_H2_stored<=0.001*Q_H2_max and t>10:
                stop_reason="H2 storage empty"; break
            if iH<0.001 and iLi<0.001 and t>50:
                stop_reason="both currents zero"; break

    # ── Save end state ─────────────────────────────────────────────────────
    save_end_state(output_dir,cH,cLi,cBF4,cSO4,cH2,Q_Li_remain,Q_H2_stored,t)

    # ── Results dict ──────────────────────────────────────────────────────
    mAh_Li = mol_Li*F/3600*10
    mAh_H  = mol_H *F/3600*10
    result = dict(
        mode=mode, t_end=t, stop_reason=stop_reason,
        mAh_Li=mAh_Li, mAh_H=mAh_H,
        SOC_Li_final=Q_Li_remain/Q_Li_max*100,
        SOC_H2_final=Q_H2_stored/Q_H2_max*100,
        output_dir=output_dir,
        times=times, iH_hist=iH_hist, iLi_hist=iLi_hist,
        SOC_Li_hist=SOC_Li_hist, SOC_H2_hist=SOC_H2_hist,
        cH_left_hist=cH_left_hist, cLi_right_hist=cLi_right_hist,
        saved_states=saved_states, saved_times=saved_times,
        Q_Li_max=Q_Li_max, Q_H2_max=Q_H2_max,
        cH_final=cH, cLi_final=cLi, cBF4_final=cBF4,
        cSO4_final=cSO4, cH2_final=cH2,
    )

    if verbose:
        print(f"\n  Stop: {stop_reason}")
        print(f"  Final SOC: Li={result['SOC_Li_final']:.2f}%  H2={result['SOC_H2_final']:.2f}%")
        print(f"  Capacity:  Li={mAh_Li:.4f} mAh/cm²   H={mAh_H:.4f} mAh/cm²")

    # ── Plots ─────────────────────────────────────────────────────────────
    _make_plots(result, output_dir)

    # ── Animation ─────────────────────────────────────────────────────────
    if save_frames and len(saved_states)>1:
        _make_animation(result, output_dir, frames_dir, mode, i_app)

    return result


# =============================================================================
# PLOTTING HELPERS
# =============================================================================
def _make_plots(r, output_dir):
    cH=r["cH_final"]; cLi=r["cLi_final"]; cBF4=r["cBF4_final"]
    cSO4=r["cSO4_final"]; cH2=r["cH2_final"]
    mode=r["mode"]; t=r["t_end"]
    Q_Li_max=r["Q_Li_max"]

    tag = f"{mode}_t{t:.0f}s"

    fig,ax=plt.subplots(figsize=(9,5))
    ax.plot(x_um,cH/1000,  lw=2,   label="H+")
    ax.plot(x_um,cLi/1000, lw=2,   label="Li+")
    ax.plot(x_um,cBF4/1000,lw=1.5, label="BF4-")
    ax.plot(x_um,cSO4/1000,lw=1.5, label="SO4²-")
    ax.plot(x_um,cH2/1000, lw=1.5, label="H2")
    ax.plot(x_um,cfix_H/1000, "--",lw=1,color="gray",       label="SO3_fix- (SLM-H)")
    ax.plot(x_um,cfix_Li/1000,"--",lw=1,color="saddlebrown",label="SO3_fix- (SLM-Li)")
    ax.axvline(L_A*1e6,ls=":",lw=1.5,color="k")
    ax.axvline((L_A+L_B)*1e6,ls=":",lw=1.5,color="k")
    ax.set_xlabel("x (μm)"); ax.set_ylabel("c (M)")
    ax.set_title(f"EN_47  t={t:.0f}s  {mode}  "
                 f"SOC_Li={r['SOC_Li_final']:.2f}%  SOC_H2={r['SOC_H2_final']:.2f}%")
    ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(os.path.join(output_dir,f"profiles_{tag}.png"),dpi=300); plt.close(fig)

    fig,axes=plt.subplots(2,1,figsize=(9,7),sharex=True)
    axes[0].plot(r["times"],r["iH_hist"], lw=2,label="i_H (anode)")
    axes[0].plot(r["times"],r["iLi_hist"],lw=2,label="i_Li (cathode)")
    axes[0].set_ylabel("Current (A/m²)"); axes[0].legend()
    axes[1].plot(r["times"],r["SOC_Li_hist"],lw=2,label="SOC_Li %")
    axes[1].plot(r["times"],r["SOC_H2_hist"],lw=2,label="SOC_H2 %")
    axes[1].set_xlabel("t (s)"); axes[1].set_ylabel("SOC (%)"); axes[1].legend()
    fig.suptitle(f"EN_47  {mode}"); fig.tight_layout()
    fig.savefig(os.path.join(output_dir,f"SOC_{tag}.png"),dpi=300); plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(12,4))
    axes[0].plot(r["times"],[c*1000 for c in r["cH_left_hist"]], lw=2,color="steelblue")
    axes[0].set_xlabel("t (s)"); axes[0].set_ylabel("cH at x=0 (mM)")
    axes[0].set_title("H+ at anode face")
    axes[1].plot(r["times"],[c*1000 for c in r["cLi_right_hist"]],lw=2,color="orange")
    axes[1].set_xlabel("t (s)"); axes[1].set_ylabel("cLi at x=L (mM)")
    axes[1].set_title("Li+ at cathode face")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir,f"face_conc_{tag}.png"),dpi=300); plt.close(fig)

    print(f"  Plots saved to {output_dir}/")


def _make_animation(r, output_dir, frames_dir, mode, i_app):
    saved_states=r["saved_states"]; saved_times=r["saved_times"]
    Q_Li_max=r["Q_Li_max"]; Q_H2_max=r["Q_H2_max"]

    ymax=0.0
    for s in saved_states:
        for blk in [0,1,2,3]:
            ymax=max(ymax,np.max(s[blk*Nx:(blk+1)*Nx])/1000)
    ymax=min(ymax*1.15,0.5)

    n_saved=len(saved_states)
    stride=max(1,n_saved//200)
    print(f"  Animation: {n_saved} states → stride {stride} → {n_saved//stride} frames")

    gif_frames=[]
    for k,(tk,s) in enumerate(zip(saved_times[::stride],saved_states[::stride])):
        ch=s[:Nx]/1000; cl=s[Nx:2*Nx]/1000; cb=s[2*Nx:3*Nx]/1000
        cs=s[3*Nx:4*Nx]/1000; ch2=s[4*Nx:5*Nx]/1000
        QLi=s[5*Nx]; QH2=s[5*Nx+1]
        SOCLi=QLi/Q_Li_max*100; SOCH2=QH2/Q_H2_max*100

        fig,axes=plt.subplots(1,2,figsize=(14,5))

        # Left: full domain
        ax=axes[0]
        ax.plot(x_um,ch, lw=1.5,label="H+")
        ax.plot(x_um,cl, lw=1.5,label="Li+")
        ax.plot(x_um,cb, lw=1,  label="BF4-")
        ax.plot(x_um,cs, lw=1,  label="SO4²-")
        ax.plot(x_um,ch2,lw=1,  label="H2")
        ax.plot(x_um,cfix_H/1000, "--",lw=0.8,color="gray")
        ax.plot(x_um,cfix_Li/1000,"--",lw=0.8,color="saddlebrown")
        ax.axvline(L_A*1e6,ls=":",lw=1,color="k")
        ax.axvline((L_A+L_B)*1e6,ls=":",lw=1,color="k")
        ax.set_xlim(0,L*1e6); ax.set_ylim(0,ymax)
        ax.set_xlabel("x (μm)"); ax.set_ylabel("c (M)")
        ax.set_title("Full domain"); ax.legend(fontsize=7)

        # Right: mode-specific zoom
        ax2=axes[1]
        if mode=="charge":
            msk=x_um<=L_A*1e6+2
            ax2.plot(x_um[msk],ch[msk], lw=2,color="steelblue",label="H+")
            ax2.plot(x_um[msk],ch2[msk],lw=2,color="purple",   label="H2")
            ax2.set_xlim(0,L_A*1e6+2)
            ax2.set_title("SLM-A (anode): H+ & H2")
        else:
            msk=x_um>=(L_A+L_B)*1e6-2
            ax2.plot(x_um[msk],ch[msk],lw=2,color="steelblue",label="H+")
            ax2.plot(x_um[msk],cl[msk],lw=2,color="orange",   label="Li+")
            ax2.set_xlim((L_A+L_B)*1e6-2,L*1e6)
            ax2.set_title("SLM-Li (cathode): H+ & Li+")
        ax2.set_xlabel("x (μm)"); ax2.set_ylabel("c (M)")
        ax2.legend(fontsize=9)

        fig.suptitle(f"EN_47  t={tk:.1f}s  {mode}  i={i_app}A/m²  "
                     f"SOC_Li={SOCLi:.2f}%  SOC_H2={SOCH2:.2f}%",fontsize=11)
        fig.tight_layout()
        fp=os.path.join(frames_dir,f"frame_{k:04d}.png")
        fig.savefig(fp,dpi=100); plt.close(fig)
        gif_frames.append(imageio.imread(fp))

    gif_path=os.path.join(output_dir,f"animation_{mode}.gif")
    imageio.mimsave(gif_path,gif_frames,duration=0.4)
    print(f"  Animation → {gif_path}")


# =============================================================================
# STANDALONE ENTRY POINT
# =============================================================================
if __name__ == "__main__":
    result = run_simulation(
        mode          = "charge",
        i_app         = 1.0,
        x_max         = 0.001,
        SOC_Li_init   = 1.0,
        max_sim_time  = 2000.0,
        output_dir    = "EN_47_charge",
        load_file     = None,
        save_frames   = True,
        verbose       = True,
    )