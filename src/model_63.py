# model_63.py
# Version 63 (2026-11-10). Parameters moved to the Planck Power V8 documents
# (SLMX Product Specification v8, Design Profile v8, Weight & Density v8;
# April 2026, "pre-data targets"). NOTE: Planck's current basis is V12 Rev 6,
# not yet received -- values below may be superseded.
#   - Geometry: SLM-H / SLM-B / SLM-Li = 11 / 20 / 11 um (was 70/20/20).
#     Nx = 85 (dx = 0.5 um).
#   - Electrolyte recipe per layer (RECIPE, mol/m^3), charge-balanced initial
#     state (fixes PENDING-P1): H_T = [anions] - [Li+].
#       SLM-H : (NH4)2SO4 1.5 M                  (LiBF4 in the PEO-GO gel: conc. unknown -> 0)
#       SLM-B : LiBF4 2 M + (NH4)2SO4 1.5 M      (LiMgCl3 0.5 M not modelled: no Mg2+/Cl- species)
#       SLM-Li: LiTFSI 1 M (PLACEHOLDER, conc. not given); TFSI- uses the anion slot "BF4"
#     NH3: 28 wt% (activation by 28% NH4OH dip, CDW-2026-03), rho 0.90 g/mL;
#     NH4+ from the ammonium sulfate is added on top of it (total ammonia).
#     No fixed charge (sPEEK eliminated in V8; PEO / PVDF-HFP gels).
#   - Capacity from the cathode loading (replaces x_max): 15 mg/cm2 x 260 mAh/g
#     = 3.9 mAh/cm2 -> Q_Li_max = 1.455 mol/m2 (x_max=None). x_max still accepted
#     for legacy runs.
#   - Electrode potentials / cutoffs from spec: E0_CATHODE 3.2 V (MoS2 3.2-3.8 V
#     vs Li), E0_ANODE -0.06 V; cutoffs = spec OCV range 2.0 / 3.2 V
#     (blade 72-108 V / 36 cells = 2.0-3.0 V per cell).
#   - ETA_MODE default "rct": eta = i * R_ct with spec R_ct = 15 mOhm cm2 (the
#     fixed 0.35 V/electrode is incompatible with a 2.0-3.2 V window). PENDING-P12.
#   - R_ohmic computed from the actual initial species (sigma = F^2/RT sum z^2 D c),
#     printed per layer next to the spec conductivities (fixes PENDING-P10).
#   - Transport: BLOCK_LI_SLMH default True (spec: Li+ rejection > 99%);
#     NH3 now ENTERS SLM-Li (D_NH3_SLMLI = 1e-10, placeholder); NH4+/OH-/H2O
#     still excluded there by low D (stand-in for the unknown barrier, P11).
#   - IMPLICIT DRIFT-DIFFUSION: migration moved into the implicit solve (central,
#     face-averaged drift consistent with dphi()): conservative, neutral, no CFL. The explicit
#     upwind + 150 V/m clamp of model_57-62 lost mass at spec concentrations
#     (junction fields of ~10^4 V/m between layers).
#   - ADAPTIVE TIME STEP: dt from 0.2% SOC per step, 2% of the
#     electrode-face inventory per step; growth <= 25%/step; DT_MAX = 2 s.
#     History saved every SAVE_DT_S = 5 s (was every 0.5 s by step count).
#   - NEW SOLVER (SOLVER="en"): coupled electroneutral Nernst-Planck step --
#     backward-Euler conservation of NH4+, OH-, Li+, A-, SO4^2- plus sum z c = 0
#     at every node, solved together with the potential by Newton (sparse).
#     Electrode reactions are sources; the current-carrying field comes out of
#     the solve. Reason: at molar concentrations the model_57-62 scheme (potential
#     from current conservation, frozen over the step) is not neutral -- Li+
#     reached 4 M against 1.5 M of anion in SLM-Li. Fixes PENDING-P1 fully.
#     SOLVER="legacy" keeps the old explicit-potential path (implicit drift).
#   - Blocking D = 1e-18 (D_BLOCK) for every excluded species: 1e-15 leaked
#     ~3 um into an 11 um layer over a 2 h run (sqrt(D t) rule).
#   - OH- concentration floor 1e-9 mol/m^3 (was c_floor = 1): at 3 M NH4+ the
#     equilibrium OH- is ~0.09 mol/m^3, so the old floor injected OH- every step
#     (hidden base source; destroyed NH4+, broke the proton balance).
#   - NEW stops (EN solver): NH4+ (proton) inventory in SLM-B exhausted (charge),
#     Li+ inventory in SLM-B exhausted (discharge) -- the dual-ion salt limits.
#   - NEW stop: electrolyte saturation (any ion > C_SAT = 5 M, PLACEHOLDER ~LiOH
#     solubility): with a dual-ion cell the salt inventory, not the cathode,
#     limits capacity -- this stop is where that shows up.
#   - Frames: concentration axis no longer clipped at 0.5 M.
#   - 63.3 FIXES (found reviewing the 6-cycle and load outputs):
#     * run_simulation default max_sim_time 2000 s -> 2e5 s (the load runner's
#       charge used the default and stopped at 1/3 of a full charge);
#     * "H2 storage empty" now at 0.1% of the H2 stored at the START of the
#       half-cycle (was 0.1% of the anode's total capacity = 0.0039 mAh/cm2,
#       i.e. 2.5% of the cycled capacity -> artificial cycle-1 CE of 97.6%);
#     * same for "cathode solid full": 0.1% of the room left in the cathode at the
#       start of the half-cycle (was 99.9% of total capacity -> same 0.0039 mAh/cm2);
#     * SLM-Li starts NH3-activated (NH3_IN_SLMLI): with NH3 allowed in, an empty
#       SLM-Li diluted the gel from 28 to 22 wt% within seconds;
#     * SOLVER="en": snapshots use the actual electrolyte potential from the EN
#       solve (phi(x) - phi(0)), so eta(x) is physical (closes P15 for "en").
#   - 63.1 FIX: reports crashed (IndexError: 85-node snapshots vs model_57's
#     110-node masks).
#   - 63.2: reports now come from report_63.py, which reads every parameter
#     from this module. The 63 series no longer imports model_57 (closes P14).
#     Only dependency: equilibrium_59.py.
#
# Pending-register status after model_63:
#   P1  FIXED (electroneutral solver + neutral ICs)
#   P3  E0 / cutoffs now from V8, but V8 is internally inconsistent: E0 OCV =
#       3.2-(-0.06) = 3.26 V > 3.2 V cutoff; "-0.06 V vs Li" for H+/H2 in an
#       alkaline aqueous electrolyte is questionable (question for Planck)
#   P4  capacity from cathode loading (x_max retired for spec runs)
#   P9  V8 geometry and salts in; V12 Rev 6 still pending; LiTFSI conc. and
#       LiBF4 in the SLM-H gel unknown; LiMgCl3 not modelled
#   P10 FIXED (R_ohmic from species). Model sigma is ~100-400x the V8 spec
#       sigma at spec concentrations and D -- see verbose output (P13)
#   P15 (61.1) eta(x) magnitude from the phi rescaling -- FIXED in 63.3 for SOLVER='en'
#   P16 blocking-by-low-D must satisfy sqrt(D t) << L (1e-18 for hour runs)
#   P17 dual-ion salt limit: charge ends when NH4+ in SLM-B is exhausted
#       (~0.16 mAh/cm2 vs 3.9 mAh/cm2 cathode)
#   P14 FIXED in 63.2 (report_63.py)
#   P18 Parylene-C (0.7 um, dense dielectric) under each SLM is NOT modelled;
#       as written it would block all ions
#
# ---- carried from model_62 ----
# Version 62 (2026-11-04). Changes over model_61 (61.1):
#   - D_NH4+ in SLM-Li lowered 3e-12 -> D_NH4_SLMLI = 1e-15 so NH4+ cannot
#     build up there (3e-12 fills a 20 um layer in ~L^2/D = 130 s). Blocking
#     criterion: sqrt(D*t_run) << L. Stand-in for the (unknown) physical
#     exclusion mechanism -- sulfonate exchangers normally PREFER NH4+ over
#     Li+ (PENDING-P11, question for Planck).
#   - NEW switch BLOCK_LI_SLMH (default False): D_Li+ in SLM-H 1e-11 -> 1e-15.
#     Test (3 cycles): removes the capacity fade (CE 87% -> ~100%); the fade
#     is Li+ diffusing into SLM-H and getting stranded there. Kept off by
#     default so this version isolates the NH4+ change. Call rebuild_D()
#     after changing D_NH4_SLMLI / BLOCK_LI_SLMH at runtime.
#   - NEW post_stop_time (s) or post_stop_frac (fraction of t_stop, min
#     POST_MIN_S) run_simulation args, default off: after the first
#     stop condition the run CONTINUES for post_stop_time with stop checks
#     off; t_end, capacity and energy are still reported AT the stop (t_stop).
#     Histories carry a 'post' flag; load plots draw the post-stop part dashed.
#   - Load mode: the circuit current is now capped by what the electrodes can
#     sustain (Li+ available at the cathode face per step, H2 left in storage),
#     and V = i*R_load. Before any limit the cap is inactive (results identical
#     to model_61); once a reactant runs out, i and V fall -- the polarisation
#     the fixed-eta model cannot show directly (PENDING-P12).
#   - Voltage cutoffs (4.5 V charge / 2.5 V discharge) are inherited from
#     model_57; not taken from any Planck document seen so far (PENDING-P3).
#   - Outputs -> EN_62_<mode>/.
#
# ---- carried from model_61 ----
# Version 61 (2026-11-03). Adds a resistive-LOAD discharge mode; galvanostatic
# charge/discharge are unchanged (regression: identical to model_60).
#   - NEW mode="load" with R_load [Ohm*m^2, area-specific]:
#       the cell discharges through an external resistor; the current is
#       solved every step from  V(i) = OCV - eta(i) - i*R_ohmic = i*R_load,
#       so it decays as the cell runs down. Reaction chemistry = discharge.
#       Start from a charged state via load_file=<charge output dir>.
#       Extra stops: load current < I_MIN_FRAC of its initial value.
#       Metric: runtime (t_end), delivered capacity and energy.
#   - NEW ETA_MODE switch: "fixed" (default, model_57-60 behaviour: 0.35 V
#     per electrode; in load mode eta -> 0 when i = 0) or "bv" (symmetric
#     Butler-Volmer, eta = 2 VT asinh(i / 2 i0); concentration factors
#     ignored) -- PENDING-P12.
#   - NEW outputs: i_hist, Q_hist (cumulative mAh/cm^2), energy_mWh (mWh/cm^2);
#     V-Q plots now use the integrated current (correct for varying i);
#     load runs also write load_<tag>.png (V and i vs t).
#   - Open-circuit self-discharge (rest mode: H2 shuttle, NH3 attack on
#     LixMoS2, electronic shunt, adaptive dt) is NOT in this version.
#   - Outputs -> EN_61_<mode>/.
#   - 61.1 FIX: default snapshots are now taken at 10/25/50/75/100% of the
#     ACTUAL run time (t_end), built after the run from the states saved every
#     0.5 s. Before, they were scheduled at fractions of max_sim_time (e.g.
#     360-3600 s with the cycler's 3600 s), never reached by ~70-100 s
#     half-cycles, so report sections 5 (profiles) and 6b (eta(x)) came out
#     empty. Explicit snapshot_times (in seconds) still work as before.
#
# ---- carried from model_60 ----
# Version 60 (2026-10-30). Visualization update over model_59, physics unchanged.
#   - ADD: H3O+ (from Kw/[OH-]), NH3 and H2O to the animation and final plots.
#     H2O is NOT a model variable (constant-activity solvent, PENDING-P7);
#     it is drawn as the constant solvent concentration implied by NH3_WT and
#     RHO_SOLN (~31 M) and labelled "(solvent, const.)".
#   - ADD: dynamic pH in every frame: pH(x) panel with twin axis, live values
#     at the anode face and the SLM-H / SLM-B means in the title.
#   - Animation is now 2x3:
#       full domain (linear) | electrode zoom      | pH(x) + live values
#       ions, log (NH4+, OH-, H3O+) | solvent wt% (NH3, H2O) | dNH3(x) vs t=0
#     NH3/H2O moved out of the log panel: at ~1e4 mol/m^3 they compress the
#     decades the ions need; wt% matches the spec unit (36 wt% NH3).
#     dNH3 shows the dynamics (~0.2% of NH3, invisible in wt%).
#     H2O wt% = complement of NH3 with fixed water mass (not modelled, P7).
#   - State vector for frames: [NH4, Li, BF4, SO4, H2, OH, NH3, Q_Li, Q_H2].
#   - Outputs -> EN_60_<mode>/.
#
# ---- carried from model_59 ----
# Version 59 (2026-10-30). Consolidates model_59b (same physics) and adds
# PENDING notes as comments: a register in this header plus inline
# "# PENDING-Pn" tags at the code they affect.
# Lineage: 59a = equilibrium-only validation (model_59a.py);
#          59b = equilibria inside the NP loop (model_59b.py);
#          59  = 59b + pending register. Outputs -> EN_59_<mode>/.
#
# =============================================================================
# PENDING REGISTER  (grep "PENDING-P" to find each one in the code)
# =============================================================================
# Provenance of key numbers (keep straight when reporting):
#   * pH ~12 in SLM-H/SLM-B is a MODEL PREDICTION (equilibrium_59 with
#     36 wt% NH3, model_57 salt/proton loadings, ideal activities). It is
#     NOT from any Planck document.
#   * -20 C operating point: SLMX cell configuration slides (targets and
#     EIS at -20 C) and Engler proposal (MD at 253 K).
#   * 2.8 V nominal: only named in Planck's TR overview as the scope of
#     PP-TR-CHEM-004; no derivation received yet.
#   * E0_CATHODE 3.5 V: SLMX slides (MoS2 3.2-3.8 V vs Li). Literature
#     usually places MoS2 lithiation ~1-2 V vs Li -> question for Planck.
#   * ~1.2 V OCV with ANODE_PH_NERNST=True is an INFERENCE (our pH + spec
#     cathode potential), to be raised with Planck as a question.
#
# P1  Electroneutrality of initial state. model_57 ICs are not charge
#     balanced (SLM-B: cations ~49 vs anions ~110 mol/m^3; SLM-H: 15 vs
#     fixed SO3- 25) and fixed charges do not enter dphi. Decide: keep
#     H_T = model_57 cH (current, baseline-comparable) or set H_T from
#     charge balance (59a approach, physically consistent).
# P2  Temperature. Runs at 298.15 K; spec is -20 C (253.15 K). Changing T
#     moves VT, Kw (pKw 14.0 -> 15.9), Kb and all D. Change as one switch,
#     alone. Kw/Ka correlations are extrapolated below 0 C.
# P3  Anode/cathode thermodynamics and cutoffs. E0_ANODE = -0.06 V vs Li
#     (model_57) vs pH-Nernst anode (ANODE_PH_NERNST); CHEM-004 2.8 V
#     nominal fits neither; MoS2 E0 (see provenance). *_PH cutoffs are
#     PLACEHOLDERS. Absolute voltages not interpretable until settled.
# P4  Capacity scale. x_max = 0.001 gives ~0.0025 mAh/cm^2; spec loadings
#     (~260 mAh/g x 15-18 mg/cm^2) imply ~4 mAh/cm^2 (~1500x). Decide if
#     the toy inventory is intentional.
# P5  Salt equilibria not yet in: (NH4)2SO4 solubility in 36 wt% NH3
#     (salting out) and NH4SO4- ion pairing; LiBF4 dissociation (SLM-B);
#     actual SLM-Li salt (v9: LiTFSI); BF4- hydrolysis + LiF precipitation
#     (later, degradation module).
# P6  Activities. a_w = 1 and ideal ions are not defensible at 18.6 M NH3;
#     treat Kw, Kb as conditional constants, fit to measured pH/sigma.
# P7  Water is a constant-activity solvent, not transported. Revisit if
#     electro-osmotic drag or hydration-vs-SOC (PP-TR-CHEM-003) matters.
# P8  Diffusivities of NH4+, OH-, NH3 per layer are placeholders
#     (OH- in SLM-H 1e-11 guessed; D_NH4 2e-8 = optimistic Grotthuss).
#     Source: Engler II.A MD study / literature.
# P9  Geometry and chemistry from V12 DBR (Rev 6): thicknesses (v9: 11 um
#     vs model 70/20/20 um), NiMoS anode instead of Pd/Pt (i0_H), SLM-Li
#     chemistry. Awaiting DBR + PP-TR-CHEM-003/004/010/011/012/014.
# P10 R_ohmic hard-coded from model_57 sigma formulas; should be computed
#     from species: sigma = F^2/RT * sum z^2 D c (responds to NH4+/OH-).
# P11 Interfaces: no Donnan potentials / partitioning. Sulfonated layers
#     should exclude anions (incl. OH-); NH3 exclusion from SLM-Li is by
#     low D (D_EXCL) rather than a partition coefficient.
# P12 Electrode kinetics: eta fixed at 0.35 V (BV i0 dormant). model_58
#     self-consistent BV was unstable; needs a separate careful attempt,
#     now with NH4+/H2O as anode reactant.
# P13 Validation vs spec at -20 C: sigma (SLM-H >10, SLM-Li >2, SLM-B
#     ~4.2 mS/cm) and transference (t_H+ >0.98 SLM-H, t_Li+ >0.95 SLM-Li).
#     Suggested first: zero-current sigma/t per layer from the 59 state.
# P14 Known modelling limits (not bugs): H3O+ computed from Kw, not
#     transported (c_floor = 1 mol/m^3 would corrupt it; revisit if pH < ~9
#     anywhere); NH4+ enters SLM-Li via D = 3e-12 (inherited from model_57);
#     if OH- builds up strongly at the anode, NH4+ can hit c_floor and the
#     clip adds mass; "NH4+ at anode depleted" rarely triggers (water
#     reduction takes over); PDF/text reports come from model_57 (labels
#     say EN_57).
# =============================================================================
#
# Changes from model_57 (carried from 59b):
#   - NEW: ammonia-water acid-base equilibria in SLM-H and SLM-B
#       NH3 + H2O <=> NH4+ + OH-  (Kb),   2 H2O <=> H3O+ + OH-  (Kw)
#     via equilibrium_59.py (local equilibrium, operator splitting):
#       1. transport every species with its own D (Crank-Nicolson, as model_57)
#       2. form components N_T = NH3 + NH4+,  H_T = NH4+ - OH-   (H3O+ ~1e-11 M,
#          not transported)
#       3. apply the anode reaction to H_T at x=0
#       4. re-speciate active nodes (Newton, warm-started from last OH-)
#   - Species: model_57's "H+" is replaced by NH4+ (the real proton carrier
#     at pH ~12). Added OH- (z=-1, enters dphi) and NH3 (neutral, ~18.6 M at
#     36 wt%). D_NH4 keeps model_57's D_H values so results stay comparable.
#   - Anode reaction (charge):  2 NH4+ + 2e- -> H2 + 2 NH3
#                         or    2 H2O  + 2e- -> H2 + 2 OH-
#     Both are dH_T = -1 per e-, dN_T = 0; the equilibrium decides the split.
#     Consequence: the anode cannot run out of protons (water takes over),
#     so "H+ at anode depleted" will rarely trigger now.
#   - SLM-Li is non-aqueous: equilibria OFF there; NH3 and OH- excluded by
#     low D rather than a boundary condition. D_EXCL = 1e-18: 1e-15 leaked
#     ~3e3 mol/m^3 NH3 into the first SLM-Li node in 90 s (18.6 M step).
#   - Initial conditions: H_T = model_57's cH profile (same proton inventory),
#     N_T = 36 wt% NH3 in SLM-H/SLM-B (not smoothed across the SLM-Li face).
#   - SWITCH ANODE_PH_NERNST (default False):
#       False -> E_an as model_57 with a_H = [NH4+]/c_ref  (OCV ~3.5 V kept)
#       True  -> E_an = E(SHE vs Li) - VT ln(10) pH(0) - VT ln(f_H2^0.5)
#                OCV drops to ~1.1-1.2 V at pH ~12; cutoffs switch to the
#                *_PH placeholders below.
#   - Diagnostics: NH3 inventory in SLM-Li (water/ammonia leak), whole-domain
#     H_T balance vs anode charge passed, pH at anode face.
#   - State files carry cNH4/cOH/cNH3; model_57 end states load too
#     (their cH is mapped to H_T and re-speciated).
#   - PDF/text report generators are re-exported from model_57 (labels in
#     those reports still say EN_57).
#
# Usage (standalone):  python model_63.py
# Usage (from cycler): from model_63 import run_simulation, generate_report

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.linalg import solve_banded
import scipy.sparse as sps
from scipy.sparse.linalg import spsolve
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os, time, json
import imageio.v2 as imageio

import equilibrium_59 as eq
import sys as _sys

# 63.2: reports come from report_63.py (standalone; model_57 no longer used).
def generate_report(*args, **kwargs):
    import report_63
    return report_63.generate_report(*args, model=_sys.modules[__name__], **kwargs)

def generate_text_reports(*args, **kwargs):
    import report_63
    return report_63.generate_text_reports(*args, model=_sys.modules[__name__], **kwargs)

TAG = "EN_63"

# =============================================================================
# PHYSICAL CONSTANTS
# =============================================================================
F  = 96485.3329
R  = 8.314462618
T  = 298.15            # same as model_57; equilibria evaluated at this T
                       # PENDING-P2: spec is -20 C (253.15 K) -- change alone
VT = R * T / F

# =============================================================================
# ELECTRODE POTENTIALS / CUTOFFS
# =============================================================================
# PENDING-P3: E0 values and cutoffs unsettled (see provenance in header)
E0_CATHODE         =  3.20   # V8 spec: MoS2 Li+ intercalation 3.2-3.8 V vs Li (model_57-62: 3.50)
E0_ANODE           = -0.06   # V8 spec: "H+ evolution potential -0.06 V vs Li/Li+"
V_CUTOFF_CHARGE    =  3.2    # V8 spec OCV range 2.0-3.2 V (model_57-62: 4.5)
V_CUTOFF_DISCHARGE =  2.0    # V8 spec OCV range lower end (model_57-62: 2.5)

ANODE_PH_NERNST       = False
ETA_MODE              = "rct"     # "rct" (i*R_ct, spec) | "fixed" (0.35 V/electrode) | "bv"  PENDING-P12
RCT_SPEC              = 1.5e-6    # Ohm m^2 = 15 mOhm cm^2 (V8 charge-transfer resistance)
EN_FLOOR              = 1e-12     # ion floor in the EN solver (absent ions ~0, so floors add no net charge)
SOLVER                = "en"      # "en": coupled electroneutral Newton solve (model_63) | "legacy": model_57-62 scheme
OH_FLOOR              = 1e-9      # mol/m^3: OH- floor (the 1 mol/m^3 c_floor was a hidden base source at 3 M NH4+)
NH3_IN_SLMLI          = True      # 63.3: SLM-Li starts with free NH3 (else it dilutes the gel 28 -> 22 wt%)
H2_EMPTY              = 1e-3      # 63.3: H2 empty at 0.1% of the H2 stored at the START of the half-cycle
C_SAT                 = 5000.0    # mol/m^3 saturation stop (PLACEHOLDER, ~LiOH solubility)
DT_MAX, DT_MIN        = 2.0, 1e-5 # adaptive time step bounds (s)
SAVE_DT_S             = 5.0       # history / frame interval (s)
THETA                 = 1.0       # diffusion time scheme: 1 = backward Euler, 0.5 = Crank-Nicolson
I_MIN_FRAC            = 0.01      # load mode: stop when i < 1% of initial
POST_MIN_S            = 20.0      # minimum post-stop tail when post_stop_frac is used
E_SHE_VS_LI           = 3.04   # SHE vs Li/Li+
V_CUTOFF_CHARGE_PH    = 2.5    # PLACEHOLDER (PENDING-P3) for the pH-Nernst anode
V_CUTOFF_DISCHARGE_PH = 0.5    # PLACEHOLDER (PENDING-P3) for the pH-Nernst anode

# =============================================================================
# AMMONIA-WATER ELECTROLYTE (SLM-H, SLM-B)
# =============================================================================
# PENDING-P5: salt equilibria ((NH4)2SO4 solubility/ion pairing, LiBF4,
#             SLM-Li salt, BF4- hydrolysis) not yet included
NH3_WT   = 0.28        # V8: 28% NH4OH activation dip (CDW-2026-03); model_59-62: 0.36
RHO_SOLN = 0.90      # g/mL (~28 wt% aqueous NH3)
A_W      = 1.0       # water activity (conditional-constant knob)
                     # PENDING-P6: ideal activities at 18.6 M NH3
                     # PENDING-P7: water = constant-activity solvent
KW, KB   = eq.constants(T, A_W)

# =============================================================================
# GEOMETRY
# =============================================================================
# PENDING-P9: V12 DBR thicknesses (v9 had 11 um layers)
L_A = 11e-6 #SLM-H  (V8: 0.7 um Parylene-C + 10 um PEO-GO-LiBF4 gel)
L_B = 20e-6 #SLM-B
L_C = 11e-6 #SLM-Li (V8: 0.7 um Parylene-C + 10 um LiTFSI-PEO-PVDF-HFP-GO gel)
L   = L_A + L_B + L_C
Nx  = 85
x    = np.linspace(0.0, L, Nx)
dx   = x[1] - x[0]
x_um = x * 1e6

mask_A = x <= L_A + 1e-12                       # model_63: exclusive masks (a node at an
mask_B = (~mask_A) & (x <= L_A + L_B + 1e-12)   # interface was in two layers due to rounding)
mask_C = ~(mask_A | mask_B)
ACTIVE = mask_A | mask_B          # aqueous equilibria on

zNH4 = +1; zOH = -1; zLi = +1; zBF4 = -1; zSO4 = -2
C_FLOOR = 1.0; C_CAP = 2e4; CH2_CAP = 100.0

def _hm(a, b):
    a = np.maximum(a, 1e-30); b = np.maximum(b, 1e-30)
    return 2*a*b/(a+b)

# Water/ammonia exclusion from SLM-Li by low D (harmonic-mean face D).
# 1e-15 is NOT enough for NH3: with an 18.6 M step it fills the first
# SLM-Li node to ~3e3 mol/m^3 within ~90 s. 1e-18 keeps it < ~1 mol/m^3.
D_EXCL = 1e-18   # PENDING-P11: replace with partition coefficient / Donnan

D_BLOCK       = 1e-18   # model_63: hour-long runs need sqrt(D t) << 11 um -> 1e-18 (1e-15 leaked ~3 um in 2 h)
D_NH4_SLMLI   = D_BLOCK # model_62: 1e-15; model_57-61: 3e-12
BLOCK_LI_SLMH = True    # model_63 default True (spec: Li+ rejection > 99%); False -> 1e-11
D_NH3_SLMLI   = 1e-10   # model_63: NH3 allowed into SLM-Li (PLACEHOLDER)
D_A_SLMLI     = 5e-10   # anion slot in SLM-Li = TFSI- (PLACEHOLDER; t_Li ~0.96 at equal c)

# node diffusivities [m^2/s]:  (SLM-H, SLM-B, SLM-Li)
# PENDING-P8: NH4+/OH-/NH3 values are placeholders (MD / literature)
D_TABLE = {
    "NH4": (2e-8,  5e-9,  D_NH4_SLMLI),  # SLM-H/B = model_57 D_H (Grotthuss-effective)
    "OH":  (1e-11, 2e-9,  D_EXCL),   # Donnan-suppressed in SLM-H; excluded SLM-Li
    "NH3": (1.5e-9, 1.5e-9, D_NH3_SLMLI), # neutral; allowed into SLM-Li (model_63)
    "Li":  (D_BLOCK if BLOCK_LI_SLMH else 1e-11, 8e-9,  1.2e-8),
    "BF4": (D_BLOCK, 1e-9,  D_A_SLMLI),   # anion slot: BF4- (H, B) / TFSI- (Li)
    "SO4": (D_BLOCK, 5e-10, D_BLOCK),
    "H2":  (5e-9,  1e-13, 1e-15),
}

def _build_D():
    Df = {}
    for k, (dA, dB, dC) in D_TABLE.items():
        n = np.zeros(Nx); n[mask_A] = dA; n[mask_B] = dB; n[mask_C] = dC
        Df[k] = _hm(n[:-1], n[1:])
    return Df

DF = _build_D()

def rebuild_D():
    """Re-apply D_NH4_SLMLI / BLOCK_LI_SLMH after changing them at runtime."""
    global DF
    D_TABLE["NH4"] = (2e-8, 5e-9, D_NH4_SLMLI)
    D_TABLE["Li"]  = ((D_BLOCK if BLOCK_LI_SLMH else 1e-11), 8e-9, 1.2e-8)
    D_TABLE["NH3"] = (1.5e-9, 1.5e-9, D_NH3_SLMLI)
    D_TABLE["BF4"] = (D_BLOCK, 1e-9, D_A_SLMLI)
    DF = _build_D()
    return DF

cfix_H  = np.zeros(Nx)   # V8: no sulfonated polymer (sPEEK eliminated) -> no fixed charge
cfix_Li = np.zeros(Nx)

# Electrolyte recipe per layer, mol/m^3 (V8). LiX = lithium salt (LiBF4 in H/B,
# LiTFSI in Li -> anion slot "BF4"); AS = (NH4)2SO4.
RECIPE = {
    "SLM-H":  dict(LiX=0.0,    AS=1500.0),   # LiBF4 in gel: concentration not given
    "SLM-B":  dict(LiX=2000.0, AS=1500.0),   # + LiMgCl3 0.5 M (not modelled)
    "SLM-Li": dict(LiX=1000.0, AS=0.0),      # LiTFSI conc. PLACEHOLDER
}
CATHODE_LOADING_MG_CM2 = 15.0     # V8
CATHODE_MAH_G          = 260.0    # V8 (cell-level, 61% derated)
Q_LI_SPEC = CATHODE_LOADING_MG_CM2*1e-3*CATHODE_MAH_G*1e-3*3600*1e4/96485.3329  # mol/m^2
SPEC_SIGMA = {"SLM-H": 0.6, "SLM-B": 0.42, "SLM-Li": 2.5}   # S/m at -20 C (V8)

def node_D(k):
    dA, dB, dC = D_TABLE[k]
    n = np.zeros(Nx); n[mask_A] = dA; n[mask_B] = dB; n[mask_C] = dC
    return n

# =============================================================================
# EQUILIBRIUM HELPERS
# =============================================================================
def N_T_default():
    N = np.full(Nx, C_FLOOR)
    N[ACTIVE] = eq.nh3_molarity(NH3_WT, RHO_SOLN)
    return N

def speciate_profile(N_T, H_T, OH_guess=None):
    """Return (cNH4, cNH3, cOH) for the whole grid; inactive nodes untouched
    except NH3 = N_T and OH- at floor."""
    cNH4 = np.maximum(H_T, C_FLOOR).copy()
    cNH3 = np.maximum(N_T, C_FLOOR).copy()
    cOH  = np.full(Nx, C_FLOOR)
    g = np.full(int(ACTIVE.sum()), 1.0) if OH_guess is None else OH_guess[ACTIVE]
    NH4, NH3, OH, _ = eq.speciate_fast(N_T[ACTIVE], H_T[ACTIVE], KW, KB, g)
    cNH4[ACTIVE] = NH4; cNH3[ACTIVE] = NH3; cOH[ACTIVE] = OH
    return cNH4, cNH3, cOH

M_H2O = 18.015  # g/mol

def water_profile():
    """Constant solvent water (mol/m^3) in aqueous layers; 0 in SLM-Li.
    Display only -- water is not transported (PENDING-P7)."""
    w = np.zeros(Nx)
    w[ACTIVE] = (1.0 - NH3_WT) * RHO_SOLN * 1000.0 / M_H2O * 1000.0
    return w

M_NH3_ = 17.031  # g/mol

def solvent_wt(cNH3):
    """wt% NH3 and H2O of the solvent (NH3 + H2O), aqueous layers only.
    Water mass is fixed (not modelled, PENDING-P7)."""
    m_nh3 = cNH3 * M_NH3_
    m_h2o = water_profile() * M_H2O
    wN = np.full(Nx, np.nan); wW = np.full(Nx, np.nan)
    tot = m_nh3[ACTIVE] + m_h2o[ACTIVE]
    wN[ACTIVE] = 100.0 * m_nh3[ACTIVE] / tot
    wW[ACTIVE] = 100.0 * m_h2o[ACTIVE] / tot
    return wN, wW

def H3O_profile(cOH):
    h = np.zeros(Nx)
    h[ACTIVE] = KW / (cOH[ACTIVE] / 1000.0) * 1000.0
    return h

def pH_profile(cOH):
    pH = np.full(Nx, np.nan)
    pH[ACTIVE] = -np.log10(KW / (cOH[ACTIVE] / 1000.0))
    return pH

# =============================================================================
# STATE SAVE / LOAD
# =============================================================================
def save_end_state(directory, cNH4, cOH, cNH3, cLi, cBF4, cSO4, cH2,
                   Q_Li_remain, Q_H2_stored, t_end):
    path = os.path.join(directory, "end_state")
    np.savez(path, cNH4=cNH4, cOH=cOH, cNH3=cNH3, cH=cNH4,
             cLi=cLi, cBF4=cBF4, cSO4=cSO4, cH2=cH2)
    with open(path+"_meta.json","w") as f:
        json.dump({"Q_Li_remain":float(Q_Li_remain),
                   "Q_H2_stored":float(Q_H2_stored),
                   "t_end":float(t_end),"Nx":Nx,"L":float(L),
                   "model":"63"},f,indent=2)
    print(f"  End state saved -> {path}.npz")

def load_end_state(path):
    if os.path.isdir(path): path = os.path.join(path,"end_state")
    data = np.load(path+".npz")
    with open(path+"_meta.json") as f: meta=json.load(f)
    if "cNH4" in data:
        cNH4, cOH, cNH3 = data["cNH4"], data["cOH"], data["cNH3"]
        src = "59-63"
    else:   # model_57 state: cH -> H_T, re-speciate
        cNH4, cNH3, cOH = speciate_profile(N_T_default(), data["cH"])
        src = "57 (cH mapped to H_T)"
    print(f"  Loaded state [{src}] from {path}  (t_end={meta['t_end']:.1f}s)")
    return (cNH4, cOH, cNH3, data["cLi"], data["cBF4"], data["cSO4"],
            data["cH2"], meta["Q_Li_remain"], meta["Q_H2_stored"])

# =============================================================================
# ANIMATION HELPER   (state = [NH4, Li, BF4, SO4, H2, OH, Q_Li, Q_H2])
# =============================================================================
def _make_frames(saved_states, saved_times, Q_Li_max, Q_H2_max,
                 mode, i_app, frames_dir, cycle_label=""):
    # state = [NH4, Li, BF4, SO4, H2, OH, NH3, Q_Li, Q_H2]
    ymax = 0.0
    for s in saved_states:
        for blk in (0, 1, 2, 3, 5):
            ymax = max(ymax, np.max(s[blk*Nx:(blk+1)*Nx])/1000)
    ymax = ymax*1.15   # model_63: no 0.5 M clip (spec salts are 1.5-3 M)
    # fixed pH axis across all frames (no jumping)
    pH_all = np.concatenate([pH_profile(s[5*Nx:6*Nx])[ACTIVE] for s in saved_states])
    _pmin, _pmax = np.nanmin(pH_all), np.nanmax(pH_all)
    _pad = max(0.05, 0.15*(_pmax-_pmin))
    pH_lo, pH_hi = _pmin - _pad, _pmax + _pad
    nh3_0 = saved_states[0][6*Nx:7*Nx].copy()
    dN_lim = max(1e-6, max(np.nanmax(np.abs((s[6*Nx:7*Nx]-nh3_0)[ACTIVE]))
                          for s in saved_states)) * 1.15
    n = len(saved_states); stride = max(1, n//200)
    print(f"  Frames: {n} states, stride {stride} -> {len(saved_states[::stride])} frames")
    frames = []
    for k,(tk,s) in enumerate(zip(saved_times[::stride],saved_states[::stride])):
        nh4=s[0*Nx:1*Nx]; li=s[1*Nx:2*Nx]; bf4=s[2*Nx:3*Nx]; so4=s[3*Nx:4*Nx]
        h2=s[4*Nx:5*Nx]; oh=s[5*Nx:6*Nx]; nh3=s[6*Nx:7*Nx]
        QLi=s[7*Nx]; QH2=s[7*Nx+1]
        SOCLi=QLi/Q_Li_max*100; SOCH2=QH2/Q_H2_max*100
        h3o=H3O_profile(oh); pH=pH_profile(oh)

        fig,axes=plt.subplots(2,3,figsize=(20,9))
        # (0,0) full domain, linear
        ax=axes[0,0]
        for c,lbl,lw in ((nh4,"NH4+",1.5),(li,"Li+",1.5),(bf4,"BF4-",1),
                         (so4,"SO4^2-",1),(h2,"H2",1),(oh,"OH-",1)):
            ax.plot(x_um,c/1000,lw=lw,label=lbl)
        ax.plot(x_um,cfix_H/1000,"--",lw=0.8,color="gray")
        ax.plot(x_um,cfix_Li/1000,"--",lw=0.8,color="saddlebrown")
        _shade(ax); ax.set_xlim(0,L*1e6); ax.set_ylim(0,ymax)
        ax.set_xlabel("x (um)"); ax.set_ylabel("c (M)")
        ax.set_title("Full domain (linear)"); ax.legend(fontsize=7)
        # (0,1) electrode zoom
        ax2=axes[0,1]
        if mode=="charge":
            msk=x_um<=L_A*1e6+2
            ax2.plot(x_um[msk],nh4[msk]/1000,lw=2,color="steelblue",label="NH4+")
            ax2.plot(x_um[msk],oh[msk]/1000,lw=2,color="tab:brown",label="OH-")
            ax2.plot(x_um[msk],h2[msk]/1000,lw=2,color="purple",label="H2")
            ax2.set_xlim(0,L_A*1e6+2); ax2.set_title("SLM-H (anode): NH4+, OH- & H2")
        else:
            msk=x_um>=(L_A+L_B)*1e6-2
            ax2.plot(x_um[msk],nh4[msk]/1000,lw=2,color="steelblue",label="NH4+")
            ax2.plot(x_um[msk],li[msk]/1000,lw=2,color="orange",label="Li+")
            ax2.set_xlim((L_A+L_B)*1e6-2,L*1e6); ax2.set_title("SLM-Li (cathode): NH4+ & Li+")
        ax2.set_xlabel("x (um)"); ax2.set_ylabel("c (M)"); ax2.legend(fontsize=9)
        # (0,2) pH(x)
        ax4=axes[0,2]
        ax4.plot(x_um,pH,lw=2.2,color="tab:blue",label="pH(x)")
        ax4.axhline(eq.pKw(T)/2,ls="--",lw=0.8,color="gray",label="neutral (pKw/2)")
        ax4.set_xlim(0,L*1e6); ax4.set_ylim(min(pH_lo,eq.pKw(T)/2-0.5),pH_hi)
        _shade(ax4)
        pA=np.nanmean(pH[mask_A]); pB=np.nanmean(pH[mask_B])
        ax4.text(0.02,0.95,f"pH anode face = {pH[0]:.3f}\n"
                 f"pH SLM-H mean = {pA:.3f}\npH SLM-B mean = {pB:.3f}\n"
                 f"[H3O+](0) = {h3o[0]/1000:.2e} M",
                 transform=ax4.transAxes,va="top",fontsize=9,family="monospace",
                 bbox=dict(fc="white",ec="0.7",alpha=0.9))
        ax4.set_xlabel("x (um)"); ax4.set_ylabel("pH")
        ax4.set_title(f"pH(x)  (T = {T-273.15:+.0f} C, SLM-Li: n/a)")
        ax4.legend(fontsize=8,loc="lower right")
        # (1,0) ions, log
        ax3=axes[1,0]
        for c,lbl,col in ((nh4,"NH4+","tab:orange"),(oh,"OH-","tab:green"),
                          (h3o,"H3O+","tab:red")):
            ax3.semilogy(x_um,np.maximum(c,1e-14),lw=1.8,color=col,label=lbl)
        ax3.set_ylim(1e-13,1e3); ax3.set_xlim(0,L*1e6); _shade(ax3)
        ax3.set_xlabel("x (um)"); ax3.set_ylabel("c (mol/m$^3$)")
        ax3.set_title("Acid-base ions (log; SLM-Li: equilibria off)")
        ax3.legend(fontsize=8,loc="center left")
        # (1,1) solvent composition, wt%
        ax5=axes[1,1]
        wN,wW=solvent_wt(nh3)
        ax5.plot(x_um,wN,lw=2.2,color="tab:blue",label="NH3")
        ax5.plot(x_um,wW,lw=2.2,ls="--",color="tab:cyan",label="H2O (complement, not modelled)")
        ax5.axhline(NH3_WT*100,ls=":",lw=0.8,color="gray")
        ax5.set_ylim(0,100); ax5.set_xlim(0,L*1e6); _shade(ax5)
        ax5.text(0.02,0.50,f"NH3 at anode face = {wN[0]:.3f} wt%\n"
                 f"NH3 SLM-H mean   = {np.nanmean(wN[mask_A]):.3f} wt%\n"
                 f"NH3 SLM-B mean   = {np.nanmean(wN[mask_B]):.3f} wt%\n"
                 f"design           = {NH3_WT*100:.1f} wt%",
                 transform=ax5.transAxes,va="center",fontsize=9,family="monospace",
                 bbox=dict(fc="white",ec="0.7",alpha=0.9))
        ax5.set_xlabel("x (um)"); ax5.set_ylabel("wt% of solvent")
        ax5.set_title("Solvent composition (SLM-Li: excluded)")
        ax5.legend(fontsize=8,loc="upper right")
        # (1,2) dNH3 vs t=0
        ax6=axes[1,2]
        dN=np.full(Nx,np.nan); dN[ACTIVE]=(nh3-nh3_0)[ACTIVE]
        ax6.plot(x_um,dN,lw=2,color="tab:blue")
        ax6.axhline(0,ls="--",lw=0.8,color="k",alpha=0.5)
        ax6.set_xlim(0,L*1e6); ax6.set_ylim(-dN_lim,dN_lim); _shade(ax6)
        ax6.set_xlabel("x (um)"); ax6.set_ylabel("NH3(x,t) - NH3(x,0)  (mol/m$^3$)")
        ax6.set_title("NH3 change since t=0 (anode reaction + equilibria)")

        cyc_str=f"  [{cycle_label}]" if cycle_label else ""
        istr = i_app if isinstance(i_app,str) else f"i={i_app} A/m^2"
        fig.suptitle(f"{TAG}{cyc_str}  t={tk:.1f}s  {mode}  {istr}"
                     f"  SOC_Li={SOCLi:.2f}%  SOC_H2={SOCH2:.2f}%"
                     f"  |  pH(anode)={pH[0]:.2f}",fontsize=11)
        fig.tight_layout()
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
    max_sim_time=2e5, output_dir=None, load_file=None,      # 63.3: was 2000 s (model_57 era)
    save_frames=True, verbose=True, cycle_label="",
    snapshot_times=None,
    R_load=None,           # Ohm*m^2, required for mode="load"
    post_stop_time=0.0,    # s to keep running after the first stop condition
    post_stop_frac=None,   # if set: post_stop_time = max(frac*t_stop, POST_MIN_S)
):
    _script_dir = os.path.dirname(os.path.abspath(__file__))
    _project_root = (os.path.dirname(_script_dir)
                     if os.path.basename(_script_dir)=="src" else _script_dir)
    if output_dir is None:
        output_dir = os.path.join(_project_root, f"{TAG}_{mode}")
    elif not os.path.isabs(output_dir):
        output_dir = os.path.join(_project_root, output_dir)
    frames_dir = os.path.join(output_dir,"frames")
    os.makedirs(output_dir,exist_ok=True); os.makedirs(frames_dir,exist_ok=True)
    print(f"  output_dir -> {output_dir}")

    load = (mode == "load")
    mode_label = mode
    if load:
        if R_load is None or R_load <= 0:
            raise ValueError("mode='load' needs R_load > 0 (Ohm*m^2)")
        mode = "discharge"          # discharge chemistry, current set by the load

    V_cut_chg = V_CUTOFF_CHARGE_PH if ANODE_PH_NERNST else V_CUTOFF_CHARGE
    V_cut_dis = V_CUTOFF_DISCHARGE_PH if ANODE_PH_NERNST else V_CUTOFF_DISCHARGE

    # PENDING-P4: x_max=0.001 -> ~0.0025 mAh/cm^2 vs ~4 mAh/cm^2 from spec loadings
    Q_Li_max=(Q_LI_SPEC if x_max is None else 0.16/0.160*x_max); Q_H2_max=Q_Li_max/2
    # PENDING-P12: eta fixed (BV i0 dormant); PENDING-P9: i0_H for NiMoS anode
    i0_H=100.0; alpha_H=0.5; eta_H_mag=0.35
    i0_Li=0.1;  alpha_Li=0.5; eta_Li_mag=0.35

    def eta_pair(i):
        """(eta_H, eta_Li) magnitudes for current density i (A/m^2)."""
        if ETA_MODE == "bv":
            return (2*VT*np.arcsinh(i/(2*i0_H)), 2*VT*np.arcsinh(i/(2*i0_Li)))
        if ETA_MODE == "rct":
            return (0.5*i*RCT_SPEC, 0.5*i*RCT_SPEC)
        if load and i <= 0:
            return (0.0, 0.0)
        return (eta_H_mag, eta_Li_mag)
    m_H_ox=0.5; m_H_red=0.5; m_Li_ox=0.5; m_Li_red=0.5; c_ref=1000.0
    R_ohmic=0.0   # model_63: computed from the initial species after the ICs (P10)
    c_floor=C_FLOOR; c_cap=C_CAP; cH2_cap=CH2_CAP
    flux_clip=500.0; dphi_hard_max=1e6   # model_63: implicit drift -> clamp only a safety net
    c_floor_H_anode=5.0; c_floor_Li_cath=5.0
    def M(c): return 1000.0*c

    if load_file is not None:
        (cNH40,cOH0,cNH30,cLi0,cBF40,cSO40,cH20,
         Q_Li_remain,Q_H2_stored)=load_end_state(load_file)
        cLi0=np.clip(cLi0,c_floor,c_cap)
        cBF40=np.clip(cBF40,c_floor,c_cap); cSO40=np.clip(cSO40,c_floor,c_cap)
        cH20=np.clip(cH20,c_floor,cH2_cap)
    else:
        Q_Li_remain=SOC_Li_init*Q_Li_max
        Q_H2_stored=(0.0 if mode=="charge" else 1.0)*Q_H2_max
        HT0=np.full(Nx,c_floor); cLi0=np.full(Nx,c_floor)
        cBF40=np.full(Nx,c_floor); cSO40=np.full(Nx,c_floor); cH20=np.full(Nx,c_floor)
        for name,msk in (("SLM-H",mask_A),("SLM-B",mask_B),("SLM-Li",mask_C)):
            rc=RECIPE[name]
            cLi0[msk]=max(rc["LiX"],c_floor); cBF40[msk]=max(rc["LiX"],c_floor)
            cSO40[msk]=max(rc["AS"],c_floor)
            if name!="SLM-Li":   # charge balance: H_T = BF4 + 2 SO4 - Li  (P1 fixed)
                HT0[msk]=eq.proton_excess_from_charge(Li=rc["LiX"],BF4=rc["LiX"],SO4=rc["AS"])
        if mode=="discharge": cH20[x<=L_A*0.20]=M(0.050)
        if SOLVER!="en":
            for arr in [HT0,cLi0,cBF40,cSO40,cH20]:
                arr[:]=gaussian_filter1d(arr,sigma=1); arr[:]=np.maximum(arr,c_floor)
        # SOLVER="en": sharp layer interfaces, exactly neutral initial state
        # model_63: NH4+ from (NH4)2SO4 ADDS to the 28 wt% NH3 (total ammonia N_T)
        cNH40,cNH30,cOH0=speciate_profile(N_T_default()+np.where(ACTIVE,np.maximum(HT0,0.0),0.0),HT0)
        if NH3_IN_SLMLI:   # 63.3: SLM-Li NH3-activated at assembly (V8) -> same free NH3 as the gel
            cNH30[mask_C]=eq.nh3_molarity(NH3_WT, RHO_SOLN)
        if SOLVER=="en":   # absent ions -> ~0 so the initial state is exactly neutral
            tiny=EN_FLOOR
            cLi0[mask_A]=tiny; cBF40[mask_A]=tiny
            cSO40[mask_C]=tiny; cNH40[mask_C]=tiny; cOH0[mask_C]=tiny
            for nm,msk in (("SLM-H",mask_A),("SLM-B",mask_B),("SLM-Li",mask_C)):
                if RECIPE[nm]["LiX"]==0: cLi0[msk]=tiny; cBF40[msk]=tiny
                if RECIPE[nm]["AS"]==0:  cSO40[msk]=tiny

    # --- R_ohmic from the actual species (model_63, P10) ---
    _sig=F**2/(R*T)*(node_D("NH4")*cNH40+node_D("OH")*cOH0+node_D("Li")*cLi0
                     +node_D("BF4")*cBF40+4*node_D("SO4")*cSO40)
    R_ohmic=float(np.sum(dx/np.maximum(_sig,1e-12)))
    sigma_layers={nm:float(np.mean(_sig[mk])) for nm,mk in
                  (("SLM-H",mask_A),("SLM-B",mask_B),("SLM-Li",mask_C))}

    def bv(i0,eta,alpha,a_ox,a_red):
        b=F/(R*T)
        return i0*(a_ox*np.exp(np.clip(alpha*b*eta,-50,50))
                  -a_red*np.exp(np.clip(-(1-alpha)*b*eta,-50,50)))

    def get_currents(cH_l,cH2_l,cLi_r,QLi,QH2):
        # cH_l = [NH4+] at the anode face (proton donor activity)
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
            if QH2<=H2_EMPTY*max(Q_H2_start,1e-30): iH=0.0      # 63.3 (was hf<=1e-4)
            iLi=min(i_app,max(0.0,-bv(i0_Li,-eta_Li_mag,alpha_Li,aLr,aLo)))
            if cLi_r<=3*c_floor: iLi=0.0
            ic=+(iH+iLi)/2
            return iH,iLi,ic,+iH/F,+iLi/F,-iH/(2*F)

    def compute_voltage(cNH4_l,cOH_l,cLi_r,Q_Li_rem,Q_H2_stor,mode):
        x_Li=np.clip(Q_Li_rem/Q_Li_max,1e-9,1-1e-9)          # 63.3 (was 1e-4)
        H2_f=np.clip(Q_H2_stor/Q_H2_max,1e-9,1-1e-9)          # 63.3 (was 1e-4)
        E_cat=E0_CATHODE-(R*T/F)*np.log(x_Li/(1-x_Li))
        if ANODE_PH_NERNST:
            pH0=-np.log10(KW/(max(float(cOH_l),1e-12)/1000.0))
            E_an=E_SHE_VS_LI-VT*np.log(10.0)*pH0-VT*np.log(H2_f**0.5)
        else:
            cH_n=max(float(cNH4_l),c_floor)/c_ref
            E_an=E0_ANODE-(R*T/F)*np.log(H2_f**0.5/cH_n)
        OCV=E_cat-E_an
        eH,eL=eta_pair(i_app)
        V=(OCV+eH+eL+i_app*R_ohmic if mode=="charge"
           else OCV-eH-eL-i_app*R_ohmic)
        return V,OCV,E_cat,E_an

    def solve_load_current(cNH4_l,cOH_l,cLi_r,QLi,QH2):
        """i such that OCV - eta(i) - i*R_ohmic = i*R_load (i >= 0)."""
        _,OCV,_,_=compute_voltage(cNH4_l,cOH_l,cLi_r,QLi,QH2,"discharge")
        Rt=R_load+R_ohmic
        if OCV<=0: return 0.0
        if ETA_MODE=="rct":
            return max(0.0,OCV)/(Rt+RCT_SPEC)
        if ETA_MODE!="bv":
            return max(0.0,OCV-eta_H_mag-eta_Li_mag)/Rt
        lo,hi=0.0,OCV/Rt
        for _ in range(60):
            mid=0.5*(lo+hi); eH,eL=eta_pair(mid)
            if OCV-eH-eL-mid*Rt>0: lo=mid
            else: hi=mid
        return 0.5*(lo+hi)

    def fa(a): return np.maximum(0.5*(a[:-1]+a[1:]),c_floor)
    def grad(a): return (a[1:]-a[:-1])/dx

    def dphi(cNH4,cOH,cLi,cBF4,cSO4,ic):
        num=(ic/F+zNH4*DF["NH4"]*grad(cNH4)+zOH*DF["OH"]*grad(cOH)
             +zLi*DF["Li"]*grad(cLi)+zBF4*DF["BF4"]*grad(cBF4)
             +zSO4*DF["SO4"]*grad(cSO4))
        den=np.maximum(DF["NH4"]*fa(cNH4)+DF["OH"]*fa(cOH)+DF["Li"]*fa(cLi)
                       +DF["BF4"]*fa(cBF4)+4*DF["SO4"]*fa(cSO4),1e-30)
        raw=-VT*num/den
        return np.nan_to_num(dphi_hard_max*np.tanh(raw/dphi_hard_max),nan=0.0)

    def reconstruct_phi(dp,E_an=0.0,E_cat=1.0):
        MAX_SCALE=50.0
        phi_raw=np.concatenate([[0.0],np.cumsum(dp)])
        phi_range=phi_raw[-1]-phi_raw[0]
        if abs(phi_range)<1e-10: return np.linspace(E_an,E_cat,Nx),False
        scale=(E_cat-E_an)/phi_range
        if abs(scale)>MAX_SCALE: return np.linspace(E_an,E_cat,Nx),False
        return E_an+(phi_raw-phi_raw[0])*scale,True

    def compute_eta(dp,E_cat,E_an):
        if SOLVER=="en":
            # 63.3: the EN solve gives the actual electrolyte potential; report
            # phi(x) - phi(0) unscaled (junction + ohmic potentials), no P15 rescaling
            phi=np.concatenate([[0.0],np.cumsum(dp)*dx])
            return phi.copy(),phi,True
        phi,valid=reconstruct_phi(dp,E_an,E_cat)
        return phi-np.linspace(E_an,E_cat,Nx),phi,valid

    def step(c,Df,z,dp,dt,JL,JR,cap=c_cap,floor=None):
        """model_63: fully implicit drift-diffusion (finite volume), field frozen.
        Face flux J = -D (c_r - c_l)/dx + v (c_l + c_r)/2, v = -z D F/RT dphi/dx.
        Central drift uses the same face-averaged c as dphi(), so sum z J = i/F
        at every face and electroneutrality is kept (1-D). Conservative,
        no CFL limit; replaces model_57's explicit upwind + flux clip."""
        fl=c_floor if floor is None else floor
        c=np.clip(c,fl,cap)
        v=-(z*Df*F/(R*T))*dp
        h=0.5*v                       # central (face-averaged) drift: consistent with dphi()
        g=dt/dx; Dd=Df/dx
        diag=np.ones(Nx); up=np.zeros(Nx-1); lo=np.zeros(Nx-1)
        diag[:-1]+=g*(Dd+h)           # right face of nodes 0..N-2
        diag[1:] +=g*(Dd-h)           # left face of nodes 1..N-1
        up[:]=g*(-Dd+h)               # coeff of c_{i+1} in row i
        lo[:]=-g*(Dd+h)               # coeff of c_{i-1} in row i+1
        ab=np.zeros((3,Nx)); ab[0,1:]=up; ab[1,:]=diag; ab[2,:-1]=lo
        rhs=c.copy(); rhs[0]+=dt*JL/dx; rhs[-1]-=dt*JR/dx
        return np.clip(solve_banded((1,1),ab,rhs),fl,cap)

    dt=1e-3; next_save=SAVE_DT_S          # model_63: adaptive dt, time-based saving
    phi_el=np.zeros(Nx)                   # electrolyte potential from the EN solve
    NH4_B0=float(np.mean(cNH40[mask_B])); LI_B0=float(np.mean(cLi0[mask_B]))
    Q_H2_start=Q_H2_stored                # 63.3: H2 'empty' measured against this
    Q_Li_start=Q_Li_remain                # 63.3: cathode 'full' measured against the room left at start
    dt_hist=[]

    ZS=np.array([zNH4,zOH,zLi,zBF4,zSO4],float)
    FLOORS=np.full(5,EN_FLOOR)
    def en_solve(C_old,phi,dt,tol=1e-9,itmax=25):
        """model_63: coupled electroneutral Nernst-Planck step (backward Euler).
        Unknowns per node: NH4+, OH-, Li+, A- (BF4-/TFSI-), SO4^2-, phi.
          dx (c - c_old)/dt + J_right - J_left = 0  (zero flux at both ends)
          J = -D dc/dx - z D (F/RT) c_face dphi/dx      (c_face = face average)
          sum z c = 0 at every node (node 0: phi = 0 gauge)
        Electrode reactions are applied as sources outside this solve; the field
        that carries the current is whatever restores neutrality."""
        N=Nx; K=5; a=F/(R*T)
        Df=np.vstack([DF["NH4"],DF["OH"],DF["Li"],DF["BF4"],DF["SO4"]])
        C=C_old.copy(); P=phi.copy(); P-=P[0]
        def idx(k,i): return i*6+k
        ii=np.arange(N-1); il=ii; ir=ii+1
        for it in range(itmax):
            dph=P[1:]-P[:-1]; cb=0.5*(C[:,:-1]+C[:,1:]); dc=C[:,1:]-C[:,:-1]
            Jf=-Df*dc/dx-ZS[:,None]*Df*a*cb*dph/dx
            Rc=(C-C_old)*dx/dt; Rc[:,:-1]+=Jf; Rc[:,1:]-=Jf
            Re=ZS@C; Re[0]=P[0]
            res=np.zeros(6*N); res[0::6][:]=0
            for k in range(K): res[k::6]=Rc[k]
            res[5::6]=Re
            rows=[];cols=[];vals=[]
            for k in range(K):
                z=ZS[k]; D=Df[k]
                dJdcl=D/dx - z*D*a*dph/(2*dx); dJdcr=-D/dx - z*D*a*dph/(2*dx)
                dJdpl= z*D*a*cb[k]/dx;        dJdpr=-z*D*a*cb[k]/dx
                # accumulation
                rows.append(np.arange(N)*6+k); cols.append(np.arange(N)*6+k); vals.append(np.full(N,dx/dt))
                # +J_f in row il, -J_f in row ir
                for sgn,rnode in ((1.0,il),(-1.0,ir)):
                    r=rnode*6+k
                    rows+= [r,r,r,r]
                    cols+= [il*6+k, ir*6+k, il*6+5, ir*6+5]
                    vals+= [sgn*dJdcl, sgn*dJdcr, sgn*dJdpl, sgn*dJdpr]
            # neutrality rows (nodes 1..N-1), gauge row node 0
            nodes=np.arange(1,N)
            for k in range(K):
                rows.append(nodes*6+5); cols.append(nodes*6+k); vals.append(np.full(N-1,ZS[k]))
            rows.append(np.array([5])); cols.append(np.array([5])); vals.append(np.array([1.0]))
            Jm=sps.csc_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),shape=(6*N,6*N))
            d=spsolve(Jm,res)
            if not np.all(np.isfinite(d)): return None,None
            dC=np.vstack([d[k::6] for k in range(K)]); dP=d[5::6]
            lam=1.0
            # damping: keep concentrations positive
            neg=(C-dC)<0
            if np.any(neg):
                ratio=np.min(np.where(neg, 0.9*C/np.maximum(dC,1e-300), 1.0))
                lam=max(min(1.0,ratio),0.05)
            C=C-lam*dC; P=P-lam*dP
            if lam==1.0 and np.max(np.abs(dC))<1e-10*max(1.0,np.max(np.abs(C))) \
               and np.max(np.abs(dP))<1e-12:
                break
        else:
            return None,None
        C=np.maximum(C,FLOORS[:,None])
        return C,P

    def adaptive_dt(dp,JHl,JLir,i_now,dt_prev):
        cand=[DT_MAX, 1.25*dt_prev]      # implicit drift: no CFL limit
        if i_now>0: cand.append(0.002*Q_Li_max*F/i_now)
        if abs(JHl)>0:  cand.append(0.02*max(cNH4[0],c_floor)*dx/abs(JHl))
        if abs(JLir)>0: cand.append(0.02*max(cLi[-1],c_floor)*dx/abs(JLir))
        return max(min(cand),DT_MIN)

    auto_snap = snapshot_times is None      # 61.1: fractions of actual t_end
    snap_set=[] if auto_snap else sorted(snapshot_times); snap_idx=0
    saved_dp=[]

    cNH4=cNH40.copy(); cOH=cOH0.copy(); cNH3=cNH30.copy()
    cLi=cLi0.copy(); cBF4=cBF40.copy(); cSO4=cSO40.copy(); cH2=cH20.copy()
    act=ACTIVE
    def HT_total(): return (np.sum(cNH4)-np.sum(cOH[act]))*dx
    HT_inv0=HT_total()

    saved_states=[]; saved_times=[]
    times=[]; iH_h=[]; iLi_h=[]; SLi_h=[]; SH2_h=[]
    cHL_h=[]; cLiR_h=[]; V_h=[]; OCV_h=[]; Ecat_h=[]; Ean_h=[]
    pH0_h=[]; NT_C_h=[]; HT_bal_h=[]
    snapshots=[]

    mol_H=0.0; mol_Li=0.0; mol_charge=0.0; mol_HT_anode=0.0
    step_n_count=0; t=0.0; wall0=time.time()
    cathode_printed=False; stop_reason="max_sim_time reached"

    if verbose:
        print(f"  Q_Li_max={Q_Li_max:.4f} mol/m^2 ({Q_Li_max*F/36000:.3f} mAh/cm^2)  "
              f"ETA_MODE={ETA_MODE}  R_ohmic={R_ohmic*1e4*1e3:.2f} mOhm cm^2")
        for nm,sg in sigma_layers.items():
            print(f"    sigma {nm:6s}: model {sg/100:.3e} S/cm   spec(-20C) {SPEC_SIGMA[nm]/100:.1e} S/cm")
        print(f"  ANODE_PH_NERNST={ANODE_PH_NERNST}  T={T:.2f} K  "
              f"pKw={eq.pKw(T):.3f}  pKb={eq.pKb_NH3(T):.3f}  "
              f"NH3={eq.nh3_molarity(NH3_WT,RHO_SOLN):.0f} mol/m^3")
        hdr=(f"  {'t(s)':>7}  {'iH':>7}  {'iLi':>7}  {'SOC_Li%':>9}  "
             f"{'SOC_H2%':>9}  {'NH4_L':>8}  {'pH_L':>6}  {'cLi_R':>8}  "
             f"{'V(V)':>7}  {'wall':>6}")
        print(hdr); print("  "+"-"*(len(hdr)-2))

    i_ref=None; i_zero=0.001; energy_J=0.0
    i_h=[]; Q_h=[]; post_h=[]
    stopped=False; t_stop=None; mol_charge_stop=0.0; energy_stop=0.0
    mol_Li_stop=0.0; mol_H_stop=0.0
    while t<max_sim_time and not (stopped and t>=t_stop+post_stop_time):
        if load:
            i_app=solve_load_current(cNH4[0],cOH[0],cLi[-1],Q_Li_remain,Q_H2_stored)
            # electrode-sustainable cap (inactive until a reactant runs out)
            Li_avail=((cLi[-1]-3.5*c_floor)*dx/dt
                      +DF["Li"][-1]*max(cLi[-2]-cLi[-1],0.0)/dx)
            H2_avail=2.0*(Q_H2_stored-2e-4*Q_H2_max)/dt
            i_app=max(0.0,min(i_app,F*max(Li_avail,0.0),F*max(H2_avail,0.0)))
            if i_ref is None:
                i_ref=max(i_app,1e-12); i_zero=1e-3*i_ref
                if verbose:
                    print(f"  LOAD: R_load={R_load} Ohm*m^2  initial i={i_app:.4f} A/m^2"
                          f"  ETA_MODE={ETA_MODE}")
        iH,iLi,ic,JHl,JLir,JH2l=get_currents(cNH4[0],cH2[0],cLi[-1],
                                              Q_Li_remain,Q_H2_stored)
        dp=dphi(cNH4,cOH,cLi,cBF4,cSO4,ic)
        dt=adaptive_dt(dp,JHl,JLir,abs(ic),dt)
        if not stopped and t+dt>max_sim_time: dt=max(max_sim_time-t,DT_MIN)
        # 1) transport (anode reaction applied to H_T below, not here)
        if SOLVER=="en":
            Cn,phi_n=en_solve(np.vstack([cNH4,cOH,cLi,cBF4,cSO4]),phi_el,dt)
            if Cn is None:
                stop_reason="electroneutral solve failed (ion inventory exhausted?)"; break
            cNH4,cOH,cLi,cBF4,cSO4=Cn; phi_el=phi_n
            dp=(phi_el[1:]-phi_el[:-1])/dx
            cLi[-1]=max(cLi[-1]-dt*JLir/dx,EN_FLOOR)     # cathode Li+ source/sink
            cNH3=step(cNH3,DF["NH3"],0,dp,dt,0.0,0.0)
            cH2 =step(cH2, DF["H2"], 0,dp,dt,JH2l,0.0,cap=cH2_cap)
        else:
            cNH4=step(cNH4,DF["NH4"],zNH4,dp,dt,0.0,0.0)
            cOH =step(cOH, DF["OH"], zOH, dp,dt,0.0,0.0,floor=OH_FLOOR)
            cNH3=step(cNH3,DF["NH3"],0,   dp,dt,0.0,0.0)
            cLi =step(cLi, DF["Li"], zLi, dp,dt,0.0,JLir)
            cBF4=step(cBF4,DF["BF4"],zBF4,dp,dt,0.0,0.0)
            cSO4=step(cSO4,DF["SO4"],zSO4,dp,dt,0.0,0.0)
            cH2 =step(cH2, DF["H2"], 0,   dp,dt,JH2l,0.0,cap=cH2_cap)
        # 2-3) components + anode reaction on H_T
        N_T=cNH3+cNH4; H_T=cNH4-cOH
        H_T[0]+=JHl*dt/dx      # H3O+ not transported (PENDING-P14)
        mol_HT_anode+=JHl*dt
        # 4) re-speciate aqueous nodes
        NH4a,NH3a,OHa,_=eq.speciate_fast(N_T[act],H_T[act],KW,KB,cOH[act])
        cNH4[act]=NH4a; cNH3[act]=NH3a; cOH[act]=OHa

        if mode=="charge":
            Q_Li_remain-=iLi*dt/F; Q_H2_stored+=iH*dt/(2*F)
        else:
            Q_Li_remain+=iLi*dt/F; Q_H2_stored-=iH*dt/(2*F)
        Q_Li_remain=np.clip(Q_Li_remain,0,Q_Li_max)
        Q_H2_stored=np.clip(Q_H2_stored,0,Q_H2_max)
        t+=dt; step_n_count+=1
        mol_H+=iH*dt/F; mol_Li+=iLi*dt/F; mol_charge+=abs(ic)*dt/F

        if snap_idx<len(snap_set) and t>=snap_set[snap_idx]:
            _,_,Ecat_s,Ean_s=compute_voltage(cNH4[0],cOH[0],cLi[-1],
                                             Q_Li_remain,Q_H2_stored,mode)
            eta_s,phi_s,valid=compute_eta(dp,Ecat_s,Ean_s)
            snapshots.append(dict(
                t=t,mode=mode,cH=cNH4.copy(),cNH4=cNH4.copy(),cOH=cOH.copy(),
                cNH3=cNH3.copy(),pH=pH_profile(cOH),
                cLi=cLi.copy(),cBF4=cBF4.copy(),cSO4=cSO4.copy(),cH2=cH2.copy(),
                SOC_Li=Q_Li_remain/Q_Li_max*100,SOC_H2=Q_H2_stored/Q_H2_max*100,
                eta=eta_s.copy(),phi=phi_s.copy(),Ecat=Ecat_s,Ean=Ean_s,
                eta_valid=valid))
            snap_idx+=1

        if t>=next_save or t>=max_sim_time:
            next_save+=SAVE_DT_S; dt_hist.append(dt)
            SLi=Q_Li_remain/Q_Li_max*100; SH2=Q_H2_stored/Q_H2_max*100
            V_now,OCV_now,Ecat,Ean=compute_voltage(cNH4[0],cOH[0],cLi[-1],
                                                   Q_Li_remain,Q_H2_stored,mode)
            if load: V_now=abs(ic)*R_load
            post_h.append(stopped)
            pH0=-np.log10(KW/(cOH[0]/1000.0))
            saved_states.append(np.hstack([cNH4,cLi,cBF4,cSO4,cH2,cOH,cNH3,
                                           [Q_Li_remain],[Q_H2_stored]]))
            saved_times.append(t); saved_dp.append(dp.copy())
            times.append(t); iH_h.append(iH); iLi_h.append(iLi)
            i_h.append(abs(ic)); Q_h.append(mol_charge*F/36000)
            SLi_h.append(SLi); SH2_h.append(SH2)
            cHL_h.append(cNH4[0]/1000); cLiR_h.append(cLi[-1]/1000)
            V_h.append(V_now); OCV_h.append(OCV_now)
            Ecat_h.append(Ecat); Ean_h.append(Ean); pH0_h.append(pH0)
            NT_C_h.append(np.sum(cNH3[mask_C]-C_FLOOR)*dx)   # NH3 leak
            HT_bal_h.append(HT_total()-HT_inv0-mol_HT_anode)
            if verbose:
                w=time.time()-wall0
                print(f"  {t:7.1f}  {iH:7.4f}  {iLi:7.4f}  {SLi:9.3f}  "
                      f"{SH2:9.3f}  {cNH4[0]:8.3f}  {pH0:6.2f}  {cLi[-1]:8.3f}  "
                      f"{V_now:7.3f}  {w:5.0f}s")
            if np.isnan(cNH4).any(): stop_reason="NaN"; break

        V_now,_,_,_=compute_voltage(cNH4[0],cOH[0],cLi[-1],
                                    Q_Li_remain,Q_H2_stored,mode)
        if load: V_now=abs(ic)*R_load
        energy_J+=V_now*abs(ic)*dt
        reason=None
        if not stopped:
            if mode=="charge" and SOLVER=="en" and t>10 and \
               float(np.mean(cNH4[mask_B]))<0.02*NH4_B0:
                reason="NH4+ (proton) inventory in SLM-B exhausted"
            if mode=="discharge" and SOLVER=="en" and t>10 and \
               float(np.mean(cLi[mask_B]))<0.02*max(LI_B0,1.0):
                reason=reason or "Li+ inventory in SLM-B exhausted"
            cmax=max(float(np.max(cLi)),float(np.max(cNH4)),float(np.max(cOH)),
                     float(np.max(cBF4)),float(np.max(cSO4)))
            if cmax>C_SAT and t>10:
                reason=f"electrolyte saturation (c > {C_SAT/1000:.1f} M)"
            if load and t>10 and abs(ic)<I_MIN_FRAC*i_ref:
                reason=reason or f"load current < {I_MIN_FRAC*100:.0f}% of initial"
            if mode=="charge":
                if V_now>V_cut_chg and t>10:
                    reason=reason or f"V_charge > {V_cut_chg}V (V={V_now:.3f}V)"
                if cNH4[0]<c_floor_H_anode and t>10:
                    reason=reason or "NH4+ at anode depleted"   # rarely triggers (PENDING-P14)
                if Q_H2_stored>=0.999*Q_H2_max and t>10:
                    reason=reason or "H2 storage full"
                if Q_Li_remain/Q_Li_max<1e-4 and not cathode_printed:
                    if verbose: print(f"  [INFO] Cathode solid depleted at t={t:.1f}s")
                    cathode_printed=True
                if iH<i_zero and iLi<i_zero and t>50:
                    reason=reason or "currents zero"
            else:
                if V_now<V_cut_dis and t>10:
                    reason=reason or f"V_discharge < {V_cut_dis}V (V={V_now:.3f}V)"
                if cLi[-1]<c_floor_Li_cath and t>10:
                    reason=reason or "Li+ at cathode depleted"
                if Q_H2_stored<=H2_EMPTY*max(Q_H2_start,1e-30) and t>10:   # 63.3
                    reason=reason or "H2 storage empty"
                if Q_Li_remain>=Q_Li_max-H2_EMPTY*max(Q_Li_max-Q_Li_start,1e-30) and t>10:   # 63.3
                    reason=reason or "cathode solid full"
                if iH<i_zero and iLi<i_zero and t>50:
                    reason=reason or "currents zero"

        if reason is not None and not stopped:
            stopped=True; stop_reason=reason; t_stop=t
            mol_charge_stop=mol_charge; energy_stop=energy_J
            mol_Li_stop=mol_Li; mol_H_stop=mol_H
            if post_stop_frac: post_stop_time=max(post_stop_frac*t,POST_MIN_S)
            if verbose and post_stop_time>0:
                print(f"  [STOP] {reason} at t={t:.1f}s -- continuing {post_stop_time:.1f}s (post-stop)")
            if post_stop_time<=0: break
    if auto_snap:
        # candidates: every saved state + the final state
        c_states=saved_states+[np.hstack([cNH4,cLi,cBF4,cSO4,cH2,cOH,cNH3,
                                          [Q_Li_remain],[Q_H2_stored]])]
        c_times=saved_times+[t]; c_dp=saved_dp+[dp.copy()]
        picked=[]
        for frac in (0.1,0.25,0.5,0.75,1.0):
            k=int(np.argmin(np.abs(np.asarray(c_times)-frac*t)))
            if k not in picked: picked.append(k)
        for k in picked:
            st=c_states[k]; blk=lambda b: st[b*Nx:(b+1)*Nx].copy()
            sNH4,sLi,sBF4,sSO4,sH2,sOH,sNH3=(blk(b) for b in range(7))
            sQLi,sQH2=st[7*Nx],st[7*Nx+1]
            _,_,Ecat_s,Ean_s=compute_voltage(sNH4[0],sOH[0],sLi[-1],sQLi,sQH2,mode)
            eta_s,phi_s,valid=compute_eta(c_dp[k],Ecat_s,Ean_s)
            snapshots.append(dict(
                t=c_times[k],mode=mode,cH=sNH4,cNH4=sNH4,cOH=sOH,cNH3=sNH3,
                pH=pH_profile(sOH),cLi=sLi,cBF4=sBF4,cSO4=sSO4,cH2=sH2,
                SOC_Li=sQLi/Q_Li_max*100,SOC_H2=sQH2/Q_H2_max*100,
                eta=eta_s,phi=phi_s,Ecat=Ecat_s,Ean=Ean_s,eta_valid=valid))

    save_end_state(output_dir,cNH4,cOH,cNH3,cLi,cBF4,cSO4,cH2,
                   Q_Li_remain,Q_H2_stored,t)
    t_total=t
    if not stopped:
        t_stop=t; mol_charge_stop=mol_charge; energy_stop=energy_J
        mol_Li_stop=mol_Li; mol_H_stop=mol_H
    mAh_with_tail=mol_charge*F/36000; energy_with_tail=energy_J/3.6/1e4
    # reported metrics are AT the stop condition
    t=t_stop; energy_J=energy_stop
    mAh_Li=mol_Li_stop*F/36000; mAh_H=mol_H_stop*F/36000; mAh_total=mol_charge_stop*F/36000
    pH_end=pH_profile(cOH)

    if verbose:
        print(f"\n  Stop: {stop_reason}")
        print(f"  Final SOC: Li={Q_Li_remain/Q_Li_max*100:.2f}%  "
              f"H2={Q_H2_stored/Q_H2_max*100:.2f}%")
        print(f"  Capacity:  total={mAh_total:.4f}  Li={mAh_Li:.4f}  "
              f"H={mAh_H:.4f}  mAh/cm^2")
        print(f"  pH: anode face {pH_end[0]:.2f}   SLM-H mean "
              f"{np.nanmean(pH_end[mask_A]):.2f}   SLM-B mean "
              f"{np.nanmean(pH_end[mask_B]):.2f}")
        print(f"  NH3 in SLM-Li (allowed in model_63) = {NT_C_h[-1]:.3e} mol/m^2")
        print(f"  dt: median {np.median(dt_hist) if dt_hist else dt:.3g} s  (steps {step_n_count})")
        if load:
            print(f"  LOAD summary: runtime={t:.1f}s  i: {i_ref:.4f} -> {abs(ic):.4f} A/m^2"
                  f"  energy={energy_J/3.6/1e4:.5f} mWh/cm^2")
        print(f"  H_T balance residual = {HT_bal_h[-1]:.3e} mol/m^2 "
              f"(anode H_T passed {mol_HT_anode:.3e})")

    _make_plots(cNH4,cOH,cNH3,cLi,cBF4,cSO4,cH2,
                Q_Li_remain/Q_Li_max*100,Q_H2_stored/Q_H2_max*100,
                times,iH_h,iLi_h,SLi_h,SH2_h,cHL_h,cLiR_h,pH0_h,
                mode_label,t,output_dir,V_h=V_h,OCV_h=OCV_h,i_app=i_app,
                V_cut=(V_cut_chg,V_cut_dis),Q_h=Q_h,i_h=i_h,R_load=R_load,
                post_h=post_h,t_stop=t_stop)

    gif_frames=[]
    if save_frames and len(saved_states)>1:
        gif_frames=_make_frames(saved_states,saved_times,Q_Li_max,Q_H2_max,
                                mode_label,(f"load R={R_load} Ohm*m^2" if load else i_app),
                                frames_dir,cycle_label=cycle_label)

    return dict(
        mode=mode_label,t_end=t,stop_reason=stop_reason,
        R_load=R_load,i_hist=i_h,Q_hist=Q_h,energy_mWh=energy_J/3.6/1e4,
        post_hist=post_h,t_stop=t_stop,t_total=t_total,
        R_ohmic=R_ohmic,sigma_layers=sigma_layers,n_steps=step_n_count,
        mAh_with_tail=mAh_with_tail,energy_mWh_with_tail=energy_with_tail,
        i_initial=(i_ref if load else i_app),
        mAh_Li=mAh_Li,mAh_H=mAh_H,mAh_total=mAh_total,
        SOC_Li_final=Q_Li_remain/Q_Li_max*100,
        SOC_H2_final=Q_H2_stored/Q_H2_max*100,
        output_dir=output_dir,
        times=times,iH_hist=iH_h,iLi_hist=iLi_h,
        SOC_Li_hist=SLi_h,SOC_H2_hist=SH2_h,
        cH_left_hist=cHL_h,cLi_right_hist=cLiR_h,
        V_hist=V_h,OCV_hist=OCV_h,Ecat_hist=Ecat_h,Ean_hist=Ean_h,
        pH_anode_hist=pH0_h,NT_SLMLi_hist=NT_C_h,HT_balance_hist=HT_bal_h,
        pH_profile=pH_end,cNH3=cNH3,cOH=cOH,cNH4=cNH4,
        Q_Li_max=Q_Li_max,Q_H2_max=Q_H2_max,
        gif_frames=gif_frames,snapshots=snapshots,i_app=i_app,
    )

# =============================================================================
# PLOT HELPER
# =============================================================================
def _shade(ax):
    ax.axvline(L_A*1e6,ls=":",lw=1.2,color="k")
    ax.axvline((L_A+L_B)*1e6,ls=":",lw=1.2,color="k")

def _make_plots(cNH4,cOH,cNH3,cLi,cBF4,cSO4,cH2,SOC_Li,SOC_H2,
                times,iH_h,iLi_h,SLi_h,SH2_h,cHL_h,cLiR_h,pH0_h,
                mode,t,output_dir,V_h=None,OCV_h=None,i_app=1.0,
                V_cut=(V_CUTOFF_CHARGE,V_CUTOFF_DISCHARGE),Q_h=None,i_h=None,
                R_load=None,post_h=None,t_stop=None):
    tag=f"{mode}_t{t:.0f}s"
    head=f"{TAG}  t={t:.0f}s  {mode}  SOC_Li={SOC_Li:.2f}%  SOC_H2={SOC_H2:.2f}%"

    fig,ax=plt.subplots(figsize=(9,5))
    for c,lbl,lw in ((cNH4,"NH4+",2),(cLi,"Li+",2),(cBF4,"BF4-",1.5),
                     (cSO4,"SO4^2-",1.5),(cH2,"H2",1.5),(cOH,"OH-",1.5)):
        ax.plot(x_um,c/1000,lw=lw,label=lbl)
    ax.plot(x_um,cfix_H/1000,"--",lw=1,color="gray",label="SO3_fix (SLM-H)")
    ax.plot(x_um,cfix_Li/1000,"--",lw=1,color="saddlebrown",label="SO3_fix (SLM-Li)")
    _shade(ax); ax.set_xlabel("x (um)"); ax.set_ylabel("c (M)")
    ax.set_title(head); ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(os.path.join(output_dir,f"profiles_{tag}.png"),dpi=300); plt.close(fig)

    # speciation (log) + pH
    fig,(a1,a2)=plt.subplots(1,2,figsize=(13,5))
    H3O=np.zeros(Nx); H3O[ACTIVE]=KW/(cOH[ACTIVE]/1000.0)*1000.0
    a1.semilogy(x_um,np.maximum(water_profile(),1e-14),lw=2,ls="--",
                color="tab:cyan",label="H2O (solvent, const.)")
    for c,lbl in ((cNH3,"NH3"),(cNH4,"NH4+"),(cOH,"OH-"),(H3O,"H3O+")):
        a1.semilogy(x_um,np.maximum(c,1e-14),lw=1.8,label=lbl)
    a1.set_ylim(1e-14,1e5); a1.set_xlim(0,L*1e6); _shade(a1)
    a1.set_xlabel("x (um)"); a1.set_ylabel("c (mol/m$^3$)")
    a1.set_title("Ammonia-water speciation (SLM-Li: equilibria off)")
    a1.legend(fontsize=8)
    a2.plot(x_um,pH_profile(cOH),lw=2,color="tab:blue")
    a2.axhline(eq.pKw(T)/2,ls="--",lw=0.8,color="gray",label="neutral")
    _shade(a2); a2.set_xlim(0,L*1e6)
    a2.set_xlabel("x (um)"); a2.set_ylabel("pH"); a2.set_title("pH(x)")
    a2.legend(fontsize=8)
    fig.suptitle(head); fig.tight_layout()
    fig.savefig(os.path.join(output_dir,f"speciation_{tag}.png"),dpi=300); plt.close(fig)

    fig,axes=plt.subplots(3,1,figsize=(9,9),sharex=True)
    axes[0].plot(times,iH_h,lw=2,label="i_H (anode)"); axes[0].plot(times,iLi_h,lw=2,label="i_Li (cathode)")
    axes[0].set_ylabel("Current (A/m^2)"); axes[0].legend()
    axes[1].plot(times,SLi_h,lw=2,label="SOC_Li %"); axes[1].plot(times,SH2_h,lw=2,label="SOC_H2 %")
    axes[1].set_ylabel("SOC (%)"); axes[1].legend()
    axes[2].plot(times,pH0_h,lw=2,color="tab:blue"); axes[2].set_ylabel("pH at anode face")
    axes[2].set_xlabel("t (s)")
    fig.suptitle(f"{TAG}  {mode}"); fig.tight_layout()
    fig.savefig(os.path.join(output_dir,f"SOC_{tag}.png"),dpi=300); plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(12,4))
    axes[0].plot(times,[c*1000 for c in cHL_h],lw=2,color="steelblue")
    axes[0].set_xlabel("t (s)"); axes[0].set_ylabel("NH4+ at x=0 (mM)"); axes[0].set_title("NH4+ at anode face")
    axes[1].plot(times,[c*1000 for c in cLiR_h],lw=2,color="orange")
    axes[1].set_xlabel("t (s)"); axes[1].set_ylabel("cLi at x=L (mM)"); axes[1].set_title("Li+ at cathode face")
    fig.tight_layout(); fig.savefig(os.path.join(output_dir,f"face_conc_{tag}.png"),dpi=300); plt.close(fig)

    if V_h is not None and len(V_h)>1:
        Q_cum=Q_h if Q_h else [i_app*tt/3600/10 for tt in times]
        fig,ax=plt.subplots(figsize=(9,5))
        color="steelblue" if mode=="charge" else "orange"
        ax.plot(Q_cum,V_h,lw=2,color=color,label=f"{mode} V(t)")
        ax.plot(Q_cum,OCV_h,lw=1.5,ls="--",color="gray",label="OCV (Nernst)")
        ax.axhline(V_cut[0],ls=":",color="red",lw=1,label=f"V_cutoff_charge={V_cut[0]}V")
        ax.axhline(V_cut[1],ls=":",color="blue",lw=1,label=f"V_cutoff_discharge={V_cut[1]}V")
        ax.set_xlabel("Cumulative capacity (mAh/cm^2)"); ax.set_ylabel("Cell voltage (V)")
        ax.set_title(f"{TAG}  V-Q  {mode}  SOC_Li={SOC_Li:.1f}%  SOC_H2={SOC_H2:.1f}%"
                     f"  [anode pH-Nernst={ANODE_PH_NERNST}]")
        ax.legend(fontsize=8); ax.grid(True,alpha=0.3); fig.tight_layout()
        fig.savefig(os.path.join(output_dir,f"VQ_{tag}.png"),dpi=300); plt.close(fig)
    if mode=="load" and i_h:
        fig,ax=plt.subplots(2,1,figsize=(9,7),sharex=True)
        tt=np.asarray(times); pp=np.asarray(post_h if post_h else [False]*len(tt),bool)
        k=int(np.argmax(pp)) if pp.any() else len(tt)
        Vh=np.asarray(V_h); ih=np.asarray(i_h)
        ax[0].plot(tt[:k],Vh[:k],lw=2,color="orange",label="V = i*R_load")
        if k<len(tt):
            ax[0].plot(tt[max(k-1,0):],Vh[max(k-1,0):],lw=2,ls="--",color="orange",
                       label="after stop (post-stop)")
            for a in ax: a.axvline(t_stop,ls=":",color="k",lw=1)
        ax[0].plot(tt,OCV_h,lw=1.2,ls=":",color="gray",label="OCV")
        ax[0].axhline(V_cut[1],ls=":",color="blue",lw=1,label=f"V_cutoff={V_cut[1]}V")
        ax[0].set_ylabel("V (V)"); ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)
        ax[1].plot(tt[:k],ih[:k],lw=2,color="tab:red")
        if k<len(tt): ax[1].plot(tt[max(k-1,0):],ih[max(k-1,0):],lw=2,ls="--",color="tab:red")
        ax[1].set_ylabel("i (A/m$^2$)"); ax[1].set_xlabel("t (s)"); ax[1].grid(alpha=0.3)
        fig.suptitle(f"{TAG}  load discharge  R_load={R_load} Ohm*m$^2$  runtime={t:.1f}s")
        fig.tight_layout()
        fig.savefig(os.path.join(output_dir,f"load_{tag}.png"),dpi=200); plt.close(fig)
    print(f"  Plots saved -> {output_dir}/")

# =============================================================================
# PENDING-P13: next suggested step -- zero-current sigma and transference
#              per layer vs spec targets
# STANDALONE ENTRY POINT
# =============================================================================
if __name__ == "__main__":
    result = run_simulation(
        mode="discharge", i_app=1.0, x_max=0.001, SOC_Li_init=0.05,
        max_sim_time=2e5, output_dir=None, load_file=None,      # 63.3: was 2000 s (model_57 era)
        save_frames=True, verbose=True, cycle_label="standalone",
    )
    if result["gif_frames"]:
        gif_path = os.path.join(result["output_dir"],"animation_discharge.gif")
        imageio.mimsave(gif_path,result["gif_frames"],duration=0.4)
        print(f"Animation -> {gif_path}")
