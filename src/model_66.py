# model_66.py
# Version 66 (2026-11-25). Built on model_65. ION RESTRICTIONS LIMITED TO SLM-Li.
#   Intent (Alvaro): the aqueous NH3 electrolyte carries its ions everywhere on
#   the anode side; only water and NH4+ (and the aqueous sulfate solution) are
#   kept out of SLM-Li and the cathode pores, by low D.
#   - Anode pores: same electrolyte as SLM-H, 1.5 M (NH4)2SO4 in 28 wt% NH3
#     (model_65 had plain NH3 solution, ANODE_PORE_AS = 0).
#   - SLM-H: SO4^2-, BF4- and OH- now MOBILE (SLM-B gel values; model_57-65
#     blocked SO4/BF4 at 1e-18 and suppressed OH- at 1e-11, an inherited
#     'fixed-charge membrane' assumption). SLM-H is no longer a single-ion
#     conductor.
#   - Li+ in SLM-H stays blocked (V8 spec: Li+ rejection > 99%; BLOCK_LI_SLMH).
#   - SLM-Li / cathode pores: NH4+ and OH- (water) excluded.
#   - 66.4: GIF/frames: large colour-coded badge with cycle + half-cycle and time (h);
#     anode-zoom legend no longer says SO4^2- is blocked in SLM-H (mobile since 66).
#   - 66.3: rebuild_D() no longer re-blocks A- (BF4-) in SLM-H. The runners call it,
#     so cycler/loader runs of 66-66.2 had A- blocked there (charge 0.2216 vs
#     0.2164 mAh/cm2 intended). load_end_state warns on states from other models.
#     Unused switches marked; stale docstrings fixed.
#   - 66.2: numerics only: stable logistic (scipy expit/log_expit) for x_Li, f_H
#     and |w|,|u| <= LOGIT_MAX = 30 -> removes the exp-overflow warning and the
#     singular Jacobian in the post-stop tail (empty anode). Results unchanged.
#   - 66.1: SO4^2- in SLM-Li back to D = 1e-15 (model_57-62 value; model_63-66
#     used 1e-18). Not excluded by intent; sqrt(D t) ~ 2.4 um over a 1.6 h charge.
#     Result: charge 7,792 s, 0.216 mAh/cm2 (66 with 1e-18: 0.208), ends on the
#     3.2 V cutoff; Li+ in SLM-B 4.6 M (below the 5 M cap); ~0.65 M SO4^2- enters
#     SLM-Li by the end of charge, paired with Li+ (2.8 M there).
# RESULTS 66 (1 A/m^2): charge 7,492 s, 0.208 mAh/cm2 (model_65: 0.085; model_64:
#   0.158), CE 99.9%, V 2.854 -> 3.197 V. The (NH4)2SO4 in SLM-H and the anode
#   pores now joins the exchange (NH4+ 3 -> 1.4 M there; SO4^2- migrates into
#   SLM-B and pairs with Li+). Charge ends when Li+ in SLM-B reaches C_SAT = 5 M
#   (placeholder; ~2.5 M SO4^2- there, above Li2SO4 solubility in water -- P5).
#   Without the cap: 0.214 mAh/cm2, then the 3.2 V cutoff, with 1.36 M NH4+
#   still unused in SLM-H and the anode pores.
# ---- model_65 ----
# model_65.py
# Version 65 (2026-11-20). POROUS ANODE + POROUS CATHODE. Built on model_64.
#   (developed as "64b"; renamed model_65)
#   - Geometry: [ANODE 27 um | SLM-H 11 | SLM-B 20 | SLM-Li 11 | CATHODE 30 um]
#     = 99 um, Nx = 199 (dx = 0.5 um). Anode: V8 25-30 um AC + NiMoS + PTFE + PEO,
#     porosity EPS_AN = 0.33 (V8 30-35 %).
#   - Anode pores filled with AQUEOUS AMMONIA (28 wt% NH3 solution), no salt
#     (ANODE_PORE_AS = 0; set > 0 to fill them with (NH4)2SO4 like SLM-H).
#     Acid-base equilibria ON in the pores (NH4+ = OH- ~ 16 mM at pH ~ 11.6).
#     Free-solution D (aqueous) x eps^BRUGG.
#   - Distributed anode reaction in every anode node, written on H_T:
#       charge   (reduction): 2 H2O + 2e- -> H2(stored) + 2 OH-
#       discharge (oxidation): H2(stored) + 2 NH3 -> 2 NH4+ + 2e-
#     BV: i_k = i0 [exp(a f eta) - (c_NH4/c_ref) exp(-(1-a) f eta)],
#     eta = phi_s,an - phi_l - (E0_AN - 0.5 VT ln f_H). The NH4+ activity in the
#     reduction branch gives the Nernst term VT ln(c_NH4/c_ref) at equilibrium
#     (same Nernst as model_63's planar anode). Unknown per node: logit(f_H,new).
#     Hydrogen stored per node (adsorbed; capacity Q_H2_max/NA, N/P = 1);
#     dissolved H2 no longer produced.
#   - Two solid potentials (phi_s,an, phi_s,cat), both uniform; V = phi_s,cat -
#     phi_s,an. Load mode: V = I R_load directly (anode Nernst barrier inside).
#   - H_T and NH4+ inventories weighted by porosity.
# VALIDATION / RESULTS 65 (1 A/m^2):
#   * plain NH3 pores (default): charge stops on the 3.2 V cutoff at 3,062 s,
#     0.085 mAh/cm2 (64a: 5,696 s, 0.158). Cause: thermodynamics, not capacity.
#     Pore NH4+ ~20 mM (pH ~12) instead of 3 M -> anode equilibrium potential
#     ~117 mV lower (VT ln(c_NH4/c_ref), i.e. the pH-Nernst shift of H+/H2) ->
#     cell V higher. Cutoff lifted to 3.6 V: 5,696 s, 0.158 mAh/cm2 (unchanged
#     capacity), V 2.930 -> 3.259 V.
#   * pores filled with SLM-H salt (ANODE_PORE_AS = 1500): reproduces 64a
#     (5,696 s, 0.158 mAh/cm2, V 2.848 -> 3.196 V).
#   * plain-NH3 pores: sigma_eff 8.4e-4 S/cm, R_ion(anode) 3.3 Ohm cm2; stored-H
#     non-uniformity ~3% (separator side fills first). ~-52 mV junction potential
#     at the anode|SLM-H interface (3 M NH4+ vs ~20 mM).
#   * the pores pick up ~5 mM SO4^2- over a charge through the SLM-H blocking face
#     (same low-D leak as P16); visible here because the pore salt is ~0.
#   * proton balance 5e-9 mol/m2; CE 99.9%; 2 cycles: 0.085 -> 0.104 mAh/cm2 to
#     the cutoff (pore pH drifts 12.06 -> 11.82, not yet periodic).
#   * load R = 1.4/2.8/5.6/14 Ohm m2 (after a cutoff-limited charge): 1,362 /
#     2,726 / 5,459 / 13,687 s, 0.085 mAh/cm2.
# ---- 64a (porous cathode) ----
# model_64.py
# Version 64 (64a, 2026-11-20). POROUS CATHODE. Built on model_63 (63.3).
#   - Geometry: [anode node | SLM-H 11 | SLM-B 20 | SLM-Li 11 | CATHODE 30 um]
#     (V8: cathode 30 um, porosity 22-28% -> EPS_CATH = 0.25). Nx = 145
#     (dx = 0.5 um). The anode is still a planar boundary node (65 later).
#   - Cathode pores are filled with the AMMONIA (NH3, non-aqueous) electrolyte,
#     continuous with SLM-Li: Li+, A- (TFSI- slot) and NH3; no water, no NH4+,
#     no OH-/SO4^2- (blocked); acid-base equilibria off. Li-salt concentration in
#     the pores = SLM-Li LiTFSI (CATH_PORE_LIX, PLACEHOLDER: not given by Planck).
#     NH3 in the pores = same molarity as in SLM-Li (NH3_CATH_PORE).
#   - Porous-electrode transport: storage eps*c, effective D = D*eps^BRUGG
#     (Bruggeman 1.5) in the cathode; tortuosity from ek_sim can replace it.
#   - Distributed Butler-Volmer reaction in every cathode node:
#       i_k = i0_k [exp(a f eta) - (c_Li/c_ref) exp(-(1-a) f eta)],
#       eta = phi_s - phi_l - U(x_k),  U = E0 - VT ln(x/(1-x))   (local Nernst)
#     i0 from the V8 R_ct (cathode half, 7.5 mOhm cm2) spread over the depth.
#     Local solid state x_Li(x) per node (no solid diffusion inside particles).
#     Solid phase phi_s uniform (sigma_s >> sigma_l assumed; carbon black +
#     MXene collector) -- one unknown.
#   - BOTH electrode reactions are now INSIDE the electroneutral Newton step
#     (anode: NH4+ source at x = 0; cathode: Li+ sources in the pores), with
#     the total current as a constraint. The charge balance closes at every
#     node: FIXES the non-neutral anode node of model_63 (NH4+ reached 5 M at
#     x = 0 at C/5). x_new is implicit in the reaction (Nernst barrier keeps
#     0 < x < 1).
#   - Cell voltage V = phi_s,cat - phi_s,an from the solve: includes the
#     junction (diffusion) potentials of the layered electrolyte and the Li+
#     activity term at the cathode (model_63 used OCV +- eta +- i R_ohm).
#     Expect ~tens of mV difference vs model_63 from these terms.
#   - Load mode: the current is an unknown of the same Newton step
#     (phi_s,cat - E_an(H2 left) - (R_ct/2 + R_load) I = 0, H2 implicit):
#     the end-of-discharge collapse comes out of the anode Nernst barrier.
#   - Only SOLVER="en" (legacy explicit path removed).
#   - New outputs: x_Li(x) and reaction-current profiles, "charge front"
#     depth, depth_<tag>.png; end_state carries the x_Li(x) profile.
#   - New stops: "cathode solid empty" (charge), "Li+ in cathode pores
#     depleted" (discharge); "Newton failed" after 10 step-size reductions.
#   - Proton (H_T) balance now counts NH4+ in every layer. Checked: NH4+ and
#     SO4^2- penetrate the first SLM-Li cell during a charge (~0.06 M NH4+,
#     ~0.09 M SO4^2- by the end; 3e-5 mol/m^2 = 0.5% of the charge). Cause: pure
#     diffusion through the blocking face, D = 2e-18 with SLM-B's 3 M right at the
#     surface (no partition coefficient). Same in model_63. Real fix = partition /
#     Donnan exclusion (P11); kinetic blocking alone always leaks (P16).
#   - Reports: report_64.py (report_63 + porous-cathode section 7, cathode rows); model_66 uses report_66.py.
# VALIDATION (64a, 1 A/m^2 unless stated):
#   * charge 5,696 s / 0.1582 mAh/cm2, discharge 0.1581, CE 99.9%  (model_63:
#     5,700 s / 0.1583) -- pore electrolyte has no NH4+, so the dual-ion limit
#     (NH4+ in SLM-B) is unchanged. Thin cathode (1 um, 2 nodes): 5,698 s, 0.1583.
#   * dt: DT_MAX 0.5 vs 2 s -> 5,696.06 vs 5,695.9 s. Proton balance 7e-9 mol/m2.
#   * C/5 (7.8 A/m2) discharge: 12.2 min, full 0.158 mAh/cm2, NH4+ at x = 0 stays
#     3.000 M (model_63: 5 M, non-neutral node, false saturation stop).
#   * Load R = 1.4/2.8/5.6/14 Ohm m2: 2,558/5,117/10,233/25,582 s, 0.158 mAh/cm2.
#   * Utilisation with depth (end of charge, spread = (max-min)/mean):
#       model sigma      : 0.04% (C/5), 0.2% (1C), 1.8% (10C)
#       spec-like sigma  : 0.7% (C/5), 3.4% (1C), 35% (10C; ends on 3.2 V cutoff)
#     -> with ideal Nernst and only ~4% of the cathode cycled, depth matters
#        only at high rate with low electrolyte conductivity.
#   * End-of-charge V = 3.196 V (model_63: 3.110 V): U(x) 3.119 + Li+ activity
#     in the pores 0.018 + junction potentials 0.069 - E_an 0.009 V. The top of
#     charge now sits at the 3.2 V V8 cutoff (cycle 2 ends on it, -0.2% capacity).
# Not in 64a: porous anode, solid-phase ohmic drop, Li diffusion inside MoS2
# particles, MnO plateau, concentrated-solution transport.
#
# ---- carried from model_63 ----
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
# Usage (standalone):  python model_66.py
# Usage (from cycler): from model_66 import run_simulation, generate_report

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.linalg import solve_banded
import scipy.sparse as sps
from scipy.sparse.linalg import spsolve
from scipy.special import expit, log_expit   # 66.2: overflow-free logistic
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os, time, json
import imageio.v2 as imageio
import warnings
warnings.filterwarnings('ignore', category=sps.SparseEfficiencyWarning)

import equilibrium_59 as eq
import sys as _sys

# 63.2: reports come from report_63.py (standalone; model_57 no longer used).
def generate_report(*args, **kwargs):
    import report_66
    return report_66.generate_report(*args, model=_sys.modules[__name__], **kwargs)

def generate_text_reports(*args, **kwargs):
    import report_66
    return report_66.generate_text_reports(*args, model=_sys.modules[__name__], **kwargs)

TAG = "EN_66"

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

ANODE_PH_NERNST       = False   # NOT USED since model_64 (kept so reports/runners still read it)
ETA_MODE              = "rct"     # "rct" (i*R_ct, spec) | "fixed" (0.35 V/electrode) | "bv"  PENDING-P12   # NOT USED since model_64 (kept so reports/runners still read it)
RCT_SPEC              = 1.5e-6    # Ohm m^2 = 15 mOhm cm^2 (V8 charge-transfer resistance)
EN_FLOOR              = 1e-12     # ion floor in the EN solver (absent ions ~0, so floors add no net charge)
SOLVER                = "en"      # "en": coupled electroneutral Newton solve (model_63) | "legacy": model_57-62 scheme   # NOT USED since model_64 (kept so reports/runners still read it)
OH_FLOOR              = 1e-9      # mol/m^3: OH- floor (the 1 mol/m^3 c_floor was a hidden base source at 3 M NH4+)   # NOT USED since model_64 (kept so reports/runners still read it)
NH3_IN_SLMLI          = True      # 63.3: SLM-Li starts with free NH3 (else it dilutes the gel 28 -> 22 wt%)
H2_EMPTY              = 1e-3      # 63.3: H2 empty at 0.1% of the H2 stored at the START of the half-cycle
DEBUG_NEWTON=False; _NEWTON_LOG=[]   # Newton diagnostics
C_SAT                 = 5000.0    # mol/m^3 saturation stop (PLACEHOLDER, ~LiOH solubility)
DT_MAX, DT_MIN        = 2.0, 1e-5 # adaptive time step bounds (s)
SAVE_DT_S             = 5.0       # history / frame interval (s)
THETA                 = 1.0       # diffusion time scheme: 1 = backward Euler, 0.5 = Crank-Nicolson   # NOT USED since model_64 (kept so reports/runners still read it)
I_MIN_FRAC            = 0.01      # load mode: stop when i < 1% of initial
POST_MIN_S            = 20.0      # minimum post-stop tail when post_stop_frac is used
E_SHE_VS_LI           = 3.04   # SHE vs Li/Li+
V_CUTOFF_CHARGE_PH    = 2.5    # PLACEHOLDER (PENDING-P3) for the pH-Nernst anode   # NOT USED since model_64 (kept so reports/runners still read it)
V_CUTOFF_DISCHARGE_PH = 0.5    # PLACEHOLDER (PENDING-P3) for the pH-Nernst anode   # NOT USED since model_64 (kept so reports/runners still read it)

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
L_E = 30e-6 #model_64: porous CATHODE (V8: 30 um, porosity 22-28 %)
L_N = 27e-6 #65: porous ANODE (V8: 25-30 um, porosity 30-35 %)
EPS_AN = 0.33
ANODE_PORE_AS  = 1500.0  # 66: anode pores = SLM-H electrolyte, 1.5 M (NH4)2SO4 (0 = plain NH3 solution)
ALPHA_AN = 0.5
ANODE_CONC_KINETICS = True
EPS_CATH = 0.25        # V8 22-28 %
BRUGG    = 1.5         # Bruggeman exponent: D_eff = D * eps^BRUGG
ALPHA_CATH = 0.5       # transfer coefficient (symmetric)
CATH_CONC_KINETICS = True   # Li+ activity in the cathodic (lithiation) branch
L   = L_N + L_A + L_B + L_C + L_E
X_NH = L_N; X_HB = L_N+L_A; X_BL = X_HB+L_B; X_LE = X_BL+L_C   # interfaces (m)
DX_TARGET = 0.5e-6
Nx  = int(round(L/DX_TARGET))+1
x    = np.linspace(0.0, L, Nx)
dx   = x[1] - x[0]
x_um = x * 1e6

mask_N = x <= X_NH + 1e-12                      # 65: porous ANODE
mask_A = (~mask_N) & (x <= X_HB + 1e-12)        # model_63: exclusive masks (a node at an
mask_B = (~(mask_N | mask_A)) & (x <= X_BL + 1e-12)   # interface was in two layers due to rounding)
mask_C = (~(mask_N | mask_A | mask_B)) & (x <= X_LE + 1e-12)
mask_E = ~(mask_N | mask_A | mask_B | mask_C)          # model_64: porous cathode
X_NH_IDX = int(np.where(mask_N)[0][-1])                # last anode node (anode|SLM-H interface)
ACTIVE = mask_N | mask_A | mask_B          # aqueous equilibria on (65: + anode pores)
IDX_N  = np.where(mask_N)[0]; NA_AN = len(IDX_N)
xN_um  = (X_NH - x[IDX_N])*1e6                 # depth into the anode from the separator
IDX_E  = np.where(mask_E)[0]; NE_CATH = len(IDX_E)
xE_um  = (x[IDX_E]-X_LE)*1e6                  # depth into the cathode from the separator
EPS = np.ones(Nx); EPS[mask_E] = EPS_CATH; EPS[mask_N] = EPS_AN     # electrolyte volume fraction

zNH4 = +1; zOH = -1; zLi = +1; zBF4 = -1; zSO4 = -2
C_FLOOR = 1.0; C_CAP = 2e4; CH2_CAP = 100.0

def _hm(a, b):
    a = np.maximum(a, 1e-30); b = np.maximum(b, 1e-30)
    return 2*a*b/(a+b)

# Water/ammonia exclusion from SLM-Li by low D (harmonic-mean face D).
# 1e-15 is NOT enough for NH3: with an 18.6 M step it fills the first
# SLM-Li node to ~3e3 mol/m^3 within ~90 s. 1e-18 keeps it < ~1 mol/m^3.
LOGIT_MAX = 30.0  # 66.2: |w|,|u| bound -> x_Li, f_H in [1e-13, 1-1e-13]; keeps the Jacobian non-singular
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
    "OH":  (2e-9,  2e-9,  D_EXCL),   # 66: mobile in SLM-H (was 1e-11); excluded SLM-Li
    "NH3": (1.5e-9, 1.5e-9, D_NH3_SLMLI), # neutral; allowed into SLM-Li (model_63)
    "Li":  (D_BLOCK if BLOCK_LI_SLMH else 1e-11, 8e-9,  1.2e-8),
    "BF4": (1e-9,  1e-9,  D_A_SLMLI),   # 66: mobile in SLM-H (was blocked); slot: BF4- (H, B) / TFSI- (Li)
    "SO4": (5e-10, 5e-10, 1e-15),         # 66: mobile in SLM-H; 66.1: SLM-Li = 1e-15 as in model_57-62 (63-66 had 1e-18)
    "H2":  (5e-9,  1e-13, 1e-15),
}

def _build_D():
    """face D (harmonic mean). Cathode pores: SLM-Li values (same NH3 electrolyte)
    times eps^BRUGG (effective, superficial)."""
    Df = {}
    for k in D_TABLE:
        n = node_D(k)
        Df[k] = _hm(n[:-1], n[1:])
    return Df

# 65: anode pores = free aqueous NH3 solution (dilute-solution D at 25 C; PLACEHOLDERS)
D_ANODE_PORE = {"NH4": 1.96e-9, "OH": 5.3e-9, "NH3": 2.0e-9, "Li": 1.03e-9,
                "BF4": 1.4e-9, "SO4": 1.07e-9, "H2": 5.0e-9}
CATH_D_SCALE = 1.0     # multiplies pore-electrolyte D in the cathode (sensitivity: spec sigma is ~19x lower)

def node_D(k):
    dA, dB, dC = D_TABLE[k]
    n = np.zeros(Nx); n[mask_A] = dA; n[mask_B] = dB; n[mask_C] = dC
    n[mask_E] = dC * EPS_CATH**BRUGG * (CATH_D_SCALE if k in ("Li","BF4","NH3") else 1.0)
    n[mask_N] = D_ANODE_PORE[k] * EPS_AN**BRUGG
    return n

DF = _build_D()

def rebuild_D():
    """Re-apply D_NH4_SLMLI / BLOCK_LI_SLMH / CATH_D_SCALE after changing them at runtime."""
    global DF
    D_TABLE["NH4"] = (2e-8, 5e-9, D_NH4_SLMLI)
    D_TABLE["Li"]  = ((D_BLOCK if BLOCK_LI_SLMH else 1e-11), 8e-9, 1.2e-8)
    D_TABLE["NH3"] = (1.5e-9, 1.5e-9, D_NH3_SLMLI)
    D_TABLE["BF4"] = (1e-9, 1e-9, D_A_SLMLI)   # 66.3: was (D_BLOCK, ...) -> re-blocked A- in SLM-H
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
    "CATH":   dict(LiX=1000.0, AS=0.0),      # model_64: cathode pores, NH3 + Li salt (PLACEHOLDER = SLM-Li)
    "ANODE":  dict(LiX=0.0, AS=ANODE_PORE_AS),   # 65: anode pores, aqueous NH3 (28 wt%)
}
LAYERS = [("SLM-H",mask_A),("SLM-B",mask_B),("SLM-Li",mask_C),("CATH",mask_E),("ANODE",mask_N)]
CATHODE_LOADING_MG_CM2 = 15.0     # V8
CATHODE_MAH_G          = 260.0    # V8 (cell-level, 61% derated)
Q_LI_SPEC = CATHODE_LOADING_MG_CM2*1e-3*CATHODE_MAH_G*1e-3*3600*1e4/96485.3329  # mol/m^2
SPEC_SIGMA = {"SLM-H": 0.6, "SLM-B": 0.42, "SLM-Li": 2.5}   # S/m at -20 C (V8)
NH3_CATH_PORE = None   # mol/m^3 free NH3 in the cathode pores; None -> same as SLM-Li (set below)

# =============================================================================
# EQUILIBRIUM HELPERS
# =============================================================================
if NH3_CATH_PORE is None:
    NH3_CATH_PORE = eq.nh3_molarity(NH3_WT, RHO_SOLN)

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
                   Q_Li_remain, Q_H2_stored, t_end, qLi=None, phis=None, I=None, qH2=None):
    path = os.path.join(directory, "end_state")
    np.savez(path, cNH4=cNH4, cOH=cOH, cNH3=cNH3, cH=cNH4,
             cLi=cLi, cBF4=cBF4, cSO4=cSO4, cH2=cH2,
             qLi=(np.zeros(0) if qLi is None else qLi),
             qH2=(np.zeros(0) if qH2 is None else qH2))
    with open(path+"_meta.json","w") as f:
        json.dump({"Q_Li_remain":float(Q_Li_remain),
                   "Q_H2_stored":float(Q_H2_stored),
                   "t_end":float(t_end),"Nx":Nx,"L":float(L),
                   "model":"66","NA":int(NA_AN),"NE":int(NE_CATH),"L_E":float(L_E),
                   "eps_cath":float(EPS_CATH),
                   "phis":(None if phis is None else float(phis)),
                   "I":(None if I is None else float(I))},f,indent=2)
    print(f"  End state saved -> {path}.npz")

def load_end_state(path):
    if os.path.isdir(path): path = os.path.join(path,"end_state")
    data = np.load(path+".npz")
    with open(path+"_meta.json") as f: meta=json.load(f)
    if len(data["cLi"]) != Nx:
        raise ValueError(f"state has {len(data['cLi'])} nodes, model_66 grid has {Nx} "
                         "(older-model states cannot be loaded into the model_66 grid)")
    print(f"  Loaded state [model {meta.get('model','?')}] from {path}  (t_end={meta['t_end']:.1f}s)")
    if str(meta.get("model")) != "66":
        print(f"  WARNING: state written by model {meta.get('model','?')}, not model_66 "
              "(same grid, different electrolyte rules) -- results mix two models")
    q = data["qLi"] if "qLi" in data and len(data["qLi"]) else None
    qa = data["qH2"] if "qH2" in data and len(data["qH2"]) else None
    return dict(cNH4=data["cNH4"], cOH=data["cOH"], cNH3=data["cNH3"], cLi=data["cLi"],
                cBF4=data["cBF4"], cSO4=data["cSO4"], cH2=data["cH2"],
                Q_Li_remain=meta["Q_Li_remain"], Q_H2_stored=meta["Q_H2_stored"], qLi=q, qH2=qa)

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
        QLi=s[7*Nx]; QH2=s[7*Nx+1]; xLi=s[7*Nx+2:7*Nx+2+NE_CATH]
        fH=s[7*Nx+2+NE_CATH:7*Nx+2+NE_CATH+NA_AN]
        SOCLi=QLi/Q_Li_max*100; SOCH2=QH2/Q_H2_max*100
        h3o=H3O_profile(oh); pH=pH_profile(oh)

        fig,axes=plt.subplots(2,4,figsize=(26,9))   # 64: anode zoom + inventories added
        # (0,0) full domain, linear
        ax=axes[0,0]
        for c,lbl,lw,ls in ((nh4,"NH4+",1.5,"-"),(li,"Li+",2.2,"-"),(bf4,"A- (BF4-/TFSI-)",1.8,"--"),
                            (so4,"SO4^2-",1,"-"),(h2,"H2",1,"-"),(oh,"OH-",1,"-")):
            ax.plot(x_um,c/1000,lw=lw,ls=ls,label=lbl)   # 64: A- dashed (= Li+ in SLM-Li/pores)
        ax.plot(x_um,cfix_H/1000,"--",lw=0.8,color="gray")
        ax.plot(x_um,cfix_Li/1000,"--",lw=0.8,color="saddlebrown")
        _shade(ax); ax.set_xlim(0,L*1e6); ax.set_ylim(0,ymax)
        ax.set_xlabel("x (um)"); ax.set_ylabel("c (M)")
        ax.set_title("Full domain (linear)"); ax.legend(fontsize=7)
        # (0,1) ANODE zoom: anode node + SLM-H (+ start of SLM-B)
        axa=axes[0,1]; xa=(X_HB+3e-6)*1e6; ma=x_um<=xa
        axa.plot(x_um[ma],nh4[ma]/1000,lw=2.2,color="tab:blue",label="NH4+ (proton carrier)")
        axa.plot(x_um[ma],so4[ma]/1000,lw=1.8,color="tab:red",label="SO4^2-")
        axa.plot(x_um[ma],li[ma]/1000,lw=1.5,color="orange",label="Li+")
        axa.plot(x_um[ma],oh[ma]/1000,lw=1.5,ls="--",color="tab:brown",label="OH-")
        axa.axvline(X_HB*1e6,ls=":",lw=1.2,color="k"); axa.axvline(X_NH*1e6,ls="-",lw=1.0,color="0.4")
        axa.axvspan(0,X_NH*1e6,color="0.85",alpha=0.35,lw=0)
        axa.set_xlim(0,xa); axa.set_ylim(0,ymax); axa.set_xlabel("x (um)"); axa.set_ylabel("c (M)")
        axab=axa.twinx(); axab.plot(x_um[IDX_N],fH,lw=2.4,color="purple",label="f_H stored (right)")
        axab.set_ylabel("stored H fraction f_H"); axab.set_ylim(0,max(0.1,float(np.max(fH))*1.2))
        axa.set_title(f"Porous anode + SLM-H  (SOC_H2 = {SOCH2:.2f}%)")
        axa.legend(fontsize=7,loc="center left"); axab.legend(fontsize=7,loc="center right")
        # (0,2) porous cathode zoom
        ax2=axes[0,2]                       # model_64: porous cathode zoom
        msk=x_um>=X_BL*1e6-2
        ax2.plot(x_um[msk],li[msk]/1000,lw=2,color="orange",label="Li+ (pore)")
        ax2.plot(x_um[msk],bf4[msk]/1000,lw=2,ls="--",color="tab:green",label="A- = TFSI- (pore)")
        ax2.set_xlim(X_BL*1e6-2,L*1e6); ax2.set_ylabel("c (M)")
        ax2.axvline(X_LE*1e6,ls="-",lw=1,color="0.4")
        ax2b=ax2.twinx(); ax2b.plot(x_um[IDX_E],xLi,lw=2.4,color="k",label="x_Li (solid)")
        ax2b.set_ylabel("x_Li (solid)"); ax2b.set_ylim(min(0.9,float(np.min(xLi))-0.02),1.005)
        ax2.set_title("SLM-Li + porous cathode: pore Li+/A-, solid x_Li")
        ax2.set_xlabel("x (um)"); ax2.legend(fontsize=8,loc="lower left"); ax2b.legend(fontsize=8,loc="lower right")
        # (0,3) pH(x)
        ax4=axes[0,3]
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
        # (1,3) electrode inventories
        ax7=axes[1,3]
        bars=ax7.bar(["cathode Li\n(SOC_Li)","anode H2\n(SOC_H2)"],[SOCLi,SOCH2],color=["tab:orange","purple"])
        for b_,v_ in zip(bars,[SOCLi,SOCH2]):
            ax7.text(b_.get_x()+b_.get_width()/2,v_+2,f"{v_:.2f}%",ha="center",fontsize=10)
        ax7.set_ylim(0,110); ax7.set_ylabel("% of capacity (3.9 mAh/cm$^2$ basis)")
        ax7.set_title("Electrode inventories"); ax7.grid(alpha=0.3,axis="y")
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
        # 66.4: large cycle / half-cycle badge (the suptitle alone is unreadable once the GIF is scaled)
        _badge_col={"charge":"tab:red","discharge":"tab:blue"}.get(mode,"tab:green")
        _badge=(cycle_label or mode).replace("_"," ").upper()
        fig.text(0.004,0.995,f"{_badge}\nt = {tk/3600:.2f} h",ha="left",va="top",fontsize=20,
                 fontweight="bold",color="white",family="monospace",
                 bbox=dict(boxstyle="round,pad=0.35",fc=_badge_col,ec="none",alpha=0.95))
        fig.tight_layout(rect=(0,0,1,0.93))
        fp=os.path.join(frames_dir,f"frame_{k:04d}.png")
        fig.savefig(fp,dpi=100); plt.close(fig)
        frames.append(imageio.imread(fp))
    print(f"  Frames generated: {len(frames)}")
    return frames

# =============================================================================
# MAIN SIMULATION
# =============================================================================
def run_simulation(
    mode="charge", i_app=1.0, x_max=None, SOC_Li_init=1.0,
    max_sim_time=2e5, output_dir=None, load_file=None,
    save_frames=True, verbose=True, cycle_label="",
    snapshot_times=None,
    R_load=None,           # Ohm*m^2, required for mode="load"
    post_stop_time=0.0,    # s to keep running after the first stop condition
    post_stop_frac=None,   # if set: post_stop_time = max(frac*t_stop, POST_MIN_S)
):
    """model_66: porous anode + porous cathode with distributed Butler-Volmer
    reactions, both inside the electroneutral Newton step."""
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
        mode = "discharge"
    s_dir = 1.0 if mode=="charge" else -1.0      # sign of the cathode ANODIC (delithiation) current
    V_cut_chg, V_cut_dis = V_CUTOFF_CHARGE, V_CUTOFF_DISCHARGE

    Q_Li_max=(Q_LI_SPEC if x_max is None else 0.16/0.160*x_max); Q_H2_max=Q_Li_max/2
    NE=int(NE_CATH); idxE=IDX_E
    qmax=np.full(NE,Q_Li_max/NE)                  # solid Li capacity per cathode node (mol/m^2)
    c_ref=1000.0; aF=F/(R*T)
    i0_node=(VT/(0.5*RCT_SPEC))/NE                # V8 R_ct (cathode half) spread over the depth
    NA=int(NA_AN); idxN=IDX_N
    qamax=np.full(NA,Q_H2_max/NA)                 # 65: H2 storage capacity per anode node (mol H2/m^2)
    i0a_node=(VT/(0.5*RCT_SPEC))/NA               # V8 R_ct (anode half) spread over the depth
    alp=ALPHA_CATH
    c_floor=C_FLOOR; cH2_cap=CH2_CAP
    def M(c): return 1000.0*c

    # ---------------- initial state ----------------
    if load_file is not None:
        st=load_end_state(load_file)
        cNH40,cOH0,cNH30,cLi0,cBF40,cSO40,cH20=(st[k] for k in
            ("cNH4","cOH","cNH3","cLi","cBF4","cSO4","cH2"))
        Q_H2_stored=st["Q_H2_stored"]
        qa=(st["qH2"].copy() if st.get("qH2") is not None and len(st["qH2"])==NA
            else np.full(NA,Q_H2_stored/NA))
        q=(st["qLi"].copy() if st.get("qLi") is not None and len(st["qLi"])==NE
           else np.full(NE,st["Q_Li_remain"]/NE))
        cH20=np.clip(cH20,c_floor,cH2_cap)
    else:
        q=np.full(NE,SOC_Li_init*Q_Li_max/NE)
        Q_H2_stored=(0.0 if mode=="charge" else 1.0)*Q_H2_max
        qa=np.full(NA,Q_H2_stored/NA)
        HT0=np.full(Nx,c_floor); cLi0=np.full(Nx,c_floor)
        cBF40=np.full(Nx,c_floor); cSO40=np.full(Nx,c_floor); cH20=np.full(Nx,c_floor)
        for name,msk in LAYERS:
            rc=RECIPE[name]
            cLi0[msk]=max(rc["LiX"],c_floor); cBF40[msk]=max(rc["LiX"],c_floor)
            cSO40[msk]=max(rc["AS"],c_floor)
            if name in ("SLM-H","SLM-B","ANODE"):   # charge balance: H_T = BF4 + 2 SO4 - Li
                HT0[msk]=eq.proton_excess_from_charge(Li=rc["LiX"],BF4=rc["LiX"],SO4=rc["AS"])
        cNH40,cNH30,cOH0=speciate_profile(N_T_default()+np.where(ACTIVE,np.maximum(HT0,0.0),0.0),HT0)
        if NH3_IN_SLMLI: cNH30[mask_C]=eq.nh3_molarity(NH3_WT, RHO_SOLN)
        cNH30[mask_E]=NH3_CATH_PORE                 # 64: cathode pores = NH3 (non-aqueous) electrolyte
        tiny=EN_FLOOR                               # absent ions ~0 -> exactly neutral
        cLi0[mask_A]=tiny; cBF40[mask_A]=tiny
        for msk in (mask_C,mask_E):
            cSO40[msk]=tiny; cNH40[msk]=tiny; cOH0[msk]=tiny
        for nm,msk in LAYERS:
            if RECIPE[nm]["LiX"]==0: cLi0[msk]=tiny; cBF40[msk]=tiny
            if RECIPE[nm]["AS"]==0:  cSO40[msk]=tiny
    q=np.clip(q,1e-9*qmax,(1-1e-9)*qmax)
    Q_Li_remain=float(q.sum())
    qa=np.clip(qa,1e-9*qamax,(1-1e-9)*qamax)
    Q_H2_stored=float(qa.sum())

    # --- conductivity / ohmic resistance from the species (P10) ---
    _sig=F**2/(R*T)*(node_D("NH4")*cNH40+node_D("OH")*cOH0+node_D("Li")*cLi0
                     +node_D("BF4")*cBF40+4*node_D("SO4")*cSO40)
    _sig=np.maximum(_sig,1e-12)
    R_ohmic=float(np.sum(dx/_sig[~(mask_E|mask_N)]))   # separator (SLM-H + SLM-B + SLM-Li)
    R_ion_an=float(np.sum(dx/_sig[mask_N]))        # 65: ionic resistance across the porous anode
    sigma_an_eff=float(np.mean(_sig[mask_N]))
    R_ion_cath=float(np.sum(dx/_sig[mask_E]))     # ionic resistance across the porous cathode
    sigma_layers={nm:float(np.mean(_sig[mk])) for nm,mk in LAYERS[:3]}
    sigma_cath_eff=float(np.mean(_sig[mask_E]))

    def U_cat(xx): return E0_CATHODE-VT*np.log(xx/(1-xx))
    def E_anode(cNH4_0,cOH_0,QH2):
        f=np.clip(QH2/Q_H2_max,1e-300,1-1e-12)
        if ANODE_PH_NERNST:
            pH0=-np.log10(KW/(max(float(cOH_0),1e-12)/1000.0))
            return E_SHE_VS_LI-VT*np.log(10.0)*pH0-0.5*VT*np.log(f)
        return E0_ANODE-VT*np.log(f**0.5/(max(float(cNH4_0),c_floor)/c_ref))

    def theta(cLi_E):
        return (np.maximum(cLi_E,EN_FLOOR)/c_ref) if CATH_CONC_KINETICS else np.ones(NE)

    def theta_a(cNH4_N):
        return (np.maximum(cNH4_N,EN_FLOOR)/c_ref) if ANODE_CONC_KINETICS else np.ones(NA)

    def an_equil(P,C,qqa):
        """local equilibrium solid potential at each anode node (vs the gauge)"""
        ff=np.clip(qqa/qamax,1e-300,1-1e-15)
        return P[idxN]+E0_ANODE-0.5*VT*np.log(ff)+VT*np.log(theta_a(C[0,idxN]))

    def cath_equil(P,C,qq):
        """local equilibrium solid potential at each cathode node (vs the gauge)"""
        xx=np.clip(qq/qmax,1e-15,1-1e-15)
        return P[idxE]+U_cat(xx)+VT*np.log(theta(C[2,idxE]))

    # ---------------- electroneutral Newton step ----------------
    ZS=np.array([zNH4,zOH,zLi,zBF4,zSO4],float)
    FLOORS=np.full(5,EN_FLOOR)
    Df=np.vstack([DF["NH4"],DF["OH"],DF["Li"],DF["BF4"],DF["SO4"]])
    acc=dx*EPS
    N=Nx; K=5; NV=6*N+NE+NA+3
    iPS=6*N+NE+NA; iPA=iPS+1; iI=iPS+2          # phi_s,cat ; phi_s,an ; I
    ii=np.arange(N-1); il=ii; ir=ii+1
    rE=6*N+np.arange(NE); rN=6*N+NE+np.arange(NA)
    alpa=ALPHA_AN
    sp_an=1 if s_dir>0 else 0          # charge: OH- produced (water); discharge: NH4+ produced (NH3)
    cs_an=-1.0 if sp_an==1 else 1.0    # source on sp_an = cs_an * i_a/F  (i_a > 0 = H2 oxidation)

    def en_solve(C_old,P0,ik0,ia0,phis0,phisa0,I0,dt,q_old,qa_old,tol=1e-10,itmax=60):
        """65 unknowns: per node NH4+, OH-, Li+, A-, SO4^2-, phi_l ; per cathode node
        w = logit(x_Li,new) ; per anode node u = logit(f_H,new) ; phi_s,cat ; phi_s,an ; I.
          eps dx (c-c_old)/dt + J_r - J_l = S
             cathode: Li+ +i_k/F ; anode: OH- -i_a/F (charge) or NH4+ +i_a/F (discharge)
          sum z c = 0 (nodes 1..N-1), phi_l(0) = 0
          i_k = F qmax (x_old - x)/dt = i0 [e^(a f eta) - th e^(-(1-a) f eta)],
                eta = phi_s,cat - phi_l - (E0_cat - VT w), th = c_Li/c_ref
          i_a = 2F qamax (f_old - f)/dt = i0a [e^(a f eta) - tha e^(-(1-a) f eta)],
                eta = phi_s,an - phi_l - (E0_an - 0.5 VT ln f), tha = c_NH4/c_ref
          sum i_k = s I ; sum i_a = -s I
          galvanostatic: I = i_app ;  load: phi_s,cat - phi_s,an - R_load I = 0"""
        C=C_old.copy(); P=P0.copy()-P0[0]; phis=float(phis0); phisa=float(phisa0); I=float(I0)
        x_old=q_old/qmax; f_old=qa_old/qamax
        xg=np.clip(x_old-ik0*dt/(F*qmax),1e-15,1-1e-15); w=np.log(xg/(1-xg))
        fg=np.clip(f_old-ia0*dt/(2*F*qamax),1e-300,1-1e-15); u=np.log(fg)-np.log1p(-fg)
        for it in range(itmax):
            dph=P[1:]-P[:-1]; cb=0.5*(C[:,:-1]+C[:,1:]); dc=C[:,1:]-C[:,:-1]
            Jf=-Df*dc/dx-ZS[:,None]*Df*aF*cb*dph/dx
            Rc=(C-C_old)*acc/dt; Rc[:,:-1]+=Jf; Rc[:,1:]-=Jf
            # cathode
            xk=expit(w); sxk=xk*(1-xk)
            ik=F*qmax*(x_old-xk)/dt; didw=-F*qmax*sxk/dt
            Rc[2,idxE]-=ik/F
            U=E0_CATHODE-VT*w; th=theta(C[2,idxE])
            eta=phis-P[idxE]-U
            ea=np.exp(np.clip(alp*aF*eta,-200,200)); ec=np.exp(np.clip(-(1-alp)*aF*eta,-200,200))
            j=i0_node*(ea-th*ec); jp=i0_node*(alp*aF*ea+th*(1-alp)*aF*ec)
            Rr=ik-j
            # anode
            fk=expit(u); sfk=fk*(1-fk); lnf=log_expit(u)
            ia=2*F*qamax*(f_old-fk)/dt; diadu=-2*F*qamax*sfk/dt
            Rc[sp_an,idxN]-=cs_an*ia/F
            tha=theta_a(C[0,idxN])
            etaa=phisa-P[idxN]-(E0_ANODE-0.5*VT*lnf)
            eaa=np.exp(np.clip(alpa*aF*etaa,-200,200)); eca=np.exp(np.clip(-(1-alpa)*aF*etaa,-200,200))
            ja=i0a_node*(eaa-tha*eca); jpa=i0a_node*(alpa*aF*eaa+tha*(1-alpa)*aF*eca)
            Ra=ia-ja
            Re=ZS@C; Re[0]=P[0]
            RAc=ik.sum()-s_dir*I; RAa=ia.sum()+s_dir*I
            RB=(phis-phisa-R_load*I) if load else (I-i_app)
            res=np.zeros(NV)
            for k in range(K): res[k:6*N:6]=Rc[k]
            res[5:6*N:6]=Re; res[rE]=Rr; res[rN]=Ra; res[iPS]=RAc; res[iPA]=RAa; res[iI]=RB
            rows=[];cols=[];vals=[]
            for k in range(K):
                z=ZS[k]; D=Df[k]
                dJdcl=D/dx-z*D*aF*dph/(2*dx); dJdcr=-D/dx-z*D*aF*dph/(2*dx)
                dJdpl=z*D*aF*cb[k]/dx;       dJdpr=-z*D*aF*cb[k]/dx
                rows.append(np.arange(N)*6+k); cols.append(np.arange(N)*6+k); vals.append(acc/dt)
                for sgn,rnode in ((1.0,il),(-1.0,ir)):
                    r=rnode*6+k
                    rows+=[r,r,r,r]; cols+=[il*6+k,ir*6+k,il*6+5,ir*6+5]
                    vals+=[sgn*dJdcl,sgn*dJdcr,sgn*dJdpl,sgn*dJdpr]
            nodes=np.arange(1,N)
            for k in range(K):
                rows.append(nodes*6+5); cols.append(nodes*6+k); vals.append(np.full(N-1,ZS[k]))
            rows.append(np.array([5])); cols.append(np.array([5])); vals.append(np.array([1.0]))
            # sources
            rows.append(idxE*6+2); cols.append(rE); vals.append(-didw/F)
            rows.append(idxN*6+sp_an); cols.append(rN); vals.append(-cs_an*diadu/F)
            # cathode reaction rows
            rows.append(rE); cols.append(rE); vals.append(didw-jp*VT)
            rows.append(rE); cols.append(idxE*6+5); vals.append(jp)
            rows.append(rE); cols.append(np.full(NE,iPS)); vals.append(-jp)
            if CATH_CONC_KINETICS:
                rows.append(rE); cols.append(idxE*6+2); vals.append(i0_node*ec/c_ref)
            # anode reaction rows: deta/du = +0.5 VT (1-f)
            rows.append(rN); cols.append(rN); vals.append(diadu-jpa*0.5*VT*(1-fk))
            rows.append(rN); cols.append(idxN*6+5); vals.append(jpa)
            rows.append(rN); cols.append(np.full(NA,iPA)); vals.append(-jpa)
            if ANODE_CONC_KINETICS:
                rows.append(rN); cols.append(idxN*6+0); vals.append(i0a_node*eca/c_ref)
            # current constraints
            rows.append(np.full(NE,iPS)); cols.append(rE); vals.append(didw)
            rows.append(np.array([iPS])); cols.append(np.array([iI])); vals.append(np.array([-s_dir]))
            rows.append(np.full(NA,iPA)); cols.append(rN); vals.append(diadu)
            rows.append(np.array([iPA])); cols.append(np.array([iI])); vals.append(np.array([s_dir]))
            if load:
                rows.append(np.array([iI,iI,iI])); cols.append(np.array([iPS,iPA,iI]))
                vals.append(np.array([1.0,-1.0,-R_load]))
            else:
                rows.append(np.array([iI])); cols.append(np.array([iI])); vals.append(np.array([1.0]))
            Jm=sps.csc_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),shape=(NV,NV))
            try:
                d=spsolve(Jm,res)
            except Exception:
                return None
            d=np.asarray(d)
            if not np.all(np.isfinite(d)): return None
            dC=np.vstack([d[k:6*N:6] for k in range(K)]); dP=d[5:6*N:6]
            dw=d[rE]; du=d[rN]; dps=d[iPS]; dpa=d[iPA]; dI=d[iI]
            lam=1.0
            neg=((C-dC)<0)&(dC>1e-8)
            if np.any(neg):
                lam=min(lam,np.min(np.where(neg,0.9*C/np.maximum(dC,1e-300),1.0)))
            vmax=max(np.max(np.abs(dP)),abs(dps),abs(dpa))
            if vmax>0.1: lam=min(lam,0.1/vmax)
            lmax=max(np.max(np.abs(dw)),np.max(np.abs(du)))
            if lmax>3.0: lam=min(lam,3.0/lmax)
            if load and I-lam*dI<0 and dI>0: lam=min(lam,0.9*I/dI)
            lam=max(lam,1e-4)
            if DEBUG_NEWTON: _NEWTON_LOG.append((it,lam,float(np.max(np.abs(dC))),float(np.max(np.abs(dP))),
                                                 float(np.max(np.abs(dw))),float(np.max(np.abs(du))),float(dI)))
            C=np.maximum(C-lam*dC,FLOORS[:,None]); P=P-lam*dP
            w=np.clip(w-lam*dw,-LOGIT_MAX,LOGIT_MAX); u=np.clip(u-lam*du,-LOGIT_MAX,LOGIT_MAX)   # 66.2
            phis-=lam*dps; phisa-=lam*dpa; I=max(I-lam*dI,0.0) if load else I-lam*dI
            if lam==1.0 and np.max(np.abs(dC))<tol*max(1.0,np.max(np.abs(C))) \
               and np.max(np.abs(dP))<1e-10 and abs(dps)<1e-10 and abs(dpa)<1e-10 \
               and np.all(np.abs(didw*dw)<1e-9*max(1.0,abs(I))+F*qmax*4e-16/dt) \
               and np.all(np.abs(diadu*du)<1e-9*max(1.0,abs(I))+2*F*qamax*4e-16/dt) \
               and (not load or abs(dI)<1e-9*max(1.0,abs(I))):
                break
        else:
            return None
        C=np.maximum(C,FLOORS[:,None])
        xk=expit(w); ik=F*qmax*(x_old-xk)/dt
        fk=expit(u); ia=2*F*qamax*(f_old-fk)/dt
        return C,P,ik,ia,phis,phisa,I

    def step(c,Dface,dt,JL,JR,cap=C_CAP,floor=None):
        """implicit diffusion of a neutral species (NH3, H2); porosity in the storage term"""
        fl=c_floor if floor is None else floor
        c=np.clip(c,fl,cap)
        g=dt/(dx*EPS); Dd=Dface/dx
        diag=np.ones(Nx); up=np.zeros(Nx-1); lo=np.zeros(Nx-1)
        diag[:-1]+=g[:-1]*Dd; diag[1:]+=g[1:]*Dd
        up[:]=-g[:-1]*Dd; lo[:]=-g[1:]*Dd
        ab=np.zeros((3,Nx)); ab[0,1:]=up; ab[1,:]=diag; ab[2,:-1]=lo
        rhs=c.copy(); rhs[0]+=g[0]*JL; rhs[-1]-=g[-1]*JR
        return np.clip(solve_banded((1,1),ab,rhs),fl,cap)

    # ---------------- state ----------------
    cNH4=cNH40.copy(); cOH=cOH0.copy(); cNH3=cNH30.copy()
    cLi=cLi0.copy(); cBF4=cBF40.copy(); cSO4=cSO40.copy(); cH2=cH20.copy()
    act=ACTIVE
    phi_el=np.zeros(Nx)
    C_now=np.vstack([cNH4,cOH,cLi,cBF4,cSO4])
    phis=float(np.mean(cath_equil(phi_el,C_now,q)))
    phisa=float(np.mean(an_equil(phi_el,C_now,qa)))
    if load:
        I=max(0.0,(phis-phisa)/(R_load+R_ohmic+R_ion_cath+R_ion_an+RCT_SPEC))
    else:
        I=i_app
    ik=np.full(NE,s_dir*I/NE); ia=np.full(NA,-s_dir*I/NA)
    qa_start=qa.copy()

    def HT_total(): return float(np.sum((cNH4-cOH)*EPS)*dx)   # 65: porosity-weighted, all nodes
    HT_inv0=HT_total()
    NH4_B0=float(np.mean(cNH40[mask_B])); LI_B0=float(np.mean(cLi0[mask_B]))
    Q_H2_start=Q_H2_stored; Q_Li_start=Q_Li_remain

    def adaptive_dt(I,ik,dt_prev):
        cand=[DT_MAX,1.25*dt_prev]
        if I>0:
            cand.append(0.002*Q_Li_max*F/I)
            if mode=="discharge": cand.append(0.05*max(Q_H2_stored,1e-6*Q_H2_max)*2*F/I)
        biga=np.abs(ia)>1e-6*max(I,1e-12)
        if np.any(biga):
            rooma=np.where(ia>0,qa,qamax-qa)
            cand.append(np.min(0.05*np.maximum(rooma,0.01*qamax)[biga]*2*F/np.abs(ia[biga])))
        big=np.abs(ik)>1e-6*max(I,1e-12)
        if np.any(big):
            room=np.where(ik>0,q,qmax-q)
            cand.append(np.min(0.05*np.maximum(room,0.01*qmax)[big]*F/np.abs(ik[big])))
            cons=ik<0   # lithiation consumes pore Li+
            if np.any(cons&big):
                cLiE=cLi[idxE]
                cand.append(np.min((0.05*np.maximum(cLiE,1.0)*dx*EPS[idxE]*F/np.abs(ik))[cons&big]))
        return max(min(cand),DT_MIN)

    auto_snap=snapshot_times is None
    snap_set=[] if auto_snap else sorted(snapshot_times); snap_idx=0
    saved_states=[]; saved_times=[]; saved_phi=[]; saved_phis=[]; saved_ik=[]; saved_ia=[]; fHprof_h=[]; iaprof_h=[]
    times=[]; iH_h=[]; iLi_h=[]; SLi_h=[]; SH2_h=[]
    cHL_h=[]; cLiR_h=[]; V_h=[]; OCV_h=[]; Ecat_h=[]; Ean_h=[]
    pH0_h=[]; NT_C_h=[]; HT_bal_h=[]; xprof_h=[]; iprof_h=[]; front_h=[]
    snapshots=[]; dt_hist=[]
    mol_charge=0.0; mol_HT_anode=0.0; energy_J=0.0
    step_n_count=0; t=0.0; dt=1e-3; next_save=SAVE_DT_S; wall0=time.time()
    stop_reason="max_sim_time reached"
    i_ref=None; i_h=[]; Q_h=[]; post_h=[]
    stopped=False; t_stop=None; mol_charge_stop=0.0; energy_stop=0.0; n_retry=0

    if verbose:
        print(f"  Q_Li_max={Q_Li_max:.4f} mol/m^2 ({Q_Li_max*F/36000:.3f} mAh/cm^2)  "
              f"porous cathode {L_E*1e6:.0f} um, eps={EPS_CATH}, {NE} nodes, Bruggeman {BRUGG}")
        print(f"  R_ohmic(separator)={R_ohmic*1e7:.2f} mOhm cm^2  R_ion(cathode, eff)={R_ion_cath*1e7:.2f}"
              f"  R_ct(cathode)={0.5*RCT_SPEC*1e7:.2f} mOhm cm^2  i0={i0_node*NE:.3g} A/m^2")
        for nm,sg in sigma_layers.items():
            print(f"    sigma {nm:6s}: model {sg/100:.3e} S/cm   spec(-20C) {SPEC_SIGMA[nm]/100:.1e} S/cm")
        print(f"    sigma cathode pores (effective): {sigma_cath_eff/100:.3e} S/cm")
        print(f"  porous anode {L_N*1e6:.0f} um, eps={EPS_AN}, {NA} nodes; pores: aqueous NH3 + (NH4)2SO4 "
              f"{ANODE_PORE_AS/1000:g} M; sigma(eff) {sigma_an_eff/100:.3e} S/cm, R_ion(anode)={R_ion_an*1e7:.2f} mOhm cm^2")
        hdr=(f"  {'t(s)':>7}  {'I':>7}  {'SOC_Li%':>9}  {'SOC_H2%':>9}  {'front_um':>8}  "
             f"{'NH4_L':>8}  {'pH_L':>6}  {'V(V)':>7}  {'wall':>6}")
        print(hdr); print("  "+"-"*(len(hdr)-2))

    def front_depth(qq):
        """depth (um from the separator) that holds 50% of the charge passed so far"""
        dq=np.abs(qq-qq_start)
        if dq.sum()<=0: return 0.0
        cum=np.cumsum(dq)/dq.sum()
        return float(xE_um[min(int(np.searchsorted(cum,0.5)),NE-1)])
    qq_start=q.copy()

    while t<max_sim_time and not (stopped and t>=t_stop+post_stop_time):
        dt=adaptive_dt(I,ik,dt)
        if not stopped and t+dt>max_sim_time: dt=max(max_sim_time-t,DT_MIN)
        C_old=np.vstack([cNH4,cOH,cLi,cBF4,cSO4])
        out=None
        for attempt in range(10):
            out=en_solve(C_old,phi_el,ik,ia,phis,phisa,I,dt,q,qa)
            if out is not None: break
            dt*=0.25; n_retry+=1
            if dt<DT_MIN: break
        if out is None:
            if not stopped:
                stop_reason="Newton failed (reactant exhausted?)"
                t_stop=t; stopped=True; mol_charge_stop=mol_charge; energy_stop=energy_J
            else:
                # both reactants exhausted: no current can flow -> I = 0, V = I*R_load = 0
                if verbose: print(f"  [post-stop] reactants exhausted at t={t:.1f}s: I -> 0")
                times.append(t); iH_h.append(0.0); iLi_h.append(0.0); i_h.append(0.0)
                Q_h.append(mol_charge*F/36000); SLi_h.append(SLi_h[-1] if SLi_h else 0.0)
                SH2_h.append(0.0); cHL_h.append(cNH4[0]/1000); cLiR_h.append(float(np.mean(cLi[idxE]))/1000)
                V_h.append(0.0 if load else (V_h[-1] if V_h else 0.0)); OCV_h.append(OCV_h[-1] if OCV_h else 0.0)
                Ecat_h.append(Ecat_h[-1] if Ecat_h else 0.0); Ean_h.append(Ean_h[-1] if Ean_h else 0.0)
                pH0_h.append(pH0_h[-1] if pH0_h else 0.0); NT_C_h.append(NT_C_h[-1] if NT_C_h else 0.0)
                HT_bal_h.append(HT_bal_h[-1] if HT_bal_h else 0.0); post_h.append(True)
                xprof_h.append(q/qmax); iprof_h.append(np.zeros(NE)); front_h.append(front_h[-1] if front_h else 0.0)
                fHprof_h.append(qa/qamax); iaprof_h.append(np.zeros(NA))
            break
        Cn,phi_el,ik,ia,phis,phisa,I=out
        cNH4,cOH,cLi,cBF4,cSO4=Cn
        dp=(phi_el[1:]-phi_el[:-1])/dx
        # solid inventories
        q=np.clip(q-ik*dt/F,1e-15*qmax,(1-1e-15)*qmax)
        Q_Li_remain=float(q.sum())
        qa=np.clip(qa-ia*dt/(2*F),1e-300*qamax,(1-1e-15)*qamax)
        Q_H2_stored=float(qa.sum())
        # anode: discharge route H2 + 2 NH3 -> 2 NH4+ consumes NH3 (N_T conserved);
        # charge route (water -> OH-) leaves NH3 unchanged
        if sp_an==0:
            cNH3[idxN]=np.maximum(cNH3[idxN]-ia*dt/(F*dx*EPS[idxN]),c_floor)
        cNH3=step(cNH3,DF["NH3"],dt,0.0,0.0)
        cH2=step(cH2,DF["H2"],dt,0.0,0.0,cap=cH2_cap)
        mol_HT_anode-=s_dir*I*dt/F
        # re-speciate aqueous nodes (H_T, N_T from the transport step)
        N_T=cNH3+cNH4; H_T=cNH4-cOH
        NH4a,NH3a,OHa,_=eq.speciate_fast(N_T[act],H_T[act],KW,KB,cOH[act])
        cNH4[act]=NH4a; cNH3[act]=NH3a; cOH[act]=OHa
        t+=dt; step_n_count+=1
        mol_charge+=I*dt/F
        V_now=(I*R_load) if load else (phis-phisa)
        energy_J+=V_now*I*dt
        if load and i_ref is None:
            i_ref=max(I,1e-12)
            if verbose: print(f"  LOAD: R_load={R_load} Ohm*m^2  initial i={I:.4f} A/m^2")
        Cs_=np.vstack([cNH4,cOH,cLi,cBF4,cSO4])
        Ceq=cath_equil(phi_el,Cs_,q); Aeq=an_equil(phi_el,Cs_,qa)
        OCV_now=float(np.mean(Ceq))-float(np.mean(Aeq))
        Ecat=float(np.mean(Ceq-phi_el[idxE])); E_an=float(np.mean(Aeq-phi_el[idxN]))

        if snap_idx<len(snap_set) and t>=snap_set[snap_idx]:
            snapshots.append(_snap(t,mode,cNH4,cOH,cNH3,cLi,cBF4,cSO4,cH2,Q_Li_remain/Q_Li_max*100,
                                   Q_H2_stored/Q_H2_max*100,phi_el,Ecat,E_an,q/qmax,ik,phis,qa/qamax,ia,phisa))
            snap_idx+=1

        if t>=next_save or t>=max_sim_time:
            next_save+=SAVE_DT_S; dt_hist.append(dt)
            SLi=Q_Li_remain/Q_Li_max*100; SH2=Q_H2_stored/Q_H2_max*100
            pH0=-np.log10(KW/(cOH[X_NH_IDX]/1000.0))     # 65: pH at the anode|SLM-H interface
            post_h.append(stopped)
            saved_states.append(np.hstack([cNH4,cLi,cBF4,cSO4,cH2,cOH,cNH3,
                                           [Q_Li_remain],[Q_H2_stored],q/qmax,qa/qamax]))
            saved_times.append(t); saved_phi.append(phi_el.copy())
            saved_phis.append(phis); saved_ik.append(ik.copy()); saved_ia.append(ia.copy())
            fHprof_h.append(qa/qamax); iaprof_h.append(ia.copy())
            fr=front_depth(q)
            times.append(t); iH_h.append(I); iLi_h.append(float(abs(ik.sum())))
            i_h.append(I); Q_h.append(mol_charge*F/36000)
            SLi_h.append(SLi); SH2_h.append(SH2)
            cHL_h.append(float(np.mean(cNH4[idxN]))/1000); cLiR_h.append(float(np.mean(cLi[idxE]))/1000)
            V_h.append(V_now); OCV_h.append(OCV_now); Ecat_h.append(Ecat); Ean_h.append(E_an)
            pH0_h.append(pH0); NT_C_h.append(np.sum(cNH3[mask_C])*dx)
            HT_bal_h.append(HT_total()-HT_inv0-mol_HT_anode)
            xprof_h.append(q/qmax); iprof_h.append(ik.copy()); front_h.append(fr)
            if verbose:
                w=time.time()-wall0
                print(f"  {t:7.1f}  {I:7.4f}  {SLi:9.3f}  {SH2:9.3f}  {fr:8.2f}  "
                      f"{float(np.mean(cNH4[idxN])):8.1f}  {pH0:6.2f}  {V_now:7.4f}  {w:5.0f}s")
            if np.isnan(cNH4).any(): stop_reason="NaN"; break

        reason=None
        if not stopped and t>10:
            if mode=="charge" and float(np.mean(cNH4[mask_B]))<0.02*NH4_B0:
                reason="NH4+ (proton) inventory in SLM-B exhausted"
            if mode=="discharge" and float(np.mean(cLi[mask_B]))<0.02*max(LI_B0,1.0):
                reason=reason or "Li+ inventory in SLM-B exhausted"
            cmax=max(float(np.max(cLi)),float(np.max(cNH4)),float(np.max(cOH)),
                     float(np.max(cBF4)),float(np.max(cSO4)))
            if cmax>C_SAT:
                reason=reason or f"electrolyte saturation (c > {C_SAT/1000:.1f} M)"
            if load and I<I_MIN_FRAC*i_ref:
                reason=reason or f"load current < {I_MIN_FRAC*100:.0f}% of initial"
            if mode=="charge":
                if V_now>V_cut_chg: reason=reason or f"V_charge > {V_cut_chg}V (V={V_now:.3f}V)"
                if Q_H2_stored>=0.999*Q_H2_max: reason=reason or "H2 storage full"
                if Q_Li_remain<=H2_EMPTY*max(Q_Li_start,1e-30):
                    reason=reason or "cathode solid empty"
            else:
                if V_now<V_cut_dis: reason=reason or f"V_discharge < {V_cut_dis}V (V={V_now:.3f}V)"
                if float(np.min(cLi[idxE]))<5.0: reason=reason or "Li+ in cathode pores depleted"
                if Q_H2_stored<=H2_EMPTY*max(Q_H2_start,1e-30): reason=reason or "H2 storage empty"
                if Q_Li_remain>=Q_Li_max-H2_EMPTY*max(Q_Li_max-Q_Li_start,1e-30):
                    reason=reason or "cathode solid full"
        if reason is not None and not stopped:
            stopped=True; stop_reason=reason; t_stop=t
            mol_charge_stop=mol_charge; energy_stop=energy_J
            if post_stop_frac: post_stop_time=max(post_stop_frac*t,POST_MIN_S)
            if verbose and post_stop_time>0:
                print(f"  [STOP] {reason} at t={t:.1f}s -- continuing {post_stop_time:.1f}s (post-stop)")
            if post_stop_time<=0: break

    if auto_snap and saved_states:
        picked=[]
        for frac in (0.1,0.25,0.5,0.75,1.0):
            k=int(np.argmin(np.abs(np.asarray(saved_times)-frac*(t_stop if t_stop else t))))
            if k not in picked: picked.append(k)
        for k in picked:
            stv=saved_states[k]; blk=lambda b: stv[b*Nx:(b+1)*Nx].copy()
            sNH4,sLi,sBF4,sSO4,sH2,sOH,sNH3=(blk(b) for b in range(7))
            sQLi,sQH2=stv[7*Nx],stv[7*Nx+1]; sx=stv[7*Nx+2:7*Nx+2+NE].copy()
            sf=stv[7*Nx+2+NE:7*Nx+2+NE+NA].copy()
            Cs=np.vstack([sNH4,sOH,sLi,sBF4,sSO4])
            Ceq_s=cath_equil(saved_phi[k],Cs,sx*qmax)
            Ean_s=float(np.mean(an_equil(saved_phi[k],Cs,sf*qamax)-saved_phi[k][idxN]))
            snapshots.append(_snap(saved_times[k],mode,sNH4,sOH,sNH3,sLi,sBF4,sSO4,sH2,
                                   sQLi/Q_Li_max*100,sQH2/Q_H2_max*100,saved_phi[k],
                                   float(np.mean(Ceq_s-saved_phi[k][idxE])),Ean_s,sx,
                                   saved_ik[k],saved_phis[k],sf,saved_ia[k],None))

    save_end_state(output_dir,cNH4,cOH,cNH3,cLi,cBF4,cSO4,cH2,
                   Q_Li_remain,Q_H2_stored,t,qLi=q,phis=phis,I=I,qH2=qa)
    t_total=t
    if not stopped:
        t_stop=t; mol_charge_stop=mol_charge; energy_stop=energy_J
    mAh_with_tail=mol_charge*F/36000; energy_with_tail=energy_J/3.6/1e4
    t=t_stop; energy_J=energy_stop
    mAh_total=mol_charge_stop*F/36000
    pH_end=pH_profile(cOH)

    if verbose:
        print(f"\n  Stop: {stop_reason}")
        print(f"  Final SOC: Li={Q_Li_remain/Q_Li_max*100:.3f}%  H2={Q_H2_stored/Q_H2_max*100:.3f}%")
        _da=np.abs(qa-qa_start)/qamax
        print(f"  Anode: stored-H non-uniformity {(100*(_da.max()-_da.min())/_da.mean() if _da.mean()>0 else 0):.2f} % "
              f"(separator side {_da[-1]:.4f}, collector side {_da[0]:.4f} in f_H)")
        _d=np.abs(q-qq_start)/qmax
        print(f"  Capacity: {mAh_total:.4f} mAh/cm^2   cathode utilisation non-uniformity "
              f"{(100*(_d.max()-_d.min())/_d.mean() if _d.mean()>0 else 0):.2f} % "
              f"(separator side {_d[0]:.4f}, collector side {_d[-1]:.4f} in x_Li)")
        print(f"  dt: median {np.median(dt_hist) if dt_hist else dt:.3g} s  (steps {step_n_count}, retries {n_retry})")
        print(f"  H_T balance residual = {HT_bal_h[-1] if HT_bal_h else 0:.3e} mol/m^2 "
              f"(anode H_T passed {mol_HT_anode:.3e})")
        neu=np.abs(ZS@np.vstack([cNH4,cOH,cLi,cBF4,cSO4]))
        print(f"  max |sum z c| = {neu.max():.2e} mol/m^3 (node {int(np.argmax(neu))})")
        if load:
            print(f"  LOAD summary: runtime={t:.1f}s  i: {i_ref:.4f} -> {I:.4f} A/m^2"
                  f"  energy={energy_J/3.6/1e4:.5f} mWh/cm^2")

    _make_plots(cNH4,cOH,cNH3,cLi,cBF4,cSO4,cH2,
                Q_Li_remain/Q_Li_max*100,Q_H2_stored/Q_H2_max*100,
                times,iH_h,iLi_h,SLi_h,SH2_h,cHL_h,cLiR_h,pH0_h,
                mode_label,t,output_dir,V_h=V_h,OCV_h=OCV_h,i_app=i_app,
                V_cut=(V_cut_chg,V_cut_dis),Q_h=Q_h,i_h=i_h,R_load=R_load,
                post_h=post_h,t_stop=t_stop)
    _make_depth_plot(times,xprof_h,iprof_h,front_h,cLi,phi_el,mode_label,t,output_dir,
                     qq_start/qmax)
    _make_anode_depth_plot(times,fHprof_h,iaprof_h,cNH4,cOH,phi_el,mode_label,t,output_dir,qa_start/qamax)

    gif_frames=[]
    if save_frames and len(saved_states)>1:
        gif_frames=_make_frames(saved_states,saved_times,Q_Li_max,Q_H2_max,
                                mode_label,(f"load R={R_load} Ohm*m^2" if load else i_app),
                                frames_dir,cycle_label=cycle_label)

    return dict(
        mode=mode_label,t_end=t,stop_reason=stop_reason,
        R_load=R_load,i_hist=i_h,Q_hist=Q_h,energy_mWh=energy_J/3.6/1e4,
        post_hist=post_h,t_stop=t_stop,t_total=t_total,
        R_ohmic=R_ohmic,R_ion_cath=R_ion_cath,sigma_layers=sigma_layers,
        sigma_cath_eff=sigma_cath_eff,n_steps=step_n_count,n_retry=n_retry,
        mAh_with_tail=mAh_with_tail,energy_mWh_with_tail=energy_with_tail,
        i_initial=(i_ref if load else i_app),
        mAh_Li=mAh_total,mAh_H=mAh_total,mAh_total=mAh_total,
        SOC_Li_final=Q_Li_remain/Q_Li_max*100,
        SOC_H2_final=Q_H2_stored/Q_H2_max*100,
        output_dir=output_dir,
        times=times,iH_hist=iH_h,iLi_hist=iLi_h,
        SOC_Li_hist=SLi_h,SOC_H2_hist=SH2_h,
        cH_left_hist=cHL_h,cLi_right_hist=cLiR_h,
        V_hist=V_h,OCV_hist=OCV_h,Ecat_hist=Ecat_h,Ean_hist=Ean_h,
        pH_anode_hist=pH0_h,NT_SLMLi_hist=NT_C_h,HT_balance_hist=HT_bal_h,
        xLi_prof_hist=xprof_h,irxn_prof_hist=iprof_h,front_hist=front_h,
        pH_profile=pH_end,cNH3=cNH3,cOH=cOH,cNH4=cNH4,cLi=cLi,cBF4=cBF4,
        xLi_final=q/qmax,phi_l=phi_el,xLi_start=qq_start/qmax,
        fH_final=qa/qamax,fH_start=qa_start/qamax,fH_prof_hist=fHprof_h,ian_prof_hist=iaprof_h,
        R_ion_an=R_ion_an,sigma_an_eff=sigma_an_eff,
        nonuniformity_an_pct=(lambda d: 100*(d.max()-d.min())/d.mean() if d.mean()>0 else 0.0)(np.abs(qa-qa_start)/qamax),
        nonuniformity_pct=(lambda d: 100*(d.max()-d.min())/d.mean() if d.mean()>0 else 0.0)(np.abs(q-qq_start)/qmax),
        Q_Li_max=Q_Li_max,Q_H2_max=Q_H2_max,
        gif_frames=gif_frames,snapshots=snapshots,i_app=i_app,
    )


def _snap(t,mode,cNH4,cOH,cNH3,cLi,cBF4,cSO4,cH2,SOC_Li,SOC_H2,phi,Ecat,Ean,xLi,ik,phis,
          fH=None,ia=None,phisa=None):
    return dict(t=t,mode=mode,cH=cNH4.copy(),cNH4=cNH4.copy(),cOH=cOH.copy(),
                cNH3=cNH3.copy(),pH=pH_profile(cOH),cLi=cLi.copy(),cBF4=cBF4.copy(),
                cSO4=cSO4.copy(),cH2=cH2.copy(),SOC_Li=SOC_Li,SOC_H2=SOC_H2,
                eta=phi.copy(),phi=phi.copy(),Ecat=Ecat,Ean=Ean,eta_valid=True,
                xLi=np.asarray(xLi).copy(),irxn=np.asarray(ik).copy(),phis=phis,
                fH=(None if fH is None else np.asarray(fH).copy()),
                irxn_an=(None if ia is None else np.asarray(ia).copy()),phisa=phisa)

# =============================================================================
# PLOT HELPER
# =============================================================================
def _shade(ax):
    ax.axvline(X_HB*1e6,ls=":",lw=1.2,color="k")
    ax.axvline(X_BL*1e6,ls=":",lw=1.2,color="k")
    ax.axvline(X_LE*1e6,ls="-",lw=1.0,color="0.4")
    ax.axvline(X_NH*1e6,ls="-",lw=1.0,color="0.4")
    ax.axvspan(X_LE*1e6,L*1e6,color="0.85",alpha=0.35,lw=0)
    ax.axvspan(0,X_NH*1e6,color="0.85",alpha=0.35,lw=0)

def _make_anode_depth_plot(times,fH_h,ia_h,cNH4,cOH,phi_l,mode,t,output_dir,f_start):
    """65: what happens INSIDE the porous anode (depth measured from the separator)."""
    if not fH_h: return
    tag=f"{mode}_t{t:.0f}s"
    fig,ax=plt.subplots(2,2,figsize=(13,8))
    n=len(fH_h); picks=sorted(set([0,n//4,n//2,3*n//4,n-1]))
    cols=plt.cm.plasma(np.linspace(0,0.85,len(picks)))
    for c,k in zip(cols,picks):
        ax[0,0].plot(xN_um,np.asarray(fH_h[k])-f_start,lw=2,color=c,label=f"t={times[k]/3600:.2f} h")
        ax[0,1].plot(xN_um,np.asarray(ia_h[k])/max(dx*1e6,1e-12),lw=2,color=c)
    ax[0,0].set_xlabel("depth into anode (um, 0 = separator)"); ax[0,0].set_ylabel("f_H(x,t) - f_H(x,0)")
    ax[0,0].set_title("Change of stored hydrogen with depth"); ax[0,0].legend(fontsize=8); ax[0,0].grid(alpha=0.3)
    ax[0,1].set_xlabel("depth into anode (um)"); ax[0,1].set_ylabel("reaction current (A/m$^2$ per um)")
    ax[0,1].set_title("Reaction distribution (+ = H2 oxidation)"); ax[0,1].grid(alpha=0.3)
    nu=[]
    for fp in fH_h:
        d=np.abs(np.asarray(fp)-f_start); mu=float(np.mean(d))
        nu.append(100*(float(np.max(d))-float(np.min(d)))/mu if mu>0 else 0.0)
    ax[1,0].plot(np.asarray(times)/3600,nu,lw=2,color="tab:purple")
    ax[1,0].set_xlabel("t (h)"); ax[1,0].set_ylabel("(max - min) / mean of |df_H| over depth (%)")
    ax[1,0].set_title("Non-uniformity of anode utilisation"); ax[1,0].grid(alpha=0.3)
    m=x_um<=X_HB*1e6+1
    ax[1,1].semilogy(x_um[m],np.maximum(cNH4[m],1e-6),lw=2,color="tab:blue",label="NH4+")
    ax[1,1].semilogy(x_um[m],np.maximum(cOH[m],1e-6),lw=2,ls="--",color="tab:brown",label="OH-")
    a2=ax[1,1].twinx(); a2.plot(x_um[m],(phi_l[m]-phi_l[0])*1e3,lw=1.5,color="k",ls=":",label="phi_l")
    a2.set_ylabel("phi_l - phi_l(0) (mV)")
    ax[1,1].axvline(X_NH*1e6,color="0.4",lw=1)
    ax[1,1].set_xlabel("x (um)"); ax[1,1].set_ylabel("c (mol/m$^3$, log)")
    ax[1,1].set_title("End state: pore NH4+/OH- and electrolyte potential")
    ax[1,1].legend(fontsize=8,loc="center left"); a2.legend(fontsize=8,loc="center right")
    fig.suptitle(f"{TAG}  porous anode ({L_N*1e6:.0f} um, eps={EPS_AN}, pores: aqueous NH3)  {mode}")
    fig.tight_layout(); fig.savefig(os.path.join(output_dir,f"depth_anode_{tag}.png"),dpi=200); plt.close(fig)

def _make_depth_plot(times,xprof_h,iprof_h,front_h,cLi,phi_l,mode,t,output_dir,x_start):
    """model_64: what happens INSIDE the porous cathode."""
    if not xprof_h: return
    tag=f"{mode}_t{t:.0f}s"
    fig,ax=plt.subplots(2,2,figsize=(13,8))
    n=len(xprof_h); picks=sorted(set([0,n//4,n//2,3*n//4,n-1]))
    cols=plt.cm.viridis(np.linspace(0,0.9,len(picks)))
    for c,k in zip(cols,picks):
        ax[0,0].plot(xE_um,xprof_h[k]-x_start,lw=2,color=c,label=f"t={times[k]/3600:.2f} h")
        ax[0,1].plot(xE_um,np.asarray(iprof_h[k])/max(dx*1e6,1e-12),lw=2,color=c)
    ax[0,0].set_xlabel("depth into cathode (um, 0 = separator)")
    ax[0,0].set_ylabel("x_Li(x,t) - x_Li(x,0)"); ax[0,0].legend(fontsize=8)
    ax[0,0].set_title("Change of solid Li content with depth"); ax[0,0].grid(alpha=0.3)
    ax[0,1].set_xlabel("depth into cathode (um)"); ax[0,1].set_ylabel("reaction current (A/m$^2$ per um)")
    ax[0,1].set_title("Reaction distribution (+ = delithiation)"); ax[0,1].grid(alpha=0.3)
    nu=[]
    for xp in xprof_h:
        d=np.abs(np.asarray(xp)-x_start); mu=float(np.mean(d))
        nu.append(100*(float(np.max(d))-float(np.min(d)))/mu if mu>0 else 0.0)
    ax[1,0].plot(np.asarray(times)/3600,nu,lw=2,color="tab:red")
    ax[1,0].set_xlabel("t (h)"); ax[1,0].set_ylabel("(max - min) / mean of |dx_Li| over depth (%)")
    ax[1,0].set_title("Non-uniformity of utilisation (0 % = uniform)"); ax[1,0].grid(alpha=0.3)
    m=x_um>=X_BL*1e6-1
    ax[1,1].plot(x_um[m],cLi[m]/1000,lw=2,color="orange",label="Li+ (pore)")
    a2=ax[1,1].twinx(); a2.plot(x_um[m],(phi_l[m]-phi_l[m][0])*1e3,lw=1.5,color="k",ls="--",label="phi_l")
    a2.set_ylabel("phi_l - phi_l(start of plot) (mV)")
    ax[1,1].axvline(X_LE*1e6,color="0.4",lw=1)
    ax[1,1].set_xlabel("x (um)"); ax[1,1].set_ylabel("c (M)")
    ax[1,1].set_title("End state: pore Li+ and electrolyte potential")
    ax[1,1].legend(fontsize=8,loc="lower left"); a2.legend(fontsize=8,loc="lower right")
    fig.suptitle(f"{TAG}  porous cathode ({L_E*1e6:.0f} um, eps={EPS_CATH})  {mode}")
    fig.tight_layout(); fig.savefig(os.path.join(output_dir,f"depth_{tag}.png"),dpi=200); plt.close(fig)

def _make_plots(cNH4,cOH,cNH3,cLi,cBF4,cSO4,cH2,SOC_Li,SOC_H2,
                times,iH_h,iLi_h,SLi_h,SH2_h,cHL_h,cLiR_h,pH0_h,
                mode,t,output_dir,V_h=None,OCV_h=None,i_app=1.0,
                V_cut=(V_CUTOFF_CHARGE,V_CUTOFF_DISCHARGE),Q_h=None,i_h=None,
                R_load=None,post_h=None,t_stop=None):
    tag=f"{mode}_t{t:.0f}s"
    head=f"{TAG}  t={t:.0f}s  {mode}  SOC_Li={SOC_Li:.2f}%  SOC_H2={SOC_H2:.2f}%"

    fig,ax=plt.subplots(figsize=(9,5))
    for c,lbl,lw,ls in ((cNH4,"NH4+",2,"-"),(cLi,"Li+",2.4,"-"),(cBF4,"A- (BF4-/TFSI-)",2,"--"),
                        (cSO4,"SO4^2-",1.5,"-"),(cH2,"H2",1.5,"-"),(cOH,"OH-",1.5,"-")):
        ax.plot(x_um,c/1000,lw=lw,ls=ls,label=lbl)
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
        mode="charge", i_app=1.0, x_max=None, SOC_Li_init=1.0,
        max_sim_time=2e5, output_dir=None, load_file=None,      # 63.3: was 2000 s (model_57 era)
        save_frames=True, verbose=True, cycle_label="standalone",
    )
    if result["gif_frames"]:
        gif_path = os.path.join(result["output_dir"],"animation_charge.gif")
        imageio.mimsave(gif_path,result["gif_frames"],duration=0.4)
        print(f"Animation -> {gif_path}")
