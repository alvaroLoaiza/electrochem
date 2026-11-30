"""
cycle_runner_66.py  --  Run N charge/discharge cycles with model_66 (porous anode + cathode).
Output: <repo root>/EN_66_cycles/
          cycle_XX_charge/ , cycle_XX_discharge/   (per half-cycle, model_66 plots)
          cycle_summary.json, cycle_performance.png, all_cycles.gif
          EN_66_report_*.txt / EN_66_simulation_report.pdf  (report_66.py)

CHANGELOG
  66.3 model_66.3: rebuild_D() fixed -- runs from 66-66.2 runners had A- blocked
       in SLM-H (charge 0.2216 instead of 0.2164 mAh/cm2). Rerun old outputs.
  66.2 model_66.2 (numerics: stable logistic + logit bound; no more overflow /
       singular-matrix warnings). No runner change needed.
  66.1 model_66.1 (SO4^2- in SLM-Li D = 1e-15, as model_57-62). No runner change needed.
  66  model_66 (ion restrictions only in SLM-Li; salted anode pores; mobile anions in SLM-H).
  65  model_65 (porous anode + porous cathode; developed as 64b).
  64  model_64 (porous cathode, both electrode reactions inside the Newton step).
      Reports from report_64.py (adds the porous-cathode section). ETA_MODE is
      not used by model_64+ (kinetics = BV from the V8 R_ct); kept for reference.
  63.2 reports from report_63.py (no model_57 dependency); text reports always written.
  63  model_63 (V8 spec parameters, electroneutral solver, adaptive dt).
      X_MAX = None (capacity from cathode loading); MAX_SIM_TIME 1e5 s
      (half-cycles now last ~1.5 h at 1 A/m^2); BLOCK_LI_SLMH default True.
  62  model_62 (D_NH4+ in SLM-Li = 1e-15), N_CYCLES = 6, BLOCK_LI_SLMH switch
      exposed (default False = same Li+ behaviour as model_61).
  61  Same as cycle_runner_60, pointed at model_61 (labels EN_61). Galvanostatic
      cycling only; for resistive-load discharges use load_runner_61.py.
      ETA_MODE exposed in settings (default "fixed" = model_57-60 behaviour).
  60  Rewritten for the model_57/60 API (replaces cycle_runner_58, which used
      the abandoned model_58 interface: C_init, r['Q'], r['C_final'], ...).
      * State handed forward via load_file=<previous half-cycle folder>.
      * Per-half-cycle output_dir so nothing is overwritten.
      * cycle_data built with the keys model_57's report generators expect.
      * GIF: frames subsampled per half-cycle and released from memory
        (model_60 frames are 2000x900 px; keeping all would need >10 GB).
      * Extra model_60 diagnostics: anode pH, NH3 leak into SLM-Li,
        H_T balance residual.
"""

import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import imageio.v2 as imageio

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model_66
from model_66 import run_simulation, generate_report, generate_text_reports

# ── Settings ──────────────────────────────────────────────────────────────────
N_CYCLES       = 6
I_APP          = 1.0       # A/m^2
X_MAX          = None      # None = capacity from V8 cathode loading (3.9 mAh/cm2)
ETA_MODE       = "rct"     # NOT USED since model_64 (kinetics = BV from V8 R_ct); kept for reference
BLOCK_LI_SLMH  = True      # spec: Li+ rejection > 99% (False: D_Li+ in SLM-H = 1e-11)
SOC_LI_INIT    = 1.0       # first charge starts from a full cathode
MAX_SIM_TIME   = 1e5    # s per half-cycle (cutoffs normally stop earlier)
SNAPSHOT_TIMES = None      # None = model default (10/25/50/75/100% of max time)
SAVE_FRAMES    = True      # per-half-cycle frames + animation
GIF_FRAMES_PER_HALF = 15   # frames kept per half-cycle in all_cycles.gif
VERBOSE        = True

ROOT    = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT_DIR = os.path.join(ROOT, "EN_66_cycles")
os.makedirs(OUT_DIR, exist_ok=True)


def _half(mode, cyc, load_from):
    rel = os.path.join("EN_66_cycles", f"cycle_{cyc:02d}_{mode}")
    r = run_simulation(
        mode=mode, i_app=I_APP, x_max=X_MAX, SOC_Li_init=SOC_LI_INIT,
        max_sim_time=MAX_SIM_TIME, output_dir=rel, load_file=load_from,
        save_frames=SAVE_FRAMES, verbose=VERBOSE,
        cycle_label=f"cycle {cyc} {mode}", snapshot_times=SNAPSHOT_TIMES,
    )
    # keep a subsample for the combined GIF, then free the rest
    fr = r.get("gif_frames") or []
    if fr:
        idx = np.linspace(0, len(fr) - 1, min(GIF_FRAMES_PER_HALF, len(fr))).astype(int)
        r["gif_keep"] = [fr[i] for i in idx]
        imageio.mimsave(os.path.join(r["output_dir"], f"animation_{mode}.gif"),
                        fr, duration=0.4)
    else:
        r["gif_keep"] = []
    r["gif_frames"] = None
    return r


def main():
    model_66.ETA_MODE = ETA_MODE
    model_66.BLOCK_LI_SLMH = BLOCK_LI_SLMH; model_66.rebuild_D()
    print(f"\n{'='*64}\n  model_66 cycle runner  --  {N_CYCLES} cycles  "
          f"i_app={I_APP} A/m^2  ETA_MODE={ETA_MODE}  BLOCK_LI_SLMH={BLOCK_LI_SLMH}\n  Output -> {OUT_DIR}\n{'='*64}")

    cycle_data, all_results, gif = [], [], []
    load_from = None                       # first charge: fresh ICs

    for cyc in range(1, N_CYCLES + 1):
        print(f"\n-- CYCLE {cyc} " + "-"*50)
        rc = _half("charge", cyc, load_from)
        rd = _half("discharge", cyc, rc["output_dir"])
        load_from = rd["output_dir"]

        ce = 100.0 * rd["mAh_total"] / rc["mAh_total"] if rc["mAh_total"] > 0 else 0.0
        cycle_data.append(dict(
            cycle=cyc,
            charge_mAh=rc["mAh_total"], discharge_mAh=rd["mAh_total"],
            coulombic_eff=ce,
            charge_t=rc["t_end"], discharge_t=rd["t_end"],
            charge_stop=rc["stop_reason"], discharge_stop=rd["stop_reason"],
            charge_mAh_Li=rc["mAh_Li"], charge_mAh_H=rc["mAh_H"],
            discharge_mAh_Li=rd["mAh_Li"], discharge_mAh_H=rd["mAh_H"],
            SOC_Li_end_charge=rc["SOC_Li_final"],
            SOC_Li_end_discharge=rd["SOC_Li_final"],
            # model_60/61 diagnostics
            pH_anode_end_charge=rc["pH_anode_hist"][-1],
            pH_anode_end_discharge=rd["pH_anode_hist"][-1],
            NH3_leak_SLMLi=rd["NT_SLMLi_hist"][-1],
            HT_residual=rd["HT_balance_hist"][-1],
        ))
        all_results.append((rc, rd))
        gif += rc["gif_keep"] + rd["gif_keep"]

    _print_summary(cycle_data)
    with open(os.path.join(OUT_DIR, "cycle_summary.json"), "w") as f:
        json.dump(cycle_data, f, indent=2, default=float)
    _plot_performance(cycle_data)

    if gif:
        imageio.mimsave(os.path.join(OUT_DIR, "all_cycles.gif"), gif, duration=0.4)
        print(f"  all_cycles.gif ({len(gif)} frames)")

    generate_text_reports(cycle_data, all_results, OUT_DIR, verbose=True)   # report_63.py
    generate_report(cycle_data, all_results,
                    os.path.join(OUT_DIR, "EN_66_simulation_report.pdf"),
                    i_app=I_APP, x_max=X_MAX)
    print(f"\nDone. All outputs in: {OUT_DIR}\n")


def _print_summary(cd):
    print("\n" + "="*92)
    print(f"  {'Cyc':>3}  {'Q_chg':>9}  {'Q_dis':>9}  {'CE%':>6}  {'pH_an chg':>9}  "
          f"{'pH_an dis':>9}  {'NH3 SLMLi':>9}  Stops (chg | dis)")
    print("  " + "-"*88)
    for d in cd:
        print(f"  {d['cycle']:>3}  {d['charge_mAh']:9.5f}  {d['discharge_mAh']:9.5f}  "
              f"{d['coulombic_eff']:6.1f}  {d['pH_anode_end_charge']:9.3f}  "
              f"{d['pH_anode_end_discharge']:9.3f}  {d['NH3_leak_SLMLi']:9.2e}  "
              f"{d['charge_stop']} | {d['discharge_stop']}")
    print("="*92)


def _plot_performance(cd):
    c = [d["cycle"] for d in cd]
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle(f"model_66 -- cycle performance  (i_app={I_APP} A/m$^2$)")
    ax[0,0].plot(c, [d["charge_mAh"] for d in cd], "o-", label="charge")
    ax[0,0].plot(c, [d["discharge_mAh"] for d in cd], "s-", label="discharge")
    ax[0,0].set_ylabel("mAh/cm$^2$"); ax[0,0].set_title("Capacity"); ax[0,0].legend()
    ax[0,1].plot(c, [d["coulombic_eff"] for d in cd], "D-", color="seagreen")
    ax[0,1].set_ylabel("%"); ax[0,1].set_title("Coulombic efficiency")
    ax[1,0].plot(c, [d["pH_anode_end_charge"] for d in cd], "o-", label="end of charge")
    ax[1,0].plot(c, [d["pH_anode_end_discharge"] for d in cd], "s-", label="end of discharge")
    ax[1,0].set_ylabel("pH"); ax[1,0].set_title("pH at anode face"); ax[1,0].legend()
    ax[1,1].plot(c, [d["NH3_leak_SLMLi"] for d in cd], "^-", color="tab:red")
    ax[1,1].set_ylabel("mol/m$^2$"); ax[1,1].set_title("NH3 inventory in SLM-Li (allowed in model_66)")
    for a in ax.flat:
        a.set_xlabel("Cycle"); a.set_xticks(c); a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "cycle_performance.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
