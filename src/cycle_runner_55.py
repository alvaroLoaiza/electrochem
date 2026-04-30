# cycle_runner_55.py
# Runs N charge/discharge cycles using model_55.run_simulation().
# Changes from cycle_runner_54:
#   - Updated to import from model_55 (eta(x) scaling fix)
#   - Output directory updated to EN_55_cycles
#   - No logic changes — all fixes are in model_55.py
# Produces GIF + performance plot + comprehensive PDF report.
#
# Usage:  python cycle_runner_55.py
# Both model_55.py and cycle_runner_55.py must be in the same folder (src/).

import os
import json
import pathlib

import numpy as np
import matplotlib.pyplot as plt
import imageio.v2 as imageio

from model_55 import run_simulation, generate_report, generate_text_reports

# =============================================================================
# RESOLVE PROJECT ROOT
# =============================================================================
_here        = pathlib.Path(__file__).resolve().parent
PROJECT_ROOT = _here.parent if _here.name == "src" else _here

# =============================================================================
# USER SETTINGS
# =============================================================================
N_CYCLES     = 5
I_APP        = 1.0       # A/m^2
X_MAX        = 0.001
MAX_SIM_TIME = 2000.0    # seconds per half-cycle
BASE_DIR     = str(PROJECT_ROOT / "EN_55_cycles")

# Set True to produce human + machine readable .txt reports
VERBOSE_REPORTS = True

# Snapshot times within each half-cycle (seconds) for concentration profiles
# The simulation will capture profiles at these moments (or nearest step)
SNAPSHOT_TIMES = [10, 30, 60, 90, 120]   # adjust to your expected run duration
# =============================================================================

os.makedirs(BASE_DIR, exist_ok=True)

print("=" * 65)
print(f"  CYCLE RUNNER 52")
print(f"  Cycles      : {N_CYCLES}")
print(f"  i_app       : {I_APP} A/m^2")
print(f"  x_max       : {X_MAX}")
print(f"  Output dir  : {BASE_DIR}")
print("=" * 65)

cycle_data     = []
all_gif_frames = []
all_results    = []   # list of (charge_result, discharge_result) per cycle

for cycle in range(N_CYCLES):
    cyc           = cycle + 1
    charge_dir    = os.path.join(BASE_DIR, f"cycle_{cyc:02d}_charge")
    discharge_dir = os.path.join(BASE_DIR, f"cycle_{cyc:02d}_discharge")
    label         = f"cycle {cyc}"

    print(f"\n{'='*65}")
    print(f"  CYCLE {cyc}/{N_CYCLES}")
    print(f"{'='*65}")

    # ── CHARGE ────────────────────────────────────────────────────────────
    print(f"\n  >> CHARGE")
    charge_load = None
    if cycle > 0:
        charge_load = os.path.join(BASE_DIR, f"cycle_{cycle:02d}_discharge")

    cr = run_simulation(
        mode            = "charge",
        i_app           = I_APP,
        x_max           = X_MAX,
        SOC_Li_init     = 1.0,
        max_sim_time    = MAX_SIM_TIME,
        output_dir      = charge_dir,
        load_file       = charge_load,
        save_frames     = True,
        verbose         = True,
        cycle_label     = label,
        snapshot_times  = SNAPSHOT_TIMES,
    )
    ch_frames = cr.get("gif_frames", [])
    print(f"  Charge frames: {len(ch_frames)}")
    all_gif_frames.extend(ch_frames)

    # ── DISCHARGE ─────────────────────────────────────────────────────────
    print(f"\n  >> DISCHARGE")
    dr = run_simulation(
        mode            = "discharge",
        i_app           = I_APP,
        x_max           = X_MAX,
        max_sim_time    = MAX_SIM_TIME,
        output_dir      = discharge_dir,
        load_file       = charge_dir,
        save_frames     = True,
        verbose         = True,
        cycle_label     = label,
        snapshot_times  = SNAPSHOT_TIMES,
    )
    dis_frames = dr.get("gif_frames", [])
    print(f"  Discharge frames: {len(dis_frames)}")
    all_gif_frames.extend(dis_frames)

    all_results.append((cr, dr))

    # ── METRICS ───────────────────────────────────────────────────────────
    CE = (dr["mAh_total"] / cr["mAh_total"] * 100
          if cr["mAh_total"] > 0 else 0.0)

    entry = dict(
        cycle                = cyc,
        charge_mAh           = cr["mAh_total"],
        discharge_mAh        = dr["mAh_total"],
        charge_mAh_Li        = cr["mAh_Li"],
        charge_mAh_H         = cr["mAh_H"],
        discharge_mAh_Li     = dr["mAh_Li"],
        discharge_mAh_H      = dr["mAh_H"],
        coulombic_eff        = CE,
        charge_t             = cr["t_end"],
        discharge_t          = dr["t_end"],
        charge_stop          = cr["stop_reason"],
        discharge_stop       = dr["stop_reason"],
        SOC_Li_end_charge    = cr["SOC_Li_final"],
        SOC_Li_end_discharge = dr["SOC_Li_final"],
    )
    cycle_data.append(entry)

    print(f"\n  -- Cycle {cyc} summary --")
    print(f"     Charge    : total={cr['mAh_total']:.4f}  "
          f"Li={cr['mAh_Li']:.4f}  H={cr['mAh_H']:.4f}  mAh/cm^2")
    print(f"     Discharge : total={dr['mAh_total']:.4f}  "
          f"Li={dr['mAh_Li']:.4f}  H={dr['mAh_H']:.4f}  mAh/cm^2")
    print(f"     CE        : {CE:.1f}%")
    print(f"     Stops     : charge={entry['charge_stop']}"
          f"  |  discharge={entry['discharge_stop']}")

# =============================================================================
# COMBINED GIF
# =============================================================================
print(f"\nTotal frames: {len(all_gif_frames)}")
if all_gif_frames:
    gif_path = os.path.join(BASE_DIR, "all_cycles.gif")
    imageio.mimsave(gif_path, all_gif_frames, duration=0.3)
    print(f"GIF ({len(all_gif_frames)} frames) -> {gif_path}")
else:
    print("WARNING: no frames — GIF not saved.")

# =============================================================================
# SUMMARY JSON
# =============================================================================
summary_path = os.path.join(BASE_DIR, "cycle_summary.json")
with open(summary_path, "w") as f:
    json.dump(cycle_data, f, indent=2)
print(f"Summary JSON -> {summary_path}")

# =============================================================================
# PERFORMANCE PLOT
# =============================================================================
cycs    = [d["cycle"]          for d in cycle_data]
q_chg   = [d["charge_mAh"]    for d in cycle_data]
q_dis   = [d["discharge_mAh"] for d in cycle_data]
CE_list = [d["coulombic_eff"]  for d in cycle_data]
chg_Li  = [d["charge_mAh_Li"]    for d in cycle_data]
chg_H   = [d["charge_mAh_H"]     for d in cycle_data]
dis_Li  = [d["discharge_mAh_Li"] for d in cycle_data]
dis_H   = [d["discharge_mAh_H"]  for d in cycle_data]

fig, axes = plt.subplots(2, 1, figsize=(9, 8), sharex=True)
axes[0].plot(cycs,q_chg,"o-",lw=2.5,color="steelblue",label="Charge (total)")
axes[0].plot(cycs,q_dis,"s-",lw=2.5,color="orange",label="Discharge (total)")
axes[0].plot(cycs,chg_Li,"o--",lw=1,color="steelblue",alpha=0.4,label="Charge Li")
axes[0].plot(cycs,chg_H,"o:",lw=1,color="steelblue",alpha=0.4,label="Charge H")
axes[0].plot(cycs,dis_Li,"s--",lw=1,color="orange",alpha=0.4,label="Discharge Li")
axes[0].plot(cycs,dis_H,"s:",lw=1,color="orange",alpha=0.4,label="Discharge H")
axes[0].set_ylabel("Capacity (mAh/cm^2)")
axes[0].set_title(f"EN_55 Cycling  |  i={I_APP} A/m^2  x_max={X_MAX}")
axes[0].legend(fontsize=8, ncol=2); axes[0].grid(True, alpha=0.3)

axes[1].plot(cycs,CE_list,"D-",lw=2,color="green",label="Coulombic efficiency")
axes[1].axhline(100,ls="--",color="k",lw=1,alpha=0.5)
for c, ce in zip(cycs, CE_list):
    axes[1].annotate(f"{ce:.1f}%",(c,ce),textcoords="offset points",
                     xytext=(0,8),ha="center",fontsize=9)
axes[1].set_xlabel("Cycle number"); axes[1].set_ylabel("CE (%)")
axes[1].set_ylim(0,115); axes[1].set_xticks(cycs)
axes[1].legend(); axes[1].grid(True, alpha=0.3)
fig.tight_layout()
plot_path = os.path.join(BASE_DIR, "cycle_performance.png")
fig.savefig(plot_path, dpi=300); plt.close(fig)
print(f"Performance plot -> {plot_path}")

# =============================================================================
# PDF REPORT
# =============================================================================
report_path = os.path.join(BASE_DIR, "EN_55_simulation_report.pdf")
print(f"\nGenerating PDF report...")
generate_report(cycle_data, all_results, report_path, i_app=I_APP, x_max=X_MAX)

# =============================================================================
# TEXT REPORTS
# =============================================================================
print(f"\nGenerating text reports (verbose={VERBOSE_REPORTS})...")
generate_text_reports(cycle_data, all_results, BASE_DIR, verbose=VERBOSE_REPORTS)

# =============================================================================
# SUMMARY TABLE
# =============================================================================
print(f"\n{'Cycle':>6}  {'Q_chg':>10}  {'Q_dis':>10}  {'CE%':>7}  Stop (charge)")
print("-" * 70)
for d in cycle_data:
    print(f"{d['cycle']:>6}  {d['charge_mAh']:>10.4f}  "
          f"{d['discharge_mAh']:>10.4f}  "
          f"{d['coulombic_eff']:>6.1f}%  {d['charge_stop']}")

print("\nDone.")
print(f"\nOutputs in: {BASE_DIR}")
print(f"  - all_cycles.gif")
print(f"  - cycle_summary.json")
print(f"  - cycle_performance.png")
print(f"  - EN_55_simulation_report.pdf   <-- main deliverable")
print(f"  - cycle_XX_charge/  and  cycle_XX_discharge/  (per-cycle plots)")
