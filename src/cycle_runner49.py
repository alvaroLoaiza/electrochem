# cycle_runner.py
# Runs N charge/discharge cycles using model_49.run_simulation().
# Produces ONE combined GIF covering all cycles + performance plot.
#
# Usage:  python cycle_runner.py
# Both model_49.py and cycle_runner.py must be in the same folder.

import os, json
import numpy as np
import matplotlib.pyplot as plt
import imageio.v2 as imageio
from model_49 import run_simulation
import pathlib

# Resolve project root (parent of src/ if running from src/)
_here = pathlib.Path(__file__).resolve().parent
PROJECT_ROOT = _here.parent if _here.name == "src" else _here

# =============================================================================
# USER SETTINGS
# =============================================================================
N_CYCLES     = 5
I_APP        = 1.0      # A/m^2
X_MAX        = 0.001
MAX_SIM_TIME = 2000.0   # seconds per half-cycle
BASE_DIR     = str(PROJECT_ROOT / "EN_49_cycles")
# =============================================================================

os.makedirs(BASE_DIR, exist_ok=True)
cycle_data     = []
all_gif_frames = []   # all frames from every half-cycle go here

print("=" * 65)
print(f"  CYCLE RUNNER  |  {N_CYCLES} cycles  |  i={I_APP} A/m^2  |  x_max={X_MAX}")
print("=" * 65)

for cycle in range(N_CYCLES):
    cyc = cycle + 1
    print(f"\n{'='*65}\n  CYCLE {cyc}/{N_CYCLES}\n{'='*65}")

    charge_dir    = os.path.join(BASE_DIR, f"cycle_{cyc:02d}_charge")
    discharge_dir = os.path.join(BASE_DIR, f"cycle_{cyc:02d}_discharge")
    label = f"cycle {cyc}"

    # ── CHARGE ────────────────────────────────────────────────────────────
    print(f"\n  >> CHARGE (cycle {cyc})")
    charge_load = None
    if cycle > 0:
        charge_load = os.path.join(BASE_DIR, f"cycle_{cycle:02d}_discharge")

    cr = run_simulation(
        mode         = "charge",
        i_app        = I_APP,
        x_max        = X_MAX,
        SOC_Li_init  = 1.0,
        max_sim_time = MAX_SIM_TIME,
        output_dir   = charge_dir,
        load_file    = charge_load,
        save_frames  = True,
        verbose      = True,
        cycle_label  = label,
    )
    ch_frames = cr.get("gif_frames", [])
    print(f"  Charge frames collected: {len(ch_frames)}")
    all_gif_frames.extend(ch_frames)

    # ── DISCHARGE ─────────────────────────────────────────────────────────
    print(f"\n  >> DISCHARGE (cycle {cyc})")
    dr = run_simulation(
        mode         = "discharge",
        i_app        = I_APP,
        x_max        = X_MAX,
        max_sim_time = MAX_SIM_TIME,
        output_dir   = discharge_dir,
        load_file    = charge_dir,
        save_frames  = True,
        verbose      = True,
        cycle_label  = label,
    )
    dis_frames = dr.get("gif_frames", [])
    print(f"  Discharge frames collected: {len(dis_frames)}")
    all_gif_frames.extend(dis_frames)

    # ── METRICS ───────────────────────────────────────────────────────────
    CE = dr["mAh_total"] / cr["mAh_total"] * 100 if cr["mAh_total"] > 0 else 0.0
    entry = dict(
        cycle           = cyc,
        charge_mAh      = cr["mAh_total"],
        discharge_mAh   = dr["mAh_total"],
        charge_mAh_Li   = cr["mAh_Li"],
        charge_mAh_H    = cr["mAh_H"],
        discharge_mAh_Li= dr["mAh_Li"],
        discharge_mAh_H = dr["mAh_H"],
        coulombic_eff   = CE,
        charge_t        = cr["t_end"],
        discharge_t     = dr["t_end"],
        charge_stop     = cr["stop_reason"],
        discharge_stop  = dr["stop_reason"],
        SOC_Li_end_charge    = cr["SOC_Li_final"],
        SOC_Li_end_discharge = dr["SOC_Li_final"],
    )
    cycle_data.append(entry)

    print(f"\n  -- Cycle {cyc} summary --")
    print(f"     Charge    total={cr['mAh_total']:.4f}  Li={cr['mAh_Li']:.4f}  H={cr['mAh_H']:.4f} mAh/cm^2")
    print(f"     Discharge total={dr['mAh_total']:.4f}  Li={dr['mAh_Li']:.4f}  H={dr['mAh_H']:.4f} mAh/cm^2")
    print(f"     Coulombic efficiency: {CE:.1f}%")
    print(f"     Stops: charge={entry['charge_stop']}  |  discharge={entry['discharge_stop']}")

# =============================================================================
# SAVE SINGLE COMBINED GIF
# =============================================================================
print(f"\nTotal frames accumulated: {len(all_gif_frames)}")
if all_gif_frames:
    gif_path = os.path.join(BASE_DIR, "all_cycles.gif")
    imageio.mimsave(gif_path, all_gif_frames, duration=0.3)
    print(f"Full cycle GIF ({len(all_gif_frames)} frames) -> {gif_path}")
else:
    print("WARNING: No frames collected — GIF not saved.")

# =============================================================================
# SAVE SUMMARY JSON
# =============================================================================
summary_path = os.path.join(BASE_DIR, "cycle_summary.json")
with open(summary_path, "w") as f:
    json.dump(cycle_data, f, indent=2)
print(f"Cycle summary -> {summary_path}")

# =============================================================================
# PERFORMANCE PLOT
# =============================================================================
cycs    = [d["cycle"]          for d in cycle_data]
q_chg   = [d["charge_mAh"]    for d in cycle_data]
q_dis   = [d["discharge_mAh"] for d in cycle_data]
CE_list = [d["coulombic_eff"] for d in cycle_data]
chg_Li  = [d["charge_mAh_Li"]    for d in cycle_data]
chg_H   = [d["charge_mAh_H"]     for d in cycle_data]
dis_Li  = [d["discharge_mAh_Li"] for d in cycle_data]
dis_H   = [d["discharge_mAh_H"]  for d in cycle_data]

fig, axes = plt.subplots(2, 1, figsize=(9, 8), sharex=True)

axes[0].plot(cycs, q_chg,  "o-", lw=2.5, color="steelblue", label="Charge (total)")
axes[0].plot(cycs, q_dis,  "s-", lw=2.5, color="orange",    label="Discharge (total)")
axes[0].plot(cycs, chg_Li, "o--",lw=1,   color="steelblue", alpha=0.4, label="Charge Li")
axes[0].plot(cycs, chg_H,  "o:", lw=1,   color="steelblue", alpha=0.4, label="Charge H")
axes[0].plot(cycs, dis_Li, "s--",lw=1,   color="orange",    alpha=0.4, label="Discharge Li")
axes[0].plot(cycs, dis_H,  "s:", lw=1,   color="orange",    alpha=0.4, label="Discharge H")
axes[0].set_ylabel("Capacity (mAh/cm^2)")
axes[0].set_title(f"Cycling performance  |  i={I_APP} A/m^2  x_max={X_MAX}")
axes[0].legend(fontsize=8, ncol=2); axes[0].grid(True, alpha=0.3)

axes[1].plot(cycs, CE_list, "D-", lw=2, color="green", label="Coulombic efficiency")
axes[1].axhline(100, ls="--", color="k", lw=1, alpha=0.5)
for c, ce in zip(cycs, CE_list):
    axes[1].annotate(f"{ce:.1f}%", (c, ce),
                     textcoords="offset points", xytext=(0, 8),
                     ha="center", fontsize=9)
axes[1].set_xlabel("Cycle number")
axes[1].set_ylabel("Coulombic efficiency (%)")
axes[1].set_ylim(0, 115); axes[1].set_xticks(cycs)
axes[1].legend(); axes[1].grid(True, alpha=0.3)

fig.tight_layout()
plot_path = os.path.join(BASE_DIR, "cycle_performance.png")
fig.savefig(plot_path, dpi=300); plt.close(fig)
print(f"Performance plot -> {plot_path}")

# =============================================================================
# SUMMARY TABLE
# =============================================================================
print(f"\n{'Cycle':>6}  {'Q_chg':>10}  {'Q_dis':>10}  {'CE%':>7}  Stop reason (charge)")
print("-" * 70)
for d in cycle_data:
    print(f"{d['cycle']:>6}  {d['charge_mAh']:>10.4f}  {d['discharge_mAh']:>10.4f}  "
          f"{d['coulombic_eff']:>6.1f}%  {d['charge_stop']}")

print("\nDone.")
