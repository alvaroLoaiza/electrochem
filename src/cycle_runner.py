# cycle_runner.py
# Runs N charge/discharge cycles using model_47.run_simulation().
#
# Usage:
#   python cycle_runner.py

import os
import json
import numpy as np
import matplotlib.pyplot as plt
from model_47 import run_simulation

# =============================================================================
# CYCLING SETTINGS
# =============================================================================
N_CYCLES      = 5        # number of full charge/discharge cycles
I_APP         = 1.0      # A/m^2 (same for charge and discharge)
X_MAX         = 0.001    # Li stoichiometry limit
MAX_SIM_TIME  = 2000.0   # seconds per half-cycle
BASE_DIR      = "EN_47_cycles"
# =============================================================================

os.makedirs(BASE_DIR, exist_ok=True)

# Track per-cycle metrics
cycle_data = []

print("=" * 65)
print(f"  CYCLE RUNNER  —  {N_CYCLES} cycles  —  i={I_APP} A/m²  x_max={X_MAX}")
print("=" * 65)

for cycle in range(N_CYCLES):
    print(f"\n{'='*65}")
    print(f"  CYCLE {cycle+1}/{N_CYCLES}")
    print(f"{'='*65}")

    charge_dir    = os.path.join(BASE_DIR, f"cycle_{cycle+1:02d}_charge")
    discharge_dir = os.path.join(BASE_DIR, f"cycle_{cycle+1:02d}_discharge")

    # ── Charge ────────────────────────────────────────────────────────────
    print(f"\n  >> CHARGE (cycle {cycle+1})")
    charge_load = None
    if cycle > 0:
        # Load from previous discharge end-state
        prev_discharge = os.path.join(BASE_DIR, f"cycle_{cycle:02d}_discharge")
        charge_load = prev_discharge

    charge_result = run_simulation(
        mode         = "charge",
        i_app        = I_APP,
        x_max        = X_MAX,
        SOC_Li_init  = 1.0,       # only used if charge_load is None (cycle 0)
        max_sim_time = MAX_SIM_TIME,
        output_dir   = charge_dir,
        load_file    = charge_load,
        save_frames  = True,
        verbose      = True,
    )

    # ── Discharge ─────────────────────────────────────────────────────────
    print(f"\n  >> DISCHARGE (cycle {cycle+1})")
    discharge_result = run_simulation(
        mode         = "discharge",
        i_app        = I_APP,
        x_max        = X_MAX,
        max_sim_time = MAX_SIM_TIME,
        output_dir   = discharge_dir,
        load_file    = charge_dir,    # always load from this cycle's charge
        save_frames  = True,
        verbose      = True,
    )

    # ── Coulombic efficiency ──────────────────────────────────────────────
    CE = (discharge_result["mAh_Li"] / charge_result["mAh_Li"] * 100
          if charge_result["mAh_Li"] > 0 else 0.0)

    entry = dict(
        cycle         = cycle + 1,
        charge_mAh    = charge_result["mAh_Li"],
        discharge_mAh = discharge_result["mAh_Li"],
        coulombic_eff = CE,
        charge_t      = charge_result["t_end"],
        discharge_t   = discharge_result["t_end"],
        charge_stop   = charge_result["stop_reason"],
        discharge_stop= discharge_result["stop_reason"],
        SOC_Li_after_charge   = charge_result["SOC_Li_final"],
        SOC_Li_after_discharge= discharge_result["SOC_Li_final"],
    )
    cycle_data.append(entry)

    print(f"\n  ── Cycle {cycle+1} summary ──")
    print(f"     Charge capacity:    {entry['charge_mAh']:.4f} mAh/cm²")
    print(f"     Discharge capacity: {entry['discharge_mAh']:.4f} mAh/cm²")
    print(f"     Coulombic eff.:     {CE:.1f}%")
    print(f"     Charge stop:        {entry['charge_stop']}")
    print(f"     Discharge stop:     {entry['discharge_stop']}")

# =============================================================================
# SAVE CYCLE SUMMARY
# =============================================================================
summary_path = os.path.join(BASE_DIR, "cycle_summary.json")
with open(summary_path, "w") as f:
    json.dump(cycle_data, f, indent=2)
print(f"\nCycle summary saved → {summary_path}")

# =============================================================================
# CYCLE PLOTS
# =============================================================================
cycles      = [d["cycle"]         for d in cycle_data]
charge_cap  = [d["charge_mAh"]    for d in cycle_data]
disch_cap   = [d["discharge_mAh"] for d in cycle_data]
CE_list     = [d["coulombic_eff"] for d in cycle_data]

fig, axes = plt.subplots(2, 1, figsize=(9, 8), sharex=True)

# Capacity vs cycle
axes[0].plot(cycles, charge_cap,  "o-", lw=2, color="steelblue", label="Charge capacity")
axes[0].plot(cycles, disch_cap,   "s-", lw=2, color="orange",    label="Discharge capacity")
axes[0].set_ylabel("Capacity (mAh/cm²)")
axes[0].set_title(f"Cycling performance  —  i={I_APP} A/m²  x_max={X_MAX}")
axes[0].legend(); axes[0].grid(True, alpha=0.3)

# Coulombic efficiency vs cycle
axes[1].plot(cycles, CE_list, "D-", lw=2, color="green", label="Coulombic efficiency")
axes[1].axhline(100, ls="--", color="k", lw=1, alpha=0.5)
axes[1].set_xlabel("Cycle number")
axes[1].set_ylabel("Coulombic efficiency (%)")
axes[1].set_ylim(0, 110)
axes[1].legend(); axes[1].grid(True, alpha=0.3)
axes[1].set_xticks(cycles)

fig.tight_layout()
plot_path = os.path.join(BASE_DIR, "cycle_performance.png")
fig.savefig(plot_path, dpi=300)
plt.close(fig)
print(f"Cycle performance plot → {plot_path}")

# Print summary table
print(f"\n{'Cycle':>7}  {'Q_charge':>10}  {'Q_discharge':>12}  {'CE%':>8}  {'Charge stop'}")
print("-" * 70)
for d in cycle_data:
    print(f"{d['cycle']:>7}  {d['charge_mAh']:>10.4f}  {d['discharge_mAh']:>12.4f}  "
          f"{d['coulombic_eff']:>7.1f}%  {d['charge_stop']}")

print("\nDone.")