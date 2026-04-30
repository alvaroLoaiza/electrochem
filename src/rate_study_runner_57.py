# rate_study_runner_57.py
# Rate capability study using model_57.run_simulation().
# Runs a single charge/discharge cycle at each specified current density,
# then produces a comprehensive rate capability report.
#
# What this answers:
#   - How does capacity fade with increasing i_app?
#   - How does eta(x) in SLM-H scale with current density?
#   - What is the safe operating window for this membrane design?
#   - At what C-rate does H+ depletion dominate vs voltage cutoff?
#
# Usage:  python rate_study_runner.py
# Requires model_57.py in the same folder.

import os
import json
import pathlib
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from model_57 import run_simulation

# =============================================================================
# RESOLVE PROJECT ROOT
# =============================================================================
_here        = pathlib.Path(__file__).resolve().parent
PROJECT_ROOT = _here.parent if _here.name == "src" else _here

# =============================================================================
# USER SETTINGS
# =============================================================================
# Current densities to test [A/m^2]
# Spans ~0.1C to ~5C equivalent
I_APP_LIST   = [0.1, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0]

X_MAX        = 0.001
MAX_SIM_TIME = 5000.0    # longer timeout for slow rates
BASE_DIR     = str(PROJECT_ROOT / "EN_57_rate_study")

# Snapshot times for eta(x) profiles
SNAPSHOT_TIMES = [5, 15, 30, 60, 90]

# Set False to skip GIF generation (much faster)
SAVE_FRAMES  = False

# Set False to skip text reports
VERBOSE_REPORTS = True
# =============================================================================

os.makedirs(BASE_DIR, exist_ok=True)

print("=" * 65)
print(f"  RATE CAPABILITY STUDY — EN_57")
print(f"  Current densities: {I_APP_LIST} A/m^2")
print(f"  x_max            : {X_MAX}")
print(f"  Output dir       : {BASE_DIR}")
print("=" * 65)

rate_data   = []   # summary per i_app
all_results = []   # (charge_result, discharge_result) per i_app

for i_app in I_APP_LIST:
    tag = f"i{i_app:.2f}".replace(".", "p")
    charge_dir    = os.path.join(BASE_DIR, f"{tag}_charge")
    discharge_dir = os.path.join(BASE_DIR, f"{tag}_discharge")

    print(f"\n{'='*65}")
    print(f"  i_app = {i_app} A/m^2")
    print(f"{'='*65}")

    # ── CHARGE ────────────────────────────────────────────────────────────
    print(f"\n  >> CHARGE  i={i_app} A/m^2")
    cr = run_simulation(
        mode           = "charge",
        i_app          = i_app,
        x_max          = X_MAX,
        SOC_Li_init    = 1.0,
        max_sim_time   = MAX_SIM_TIME,
        output_dir     = charge_dir,
        load_file      = None,
        save_frames    = SAVE_FRAMES,
        verbose        = True,
        cycle_label    = f"rate_{tag}",
        snapshot_times = SNAPSHOT_TIMES,
    )

    # ── DISCHARGE ─────────────────────────────────────────────────────────
    print(f"\n  >> DISCHARGE  i={i_app} A/m^2")
    dr = run_simulation(
        mode           = "discharge",
        i_app          = i_app,
        x_max          = X_MAX,
        max_sim_time   = MAX_SIM_TIME,
        output_dir     = discharge_dir,
        load_file      = charge_dir,
        save_frames    = SAVE_FRAMES,
        verbose        = True,
        cycle_label    = f"rate_{tag}",
        snapshot_times = SNAPSHOT_TIMES,
    )

    all_results.append((cr, dr))

    # ── eta(x) stats from last VALID charge snapshot ─────────────────────
    eta_slmh_min = eta_slmh_max = eta_slmh_mean = float("nan")
    eta_slmb_min = eta_slmb_max = eta_slmb_mean = float("nan")
    eta_valid_flag = False
    if cr["snapshots"]:
        from model_57 import mask_A, mask_B, mask_C
        # use last valid snapshot
        for snap in reversed(cr["snapshots"]):
            if "eta" in snap and snap.get("eta_valid", False):
                eta = snap["eta"] * 1000
                eta_slmh_min   = float(eta[mask_A].min())
                eta_slmh_max   = float(eta[mask_A].max())
                eta_slmh_mean  = float(eta[mask_A].mean())
                eta_slmb_min   = float(eta[mask_B].min())
                eta_slmb_max   = float(eta[mask_B].max())
                eta_slmb_mean  = float(eta[mask_B].mean())
                eta_valid_flag = True
                break

    CE = (dr["mAh_total"] / cr["mAh_total"] * 100
          if cr["mAh_total"] > 0 else 0.0)

    entry = dict(
        i_app          = i_app,
        charge_mAh     = cr["mAh_total"],
        discharge_mAh  = dr["mAh_total"],
        CE_pct         = CE,
        charge_t_s     = cr["t_end"],
        discharge_t_s  = dr["t_end"],
        charge_stop    = cr["stop_reason"],
        discharge_stop = dr["stop_reason"],
        V_charge_mean  = float(np.mean(cr["V_hist"])) if cr["V_hist"] else float("nan"),
        V_charge_max   = float(np.max(cr["V_hist"]))  if cr["V_hist"] else float("nan"),
        V_disch_mean   = float(np.mean(dr["V_hist"])) if dr["V_hist"] else float("nan"),
        V_disch_min    = float(np.min(dr["V_hist"]))  if dr["V_hist"] else float("nan"),
        eta_slmh_min_mV  = eta_slmh_min,
        eta_slmh_max_mV  = eta_slmh_max,
        eta_slmh_mean_mV = eta_slmh_mean,
        eta_slmb_min_mV  = eta_slmb_min,
        eta_slmb_max_mV  = eta_slmb_max,
        eta_slmb_mean_mV = eta_slmb_mean,
        eta_valid        = eta_valid_flag,
        SOC_Li_final_charge    = cr["SOC_Li_final"],
        SOC_Li_final_discharge = dr["SOC_Li_final"],
    )
    rate_data.append(entry)

    print(f"\n  -- Rate {i_app} A/m^2 summary --")
    print(f"     Charge   : {cr['mAh_total']:.5f} mAh/cm^2  stop=[{cr['stop_reason']}]")
    print(f"     Discharge: {dr['mAh_total']:.5f} mAh/cm^2  stop=[{dr['stop_reason']}]")
    print(f"     CE       : {CE:.1f}%")
    print(f"     eta SLM-H: min={eta_slmh_min:.1f}mV  max={eta_slmh_max:.1f}mV  mean={eta_slmh_mean:.1f}mV")

# =============================================================================
# SAVE SUMMARY JSON
# =============================================================================
summary_path = os.path.join(BASE_DIR, "rate_summary.json")
with open(summary_path, "w") as f:
    json.dump(rate_data, f, indent=2)
print(f"\nRate summary JSON -> {summary_path}")

# =============================================================================
# RATE CAPABILITY PLOTS
# =============================================================================
i_vals   = [d["i_app"]        for d in rate_data]
q_chg    = [d["charge_mAh"]   for d in rate_data]
q_dis    = [d["discharge_mAh"] for d in rate_data]
CE_list  = [d["CE_pct"]       for d in rate_data]
v_c_mean = [d["V_charge_mean"] for d in rate_data]
v_d_mean = [d["V_disch_mean"]  for d in rate_data]
eta_min  = [d["eta_slmh_min_mV"]  for d in rate_data]
eta_mean = [d["eta_slmh_mean_mV"] for d in rate_data]

fig = plt.figure(figsize=(14, 10))
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

# Panel 1: Capacity vs rate
ax1 = fig.add_subplot(gs[0, 0])
ax1.plot(i_vals, q_chg, "o-", lw=2, color="steelblue", label="Charge")
ax1.plot(i_vals, q_dis, "s-", lw=2, color="orange",    label="Discharge")
ax1.set_xlabel("i_app (A/m²)"); ax1.set_ylabel("Capacity (mAh/cm²)")
ax1.set_title("Rate Capability"); ax1.legend(); ax1.grid(True, alpha=0.3)
for i, q in zip(i_vals, q_dis):
    ax1.annotate(f"{q:.4f}", (i, q), textcoords="offset points",
                 xytext=(0, -14), ha="center", fontsize=7, color="orange")

# Panel 2: Coulombic efficiency vs rate
ax2 = fig.add_subplot(gs[0, 1])
ax2.plot(i_vals, CE_list, "D-", lw=2, color="green")
ax2.axhline(100, ls="--", color="k", lw=1, alpha=0.4)
ax2.set_xlabel("i_app (A/m²)"); ax2.set_ylabel("CE (%)")
ax2.set_title("Coulombic Efficiency vs Rate")
ax2.set_ylim(0, 115); ax2.grid(True, alpha=0.3)
for i, ce in zip(i_vals, CE_list):
    ax2.annotate(f"{ce:.1f}%", (i, ce), textcoords="offset points",
                 xytext=(0, 6), ha="center", fontsize=8)

# Panel 3: Mean voltage vs rate
ax3 = fig.add_subplot(gs[0, 2])
ax3.plot(i_vals, v_c_mean, "o-", lw=2, color="steelblue", label="Charge mean V")
ax3.plot(i_vals, v_d_mean, "s-", lw=2, color="orange",    label="Discharge mean V")
ax3.set_xlabel("i_app (A/m²)"); ax3.set_ylabel("Mean cell voltage (V)")
ax3.set_title("Voltage vs Rate"); ax3.legend(); ax3.grid(True, alpha=0.3)

# Panel 4: eta SLM-H vs rate
ax4 = fig.add_subplot(gs[1, 0])
ax4.plot(i_vals, eta_min,  "o-", lw=2, color="crimson", label="η_min SLM-H")
ax4.plot(i_vals, eta_mean, "s-", lw=2, color="salmon",  label="η_mean SLM-H")
ax4.axhline(0, ls="--", color="k", lw=0.8, alpha=0.5)
ax4.set_xlabel("i_app (A/m²)"); ax4.set_ylabel("η (mV)")
ax4.set_title("SLM-H Overpotential vs Rate\n(end of charge, last snapshot)")
ax4.legend(); ax4.grid(True, alpha=0.3)

# Panel 5: V-Q overlay (discharge only)
ax5 = fig.add_subplot(gs[1, 1:])
colors = plt.cm.plasma(np.linspace(0.1, 0.9, len(all_results)))
for idx, (cr, dr) in enumerate(all_results):
    i_app = rate_data[idx]["i_app"]
    if dr["V_hist"] and dr["times"]:
        Q_cum = [i_app * tt / 3600 / 10 for tt in dr["times"]]
        ax5.plot(Q_cum, dr["V_hist"], lw=1.8, color=colors[idx],
                 label=f"i={i_app} A/m²")
ax5.axhline(2.5, ls=":", color="blue", lw=1, label="V_cutoff=2.5V")
ax5.set_xlabel("Cumulative capacity (mAh/cm²)")
ax5.set_ylabel("Cell voltage (V)")
ax5.set_title("Discharge V-Q curves at different rates")
ax5.legend(fontsize=8, ncol=2); ax5.grid(True, alpha=0.3)

fig.suptitle(f"EN_57 Rate Capability Study  |  x_max={X_MAX}", fontsize=13)
plot_path = os.path.join(BASE_DIR, "rate_capability.png")
fig.savefig(plot_path, dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"Rate capability plot -> {plot_path}")

# =============================================================================
# eta(x) OVERLAY AT DIFFERENT RATES (last charge snapshot)
# =============================================================================
from model_57 import x_um, L_A, L_B, L_C, L

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
colors = plt.cm.plasma(np.linspace(0.1, 0.9, len(all_results)))

for idx, (cr, dr) in enumerate(all_results):
    i_app = rate_data[idx]["i_app"]
    lbl   = f"i={i_app} A/m²"

    # charge last VALID snapshot
    for snap in reversed(cr["snapshots"]):
        if "eta" in snap and snap.get("eta_valid", False):
            axes[0].plot(x_um, snap["eta"]*1000, lw=1.8, color=colors[idx], label=lbl)
            break
    else:
        axes[0].plot([], [], lw=1.8, color=colors[idx], label=f"{lbl} [no valid η]", ls=":")

    # discharge last VALID snapshot
    for snap in reversed(dr["snapshots"]):
        if "eta" in snap and snap.get("eta_valid", False):
            axes[1].plot(x_um, snap["eta"]*1000, lw=1.8, color=colors[idx], label=lbl)
            break
    else:
        axes[1].plot([], [], lw=1.8, color=colors[idx], label=f"{lbl} [no valid η]", ls=":")

for ax, title in zip(axes, ["Charge (last snapshot)", "Discharge (last snapshot)"]):
    ax.axhline(0, ls="--", lw=0.8, color="k", alpha=0.5)
    ax.axvline(L_A*1e6,        ls=":", lw=1, color="k")
    ax.axvline((L_A+L_B)*1e6, ls=":", lw=1, color="k")
    ax.axvspan(0,              L_A*1e6,        alpha=0.07, color="steelblue")
    ax.axvspan(L_A*1e6,       (L_A+L_B)*1e6,  alpha=0.07, color="green")
    ax.axvspan((L_A+L_B)*1e6, L*1e6,          alpha=0.07, color="orange")
    ax.set_xlabel("x (um)"); ax.set_ylabel("η (mV)")
    ax.set_title(f"η(x) vs rate — {title}")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
    ylo, yhi = ax.get_ylim()
    mid = ylo + (yhi-ylo)*0.05
    ax.text(L_A*1e6*0.5,          mid, "SLM-H",  ha="center", fontsize=8, color="steelblue")
    ax.text((L_A+L_B/2)*1e6,      mid, "SLM-B",  ha="center", fontsize=8, color="green")
    ax.text((L_A+L_B+L_C/2)*1e6, mid, "SLM-Li", ha="center", fontsize=8, color="darkorange")

fig.suptitle("η(x) spatial overpotential at different current densities", fontsize=12)
fig.tight_layout()
eta_path = os.path.join(BASE_DIR, "rate_eta_profiles.png")
fig.savefig(eta_path, dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"η(x) rate overlay plot -> {eta_path}")

# =============================================================================
# TEXT REPORT
# =============================================================================
if VERBOSE_REPORTS:
    import datetime
    report_path = os.path.join(BASE_DIR, "rate_study_report.txt")
    with open(report_path, "w") as f:
        w = f.write
        w("=" * 72 + "\n")
        w("  EN_57 RATE CAPABILITY STUDY\n")
        w(f"  Generated : {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}\n")
        w(f"  x_max     : {X_MAX}\n")
        w("=" * 72 + "\n\n")

        w("SUMMARY TABLE\n")
        w("-" * 72 + "\n")
        hdr = (f"  {'i(A/m2)':>8}  {'Q_chg':>10}  {'Q_dis':>10}  {'CE%':>7}  "
               f"{'V_dis_mean':>10}  {'eta_H_min':>10}  Charge stop\n")
        w(hdr); w("  " + "-"*68 + "\n")
        for d in rate_data:
            w(f"  {d['i_app']:>8.2f}  {d['charge_mAh']:>10.5f}  "
              f"{d['discharge_mAh']:>10.5f}  {d['CE_pct']:>6.1f}%  "
              f"{d['V_disch_mean']:>10.3f}V  {d['eta_slmh_min_mV']:>9.1f}mV  "
              f"{d['charge_stop']}  [eta_valid={d.get('eta_valid','?')}]\n")
        w("\n")

        w("PER-RATE DETAIL\n")
        w("-" * 72 + "\n")
        for d in rate_data:
            w(f"\ni_app = {d['i_app']} A/m^2\n")
            w(f"  Charge   : {d['charge_mAh']:.6f} mAh/cm^2\n")
            w(f"  Discharge: {d['discharge_mAh']:.6f} mAh/cm^2\n")
            w(f"  CE       : {d['CE_pct']:.2f}%\n")
            w(f"  Duration : charge={d['charge_t_s']:.1f}s  discharge={d['discharge_t_s']:.1f}s\n")
            w(f"  Stop     : charge=[{d['charge_stop']}]  discharge=[{d['discharge_stop']}]\n")
            w(f"  V charge : mean={d['V_charge_mean']:.3f}V  max={d['V_charge_max']:.3f}V\n")
            w(f"  V disch  : mean={d['V_disch_mean']:.3f}V  min={d['V_disch_min']:.3f}V\n")
            w(f"  eta SLM-H: min={d['eta_slmh_min_mV']:.1f}mV  "
              f"max={d['eta_slmh_max_mV']:.1f}mV  mean={d['eta_slmh_mean_mV']:.1f}mV\n")
            w(f"  eta SLM-B: min={d['eta_slmb_min_mV']:.1f}mV  "
              f"max={d['eta_slmb_max_mV']:.1f}mV  mean={d['eta_slmb_mean_mV']:.1f}mV\n")
            w(f"  SOC_Li   : end-of-charge={d['SOC_Li_final_charge']:.2f}%  "
              f"end-of-discharge={d['SOC_Li_final_discharge']:.2f}%\n")

        w("\n" + "=" * 72 + "\n")
        w("END OF RATE STUDY REPORT\n")

    print(f"Text report -> {report_path}")

# =============================================================================
# SUMMARY TABLE TO CONSOLE
# =============================================================================
print(f"\n{'i(A/m2)':>8}  {'Q_chg':>10}  {'Q_dis':>10}  {'CE%':>7}  "
      f"{'eta_H_min':>10}  Charge stop")
print("-" * 75)
for d in rate_data:
    print(f"{d['i_app']:>8.2f}  {d['charge_mAh']:>10.5f}  "
          f"{d['discharge_mAh']:>10.5f}  {d['CE_pct']:>6.1f}%  "
          f"{d['eta_slmh_min_mV']:>9.1f}mV  {d['charge_stop']}")

print(f"\nDone. Outputs in: {BASE_DIR}")
print(f"  - rate_summary.json")
print(f"  - rate_capability.png    (4-panel: capacity, CE, voltage, eta vs rate)")
print(f"  - rate_eta_profiles.png  (η(x) spatial profiles at each rate)")
print(f"  - rate_study_report.txt")
print(f"  - i*_charge/ and i*_discharge/ per-rate simulation folders")
