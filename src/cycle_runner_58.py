"""
cycle_runner_58.py  —  Run N charge/discharge cycles using model_58.
Output folder: EN_58_cycles/  (one level above src/)
"""

import os, sys, json, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import imageio

sys.path.insert(0, os.path.dirname(__file__))
from model_58 import run_simulation, generate_report, generate_text_reports

# ── Settings ──────────────────────────────────────────────────────────────────
N_CYCLES      = 5
I_APP         = 1.0        # A/m²
X_MAX         = None       # mAh/cm²  (None = run until cutoff)
MAX_SIM_TIME  = 3600.0     # s  per half-cycle
SNAPSHOT_TIMES = [0.0, 0.25, 0.5, 0.75, 1.0]
SAVE_FRAMES   = True
VERBOSE       = True

# Output directory (one level up from src/)
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "EN_58_cycles")
OUT_DIR = os.path.normpath(OUT_DIR)
os.makedirs(OUT_DIR, exist_ok=True)

def main():
    print(f"\n{'='*60}")
    print(f"  model_58 cycle runner  —  {N_CYCLES} cycles  i_app={I_APP} A/m²")
    print(f"  Output → {OUT_DIR}")
    print(f"{'='*60}\n")

    cycle_data  = []
    all_results = []
    gif_frames  = []
    C_carry     = None   # concentration handed forward from one half-cycle to the next

    for cyc in range(1, N_CYCLES + 1):
        print(f"\n── CYCLE {cyc} ──────────────────────────────────────────")

        # ── Charge ────────────────────────────────────────────────────────────
        r_chg = run_simulation(
            mode='charge', i_app=I_APP, x_max=X_MAX,
            max_sim_time=MAX_SIM_TIME,
            snapshot_times=SNAPSHOT_TIMES,
            save_frames=SAVE_FRAMES,
            verbose=VERBOSE,
            C_init=C_carry,          # start from where last discharge left off
        )
        C_carry = r_chg['C_final']   # hand end-of-charge state to discharge

        # ── Discharge ─────────────────────────────────────────────────────────
        r_dis = run_simulation(
            mode='discharge', i_app=I_APP, x_max=X_MAX,
            max_sim_time=MAX_SIM_TIME,
            snapshot_times=SNAPSHOT_TIMES,
            save_frames=SAVE_FRAMES,
            verbose=VERBOSE,
            C_init=C_carry,          # start from end-of-charge state
        )
        C_carry = r_dis['C_final']   # hand end-of-discharge state to next charge

        cycle_data.append({'charge': r_chg, 'discharge': r_dis})
        all_results.extend([r_chg, r_dis])

        # ── Per-cycle plots ───────────────────────────────────────────────────
        cyc_dir = os.path.join(OUT_DIR, f"cycle_{cyc:02d}")
        os.makedirs(cyc_dir, exist_ok=True)
        _plot_cycle(r_chg, r_dis, cyc_dir, cyc)

        # Collect GIF frames
        if SAVE_FRAMES:
            gif_frames.extend(r_chg.get('frames', []))
            gif_frames.extend(r_dis.get('frames', []))

    # ── Cycle summary ─────────────────────────────────────────────────────────
    _print_summary(cycle_data)
    _save_summary_json(cycle_data, OUT_DIR)
    _plot_performance(cycle_data, OUT_DIR)

    # ── GIF ───────────────────────────────────────────────────────────────────
    if SAVE_FRAMES and gif_frames:
        _make_gif(gif_frames, all_results[0]['x'], OUT_DIR)

    # ── Reports ───────────────────────────────────────────────────────────────
    generate_text_reports(cycle_data, all_results, OUT_DIR, verbose=VERBOSE)
    generate_report(cycle_data, all_results,
                    os.path.join(OUT_DIR, "EN_58_simulation_report.pdf"),
                    verbose=VERBOSE)

    print(f"\nDone. All outputs in: {OUT_DIR}\n")


def _plot_cycle(r_chg, r_dis, out_dir, cyc_num):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f"model_58 — Cycle {cyc_num}  (i_app={r_chg['i_app']} A/m²)", fontsize=13)

    for ax, r, ttl in zip(axes, [r_chg, r_dis], ['Charge', 'Discharge']):
        ax.plot(r['Q'], r['V'], lw=2)
        ax.set_xlabel("Capacity (mAh/cm²)")
        ax.set_ylabel("Voltage (V)")
        ax.set_title(f"{ttl}  —  {r['stop_reason']}")
        ax.grid(True, alpha=0.3)
        # annotate overpotentials
        ax.text(0.02, 0.05,
                f"η_H={r['eta_H']*1e3:.2f}mV  η_Li={r['eta_Li']*1e3:.2f}mV",
                transform=ax.transAxes, fontsize=9,
                bbox=dict(boxstyle='round', fc='lightyellow', alpha=0.8))

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"cycle_{cyc_num:02d}_VQ.png"), dpi=120)
    plt.close(fig)


def _print_summary(cycle_data):
    print("\n" + "="*60)
    print(f"{'Cycle':>6} {'Q_chg (mAh/cm²)':>18} {'Q_dis':>12} {'CE%':>8}  Stop")
    print("-"*60)
    for i, cyc in enumerate(cycle_data):
        Q_c = cyc['charge']['Q'][-1]
        Q_d = cyc['discharge']['Q'][-1]
        CE  = 100 * Q_d / Q_c if Q_c > 0 else 0.0
        stp = cyc['discharge']['stop_reason']
        print(f"  {i+1:>4}   {Q_c:>16.6f}   {Q_d:>10.6f}   {CE:>6.1f}%  {stp}")
    print("="*60)


def _save_summary_json(cycle_data, out_dir):
    summary = []
    for i, cyc in enumerate(cycle_data):
        Q_c = cyc['charge']['Q'][-1]
        Q_d = cyc['discharge']['Q'][-1]
        summary.append({
            "cycle":         i + 1,
            "Q_charge":      Q_c,
            "Q_discharge":   Q_d,
            "CE_pct":        100 * Q_d / Q_c if Q_c > 0 else 0.0,
            "stop_charge":   cyc['charge']['stop_reason'],
            "stop_discharge":cyc['discharge']['stop_reason'],
            "eta_H_mV":      cyc['charge']['eta_H'] * 1e3,
            "eta_Li_mV":     cyc['charge']['eta_Li'] * 1e3,
        })
    with open(os.path.join(out_dir, "cycle_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


def _plot_performance(cycle_data, out_dir):
    cyc_nums = list(range(1, len(cycle_data) + 1))
    Q_chg = [c['charge']['Q'][-1]    for c in cycle_data]
    Q_dis = [c['discharge']['Q'][-1] for c in cycle_data]
    CE    = [100*d/c if c>0 else 0   for c,d in zip(Q_chg, Q_dis)]
    eta_H  = [c['charge']['eta_H']*1e3  for c in cycle_data]
    eta_Li = [c['charge']['eta_Li']*1e3 for c in cycle_data]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("model_58 — Cycle Performance (self-consistent BV)", fontsize=13)

    axes[0,0].plot(cyc_nums, Q_chg, 'o-', color='steelblue', label='Charge')
    axes[0,0].plot(cyc_nums, Q_dis, 's-', color='tomato',    label='Discharge')
    axes[0,0].set_title("Capacity"); axes[0,0].set_ylabel("mAh/cm²")
    axes[0,0].legend(); axes[0,0].grid(True, alpha=0.3)

    axes[0,1].plot(cyc_nums, CE, 'D-', color='seagreen')
    axes[0,1].set_title("Coulombic Efficiency"); axes[0,1].set_ylabel("%")
    axes[0,1].grid(True, alpha=0.3)

    axes[1,0].plot(cyc_nums, eta_H,  'o-', color='steelblue', label='η_H')
    axes[1,0].plot(cyc_nums, eta_Li, 's-', color='tomato',    label='η_Li')
    axes[1,0].set_title("Electrode Overpotentials (self-consistent BV)")
    axes[1,0].set_ylabel("mV"); axes[1,0].legend(); axes[1,0].grid(True, alpha=0.3)

    axes[1,1].bar(cyc_nums, [e+l for e,l in zip(eta_H, eta_Li)],
                  color='orchid', alpha=0.8, label='η_H + η_Li')
    axes[1,1].set_title("Total Kinetic Loss"); axes[1,1].set_ylabel("mV")
    axes[1,1].legend(); axes[1,1].grid(True, alpha=0.3, axis='y')

    for ax in axes.flat:
        ax.set_xlabel("Cycle")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "cycle_performance.png"), dpi=120)
    plt.close(fig)


def _make_gif(frames, x, out_dir):
    gif_imgs = []
    species_labels = ['H+', 'Li+', 'BF4-', 'SO4²-', 'H2']
    colors = ['steelblue', 'tomato', 'seagreen', 'orchid', 'goldenrod']

    for C in frames[::max(1, len(frames)//30)]:   # max 30 frames
        fig, ax = plt.subplots(figsize=(8, 4))
        for s in range(5):
            ax.plot(x * 1e6, C[s], label=species_labels[s], color=colors[s])
        ax.set_xlabel("Position (µm)")
        ax.set_ylabel("Concentration (mol/m³)")
        ax.set_title("model_58 — Concentration profiles")
        ax.legend(fontsize=8, loc='upper right')
        ax.grid(True, alpha=0.3)

        fig.canvas.draw()
        buf = fig.canvas.buffer_rgba()
        img = np.asarray(buf)[..., :3]   # drop alpha channel → RGB
        gif_imgs.append(img)
        plt.close(fig)

    if gif_imgs:
        imageio.mimsave(os.path.join(out_dir, "all_cycles.gif"), gif_imgs, fps=4)
        print(f"  GIF saved ({len(gif_imgs)} frames)")


if __name__ == "__main__":
    main()
