"""
rate_study_runner_58.py  —  Rate capability study using model_58.
Sweeps i_app across a log-spaced range. Shows how self-consistent BV
changes the overpotential breakdown vs model_57's fixed eta_mag=0.35V.
Output folder: EN_58_rate_study/
"""

import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from model_58 import run_simulation, bv_eta, i0_H, i0_Li, OCV_NOM, ohmic_resistance

# ── Settings ──────────────────────────────────────────────────────────────────
I_VALS       = [0.1, 0.5, 1.0, 2.0, 3.0, 5.0]   # A/m²
MAX_SIM_TIME = 1800.0    # s per half-cycle
VERBOSE      = True

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "EN_58_rate_study")
OUT_DIR = os.path.normpath(OUT_DIR)
os.makedirs(OUT_DIR, exist_ok=True)


def main():
    print(f"\n{'='*60}")
    print(f"  model_58 rate study  —  {len(I_VALS)} current rates")
    print(f"  Output → {OUT_DIR}")
    print(f"{'='*60}\n")

    results = []

    for i_app in I_VALS:
        print(f"\n── i_app = {i_app} A/m² ─────────────────────────────────")
        r_chg = run_simulation('charge',    i_app, max_sim_time=MAX_SIM_TIME, verbose=VERBOSE)
        r_dis = run_simulation('discharge', i_app, max_sim_time=MAX_SIM_TIME, verbose=VERBOSE)

        Q_c   = r_chg['Q'][-1]
        Q_d   = r_dis['Q'][-1]
        CE    = 100 * Q_d / Q_c if Q_c > 0 else 0.0
        eta_H  = r_chg['eta_H']  * 1e3   # mV
        eta_Li = r_chg['eta_Li'] * 1e3   # mV
        R_ohm  = r_chg['R_ohm']
        V_ohm  = i_app * R_ohm * 1e3     # mV

        print(f"  Q_chg={Q_c:.6f}  Q_dis={Q_d:.6f}  CE={CE:.1f}%")
        print(f"  η_H={eta_H:.2f}mV  η_Li={eta_Li:.2f}mV  V_ohm={V_ohm:.2f}mV")

        results.append({
            'i_app':      i_app,
            'Q_charge':   Q_c,
            'Q_discharge':Q_d,
            'CE_pct':     CE,
            'eta_H_mV':   eta_H,
            'eta_Li_mV':  eta_Li,
            'V_ohm_mV':   V_ohm,
            'stop_chg':   r_chg['stop_reason'],
            'stop_dis':   r_dis['stop_reason'],
            'V_chg':      r_chg['V'].tolist(),
            'Q_chg':      r_chg['Q'].tolist(),
            'V_dis':      r_dis['V'].tolist(),
            'Q_dis':      r_dis['Q'].tolist(),
        })

    _print_summary(results)
    _save_json(results, OUT_DIR)
    _plot_rate_capability(results, OUT_DIR)
    _plot_eta_breakdown(results, OUT_DIR)
    _plot_vq_curves(results, OUT_DIR)
    _write_text_report(results, OUT_DIR)

    print(f"\nDone. All outputs in: {OUT_DIR}\n")


def _print_summary(results):
    print("\n" + "="*80)
    print(f"{'i_app':>8} {'Q_chg':>12} {'Q_dis':>12} {'CE%':>7} "
          f"{'η_H(mV)':>10} {'η_Li(mV)':>10} {'V_ohm(mV)':>11}  Stop_dis")
    print("-"*80)
    for r in results:
        print(f"  {r['i_app']:>6.1f}   {r['Q_charge']:>10.6f}   {r['Q_discharge']:>10.6f}"
              f"   {r['CE_pct']:>5.1f}%   {r['eta_H_mV']:>8.3f}   {r['eta_Li_mV']:>8.3f}"
              f"   {r['V_ohm_mV']:>9.3f}  {r['stop_dis']}")
    print("="*80)


def _save_json(results, out_dir):
    exportable = [{k: v for k, v in r.items() if k not in ('V_chg','Q_chg','V_dis','Q_dis')}
                  for r in results]
    with open(os.path.join(out_dir, "rate_summary.json"), "w") as f:
        json.dump(exportable, f, indent=2)


def _plot_rate_capability(results, out_dir):
    i_vals = [r['i_app']  for r in results]
    CE     = [r['CE_pct'] for r in results]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.semilogx(i_vals, CE, 'o-', color='seagreen', lw=2, ms=8)
    ax.set_xlabel("Applied current density (A/m²)")
    ax.set_ylabel("Coulombic Efficiency (%)")
    ax.set_title("model_58 — Rate Capability (self-consistent BV)")
    ax.grid(True, alpha=0.3, which='both')
    for r in results:
        ax.annotate(f"  {r['stop_dis'][:12]}", xy=(r['i_app'], r['CE_pct']),
                    fontsize=7, va='bottom')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "rate_capability.png"), dpi=120)
    plt.close(fig)


def _plot_eta_breakdown(results, out_dir):
    i_vals  = [r['i_app']     for r in results]
    eta_H   = [r['eta_H_mV']  for r in results]
    eta_Li  = [r['eta_Li_mV'] for r in results]
    V_ohm   = [r['V_ohm_mV']  for r in results]

    # Also plot smooth BV curves
    i_smooth = np.logspace(-2, 1, 300)
    eta_H_s  = [bv_eta(i, i0_H)  * 1e3 for i in i_smooth]
    eta_Li_s = [bv_eta(i, i0_Li) * 1e3 for i in i_smooth]
    R_ohm    = ohmic_resistance()
    V_ohm_s  = [i * R_ohm * 1e3        for i in i_smooth]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("model_58 — Overpotential Breakdown (self-consistent BV)", fontsize=13)

    # Left: individual components
    ax = axes[0]
    ax.loglog(i_smooth, eta_H_s,  '-',  color='steelblue', lw=2, label='η_H (anode, Pd/Pt)')
    ax.loglog(i_smooth, eta_Li_s, '-',  color='tomato',    lw=2, label='η_Li (cathode, MoS₂)')
    ax.loglog(i_smooth, V_ohm_s,  '--', color='gray',      lw=2, label='V_ohm (resistive)')
    ax.loglog(i_vals, eta_H,  'o', color='steelblue', ms=9)
    ax.loglog(i_vals, eta_Li, 's', color='tomato',    ms=9)
    ax.loglog(i_vals, V_ohm,  '^', color='gray',      ms=9)
    ax.set_xlabel("i_app (A/m²)"); ax.set_ylabel("Loss (mV)")
    ax.set_title("Individual overpotential components")
    ax.legend(); ax.grid(True, alpha=0.3, which='both')

    # Right: stacked bar
    ax = axes[1]
    x  = np.arange(len(i_vals))
    w  = 0.5
    ax.bar(x, eta_H,  w, label='η_H',   color='steelblue', alpha=0.8)
    ax.bar(x, eta_Li, w, bottom=eta_H,   label='η_Li',  color='tomato',    alpha=0.8)
    ax.bar(x, V_ohm,  w, bottom=[h+l for h,l in zip(eta_H, eta_Li)],
           label='V_ohm', color='gray', alpha=0.6)
    ax.set_xticks(x); ax.set_xticklabels([f"{i}" for i in i_vals])
    ax.set_xlabel("i_app (A/m²)"); ax.set_ylabel("Voltage loss (mV)")
    ax.set_title("Stacked loss breakdown per rate")
    ax.legend(); ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "rate_eta_profiles.png"), dpi=120)
    plt.close(fig)


def _plot_vq_curves(results, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("model_58 — V-Q at Multiple Rates", fontsize=13)
    cmap = plt.cm.plasma(np.linspace(0.1, 0.9, len(results)))

    for r, col in zip(results, cmap):
        lbl = f"{r['i_app']} A/m²"
        axes[0].plot(r['Q_chg'], r['V_chg'], color=col, label=lbl, lw=1.5)
        axes[1].plot(r['Q_dis'], r['V_dis'], color=col, label=lbl, lw=1.5)

    for ax, ttl in zip(axes, ['Charge', 'Discharge']):
        ax.set_xlabel("Capacity (mAh/cm²)")
        ax.set_ylabel("Voltage (V)")
        ax.set_title(ttl)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "rate_VQ_curves.png"), dpi=120)
    plt.close(fig)


def _write_text_report(results, out_dir):
    from datetime import datetime
    lines = ["SLMX model_58 — Rate Study Report",
             f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
             "",
             "KEY: eta computed self-consistently via arcsinh(i_app / 2*i0)",
             f"  i0_H  = {i0_H} A/m²  (Pd/Pt anode)",
             f"  i0_Li = {i0_Li} A/m²  (MoS2 cathode)",
             ""]
    for r in results:
        lines.append(f"i_app = {r['i_app']:5.1f} A/m²")
        lines.append(f"  Q_chg    = {r['Q_charge']:.6f} mAh/cm²  ({r['stop_chg']})")
        lines.append(f"  Q_dis    = {r['Q_discharge']:.6f} mAh/cm²  ({r['stop_dis']})")
        lines.append(f"  CE       = {r['CE_pct']:.2f}%")
        lines.append(f"  η_H      = {r['eta_H_mV']:.4f} mV")
        lines.append(f"  η_Li     = {r['eta_Li_mV']:.4f} mV")
        lines.append(f"  V_ohm    = {r['V_ohm_mV']:.4f} mV")
        lines.append("")

    with open(os.path.join(out_dir, "rate_study_report.txt"), "w") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    main()
