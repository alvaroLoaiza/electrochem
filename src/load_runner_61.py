"""
load_runner_61.py  --  Charge once, then discharge through resistive loads.
Answers: "how long does the charged cell last under a given load?"

Output: <repo root>/EN_61_load/
          charge/                   (skipped if CHARGE_DIR is set)
          R_<value>/                one folder per load (model_61 plots)
          load_summary.json, load_summary.png

CHANGELOG
  61  First version. Uses model_61 mode="load" (current solved from
      OCV - eta(i) - i*R_ohmic = i*R_load). Every load run starts from the
      SAME charged state (load_file = charge folder).
"""

import os, sys, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model_61 as m

# ── Settings ──────────────────────────────────────────────────────────────────
R_LOADS      = [1.4, 2.8, 5.6, 14.0]   # Ohm*m^2 (~2, 1, 0.5, 0.2 A/m^2 at start)
CHARGE_I     = 1.0                     # A/m^2 for the initial charge
X_MAX        = 0.001                   # inventory scale (PENDING-P4)
CHARGE_DIR   = None                    # reuse an existing charged state, e.g.
                                       # "EN_61_load/charge" or "EN_60_cycles/cycle_01_charge"
MAX_SIM_TIME = 20000.0                 # s per load run (cutoffs normally stop earlier)
ETA_MODE     = "fixed"                 # "fixed" | "bv"  (see model_61 header)
SAVE_FRAMES  = False                   # True = animation per load (slow)
VERBOSE      = False

ROOT    = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT_REL = "EN_61_load"
OUT_DIR = os.path.join(ROOT, OUT_REL)
os.makedirs(OUT_DIR, exist_ok=True)


def main():
    m.ETA_MODE = ETA_MODE
    print(f"\n{'='*70}\n  model_61 load runner   R_loads={R_LOADS} Ohm*m^2   "
          f"ETA_MODE={ETA_MODE}\n  Output -> {OUT_DIR}\n{'='*70}")

    if CHARGE_DIR is None:
        print("\n-- charge " + "-"*40)
        rc = m.run_simulation(mode="charge", i_app=CHARGE_I, x_max=X_MAX,
                              SOC_Li_init=1.0, output_dir=os.path.join(OUT_REL, "charge"),
                              save_frames=SAVE_FRAMES, verbose=VERBOSE)
        charge_dir = rc["output_dir"]
        print(f"  charge: {rc['t_end']:.1f}s  {rc['mAh_total']:.5f} mAh/cm^2  "
              f"[{rc['stop_reason']}]  SOC_Li={rc['SOC_Li_final']:.2f}%  "
              f"SOC_H2={rc['SOC_H2_final']:.2f}%")
    else:
        charge_dir = (CHARGE_DIR if os.path.isabs(CHARGE_DIR)
                      else os.path.join(ROOT, CHARGE_DIR))
        print(f"\n  using charged state from {charge_dir}")

    rows = []
    for R in R_LOADS:
        print(f"\n-- load R = {R} Ohm*m^2 " + "-"*30)
        r = m.run_simulation(mode="load", R_load=R, x_max=X_MAX,
                             load_file=charge_dir, max_sim_time=MAX_SIM_TIME,
                             output_dir=os.path.join(OUT_REL, f"R_{R:g}"),
                             save_frames=SAVE_FRAMES, verbose=VERBOSE,
                             cycle_label=f"R={R:g}")
        if r.get("gif_frames"):
            import imageio.v2 as imageio
            imageio.mimsave(os.path.join(r["output_dir"], "animation_load.gif"),
                            r["gif_frames"], duration=0.4)
        Vh = r["V_hist"]
        row = dict(R_load=R, runtime_s=r["t_end"], stop=r["stop_reason"],
                   i_initial=r["i_initial"], i_final=r["i_hist"][-1],
                   V_initial=Vh[0], V_final=Vh[-1], V_mean=sum(Vh)/len(Vh),
                   capacity_mAh_cm2=r["mAh_total"], energy_mWh_cm2=r["energy_mWh"],
                   SOC_Li_final=r["SOC_Li_final"], SOC_H2_final=r["SOC_H2_final"],
                   times=r["times"], V_hist=Vh, i_hist=r["i_hist"])
        rows.append(row)
        print(f"  runtime {row['runtime_s']:.1f}s  i {row['i_initial']:.4f}->"
              f"{row['i_final']:.4f} A/m^2  Q={row['capacity_mAh_cm2']:.5f} mAh/cm^2  "
              f"E={row['energy_mWh_cm2']:.5f} mWh/cm^2  [{row['stop']}]")

    _summary(rows)
    print(f"\nDone. Outputs in {OUT_DIR}\n")


def _summary(rows):
    print("\n" + "="*100)
    print(f"  {'R_load':>7}  {'runtime(s)':>10}  {'i0':>7}  {'i_end':>7}  {'V_mean':>7}  "
          f"{'Q mAh/cm2':>10}  {'E mWh/cm2':>10}  stop")
    print("  " + "-"*96)
    for r in rows:
        print(f"  {r['R_load']:7.2f}  {r['runtime_s']:10.1f}  {r['i_initial']:7.4f}  "
              f"{r['i_final']:7.4f}  {r['V_mean']:7.3f}  {r['capacity_mAh_cm2']:10.5f}  "
              f"{r['energy_mWh_cm2']:10.6f}  {r['stop']}")
    print("="*100)

    slim = [{k: v for k, v in r.items() if k not in ("times", "V_hist", "i_hist")}
            for r in rows]
    with open(os.path.join(OUT_DIR, "load_summary.json"), "w") as f:
        json.dump(slim, f, indent=2, default=float)

    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    R = [r["R_load"] for r in rows]
    ax[0,0].plot(R, [r["runtime_s"] for r in rows], "o-")
    ax[0,0].set_xlabel("R_load (Ohm m$^2$)"); ax[0,0].set_ylabel("runtime (s)")
    ax[0,0].set_title("Runtime vs load")
    ax[0,1].plot(R, [r["capacity_mAh_cm2"] for r in rows], "s-", label="capacity (mAh/cm$^2$)")
    ax[0,1].plot(R, [r["energy_mWh_cm2"] for r in rows], "D-", label="energy (mWh/cm$^2$)")
    ax[0,1].set_xlabel("R_load (Ohm m$^2$)"); ax[0,1].set_title("Delivered capacity / energy")
    ax[0,1].legend()
    for r in rows:
        ax[1,0].plot(r["times"], r["V_hist"], lw=1.8, label=f"R={r['R_load']:g}")
        ax[1,1].plot(r["times"], r["i_hist"], lw=1.8, label=f"R={r['R_load']:g}")
    ax[1,0].set_xlabel("t (s)"); ax[1,0].set_ylabel("V (V)"); ax[1,0].set_title("Voltage under load")
    ax[1,1].set_xlabel("t (s)"); ax[1,1].set_ylabel("i (A/m$^2$)"); ax[1,1].set_title("Load current")
    for a in ax.flat:
        a.grid(alpha=0.3)
    ax[1,0].legend(fontsize=8); ax[1,1].legend(fontsize=8)
    fig.suptitle(f"model_61 -- discharge through resistive loads (ETA_MODE={m.ETA_MODE})")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "load_summary.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
