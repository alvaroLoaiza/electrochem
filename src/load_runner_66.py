"""
load_runner_66.py  --  Charge once, then discharge through resistive loads.
Answers: "how long does the charged cell last under a given load?"

Output: <repo root>/EN_66_load/
          charge/                   (skipped if CHARGE_DIR is set)
          R_<value>/                one folder per load (model_61 plots)
          load_summary.json, load_summary.png

CHANGELOG
  66.3 model_66.3: rebuild_D() fixed -- runs from 66-66.2 runners had A- blocked
       in SLM-H (charge 0.2216 instead of 0.2164 mAh/cm2). Rerun old outputs.
  66.2 model_66.2 (numerics: stable logistic + logit bound; no more overflow /
       singular-matrix warnings). No runner change needed.
  66.1 model_66.1 (SO4^2- in SLM-Li D = 1e-15, as model_57-62). No runner change needed.
  66  model_66 (ion restrictions only in SLM-Li; salted anode pores; mobile anions in SLM-H).
  65  model_65 (porous anode + porous cathode; developed as 64b).
  64  model_64: the load current is solved inside the Newton step (implicit, with
      the H2 left as an unknown), so the end-of-discharge collapse is physical; the
      post-stop tail closes at I = 0 once both electrodes are exhausted.
  63.3 charge now gets MAX_SIM_TIME (it used the model default of 2000 s and
       stopped at 1/3 of a full charge, so every load discharged only that third).
  63  model_63 (V8 spec parameters, electroneutral solver, adaptive dt).
      X_MAX = None; MAX_SIM_TIME 2e5 s; POST_FRAC 0.3 (runs are hours long).
  62  model_62. Each load run continues POST_FRAC x runtime after its stop
      condition (min model_62.POST_MIN_S = 20 s); that tail is drawn DASHED in
      the summary plots, while runtime/capacity/energy are still taken AT the
      stop. Summary adds capacity incl. tail and the time the current actually
      collapses (< 5% of initial). BLOCK_LI_SLMH switch exposed.
  61  First version. Uses model_61 mode="load" (current solved from
      OCV - eta(i) - i*R_ohmic = i*R_load). Every load run starts from the
      SAME charged state (load_file = charge folder).
"""

import os, sys, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model_66 as m

# ── Settings ──────────────────────────────────────────────────────────────────
R_LOADS      = [1.4, 2.8, 5.6, 14.0]   # Ohm*m^2 (~2, 1, 0.5, 0.2 A/m^2 at start)
CHARGE_I     = 1.0                     # A/m^2 for the initial charge
X_MAX        = None                    # None = capacity from V8 cathode loading
CHARGE_DIR   = None                    # reuse an existing charged state, e.g.
                                       # "EN_61_load/charge" or "EN_60_cycles/cycle_01_charge"
MAX_SIM_TIME = 2e5                 # s per load run (cutoffs normally stop earlier)
ETA_MODE     = "rct"                   # NOT USED since model_64 (BV from V8 R_ct); kept for reference
POST_FRAC    = 0.3                     # post-stop tail = 30% of each runtime (min 20 s)
BLOCK_LI_SLMH = True                   # spec: Li+ rejection > 99%
SAVE_FRAMES  = False                   # True = animation per load (slow)
VERBOSE      = False

ROOT    = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT_REL = "EN_66_load"
OUT_DIR = os.path.join(ROOT, OUT_REL)
os.makedirs(OUT_DIR, exist_ok=True)


def main():
    m.ETA_MODE = ETA_MODE
    m.BLOCK_LI_SLMH = BLOCK_LI_SLMH; m.rebuild_D()
    print(f"\n{'='*70}\n  model_66 load runner   R_loads={R_LOADS} Ohm*m^2   "
          f"ETA_MODE={ETA_MODE}\n  Output -> {OUT_DIR}\n{'='*70}")

    if CHARGE_DIR is None:
        print("\n-- charge " + "-"*40)
        rc = m.run_simulation(mode="charge", i_app=CHARGE_I, x_max=X_MAX,
                              SOC_Li_init=1.0, output_dir=os.path.join(OUT_REL, "charge"),
                              max_sim_time=MAX_SIM_TIME,          # 63.3: was missing -> 2000 s cap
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
                             cycle_label=f"R={R:g}", post_stop_frac=POST_FRAC)
        if r.get("gif_frames"):
            import imageio.v2 as imageio
            imageio.mimsave(os.path.join(r["output_dir"], "animation_load.gif"),
                            r["gif_frames"], duration=0.4)
        Vh = r["V_hist"]
        pre = [k for k, p in enumerate(r["post_hist"]) if not p] or [0]
        Vp = [Vh[k] for k in pre]                       # values up to the stop
        row = dict(R_load=R, runtime_s=r["t_end"], stop=r["stop_reason"],
                   i_initial=r["i_initial"], i_final=r["i_hist"][pre[-1]],
                   V_initial=Vh[0], V_final=Vp[-1], V_mean=sum(Vp)/len(Vp),
                   capacity_mAh_cm2=r["mAh_total"], energy_mWh_cm2=r["energy_mWh"],
                   SOC_Li_end_tail=r["SOC_Li_final"], SOC_H2_end_tail=r["SOC_H2_final"],
                   times=r["times"], V_hist=Vh, i_hist=r["i_hist"],
                   post=r["post_hist"], t_total=r["t_total"],
                   capacity_with_tail=r["mAh_with_tail"], t_collapse=_t_collapse(r))
        rows.append(row)
        print(f"  runtime {row['runtime_s']:.1f}s  i {row['i_initial']:.4f}->"
              f"{row['i_final']:.4f} A/m^2  Q={row['capacity_mAh_cm2']:.5f} mAh/cm^2  "
              f"E={row['energy_mWh_cm2']:.5f} mWh/cm^2  [{row['stop']}]")
        tc = row['t_collapse']
        print(f"    tail: +{row['t_total']-row['runtime_s']:.1f}s   Q incl. tail="
              f"{row['capacity_with_tail']:.5f} mAh/cm^2   current collapse at "
              + ("n/a" if tc is None else f"{tc:.1f}s"))

    _summary(rows)
    print(f"\nDone. Outputs in {OUT_DIR}\n")


def _t_collapse(r):
    """First time after the stop when i < 5% of the initial load current."""
    i0 = r["i_initial"] or 1e-12
    for t, i, p in zip(r["times"], r["i_hist"], r["post_hist"]):
        if p and i < 0.05 * i0:
            return t
    return None


def _summary(rows):
    print("\n" + "="*100)
    print(f"  {'R_load':>7}  {'runtime(s)':>10}  {'i0':>7}  {'i_end':>7}  {'V_mean':>7}  "
          f"{'Q mAh/cm2':>10}  {'E mWh/cm2':>10}  {'Q+tail':>9}  {'t_collapse':>10}  stop")
    print("  " + "-"*96)
    for r in rows:
        print(f"  {r['R_load']:7.2f}  {r['runtime_s']:10.1f}  {r['i_initial']:7.4f}  "
              f"{r['i_final']:7.4f}  {r['V_mean']:7.3f}  {r['capacity_mAh_cm2']:10.5f}  "
              f"{r['energy_mWh_cm2']:10.6f}  {r['capacity_with_tail']:9.5f}  "
              f"{(r['t_collapse'] if r['t_collapse'] is not None else float('nan')):10.1f}  {r['stop']}")
    print("="*100)

    slim = [{k: v for k, v in r.items() if k not in ("times", "V_hist", "i_hist", "post")}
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
    import numpy as np
    for r in rows:
        t = np.asarray(r["times"]); V = np.asarray(r["V_hist"]); i = np.asarray(r["i_hist"])
        p = np.asarray(r["post"], bool); k = int(np.argmax(p)) if p.any() else len(t)
        ln, = ax[1,0].plot(t[:k], V[:k], lw=1.8, label=f"R={r['R_load']:g}")
        ax[1,1].plot(t[:k], i[:k], lw=1.8, color=ln.get_color(), label=f"R={r['R_load']:g}")
        if k < len(t):
            ax[1,0].plot(t[k-1:], V[k-1:], lw=1.5, ls="--", color=ln.get_color())
            ax[1,1].plot(t[k-1:], i[k-1:], lw=1.5, ls="--", color=ln.get_color())
            ax[1,0].plot(t[k-1], V[k-1], "o", ms=4, color=ln.get_color())
            ax[1,1].plot(t[k-1], i[k-1], "o", ms=4, color=ln.get_color())
    ax[1,0].axhline(m.V_CUTOFF_DISCHARGE, ls=":", color="blue", lw=1, label="V cutoff")
    ax[1,0].set_xlabel("t (s)"); ax[1,0].set_ylabel("V (V)"); ax[1,0].set_title("Voltage under load (dashed = after stop, dot = stop)")
    ax[1,1].set_xlabel("t (s)"); ax[1,1].set_ylabel("i (A/m$^2$)"); ax[1,1].set_title("Load current (dashed = after stop)")
    for a in ax.flat:
        a.grid(alpha=0.3)
    ax[1,0].legend(fontsize=8); ax[1,1].legend(fontsize=8)
    fig.suptitle(f"model_66 -- discharge through resistive loads (ETA_MODE={m.ETA_MODE})")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "load_summary.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
