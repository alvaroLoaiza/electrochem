"""
report_66.py -- PDF and text reports for model_66 (porous anode + cathode); also reads model_64/65.
CHANGES 66.3: overpotential row describes the BV kinetics actually used (ETA_MODE is
  unused since model_64); solver row fixed; section 4 text: porous-anode mean NH4+.
CHANGES 66.2: none needed (model numerics only).
CHANGES 66.1: "Excluded from SLM-Li" row built from D_TABLE (D <= 1e-16);
  Li+ blocking row shows the model's D_BLOCK instead of a hard-coded 1e-18.
Built on report_63.py. CHANGES 65: anode rows, anode depth overlay, layer lines from X_* positions.
CHANGES 64: cathode rows in the parameter table
(thickness, porosity, Bruggeman, pore electrolyte, R_ion, i0); section 4
uses the mean pore Li+ in the cathode; section 7 (Li vs H, trivially equal)
replaced by "Porous cathode: utilisation with depth" (x_Li change vs depth at
the end of every half-cycle, non-uniformity per half-cycle).
-------------------------------------------------------------------------------
report_63.py -- PDF and text reports for the model_63 series (standalone).
==========================================================================
Version 63 (2026-11-10). Replaces the report generators that model_59-63
borrowed from model_57 (PENDING-P14).

CHANGELOG
  63.3 NH4+ label fixed; section 6b shows the physical electrolyte potential
       phi(x)-phi(0) when the model uses the EN solver (P15 caveat otherwise).
  63  First version, adapted from model_57's generate_report /
      generate_text_reports:
      * Every parameter is read from the model module passed in (geometry,
        E0, cutoffs, ETA_MODE / R_ct, recipe, D table, NH3 wt%, T, solver),
        so nothing model_57-specific is hard-coded any more.
      * Species: NH4+ (proton carrier), OH-, Li+, A- (BF4-/TFSI-), SO4^2-, H2;
        pH and per-layer conductivity / R_ohmic are reported.
      * File names and titles use the model's TAG (e.g. EN_63).
      * eta(x) section carries the PENDING-P15 caveat (magnitude set by the
        phi rescaling).

Usage (normally via model_63.generate_report / generate_text_reports):
    import report_63
    report_63.generate_report(cycle_data, all_results, "report.pdf", model=model_63)
    report_63.generate_text_reports(cycle_data, all_results, out_dir, model=model_63)
"""

import os
import datetime
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

SP_LABELS = {"NH4": "NH4+", "OH": "OH-", "NH3": "NH3", "Li": "Li+",
             "BF4": "A- (BF4-/TFSI-)", "SO4": "SO4^2-", "H2": "H2"}


def _model(model):
    if model is None:
        import model_66 as model
    return model


# =============================================================================
# PARAMETER SUMMARY (shared by PDF and text reports)
# =============================================================================
def parameter_rows(m, i_app=None):
    """List of (parameter, value, note) describing the model actually run."""
    eta = (f"distributed Butler-Volmer, i0 from R_ct = {m.RCT_SPEC*1e4*1e3:.0f} mOhm cm^2",
           "V8 spec R_ct split equally between electrodes (ETA_MODE unused)")
    rows = [
        ["E0_CATHODE", f"{m.E0_CATHODE:.2f} V vs Li/Li+", "MoS2 intercalation"],
        ["E0_ANODE", f"{m.E0_ANODE:.2f} V vs Li/Li+", "H+/H2 (V8 value)"],
        ["E0 difference", f"{m.E0_CATHODE - m.E0_ANODE:.2f} V", "E0_cat - E0_an"],
        ["Cutoffs (chg / dis)", f"{m.V_CUTOFF_CHARGE} / {m.V_CUTOFF_DISCHARGE} V", "V8 OCV range"],
        ["Overpotential", eta[0], eta[1]],
        ["SLM-H / SLM-B / SLM-Li", f"{m.L_A*1e6:.0f} / {m.L_B*1e6:.0f} / {m.L_C*1e6:.0f} um",
         f"Nx = {m.Nx}"],
        ["Cathode capacity", f"{m.Q_LI_SPEC*m.F/36000:.2f} mAh/cm^2",
         f"{m.CATHODE_LOADING_MG_CM2:g} mg/cm^2 x {m.CATHODE_MAH_G:g} mAh/g"],
        ["NH3", f"{m.NH3_WT*100:.0f} wt%", "aqueous ammonia (solvent)"],
        ["Temperature", f"{m.T - 273.15:+.0f} C", "equilibria and VT"],
        ["Solver", "en", "coupled electroneutral Newton (+ fast NH3 equilibrium)"],
        ["Li+ blocked in SLM-H", str(m.BLOCK_LI_SLMH), f"D = {getattr(m, 'D_BLOCK', 1e-18):.0e} if True"],
        ["Excluded from SLM-Li / cathode", ", ".join(SP_LABELS[k] for k in ("NH4", "OH", "NH3", "Li", "BF4", "SO4", "H2")
                                                if m.D_TABLE[k][2] <= 1e-16) or "none",
         "blocking D (<= 1e-16 m^2/s), not a partition coefficient"],
    ]
    for nm in ("SLM-H", "SLM-B", "SLM-Li"):
        rc = m.RECIPE[nm]
        rows.append([f"Salts {nm}", f"LiX {rc['LiX']/1000:g} M, (NH4)2SO4 {rc['AS']/1000:g} M",
                     "LiX = LiBF4 (H, B) / LiTFSI (Li)"])
    if hasattr(m, "L_E"):
        rows += [
            ["Cathode (porous)", f"{m.L_E*1e6:.0f} um, eps = {m.EPS_CATH}, {m.NE_CATH} nodes",
             f"D_eff = D eps^{m.BRUGG} (Bruggeman)"],
            ["Cathode pore electrolyte", f"NH3 + LiX {m.RECIPE['CATH']['LiX']/1000:g} M",
             "non-aqueous, as SLM-Li (salt conc. PLACEHOLDER)"],
            ["Cathode kinetics", f"BV, i0 = {m.VT/(0.5*m.RCT_SPEC):.3g} A/m^2 (geometric)",
             "from V8 R_ct (cathode half); local Nernst U(x_Li)"],
        ]
    if hasattr(m, "L_N"):
        rows += [
            ["Anode (porous)", f"{m.L_N*1e6:.0f} um, eps = {m.EPS_AN}, {m.NA_AN} nodes",
             f"D_eff = D eps^{m.BRUGG}; aqueous D"],
            ["Anode pore electrolyte", f"28 wt% NH3(aq) + (NH4)2SO4 {m.ANODE_PORE_AS/1000:g} M",
             "acid-base equilibria on"],
            ["Anode kinetics", f"BV, i0 = {m.VT/(0.5*m.RCT_SPEC):.3g} A/m^2 (geometric)",
             "local Nernst in stored H and NH4+"],
        ]
    if i_app is not None:
        rows.append(["Applied current", f"{i_app} A/m^2", f"= {i_app/10:.2f} mA/cm^2"])
    return rows


def d_table_rows(m):
    rows = [["Species", "SLM-H", "SLM-B", "SLM-Li"]]
    for k in ("NH4", "OH", "NH3", "Li", "BF4", "SO4", "H2"):
        dA, dB, dC = m.D_TABLE[k]
        rows.append([SP_LABELS[k], f"{dA:.1e}", f"{dB:.1e}", f"{dC:.1e}"])
    return rows


# =============================================================================
# PDF REPORT
# =============================================================================
def generate_report(cycle_data, all_results, report_path, i_app=1.0, x_max=None, model=None):
    m = _model(model)
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer,
                                        Image as RLImage, Table, TableStyle,
                                        PageBreak, HRFlowable)
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib import colors
        from reportlab.lib.units import inch
    except ImportError:
        print("  reportlab not found -- skipping PDF report. pip install reportlab")
        return
    import tempfile, shutil

    tmp_dir = tempfile.mkdtemp()
    story = []
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("T", parent=styles["Title"], fontSize=20, spaceAfter=12)
    h1 = ParagraphStyle("H1", parent=styles["Heading1"], fontSize=14, spaceBefore=14, spaceAfter=6)
    h2 = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=11, spaceBefore=8, spaceAfter=4)
    body = ParagraphStyle("B", parent=styles["Normal"], fontSize=9, spaceAfter=4)
    small = ParagraphStyle("S", parent=styles["Normal"], fontSize=8)

    def img(path, width=6.5*inch, max_height=4.2*inch):
        if not path or not os.path.exists(path):
            return Paragraph(f"[Image not found: {os.path.basename(str(path))}]", small)
        from PIL import Image as PILImage
        with PILImage.open(path) as p:
            pw, ph = p.size
        aspect = ph / pw
        h = width * aspect
        if h > max_height:
            width, h = max_height / aspect, max_height
        return RLImage(path, width=width, height=h)

    def section(t):
        story.append(HRFlowable(width="100%", thickness=1, color=colors.grey))
        story.append(Spacer(1, 4))
        story.append(Paragraph(t, h1))

    def table(rows, widths, head="#2c3e50", band="#f2f2f2"):
        tb = Table(rows, colWidths=widths)
        tb.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(head)),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor(band)]),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ]))
        return tb

    # cover
    story.append(Spacer(1, 1.0*inch))
    story.append(Paragraph("SLMX Cell Simulation Report", title_style))
    story.append(Paragraph(f"{m.TAG} -- electroneutral Nernst-Planck model with ammonia-water equilibria",
                           styles["Heading2"]))
    story.append(Spacer(1, 0.15*inch))
    story.append(Paragraph(f"Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}", body))
    story.append(Paragraph(f"Applied current: {i_app} A/m<super>2</super>  |  Cycles: {len(cycle_data)}  |  "
                           f"capacity basis: {'cathode loading' if x_max is None else f'x_max = {x_max}'}", body))
    story.append(Spacer(1, 0.2*inch))
    rows = [["Parameter", "Value", "Notes"]] + parameter_rows(m, i_app)
    story.append(table(rows, [1.9*inch, 2.4*inch, 2.7*inch]))
    story.append(Spacer(1, 0.15*inch))
    story.append(Paragraph("Diffusion coefficients (m<super>2</super>/s)", h2))
    story.append(table(d_table_rows(m), [1.8*inch, 1.3*inch, 1.3*inch, 1.3*inch]))
    if all_results and all_results[0][0].get("sigma_layers"):
        r0 = all_results[0][0]
        sg = r0["sigma_layers"]
        rows = [["Layer", "Model sigma (S/cm)", "V8 spec sigma (S/cm, -20 C)"]]
        for nm in ("SLM-H", "SLM-B", "SLM-Li"):
            rows.append([nm, f"{sg[nm]/100:.2e}", f"{m.SPEC_SIGMA[nm]/100:.1e}"])
        story.append(Spacer(1, 0.1*inch))
        story.append(Paragraph(f"Initial conductivity (R_ohmic = {r0['R_ohmic']*1e7:.2f} mOhm cm<super>2</super>)", h2))
        story.append(table(rows, [1.5*inch, 2.0*inch, 2.4*inch]))
    story.append(PageBreak())

    # 1 cycling overview
    section("1. Cycling Overview")
    rows = [["Cycle", "Charge (mAh/cm2)", "Discharge (mAh/cm2)", "CE (%)", "Charge stop", "t_chg (h)", "t_dis (h)"]]
    for d in cycle_data:
        rows.append([str(d["cycle"]), f"{d['charge_mAh']:.4f}", f"{d['discharge_mAh']:.4f}",
                     f"{d['coulombic_eff']:.1f}", Paragraph(d["charge_stop"][:60], small),
                     f"{d['charge_t']/3600:.2f}", f"{d['discharge_t']/3600:.2f}"])
    story.append(table(rows, [0.5*inch, 1.15*inch, 1.25*inch, 0.6*inch, 2.4*inch, 0.65*inch, 0.65*inch],
                       head="#2980b9", band="#eaf4fb"))
    story.append(Spacer(1, 0.15*inch))
    _make_cycling_plot(m, cycle_data, tmp_dir, i_app)
    story.append(img(os.path.join(tmp_dir, "cycling_overview.png")))
    story.append(PageBreak())

    # 2 V-Q
    section("2. Voltage-Capacity (V-Q) Curves")
    story.append(Paragraph(
        f"Cell voltage vs cumulative capacity per half-cycle. Cutoffs: {m.V_CUTOFF_CHARGE} V (charge) and "
        f"{m.V_CUTOFF_DISCHARGE} V (discharge). Overpotential model: {parameter_rows(m)[4][1]}.", body))
    for k, (cr, dr) in enumerate(all_results):
        story.append(Paragraph(f"Cycle {k+1}", h2))
        for res, mode in ((cr, "charge"), (dr, "discharge")):
            fn = _find_vq(res["output_dir"], mode)
            if fn:
                story.append(img(os.path.join(res["output_dir"], fn), width=6.0*inch, max_height=3.6*inch))
    story.append(PageBreak())

    # 3 SOC
    section("3. State of Charge Histories")
    story.append(Paragraph("SOC_Li: lithium left in the cathode solid. SOC_H2: hydrogen stored at the anode.", body))
    _make_soc_overlay(all_results, tmp_dir)
    story.append(img(os.path.join(tmp_dir, "soc_overlay.png")))
    story.append(PageBreak())

    # 4 faces
    section("4. Electrode Face Concentrations")
    story.append(Paragraph(
        "NH<sub>4</sub><super>+</super> (mean over the porous-anode pores) is the proton donor for the H2 reaction; "
        "Li<super>+</super> (mean over the cathode pores) feeds intercalation.", body))
    _make_face_overlay(all_results, tmp_dir)
    story.append(img(os.path.join(tmp_dir, "face_overlay.png")))
    story.append(PageBreak())

    # 5 snapshots
    section("5. Concentration Profiles at Key Time Steps")
    story.append(Paragraph(
        "Snapshots at 10/25/50/75/100% of each half-cycle. Dotted lines mark SLM-H | SLM-B | SLM-Li.", body))
    for k, (cr, dr) in enumerate(all_results):
        for res, mode in ((cr, "charge"), (dr, "discharge")):
            story.append(Paragraph(f"Cycle {k+1} -- {mode} snapshots", h2))
            p = _make_snapshot_grid(m, res.get("snapshots", []), tmp_dir, f"c{k+1}_{mode}", mode)
            if p:
                story.append(img(p))
    story.append(PageBreak())

    # 6 potentials
    section("6. Electrode Potential Analysis")
    story.append(Paragraph("Nernst potentials of each electrode during every half-cycle.", body))
    _make_potential_overlay(all_results, tmp_dir)
    story.append(img(os.path.join(tmp_dir, "potential_overlay.png")))
    story.append(PageBreak())

    # 6b eta(x)
    if getattr(m, "SOLVER", "") == "en":
        section("6b. Electrolyte Potential phi(x)")
        story.append(Paragraph(
            "phi(x) - phi(0) taken directly from the electroneutral solve (no rescaling): the ohmic drop "
            "plus the junction (diffusion) potentials at the layer interfaces. Physical magnitude.", body))
    else:
        section("6b. Spatial Overpotential Distribution eta(x)")
        story.append(Paragraph(
            "eta(x) = phi(x) - phi_eq(x). CAVEAT (PENDING-P15): phi(x) is rescaled to span E_an..E_cat, so the "
            "SHAPE shows where losses concentrate but the MAGNITUDE is not physical.", body))
    p = _make_eta_overlay(m, all_results, tmp_dir)
    if p:
        story.append(img(p, max_height=3.5*inch))
    story.append(PageBreak())

    # 7 porous cathode
    if hasattr(m, "L_E") and all_results and "xLi_final" in all_results[0][0]:
        section("7. Porous Cathode: Utilisation with Depth")
        story.append(Paragraph(
            "Change of the solid lithium fraction x<sub>Li</sub> through the cathode thickness at the end of "
            "each half-cycle (0 = separator side). A flat line means every depth reacted equally. "
            "Non-uniformity = (max - min)/mean of |dx<sub>Li</sub>| over the depth.", body))
        p = _make_depth_overlay(m, all_results, tmp_dir)
        story.append(img(p, max_height=3.6*inch))
        if hasattr(m, "L_N") and "fH_final" in all_results[0][0]:
            story.append(Paragraph("Porous anode: change of the stored hydrogen fraction f<sub>H</sub> with depth "
                                   "(0 = separator side).", body))
            story.append(img(_make_anode_overlay(m, all_results, tmp_dir), max_height=3.6*inch))
        rows = [["Cycle", "Charge non-uniformity (%)", "Discharge non-uniformity (%)", "x_Li end of charge (mean)"]]
        for k, (cr, dr) in enumerate(all_results):
            rows.append([str(k+1), f"{cr.get('nonuniformity_pct', 0):.3f}", f"{dr.get('nonuniformity_pct', 0):.3f}",
                         f"{float(np.mean(cr['xLi_final'])):.4f}"])
        story.append(Spacer(1, 0.1*inch))
        story.append(table(rows, [0.8*inch, 2.0*inch, 2.1*inch, 2.0*inch]))
    else:
        section("7. Capacity Balance: Li vs H Contributions")
        story.append(Paragraph(
            "Both rails carry the same current in this model (iH = iLi = i_app), so Li and H capacities are equal.",
            body))
        _make_capacity_breakdown(cycle_data, tmp_dir)
        story.append(img(os.path.join(tmp_dir, "capacity_breakdown.png")))

    doc = SimpleDocTemplate(report_path, pagesize=letter, rightMargin=0.6*inch, leftMargin=0.6*inch,
                            topMargin=0.7*inch, bottomMargin=0.7*inch)
    doc.build(story)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"  PDF report -> {report_path}")


# =============================================================================
# PLOT HELPERS
# =============================================================================
def _find_vq(output_dir, mode):
    try:
        for fn in os.listdir(output_dir):
            if fn.startswith("VQ_") and mode in fn and fn.endswith(".png"):
                return fn
    except FileNotFoundError:
        pass
    return ""


def _eta_label(m):
    return ("phi(x)-phi(0) (mV)" if getattr(m, "SOLVER", "") == "en" else "eta (mV, qualitative)")


def _shade(m, ax):
    xhb = getattr(m, "X_HB", m.L_A); xbl = getattr(m, "X_BL", m.L_A+m.L_B)
    ax.axvline(xhb*1e6, ls=":", lw=0.8, color="k")
    ax.axvline(xbl*1e6, ls=":", lw=0.8, color="k")
    if hasattr(m, "X_NH"):
        ax.axvline(m.X_NH*1e6, ls="-", lw=0.8, color="0.4"); ax.axvspan(0, m.X_NH*1e6, color="0.85", alpha=0.35, lw=0)
    if hasattr(m, "X_LE"):
        ax.axvline(m.X_LE*1e6, ls="-", lw=0.8, color="0.4"); ax.axvspan(m.X_LE*1e6, m.L*1e6, color="0.85", alpha=0.35, lw=0)


def _make_cycling_plot(m, cd, tmp_dir, i_app):
    c = [d["cycle"] for d in cd]
    fig, ax = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    ax[0].plot(c, [d["charge_mAh"] for d in cd], "o-", lw=2.5, label="Charge")
    ax[0].plot(c, [d["discharge_mAh"] for d in cd], "s-", lw=2.5, label="Discharge")
    ax[0].set_ylabel("Capacity (mAh/cm$^2$)"); ax[0].legend(); ax[0].grid(alpha=0.3)
    ax[0].set_title(f"{m.TAG} cycling  |  i = {i_app} A/m$^2$")
    ax[1].plot(c, [d["coulombic_eff"] for d in cd], "D-", lw=2, color="green")
    for cc, ce in zip(c, [d["coulombic_eff"] for d in cd]):
        ax[1].annotate(f"{ce:.1f}%", (cc, ce), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
    ax[1].axhline(100, ls="--", color="k", lw=1, alpha=0.5)
    ax[1].set_ylim(0, 115); ax[1].set_xlabel("Cycle"); ax[1].set_ylabel("CE (%)")
    ax[1].set_xticks(c); ax[1].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(tmp_dir, "cycling_overview.png"), dpi=150); plt.close(fig)


def _make_soc_overlay(all_results, tmp_dir):
    fig, ax = plt.subplots(2, 1, figsize=(10, 7))
    cc = plt.cm.Blues(np.linspace(0.4, 0.9, max(len(all_results), 1)))
    cd = plt.cm.Oranges(np.linspace(0.4, 0.9, max(len(all_results), 1)))
    off = 0.0
    for k, (cr, dr) in enumerate(all_results):
        tc = [(t + off)/3600 for t in cr["times"]]
        od = off + cr["t_end"]
        td = [(t + od)/3600 for t in dr["times"]]
        ax[0].plot(tc, cr["SOC_Li_hist"], color=cc[k], lw=1.5, label=f"C{k+1} chg")
        ax[0].plot(td, dr["SOC_Li_hist"], color=cd[k], lw=1.5, ls="--", label=f"C{k+1} dis")
        ax[1].plot(tc, cr["SOC_H2_hist"], color=cc[k], lw=1.5)
        ax[1].plot(td, dr["SOC_H2_hist"], color=cd[k], lw=1.5, ls="--")
        off += cr["t_end"] + dr["t_end"]
    ax[0].set_ylabel("SOC_Li (%)"); ax[0].legend(fontsize=7, ncol=4); ax[0].grid(alpha=0.3)
    ax[1].set_ylabel("SOC_H2 (%)"); ax[1].grid(alpha=0.3); ax[1].set_xlabel("Cumulative time (h)")
    fig.tight_layout(); fig.savefig(os.path.join(tmp_dir, "soc_overlay.png"), dpi=150); plt.close(fig)


def _make_face_overlay(all_results, tmp_dir):
    fig, ax = plt.subplots(2, 1, figsize=(10, 7))
    cc = plt.cm.Blues(np.linspace(0.4, 0.9, max(len(all_results), 1)))
    cd = plt.cm.Oranges(np.linspace(0.4, 0.9, max(len(all_results), 1)))
    for k, (cr, dr) in enumerate(all_results):
        for res, col, ls, lab in ((cr, cc[k], "-", "chg"), (dr, cd[k], "--", "dis")):
            th = [t/3600 for t in res["times"]]
            ax[0].plot(th, [c*1000 for c in res["cH_left_hist"]], color=col, ls=ls, lw=1.5, label=f"C{k+1} {lab}")
            ax[1].plot(th, [c*1000 for c in res["cLi_right_hist"]], color=col, ls=ls, lw=1.5)
    ax[0].set_ylabel("NH4+ at anode face (mM)"); ax[0].legend(fontsize=7, ncol=4); ax[0].grid(alpha=0.3)
    ax[1].set_ylabel("Li+ at cathode face (mM)"); ax[1].grid(alpha=0.3); ax[1].set_xlabel("Time in half-cycle (h)")
    fig.tight_layout(); fig.savefig(os.path.join(tmp_dir, "face_overlay.png"), dpi=150); plt.close(fig)


def _make_snapshot_grid(m, snapshots, tmp_dir, tag, mode):
    if not snapshots:
        return None
    n = min(len(snapshots), 3)
    sel = [snapshots[0], snapshots[len(snapshots)//2], snapshots[-1]][:n] if len(snapshots) >= 3 else snapshots
    eta_all = [v for s in sel if "eta" in s for v in (s["eta"]*1000).tolist()]
    lo = min(min(eta_all)*1.15, -10) if eta_all else -300
    hi = max(max(eta_all)*1.15, 10) if eta_all else 200
    fig = plt.figure(figsize=(5*len(sel), 7))
    outer = gridspec.GridSpec(2, 1, figure=fig, hspace=0.45, height_ratios=[1, 0.6])
    gt = gridspec.GridSpecFromSubplotSpec(1, len(sel), subplot_spec=outer[0], wspace=0.4)
    gb = gridspec.GridSpecFromSubplotSpec(1, len(sel), subplot_spec=outer[1], wspace=0.4)
    for i, s in enumerate(sel):
        ax = fig.add_subplot(gt[i])
        for key, lab, lw in (("cNH4", "NH4+", 1.2), ("cLi", "Li+", 1.6), ("cBF4", "A- (BF4-/TFSI-)", 1.2),
                             ("cSO4", "SO4^2-", 0.9), ("cOH", "OH-", 0.9), ("cH2", "H2", 0.9)):
            if key in s:
                ax.plot(m.x_um, s[key]/1000, lw=lw, label=lab, ls=("--" if key=="cBF4" else "-"))
        _shade(m, ax)
        ax.set_title(f"t={s['t']/3600:.2f} h  SOC_Li={s['SOC_Li']:.1f}%", fontsize=8)
        ax.set_xlabel("x (um)", fontsize=7); ax.set_ylabel("c (M)", fontsize=7); ax.tick_params(labelsize=6)
        if i == 0:
            ax.legend(fontsize=5, ncol=2)
        ax2 = fig.add_subplot(gb[i])
        if "eta" in s:
            ax2.plot(m.x_um, s["eta"]*1000, lw=1.5, color="crimson")
            ax2.axhline(0, ls="--", lw=0.8, color="k", alpha=0.5); _shade(m, ax2)
            ax2.set_ylim(lo, hi); ax2.set_xlabel("x (um)", fontsize=7)
            ax2.set_ylabel(_eta_label(m), fontsize=7); ax2.tick_params(labelsize=6)
    fig.suptitle(f"{mode.capitalize()} snapshots: concentrations (top) and {_eta_label(m).split(' (')[0]} (bottom)", fontsize=10)
    p = os.path.join(tmp_dir, f"snapshots_{tag}.png")
    fig.savefig(p, dpi=130, bbox_inches="tight"); plt.close(fig)
    return p


def _make_potential_overlay(all_results, tmp_dir):
    fig, ax = plt.subplots(2, 1, figsize=(10, 7))
    for k, (cr, dr) in enumerate(all_results):
        for res, ls, lab in ((cr, "-", "chg"), (dr, "--", "dis")):
            if res.get("Ecat_hist"):
                th = [t/3600 for t in res["times"]]
                ax[0].plot(th, res["Ecat_hist"], ls=ls, lw=1.5, label=f"C{k+1} {lab}")
                ax[1].plot(th, res["Ean_hist"], ls=ls, lw=1.5, label=f"C{k+1} {lab}")
    ax[0].set_ylabel("E_cathode (V vs Li/Li+)"); ax[0].legend(fontsize=7, ncol=4); ax[0].grid(alpha=0.3)
    ax[1].set_ylabel("E_anode (V vs Li/Li+)"); ax[1].grid(alpha=0.3); ax[1].set_xlabel("Time in half-cycle (h)")
    fig.tight_layout(); fig.savefig(os.path.join(tmp_dir, "potential_overlay.png"), dpi=150); plt.close(fig)


def _make_eta_overlay(m, all_results, tmp_dir):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    cc = plt.cm.Blues(np.linspace(0.4, 0.9, max(len(all_results), 1)))
    cd = plt.cm.Oranges(np.linspace(0.4, 0.9, max(len(all_results), 1)))
    for k, (cr, dr) in enumerate(all_results):
        for j, (res, col) in enumerate(((cr, cc[k]), (dr, cd[k]))):
            sn = res.get("snapshots") or []
            if sn and "eta" in sn[-1]:
                ax[j].plot(m.x_um, sn[-1]["eta"]*1000, color=col, lw=1.6, label=f"Cycle {k+1}")
    for a, t in zip(ax, ("Charge (end)", "Discharge (end)")):
        a.axhline(0, ls="--", lw=0.8, color="k", alpha=0.5); _shade(m, a)
        a.set_xlabel("x (um)"); a.set_ylabel(_eta_label(m)); a.set_title(f"{_eta_label(m).split(' (')[0]} -- {t}")
        a.legend(fontsize=8); a.grid(alpha=0.3)
    fig.tight_layout()
    p = os.path.join(tmp_dir, "eta_overlay.png"); fig.savefig(p, dpi=150); plt.close(fig)
    return p


def _make_depth_overlay(m, all_results, tmp_dir):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    cc = plt.cm.Blues(np.linspace(0.4, 0.9, max(len(all_results), 1)))
    cd = plt.cm.Oranges(np.linspace(0.4, 0.9, max(len(all_results), 1)))
    for k, (cr, dr) in enumerate(all_results):
        for j, (res, col) in enumerate(((cr, cc[k]), (dr, cd[k]))):
            if "xLi_final" in res:
                ax[j].plot(m.xE_um, np.asarray(res["xLi_final"]) - np.asarray(res["xLi_start"]),
                           color=col, lw=1.8, label=f"Cycle {k+1}")
    for a, t in zip(ax, ("Charge (delithiation)", "Discharge (lithiation)")):
        a.set_xlabel("depth into cathode (um, 0 = separator)"); a.set_ylabel("x_Li(end) - x_Li(start)")
        a.set_title(t); a.grid(alpha=0.3); a.legend(fontsize=8)
    fig.tight_layout()
    p = os.path.join(tmp_dir, "depth_overlay.png"); fig.savefig(p, dpi=150); plt.close(fig)
    return p


def _make_anode_overlay(m, all_results, tmp_dir):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    cc = plt.cm.Purples(np.linspace(0.4, 0.9, max(len(all_results), 1)))
    for k, (cr, dr) in enumerate(all_results):
        for j, res in enumerate((cr, dr)):
            if "fH_final" in res:
                ax[j].plot(m.xN_um, np.asarray(res["fH_final"]) - np.asarray(res["fH_start"]),
                           color=cc[k], lw=1.8, label=f"Cycle {k+1}")
    for a, t in zip(ax, ("Charge (H stored)", "Discharge (H released)")):
        a.set_xlabel("depth into anode (um, 0 = separator)"); a.set_ylabel("f_H(end) - f_H(start)")
        a.set_title(t); a.grid(alpha=0.3); a.legend(fontsize=8)
    fig.tight_layout()
    p = os.path.join(tmp_dir, "anode_overlay.png"); fig.savefig(p, dpi=150); plt.close(fig)
    return p


def _make_capacity_breakdown(cd, tmp_dir):
    c = [d["cycle"] for d in cd]; xx = np.arange(len(c)); w = 0.35
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for a, (kli, kh, t, col1, col2) in zip(ax, (("charge_mAh_Li", "charge_mAh_H", "Charge", "steelblue", "skyblue"),
                                             ("discharge_mAh_Li", "discharge_mAh_H", "Discharge", "orange", "moccasin"))):
        a.bar(xx - w/2, [d[kli] for d in cd], w, label="Li", color=col1)
        a.bar(xx + w/2, [d[kh] for d in cd], w, label="H", color=col2)
        a.set_xticks(xx); a.set_xticklabels([f"C{v}" for v in c]); a.set_ylabel("mAh/cm$^2$")
        a.set_title(f"{t} contributions"); a.legend(); a.grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(os.path.join(tmp_dir, "capacity_breakdown.png"), dpi=150); plt.close(fig)


# =============================================================================
# TEXT REPORTS
# =============================================================================
def generate_text_reports(cycle_data, all_results, output_dir, verbose=True, model=None):
    """Human-readable and machine-readable reports, named <TAG>_report_*.txt."""
    m = _model(model)
    if not verbose:
        print("  Text reports skipped (verbose=False)")
        return
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    tag = m.TAG
    masks = (("SLM-H", m.mask_A), ("SLM-B", m.mask_B), ("SLM-Li", m.mask_C))

    hp = os.path.join(output_dir, f"{tag}_report_human.txt")
    with open(hp, "w", encoding="utf-8") as f:
        w = f.write
        w("=" * 76 + f"\n  SLMX CELL SIMULATION REPORT -- {tag}\n  Generated : {now}\n"
          f"  Cycles    : {len(cycle_data)}\n" + "=" * 76 + "\n\n")
        w("MODEL PARAMETERS\n" + "-" * 76 + "\n")
        for p, v, n in parameter_rows(m):
            w(f"  {p:<24s}: {v:<44s} {n}\n")
        w("\nDIFFUSION COEFFICIENTS [m^2/s]\n" + "-" * 76 + "\n")
        for r in d_table_rows(m):
            w(f"  {r[0]:<18s}{r[1]:>12s}{r[2]:>12s}{r[3]:>12s}\n")
        if all_results and all_results[0][0].get("sigma_layers"):
            r0 = all_results[0][0]
            w("\nINITIAL CONDUCTIVITY (model vs V8 spec at -20 C)\n" + "-" * 76 + "\n")
            for nm in ("SLM-H", "SLM-B", "SLM-Li"):
                w(f"  {nm:<8s} model {r0['sigma_layers'][nm]/100:.3e} S/cm   spec {m.SPEC_SIGMA[nm]/100:.1e} S/cm\n")
            w(f"  R_ohmic (model) = {r0['R_ohmic']*1e7:.2f} mOhm cm^2\n")

        w("\nCYCLING SUMMARY\n" + "-" * 76 + "\n")
        w(f"  {'Cyc':>4} {'Q_chg':>9} {'Q_dis':>9} {'CE%':>7} {'t_chg(h)':>9} {'t_dis(h)':>9}  stops (chg | dis)\n")
        for d in cycle_data:
            w(f"  {d['cycle']:>4} {d['charge_mAh']:>9.5f} {d['discharge_mAh']:>9.5f} {d['coulombic_eff']:>6.1f}% "
              f"{d['charge_t']/3600:>9.3f} {d['discharge_t']/3600:>9.3f}  {d['charge_stop']} | {d['discharge_stop']}\n")

        w("\nPER-CYCLE DETAIL\n" + "-" * 76 + "\n")
        for d, (cr, dr) in zip(cycle_data, all_results):
            w(f"\nCYCLE {d['cycle']}\n")
            w(f"  Charge    : {d['charge_mAh']:.5f} mAh/cm^2 in {d['charge_t']/3600:.3f} h  [{d['charge_stop']}]\n")
            w(f"  Discharge : {d['discharge_mAh']:.5f} mAh/cm^2 in {d['discharge_t']/3600:.3f} h  [{d['discharge_stop']}]\n")
            w(f"  CE        : {d['coulombic_eff']:.2f}%\n")
            w(f"  SOC_Li    : end of charge {d['SOC_Li_end_charge']:.2f}%  end of discharge {d['SOC_Li_end_discharge']:.2f}%\n")
            for res, lab in ((cr, "V_charge"), (dr, "V_disch ")):
                v = res.get("V_hist") or []
                if v:
                    w(f"  {lab}  : min {min(v):.3f} V  max {max(v):.3f} V  mean {sum(v)/len(v):.3f} V\n")
            for res, lab in ((cr, "charge"), (dr, "discharge")):
                if res.get("pH_anode_hist"):
                    w(f"  pH anode  : end of {lab} {res['pH_anode_hist'][-1]:.3f}\n")
            for snap in (cr.get("snapshots", []) + dr.get("snapshots", [])):
                w(f"  snapshot t={snap['t']/3600:.3f} h [{snap['mode']}] SOC_Li={snap['SOC_Li']:.2f}%\n")
                for nm, mk in masks:
                    li = np.mean(snap["cLi"][mk]); nh = np.mean(snap["cNH4"][mk])
                    an = np.mean(snap["cBF4"][mk]); so = np.mean(snap["cSO4"][mk])
                    w(f"    {nm:<7s} mean c (M): Li+ {li/1000:.3f}  NH4+ {nh/1000:.3f}  A- {an/1000:.3f}  SO4 {so/1000:.3f}")
                    if "pH" in snap and np.any(np.isfinite(snap["pH"][mk])):
                        w(f"  pH {np.nanmean(snap['pH'][mk]):.2f}")
                    w("\n")
        w("\n" + "=" * 76 + "\nEND OF HUMAN REPORT\n")
    print(f"  Human report  -> {hp}")

    mp = os.path.join(output_dir, f"{tag}_report_machine.txt")
    with open(mp, "w", encoding="utf-8") as f:
        w = f.write
        w(f"# {tag} MACHINE-READABLE SIMULATION REPORT\n# generated={now}\n# n_cycles={len(cycle_data)}\n")
        w(f"# E0_CATHODE={m.E0_CATHODE}|E0_ANODE={m.E0_ANODE}|V_cut_chg={m.V_CUTOFF_CHARGE}|"
          f"V_cut_dis={m.V_CUTOFF_DISCHARGE}|ETA_MODE={m.ETA_MODE}|SOLVER={m.SOLVER}\n")
        w(f"# L_A_um={m.L_A*1e6:g}|L_B_um={m.L_B*1e6:g}|L_C_um={m.L_C*1e6:g}|Nx={m.Nx}|T_K={m.T}|NH3_wt={m.NH3_WT}\n")
        for k in ("NH4", "OH", "NH3", "Li", "BF4", "SO4", "H2"):
            w(f"# D_{k}=" + "|".join(f"{v:.2e}" for v in m.D_TABLE[k]) + " [SLM-H|SLM-B|SLM-Li, m^2/s]\n")
        w("# eta_V: " + ("phi(x)-phi(0) from the EN solve (physical)" if getattr(m, "SOLVER", "") == "en"
                         else "qualitative (PENDING-P15)") + "\n\n## CYCLE_SUMMARY\n")
        w("cycle,charge_mAh,discharge_mAh,CE_pct,charge_t_s,discharge_t_s,SOC_Li_end_charge_pct,"
          "SOC_Li_end_discharge_pct,charge_stop,discharge_stop\n")
        for d in cycle_data:
            w(f"{d['cycle']},{d['charge_mAh']:.6f},{d['discharge_mAh']:.6f},{d['coulombic_eff']:.4f},"
              f"{d['charge_t']:.3f},{d['discharge_t']:.3f},{d['SOC_Li_end_charge']:.4f},"
              f"{d['SOC_Li_end_discharge']:.4f},{d['charge_stop']},{d['discharge_stop']}\n")
        w("\n")
        for d, (cr, dr) in zip(cycle_data, all_results):
            for half, res in (("charge", cr), ("discharge", dr)):
                w(f"## TIMESERIES cycle={d['cycle']} mode={half}\n")
                w("t_s,iH,iLi,SOC_Li_pct,SOC_H2_pct,cNH4_left_mM,cLi_right_mM,V_V,OCV_V,Ecat_V,Ean_V,pH_anode\n")
                n = len(res.get("times", []))
                pHh = res.get("pH_anode_hist", [float("nan")]*n)
                for i in range(n):
                    w(f"{res['times'][i]:.3f},{res['iH_hist'][i]:.5f},{res['iLi_hist'][i]:.5f},"
                      f"{res['SOC_Li_hist'][i]:.4f},{res['SOC_H2_hist'][i]:.4f},"
                      f"{res['cH_left_hist'][i]*1000:.4f},{res['cLi_right_hist'][i]*1000:.4f},"
                      f"{res['V_hist'][i]:.5f},{res['OCV_hist'][i]:.5f},{res['Ecat_hist'][i]:.5f},"
                      f"{res['Ean_hist'][i]:.5f},{pHh[i]:.4f}\n")
                w("\n")
            for half, res in (("charge", cr), ("discharge", dr)):
                for s in res.get("snapshots", []):
                    w(f"## SNAPSHOT cycle={d['cycle']} mode={half} t={s['t']:.2f} SOC_Li={s['SOC_Li']:.3f} "
                      f"SOC_H2={s['SOC_H2']:.3f}\n")
                    w("x_um,cNH4_M,cOH_M,cNH3_M,cLi_M,cA_M,cSO4_M,cH2_M,pH,eta_V,phi_V,eta_valid\n")
                    for i in range(m.Nx):
                        ph = s["pH"][i] if "pH" in s else float("nan")
                        w(f"{m.x_um[i]:.3f},{s['cNH4'][i]/1000:.6f},{s['cOH'][i]/1000:.3e},{s['cNH3'][i]/1000:.5f},"
                          f"{s['cLi'][i]/1000:.6f},{s['cBF4'][i]/1000:.6f},{s['cSO4'][i]/1000:.6f},"
                          f"{s['cH2'][i]/1000:.6f},{ph:.4f},{s['eta'][i]:.6e},{s['phi'][i]:.6f},"
                          f"{1 if s.get('eta_valid', True) else 0}\n")
                    w("\n")
        w("# END\n")
    print(f"  Machine report -> {mp}")
