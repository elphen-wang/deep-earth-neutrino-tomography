#!/usr/bin/env python3
"""Generate publication-grade direct-PDF PRL figures (Figs. 2, 3, 4) from the
mainstream SEMUCB-WM1 (+ S40RTS cross-check) 3D Earth tomography outputs.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.collections import LineCollection

HERE = Path(__file__).resolve().parent
STAGED = HERE.name == "revision"
ROOT = HERE.parent.parent if STAGED else HERE.parent
sys.path.insert(0, str(HERE.parent if STAGED else HERE))
import earth_model_3d as em3d

OUT = ROOT / ("outputs" if STAGED else "results")
DATA = ROOT / ("input_data" if STAGED else "data")
FIG_DIR = ROOT / ("tex/revision/figs" if STAGED else "figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "STIXGeneral"],
    "mathtext.fontset": "stix",
    "font.size": 8.5,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.0,
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def load_coastline():
    # Public domain Natural Earth 1:50,000,000 physical coastline, including offshore islands.
    path = (HERE if STAGED else DATA) / "ne_50m_coastline.geojson"
    segments = []
    for feature in json.loads(path.read_text())["features"]:
        geom = feature["geometry"]
        coords = geom["coordinates"]
        lines = [coords] if geom["type"] == "LineString" else coords
        for line in lines:
            points = np.asarray(line, dtype=float)
            cuts = np.flatnonzero(abs(np.diff(points[:, 0])) > 180) + 1
            segments.extend(seg for seg in np.split(points, cuts) if len(seg) > 1)
    assert sum(map(len, segments)) > 50000
    return segments


CONTINENTS = load_coastline()


def save(fig, stem, pdf_dpi=600):
    for ext, dpi in [("pdf", pdf_dpi), ("png", 240)]:
        fig.savefig(FIG_DIR / f"{stem}.{ext}", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {stem}.pdf/.png")


def make_fig2():
    d = json.loads((OUT / "semucb_8fac_results.json").read_text())
    per = d["per_facility"]
    jnt = d["joint_7fac_upgrade"]

    exps = sorted(per.keys(), key=lambda e: per[e]["llsvp_q2"]["T3sigma_yr"])
    exp_labels = {
        "ORCA": "KM3NeT-ORCA",
        "Upgrade": "IceCube Upgrade",
        "DeepCore": "IceCube DeepCore",
        "Hyper-K": "Hyper-K",
        "ESSnuSB": r"ESS$\nu$SB",
        "INO-ICAL": "INO-ICAL",
        "DUNE": "DUNE",
        "Super-K": "Super-K",
    }
    structs = [
        ("tuzo", "Tuzo\nLLSVP"),
        ("jason", "Jason\nLLSVP"),
        ("hawaii", "Hawaii"),
        ("iceland", "Iceland"),
        ("afar", "Afar"),
        ("all13_plumes", "13-plume\n(sep. fit)"),
    ]

    rows = ["7 incl. Upgrade"] + exps
    y_labels = ["7 incl. Upgrade"] + [exp_labels[e] for e in exps]
    t_llsvp = [jnt["llsvp_q2"]["T3sigma_yr"]] + [per[e]["llsvp_q2"]["T3sigma_yr"] for e in exps]
    t_plume = [jnt["plumes_q3"]["T3sigma_yr"]] + [per[e]["plumes_q3"]["T3sigma_yr"] for e in exps]
    matched = [jnt["crosscheck_llsvp_q2"]] + [per[e]["matched_2d_llsvp_q2"] for e in exps]
    t_s40 = [m["s40rts_weighted"]["T3sigma_yr"] for m in matched]
    t_sem = [m["semucb_weighted"]["T3sigma_yr"] for m in matched]
    ratios = [s40 / sem for s40, sem in zip(t_s40, t_sem)]

    fig = plt.figure(figsize=(7.15, 3.05))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.96, 0.30, 1.04], wspace=0.14)
    ax1 = fig.add_subplot(gs[0, 0])
    axr = fig.add_subplot(gs[0, 1], sharey=ax1)
    ax2 = fig.add_subplot(gs[0, 2])

    y = np.arange(len(rows))
    dy = 0.18
    ax1.axvspan(10, 30, color="#2d6a4f", alpha=0.18, zorder=0)
    ax1.axvline(10, color="#2d6a4f", lw=0.75, ls="--", zorder=1)
    ax1.axvline(30, color="#2d6a4f", lw=0.75, ls="--", zorder=1)
    ax1.text(17.5, 4.4, "10–30 yr", color="#1b4332", fontsize=5.6, ha="center", va="center", rotation=90, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="#2d6a4f", lw=0.4, alpha=0.92), zorder=8)

    for yi, tl, tp in zip(y, t_llsvp, t_plume):
        ax1.hlines(yi - dy, 5.0, tl, color="#1b4965", lw=1.35, alpha=0.48, zorder=2)
        ax1.hlines(yi + dy, 5.0, tp, color="#c8553d", lw=1.35, alpha=0.48, zorder=2)
    ax1.scatter(t_llsvp, y - dy, marker="s", s=21, color="#1b4965", edgecolors="white", linewidths=0.4,
                label=r"LLSVPs ($q=2$, 5-param.)", zorder=5)
    ax1.scatter(t_plume, y + dy, marker="^", s=23, color="#c8553d", edgecolors="white", linewidths=0.4,
                label=r"3 plumes ($q=3$, 5-param.)", zorder=5)

    for yi, tl, tp in zip(y, t_llsvp, t_plume):
        ax1.text(tl * 1.9, yi - dy, f"{tl:.1e}".replace("e+0", "e").replace("e+", "e"),
                 va="center", ha="left", fontsize=5.4, color="#1b4965")
        ax1.text(tp * 1.7, yi + dy, f"{tp:.1e}".replace("e+0", "e").replace("e+", "e"),
                 va="center", ha="left", fontsize=5.4, color="#9e2a2b")

    ax1.axhline(0.5, color="0.55", lw=0.6, ls=":")
    ax1.set_yticks(y)
    ax1.set_yticklabels(y_labels, fontsize=6.6)
    ax1.get_yticklabels()[0].set_fontweight("bold")
    ax1.set_ylim(8.65, -1.45)
    ax1.set_xscale("log")
    ax1.set_xlim(5, 2.2e13)
    ax1.set_xlabel(r"Asimov $3\sigma$ time $T_{3\sigma}$ [yr]", fontsize=7.6)
    ax1.set_title(r"(a) $3\sigma$ threshold (NO)", loc="left", fontweight="bold", fontsize=8.0)
    ax1.grid(axis="x", alpha=0.25, which="major")
    ax1.legend(loc="upper center", ncol=1, frameon=False, fontsize=5.6, handlelength=0.9,
               handletextpad=0.30, labelspacing=0.18, borderaxespad=0.15)

    # Panel (b): S40RTS / SEMUCB matched 2-param. ratio strip
    axr.axvline(1.0, color="0.35", lw=0.75, ls="--", zorder=1)
    axr.axhline(0.5, color="0.55", lw=0.6, ls=":")
    for yi, rv in zip(y, ratios):
        axr.hlines(yi, 1.0, rv, color="#1d3557", lw=1.4, alpha=0.65, zorder=2)
    axr.scatter(ratios, y, marker="D", s=18, facecolors="#ffd166", edgecolors="#1b4965", linewidths=0.65, zorder=5)
    for yi, rv in zip(y, ratios):
        axr.text(rv + 0.055, yi, f"{rv:.2f}", va="center", ha="left", fontsize=5.4, color="#1b4965")
    axr.set_xlim(0.70, max(ratios) + 0.55)
    axr.set_xticks([1.0, 1.5])
    axr.set_xticklabels(["1.0", "1.5"], fontsize=6.4)
    axr.tick_params(axis="y", labelleft=False, length=0)
    axr.set_xlabel(r"$T_{\mathrm{S40}}/T_{\mathrm{SEM}}$", fontsize=7.3)
    axr.set_title("(b) 2-param.", loc="left", fontweight="bold", fontsize=7.8)
    axr.grid(axis="x", alpha=0.22)

    # Panel (c): Full-range single-template heatmap (no clipped cells)
    mat = np.zeros((len(exps), len(structs)))
    for i, e in enumerate(exps):
        for j, (skey, _) in enumerate(structs):
            mat[i, j] = np.log10(max(per[e]["single"][skey]["dchi2_yr"], 1e-12))

    vmin_h = float(np.floor(mat.min() * 2.0) / 2.0)  # -10.5 -> zero clipped cells
    vmax_h = float(np.ceil(mat.max()))
    im = ax2.imshow(mat, cmap="viridis", aspect="auto", vmin=vmin_h, vmax=vmax_h)
    for i in range(len(exps)):
        for j in range(len(structs)):
            val = mat[i, j]
            txt_col = "black" if im.norm(val) > 0.54 else "white"
            ax2.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=5.7, color=txt_col)
    ax2.axvline(1.5, color="white", lw=1.1, ls="--")
    ax2.axvline(4.5, color="white", lw=1.8, ls="-")
    ax2.set_xticks(range(len(structs)))
    ax2.set_xticklabels([s[1] for s in structs], fontsize=5.0)
    ax2.set_yticks(range(len(exps)))
    ax2.set_yticklabels([exp_labels[e] for e in exps], fontsize=6.2)
    ax2.set_title(r"(c) Single-template $\log_{10}(\Delta\chi^2/\mathrm{yr})$", loc="left", fontweight="bold", fontsize=8.0)
    cb = fig.colorbar(im, ax=ax2, fraction=0.048, pad=0.03)
    cb.ax.tick_params(labelsize=6.3)
    cb.set_label(r"$\log_{10}(\Delta\chi^2/\mathrm{yr})$", fontsize=7.0)

    fig.subplots_adjust(left=0.14, right=0.95, top=0.90, bottom=0.17)
    save(fig, "fig2_current_facilities")


def coords(pair):
    lat, lon = pair
    return f"{abs(lat):g}°{'N' if lat >= 0 else 'S'}, {abs(lon):g}°{'E' if lon >= 0 else 'W'}"


def roadmap():
    rm = json.loads((OUT / "semucb_roadmap_results.json").read_text())
    if "screened_semucb_coords" not in rm["bathymetry_constraint"]:
        raise ValueError("Full-grid roadmap required for publication figures")
    return rm


def make_fig3():
    rm = roadmap()
    z = np.load(OUT / "semucb_global_grids.npz")
    lat, lon = z["lat_grid"], z["lon_grid"]
    ll, pl = z["grid_llsvp"], z["grid_all13"]
    if not (np.array_equal(lat, np.arange(-90, 91)) and np.array_equal(lon, np.arange(-180, 180))):
        raise ValueError("Expected complete 1° global grid")
    for field in [ll, pl, z["s40_llsvp"], z["grid_llsvp_2d"]]:
        if field.shape != (len(lat), len(lon)) or not np.all(np.isfinite(field) & (field > 0)):
            raise ValueError("Invalid or unfinished global grid")

    fig, axes = plt.subplots(1, 2, figsize=(7.15, 3.22), subplot_kw={"projection": "mollweide"})
    fig.subplots_adjust(left=.04, right=.97, top=.90, bottom=.37, wspace=.08)
    titles = ["(a) Joint LLSVP test (SEMUCB-WM1, NO)", "(b) Combined 13-plume template (q=1)"]

    # Center Mollweide on Indo-Pacific (120°E) so Indian Ocean (-68°) and Pacific (+69°) peaks sit symmetrically inside.
    lon0_deg = 120
    shift_lon = lambda lo: ((lo - lon0_deg + 180.0) % 360.0) - 180.0
    roll_grid = lambda g: np.c_[np.roll(g, -lon0_deg, axis=1), np.roll(g, -lon0_deg, axis=1)[:, 0]]
    lon_wrap = np.r_[lon, 180.]
    lon_rad = np.deg2rad(lon_wrap)
    lat_rad = np.deg2rad(lat)
    continents_rad = []
    for seg in CONTINENTS:
        xs = shift_lon(seg[:, 0])
        ys = seg[:, 1]
        cuts = np.flatnonzero(np.abs(np.diff(xs)) > 180.0) + 1
        for sx, sy in zip(np.split(xs, cuts), np.split(ys, cuts)):
            if len(sx) > 1:
                continents_rad.append(np.deg2rad(np.column_stack([sx, sy])))

    for idx_ax, (ax, field, title, cmap) in enumerate(zip(axes, [ll, pl], titles, ["inferno", "magma"])):
        log = np.log10(roll_grid(field))
        im = ax.pcolormesh(lon_rad, lat_rad, log, shading="nearest", cmap=cmap, rasterized=True)
        ax.add_collection(LineCollection(continents_rad, colors="white", linewidths=0.30,
                                         alpha=0.75, joinstyle="round", zorder=3))
        ax.set_xticks(np.deg2rad([-120, -60, 0, 60, 120]))
        ax.set_xticklabels([])
        ax.set_yticks(np.deg2rad([-60, -30, 0, 30, 60]))
        ax.set_yticklabels([r"$-60^\circ$", r"$-30^\circ$", r"$0^\circ$", r"$30^\circ$", r"$60^\circ$"] if idx_ax == 0 else [], fontsize=5.8)
        ax.grid(color="white", alpha=0.22, lw=0.35, ls=":")
        ax.set_title(title, loc="left", fontsize=7.9, fontweight="bold", pad=6)
        cax = ax.inset_axes([0.04, -.25, 0.92, .07])
        cb = fig.colorbar(im, cax=cax, orientation="horizontal")
        cb.ax.tick_params(labelsize=6.2, pad=1.4)
        cb.set_label(r"$\log_{10}[\Delta\chi^2/(\mathrm{Mt}\,\mathrm{yr})]$", fontsize=6.8, labelpad=1.2)
        if idx_ax == 0:
            c_top = cax.twiny()
            c_top.patch.set_visible(False)
            for sp in c_top.spines.values():
                sp.set_visible(False)
            c_top.set_xlim(cax.get_xlim())
            m_ticks_gt = [20.0, 10.0, 6.5]
            c2 = rm["thresholds_3sigma"]["2"]
            t_pos = [np.log10(c2 / (m * 30e3)) for m in m_ticks_gt]
            c_top.set_xticks(t_pos)
            c_top.set_xticklabels([f"{m:g} Gt" for m in m_ticks_gt], fontsize=5.5, color="0.22")
            c_top.tick_params(axis="x", pad=0.8, length=2.2, width=0.5, color="0.35")

    a, b = axes
    handles = []
    for name, loc, marker, ms, mfc in [
        ("Somali", rm["best_llsvp_coords"], "*", 7.4, "#ffd166"),
        ("SW Indian", [-28.0, 61.0], "D", 4.2, "#ff9f1c"),
        ("Pacific", rm["best_pacific_coords"], "*", 7.4, "#63caff"),
    ]:
        h, = a.plot(np.deg2rad(shift_lon(loc[1])), np.deg2rad(loc[0]), marker=marker, ls="none", ms=ms,
                    mfc=mfc, mec="black", mew=.55, label=f"{name} ({coords(loc)})", zorder=9)
        handles.append(h)

    mask = ll >= .9 * ll.max()
    fields = [(mask, .5, "#00d870", "-", "≥90% of peak (5-param.)"),
              (z["grid_llsvp_2d"], 4e-5, "white", ":", "SEMUCB (2-param.)"),
              (z["s40_llsvp"], 4e-5, "#00deff", "--", "S40RTS (2-param.)")]
    for field, level, color, style, label in fields:
        for col, width in [("#24212b", 1.5), (color, .82)]:
            a.contour(lon_rad, lat_rad, roll_grid(field), levels=[level], colors=col,
                      linewidths=width, linestyles=style, zorder=5)
        handles.append(Line2D([], [], color="#545454" if color == "white" else color,
                              lw=1.3, ls=style, label=label))
    kw = dict(loc="upper center", bbox_to_anchor=(.5, -.49), frameon=False, fontsize=5.5,
              handlelength=1.35, columnspacing=.65, handletextpad=.30, ncol=2)
    a.legend(handles=handles, **kw)

    markers = []
    # Screened 13-plume detector optimum (26°S, 146°W)
    p13_loc = rm["special_sites"]["Plume13_Peak"]
    h_p13, = b.plot(np.deg2rad(shift_lon(p13_loc["lon"])), np.deg2rad(p13_loc["lat"]),
                    marker="*", ls="none", ms=7.6, mfc="#ffd166", mec="black", mew=0.55,
                    label=f"13-plume peak ({coords([p13_loc['lat'], p13_loc['lon']])})", zorder=10)
    markers.append(h_p13)
    for idx, (name, y_h, x_h) in enumerate(em3d.PRIMARY_HOTSPOTS):
        main = idx < 3
        xr, yr = np.deg2rad(shift_lon(x_h)), np.deg2rad(y_h)
        h, = b.plot(xr, yr, marker="^", ls="none", ms=4.8 if main else 3.4,
                    mfc="#4cc9f0" if main else "#acecf8", mec="black", mew=.48, zorder=7,
                    label="Profiled individually (3)" if main else "Other hotspots (10)")
        if idx in [0, 3]:
            markers.append(h)
        if main:
            b.annotate(name, (xr, yr), xytext=(4, 3), textcoords="offset points", color="white",
                       fontsize=5.6, fontweight="bold", bbox=dict(fc="black", ec="none", alpha=.65, pad=0.7))
    b.legend(handles=markers, **kw)
    save(fig, "fig3_global_siting_map", pdf_dpi=350)


def make_fig4():
    d = roadmap()
    rc = json.loads((OUT / "referee_checks.json").read_text())
    s1 = rc["suite1_radial_and_lateral"]["candidate_sites_DW_M30_Gt"]
    s2 = rc["suite2_ordering_and_cid"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 3.20), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # --- Panel (a): 30-yr 3sigma Target Mass comparing Siting, CID, NO vs IO, and +Basal Radial Shell ---
    rows_a = [
        ("ORCA-class\n(Mediterranean)", 31.6, None, None),
        ("Dense ice\n(South Pole)", 10.9, None, None),
        ("Dense water\n(S. Pacific, 58°S 171°W)", 7.86, None, s1["SPac_58S_171W"]["plus_basal_shell"]),
        ("Dense water\n(Somali, no CID)", s2["PDG2016_NO"]["DW_noCID"], s2["PDG2016_IO"]["DW_noCID"], s1["Somali_9N_52E"]["plus_basal_shell"]),
        ("Dense water + μ-CID\n(Somali, matched)", s2["PDG2016_NO"]["DW_muCID"], s2["PDG2016_IO"]["DW_muCID"], None),
        ("Dense water + full CID\n(Somali, matched)", s2["PDG2016_NO"]["DW_fullCID"], s2["PDG2016_IO"]["DW_fullCID"], None),
        ("High-res. + full CID\n(Somali, 10%, 2°, 85%)", s2["PDG2016_NO"]["HR_fullCID"], s2["PDG2016_IO"]["HR_fullCID"], None),
        ("Perfect in bins, CID\n(Somali, 0.3 GeV, ε=1)", 1.16, None, None),
    ]
    y = np.arange(len(rows_a))
    ax1.axvline(1.0, color="0.55", lw=0.7, ls=":", zorder=1)
    for sep in [2.5, 5.5, 6.5]:
        ax1.axhline(sep, color="0.80", lw=0.55, ls=":", zorder=1)

    for yi, (_, m_no, m_io, m_rad) in enumerate(rows_a):
        if m_io is not None:
            ax1.hlines(yi, m_no, m_io, color="#6c757d", lw=1.6, alpha=0.65, zorder=2)
        if m_rad is not None and m_io is None:
            ax1.hlines(yi, m_no, m_rad, color="#2a9d8f", lw=1.3, ls="--", alpha=0.75, zorder=2)
        is_floor = (yi == len(rows_a) - 1)
        ax1.scatter([m_no], [yi], marker="o", s=30,
                    facecolors="white" if is_floor else "#1d3557",
                    edgecolors="#1d3557", linewidths=1.1 if is_floor else 0.6, zorder=5)
        if m_io is not None:
            ax1.scatter([m_io], [yi], marker="D", s=26, facecolors="#e63946", edgecolors="white", linewidths=0.5, zorder=6)
            ax1.text(m_io * 1.14, yi, f"{m_io:.1f}", va="center", ha="left", fontsize=5.5, color="#b5172a", fontweight="bold")
        if m_rad is not None:
            ax1.scatter([m_rad], [yi], marker="^", s=26, facecolors="#2a9d8f", edgecolors="white", linewidths=0.5, zorder=6)
        # Value label for NO point
        if m_io is not None:
            ax1.text(m_no * 0.87, yi, f"{m_no:.2f}", va="center", ha="right", fontsize=5.5, color="#1d3557", fontweight="bold")
        else:
            ax1.text((m_rad if m_rad else m_no) * 1.14, yi, f"{m_no:.2f}" if not m_rad else f"{m_no:.2f} / {m_rad:.1f}",
                     va="center", ha="left", fontsize=5.5, color="#1d3557", fontweight="bold")

    leg_a = [
        Line2D([], [], marker="o", ls="none", ms=5.0, mfc="#1d3557", mec="#1d3557", label="NO (baseline)"),
        Line2D([], [], marker="D", ls="none", ms=4.8, mfc="#e63946", mec="white", label="IO (baseline)"),
        Line2D([], [], marker="^", ls="none", ms=5.0, mfc="#2a9d8f", mec="white", label="NO + free radial shell"),
    ]
    ax1.set_yticks(y)
    ax1.set_yticklabels([r[0] for r in rows_a], fontsize=5.8)
    ax1.invert_yaxis()
    ax1.set_xscale("log")
    ax1.set_xlim(0.72, 72.0)
    ax1.set_xticks([1, 2, 5, 10, 20, 50])
    ax1.set_xticklabels(["1", "2", "5", "10", "20", "50"])
    ax1.set_xlabel(r"30-yr $3\sigma$ target mass $M$ [Gt] (joint LLSVP)")
    ax1.set_title("(a) Ordering, CID & 3D radial nuisance", loc="left", fontweight="bold", fontsize=8.0)
    ax1.grid(axis="x", alpha=0.25, which="major")
    ax1.legend(handles=leg_a, loc="lower right", frameon=True, framealpha=0.94, edgecolor="0.82",
               fontsize=5.4, handletextpad=0.3, borderpad=0.25)

    # --- Panel (b): Dual-site mass allocation curve (Indian Ocean + South Pacific) ---
    F_som = np.array(d["special_sites"]["Deep_IO_LLSVP_Peak"]["nextgen_mid"]["F_matrix"])[:5, :5]
    F_pac = np.array(d["special_sites"]["Pacific_LLSVP_Peak"]["nextgen_mid"]["F_matrix"])[:5, :5]
    c1, c2 = 9.0, d["thresholds_3sigma"]["2"]
    xs = np.linspace(0.0, 1.0, 501)
    m_j, m_t, m_ja = [], [], []
    for x in xs:
        Fx = x * F_som + (1.0 - x) * F_pac
        invF = np.linalg.inv(Fx)
        S = Fx[:2, :2] - Fx[:2, 2:] @ np.linalg.solve(Fx[2:, 2:], Fx[2:, :2])
        m_j.append(c2 / (30e3 * float(np.ones(2) @ S @ np.ones(2))))
        m_t.append(c1 / (30e3 * (1.0 / invF[0, 0])))
        m_ja.append(c1 / (30e3 * (1.0 / invF[1, 1])))
    m_j, m_t, m_ja = np.array(m_j), np.array(m_t), np.array(m_ja)
    m_both = np.maximum(m_t, m_ja)
    i_opt = int(np.argmin(m_both))
    x_opt = xs[i_opt] * 100.0
    m_opt = m_both[i_opt]
    m_lb = rc["suite6_audits"]["single_site_dual_province_lower_bound"]["M30_Gt"]

    xp = xs * 100.0
    ax2.axhspan(m_lb, 240.0, color="#f8f9fa", alpha=0.5, zorder=0)
    ax2.axhline(m_lb, color="#b5172a", lw=1.05, ls="--", zorder=2)
    ax2.text(98.0, m_lb * 1.11, f"Any single screened site ≥ {m_lb:.2f} Gt (fixed nuis.)",
             fontsize=5.3, color="#b5172a", ha="right", va="bottom", fontweight="bold")

    ax2.semilogy(xp, m_t, color="#c8553d", lw=1.25, ls="-.", label=r"Tuzo alone ($q=1$, prof.)", zorder=3)
    ax2.semilogy(xp, m_ja, color="#0b7285", lw=1.25, ls=":", label=r"Jason alone ($q=1$, prof.)", zorder=3)
    ax2.semilogy(xp, m_both, color="#111827", lw=1.85, ls="-", label=r"Both individually ($\max[\mathrm{T,J}]$)", zorder=4)
    ax2.semilogy(xp, m_j, color="#1d3557", lw=1.35, ls="--", label=r"Joint null ($q=2$, prof.)", zorder=4)

    # Highlight optimal split (41.9%, 10.63 Gt) and 50/50 split (12.18 Gt)
    ax2.scatter([x_opt], [m_opt], marker="*", s=72, facecolors="#ffd166", edgecolors="black", linewidths=0.6, zorder=7)
    ax2.annotate(f"Opt. {x_opt:.0f}/{100-x_opt:.0f}\n({m_opt:.2f} Gt)",
                 xy=(x_opt, m_opt), xytext=(x_opt - 28.0, m_opt * 0.44),
                 fontsize=5.5, fontweight="bold", color="#111827", ha="center", va="top",
                 arrowprops=dict(arrowstyle="-|>,head_length=0.32,head_width=0.16", color="#111827", lw=0.7), zorder=8)
    ax2.scatter([50.0], [m_both[250]], marker="D", s=24, facecolors="white", edgecolors="#111827", linewidths=0.9, zorder=7)
    ax2.annotate(f"50/50\n({m_both[250]:.2f} Gt)",
                 xy=(50.0, m_both[250]), xytext=(68.0, m_both[250] * 2.15),
                 fontsize=5.4, color="#111827", ha="center", va="bottom",
                 arrowprops=dict(arrowstyle="-|>,head_length=0.30,head_width=0.15", color="0.35", lw=0.65), zorder=8)

    ax2.set_xlim(0, 100)
    ax2.set_ylim(3.8, 240.0)
    ax2.set_xlabel("Indian Ocean mass share $x$ [%] (Pacific: $100\\%-x$)")
    ax2.set_ylabel(r"Total 30-yr $3\sigma$ mass $M$ [Gt] (Dense water, NO)")
    ax2.set_title("(b) Dual-site allocation (Somali + S. Pacific)", loc="left", fontweight="bold", fontsize=8.0)
    ax2.grid(alpha=0.25, which="major")
    ax2.legend(loc="upper center", frameon=True, framealpha=0.94, edgecolor="0.82",
               fontsize=5.3, ncol=2, columnspacing=0.65, handlelength=1.4, borderpad=0.25)

    plt.tight_layout(w_pad=0.9)
    save(fig, "fig4_detector_roadmap")


if __name__ == "__main__":
    plots = {"2": make_fig2, "3": make_fig3, "4": make_fig4}
    for number in sys.argv[1:] or plots:
        plots[number]()
