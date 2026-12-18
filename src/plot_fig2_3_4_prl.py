#!/usr/bin/env python3
"""Generate publication-grade direct-PDF PRL figures (Figs. 2, 3, 4, S2, and S3) from
the mainstream SEMUCB-WM1 (+ S40RTS cross-check) 3D Earth tomography outputs.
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
    gs = fig.add_gridspec(1, 3, width_ratios=[1.02, 0.34, 1.00], wspace=0.09)
    ax1 = fig.add_subplot(gs[0, 0])
    axr = fig.add_subplot(gs[0, 1], sharey=ax1)
    ax2 = fig.add_subplot(gs[0, 2], sharey=ax1)

    y = np.arange(len(rows))
    dy = 0.18
    ax1.axvspan(10, 30, color="#2d6a4f", alpha=0.18, zorder=0)
    ax1.axvline(10, color="#2d6a4f", lw=0.75, ls="--", zorder=1)
    ax1.axvline(30, color="#2d6a4f", lw=0.75, ls="--", zorder=1)
    ax1.text(17.5, 4.5, "10–30 yr", color="#1b4332", fontsize=5.6, ha="center", va="center", rotation=90, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="#2d6a4f", lw=0.4, alpha=0.92), zorder=8)

    for yi, tl, tp in zip(y, t_llsvp, t_plume):
        ax1.hlines(yi - dy, 5.0, tl, color="#1b4965", lw=1.35, alpha=0.48, zorder=2)
        ax1.hlines(yi + dy, 5.0, tp, color="#c8553d", lw=1.35, alpha=0.48, zorder=2)
    ax1.scatter(t_llsvp, y - dy, marker="s", s=20, color="#1b4965", edgecolors="white", linewidths=0.4,
                label=r"LLSVPs ($q=2$, 5-param.)", zorder=5)
    ax1.scatter(t_plume, y + dy, marker="^", s=22, color="#c8553d", edgecolors="white", linewidths=0.4,
                label=r"3 plumes ($q=3$, 5-param.)", zorder=5)

    for yi, tl, tp in zip(y, t_llsvp, t_plume):
        ax1.text(tl * 1.8, yi - dy, f"{tl:.1e}".replace("e+0", "e").replace("e+", "e"),
                 va="center", ha="left", fontsize=5.3, color="#1b4965")
        ax1.text(tp * 1.6, yi + dy, f"{tp:.1e}".replace("e+0", "e").replace("e+", "e"),
                 va="center", ha="left", fontsize=5.3, color="#9e2a2b")

    ax1.axhline(0.5, color="0.50", lw=0.65, ls=":")
    ax1.set_yticks(y)
    ax1.set_yticklabels(y_labels, fontsize=6.6)
    ax1.get_yticklabels()[0].set_fontweight("bold")
    ax1.set_ylim(8.55, -0.55)
    ax1.set_xscale("log")
    ax1.set_xlim(5, 2.5e13)
    ax1.set_xticks([1e1, 1e4, 1e7, 1e10])
    ax1.set_xlabel(r"Asimov $3\sigma$ time $T_{3\sigma}$ [yr]", fontsize=7.6)
    ax1.set_title(r"(a) $3\sigma$ threshold (NO)", loc="left", fontweight="bold", fontsize=8.0, pad=16)
    ax1.grid(axis="x", alpha=0.25, which="major")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.50, 1.005), ncol=2, frameon=False,
               fontsize=5.3, handlelength=0.85, handletextpad=0.25, columnspacing=0.5)

    # Panel (b): S40RTS / SEMUCB matched 2-param. ratio strip
    axr.axvline(1.0, color="0.35", lw=0.75, ls="--", zorder=1)
    axr.axhline(0.5, color="0.50", lw=0.65, ls=":")
    for yi, rv in zip(y, ratios):
        axr.hlines(yi, 1.0, rv, color="#1d3557", lw=1.4, alpha=0.65, zorder=2)
    axr.scatter(ratios, y, marker="D", s=18, facecolors="#ffd166", edgecolors="#1b4965", linewidths=0.65, zorder=5)
    for yi, rv in zip(y, ratios):
        axr.text(rv + 0.055, yi, f"{rv:.2f}", va="center", ha="left", fontsize=5.4, color="#1b4965")
    axr.set_xlim(0.80, max(ratios) + 0.48)
    axr.set_xticks([1.0, 1.5])
    axr.set_xticklabels(["1.0", "1.5"], fontsize=6.5)
    axr.tick_params(axis="y", labelleft=False, length=0)
    axr.set_xlabel(r"$T_{\mathrm{S40}}/T_{\mathrm{SEM}}$", fontsize=7.3)
    axr.set_title("(b) 2-param.", loc="left", fontweight="bold", fontsize=7.8, pad=16)
    axr.grid(axis="x", alpha=0.22)

    # Panel (c): Full-range heatmap aligned to all 9 rows (row 0 = 7-fac profiled/composite)
    mat = np.full((len(rows), len(structs)), np.nan)
    mat[0, 0] = np.log10(jnt["tuzo_marginal_q1"]["dchi2_yr"])
    mat[0, 1] = np.log10(jnt["jason_marginal_q1"]["dchi2_yr"])
    mat[0, 5] = np.log10(jnt["all13_plumes_q1"]["dchi2_yr"])
    for i, e in enumerate(exps, start=1):
        for j, (skey, _) in enumerate(structs):
            mat[i, j] = np.log10(max(per[e]["single"][skey]["dchi2_yr"], 1e-12))

    vmin_h = float(np.floor(np.nanmin(mat) * 2.0) / 2.0)  # -10.5 -> zero clipped cells
    vmax_h = float(np.ceil(np.nanmax(mat)))
    cmap_h = plt.cm.viridis.copy()
    cmap_h.set_bad(color="#f1f3f5")
    im = ax2.imshow(mat, cmap=cmap_h, aspect="auto", vmin=vmin_h, vmax=vmax_h,
                    extent=[-0.5, len(structs) - 0.5, len(rows) - 0.5, -0.5])
    for i in range(len(rows)):
        for j in range(len(structs)):
            val = mat[i, j]
            if np.isnan(val):
                ax2.text(j, i, "—", ha="center", va="center", fontsize=6.0, color="0.45")
            else:
                txt_col = "black" if im.norm(val) > 0.54 else "white"
                ax2.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=5.6,
                         fontweight="bold" if i == 0 else "normal", color=txt_col)
    ax2.axhline(0.5, color="white", lw=1.4, ls="-")
    ax2.axvline(1.5, color="white", lw=1.1, ls="--")
    ax2.axvline(4.5, color="white", lw=1.8, ls="-")
    ax2.set_xticks(range(len(structs)))
    ax2.set_xticklabels([s[1] for s in structs], fontsize=5.1)
    ax2.tick_params(axis="y", labelleft=False, length=0)
    ax2.set_title(r"(c) Single-template $\log_{10}(\Delta\chi^2/\mathrm{yr})$", loc="left", fontweight="bold", fontsize=8.0, pad=16)
    cb = fig.colorbar(im, ax=ax2, fraction=0.052, pad=0.03)
    cb.ax.tick_params(labelsize=6.2)
    cb.set_label(r"$\log_{10}(\Delta\chi^2/\mathrm{yr})$", fontsize=7.0)

    fig.subplots_adjust(left=0.14, right=0.94, top=0.86, bottom=0.18)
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
    rm = roadmap()
    rc = json.loads((OUT / "referee_checks.json").read_text())
    arch = rm["archetypes"]
    s2 = rc["suite2_ordering_and_cid"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 3.15), gridspec_kw={"width_ratios": [1.0, 1.18]})

    # --- Panel (a): Siting & detector leverage staircase relative to ORCA-class at ORCA (NO) ---
    configs = [
        ("ORCA-class at ORCA\n2 GeV, 27.5/30%, 7.5°, ε=0.80", "ORCA_class_at_ORCA"),
        ("ORCA-class, Somali\n9°N, 52°E, ε=0.80", "ORCA_class_at_OptSite"),
        ("Dense ice at South Pole\n1 GeV, 12%, 5°, ε=0.80", "NextGen_Ice_at_SouthPole"),
        ("Dense water at ORCA\n1 GeV, 12%, 5°, ε=0.80", "NextGen_Water_at_ORCA"),
        ("Dense water, S. Pacific\n58°S, 171°W, ε=0.80", "NextGen_Water_at_SWPac"),
        ("Dense water, Somali\n9°N, 52°E, ε=0.80", "NextGen_Water_at_OptSite"),
        ("High-res. CID, Somali\n1 GeV, 10%, 2°, ε=0.80", "HighRes_CID_eff80_OptSite"),
        ("High-res. CID, Somali\n1 GeV, 10%, 2°, ε=0.85", "HighRes_CID_at_OptSite"),
        ("Perfect in bins, CID\nSomali, 0.3 GeV, ε=1", "Ideal_0res_CID_at_OptSite"),
    ]
    base = arch["ORCA_class_at_ORCA"]["dchi2_Mt_yr"]["llsvp_group"]
    gains = [arch[k]["dchi2_Mt_yr"]["llsvp_group"] / base for _, k in configs]
    bar_cols = ["#6c757d", "#4ea8de", "#64b6ac", "#3a86a8", "#2a9d8f", "#1d3557", "#0096c7", "#023e8a", "#e9ecef"]
    y = np.arange(len(configs))
    ax1.axvline(1.0, color="0.4", lw=0.8, ls="--", zorder=1)
    for yi, g, fc in zip(y, gains, bar_cols):
        is_floor = (yi == len(configs) - 1)
        ax1.barh(yi, g, height=0.64, color=fc, edgecolor="#343a40" if is_floor else "none",
                 linewidth=0.9 if is_floor else 0.0, linestyle="--" if is_floor else "-", zorder=3)
    for sep in [1.5, 5.5, 7.5]:
        ax1.axhline(sep, color="0.78", lw=0.55, ls=":", zorder=1)
    for yi, g in zip(y, gains):
        ax1.text(g + 0.025 * max(gains), yi, f"{g:.1f}×", va="center", ha="left",
                 fontsize=6.1, fontweight="bold", color="0.15")
    ax1.set_yticks(y)
    ax1.set_yticklabels([c[0] for c in configs], fontsize=5.8)
    ax1.invert_yaxis()
    ax1.set_xlim(0, max(gains) * 1.24)
    ax1.set_xlabel(r"LLSVP info. gain vs ORCA-class at ORCA")
    ax1.set_title("(a) Siting & detector leverage (NO)", loc="left", fontweight="bold", fontsize=8.0)
    ax1.grid(axis="x", alpha=0.25)

    # --- Panel (b): Decluttered Mass & Exposure Roadmap (with IO, plumes, and dual-site opt.) ---
    M = np.logspace(0.4, 4.3, 200)
    m_orca = arch["ORCA_class_at_ORCA"]["Mton_yr_3sigma"]["llsvp_q2"]
    m_next = arch["NextGen_Water_at_OptSite"]["Mton_yr_3sigma"]["llsvp_q2"]
    m_next_io = s2["PDG2016_IO"]["DW_noCID"] * 30e3
    m_hcid = arch["HighRes_CID_at_OptSite"]["Mton_yr_3sigma"]["llsvp_q2"]
    m_ideal = arch["Ideal_0res_CID_at_OptSite"]["Mton_yr_3sigma"]["llsvp_q2"]
    m_pl13 = arch["HighRes_CID_at_13Plume"]["Mton_yr_3sigma"]["all13_plumes_q1"]
    m_pl1 = arch["HighRes_CID_at_PlumeOpt"]["Mton_yr_3sigma"]["best_plume_q1"]

    ax2.axhspan(10, 30, color="#2d6a4f", alpha=0.17, zorder=0)
    ax2.axhline(10, color="#2d6a4f", lw=0.75, ls="--", zorder=1)
    ax2.axhline(30, color="#2d6a4f", lw=0.75, ls="--", zorder=1)
    ax2.text(13.0, 17.0, "10–30 yr", color="#1b4332", fontsize=5.8, fontweight="bold", va="center",
             bbox=dict(boxstyle="round,pad=0.10", fc="#eef6f1", ec="none", alpha=0.88), zorder=5)

    ax2.axvline(6.98, color="0.45", lw=0.75, ls=":", zorder=1)
    ax2.text(8.2, 2.1, "ORCA\n(6.98 Mt)", color="0.28", fontsize=5.2, ha="left", va="bottom")
    ax2.axvline(1000.0, color="0.45", lw=0.75, ls=":", zorder=1)
    ax2.text(860.0, 2.1, "1 Gton", color="0.22", fontsize=5.5, ha="right", va="bottom")

    ax2.fill_between(M, (m_hcid / 16.0) / M, m_hcid / M, color="#0b7285", alpha=0.13, zorder=2)

    ax2.loglog(M, m_next_io / M, color="#e63946", lw=1.25, ls=":", label="Dense water, Somali (IO, +0.5%)", zorder=3)
    ax2.loglog(M, m_orca / M, color="#6c757d", lw=1.05, ls="--", label="ORCA-class @ Med. (NO, +0.5%)", zorder=3)
    ax2.loglog(M, m_next / M, color="#1d3557", lw=1.65, ls="-", label="Dense water, Somali (NO, +0.5%)", zorder=4)
    ax2.loglog(M, m_hcid / M, color="#0b7285", lw=1.65, ls="-", label="High-res. CID, Somali (NO, +0.5%→+2%)", zorder=4)
    ax2.loglog(M, (m_hcid / 16.0) / M, color="#0b7285", lw=0.85, ls="--", zorder=3)
    ax2.loglog(M, m_ideal / M, color="#343a40", lw=1.0, ls=":", label="Perfect in bins, CID (NO, +0.5%)", zorder=3)
    ax2.loglog(M, m_pl13 / M, color="#c8553d", lw=1.30, ls="-.", label="13-plume composite, CID (q=1)", zorder=3)
    ax2.loglog(M, m_pl1 / M, color="#e76f51", lw=1.05, ls=(0, (3, 1.5, 1, 1.5)), label="Best single plume, CID (q=1)", zorder=3)

    m_opt = rc["suite6_audits"]["dual_site_Somali_SPac_optimal"]["M30_both_opt_Gt"] * 1e3
    ax2.scatter([m_opt], [30.0], marker="*", s=65, facecolors="#ffd166", edgecolors="black", linewidths=0.55,
                label="Opt. dual-site both 3σ (10.6 Gt)", zorder=8)
    ax2.annotate("Dual opt.\n10.6 Gt", xy=(m_opt, 30.0), xytext=(3.6e3, 3.0),
                 fontsize=5.2, fontweight="bold", color="#1d3557", ha="center", va="bottom",
                 arrowprops=dict(arrowstyle="-|>,head_length=0.3,head_width=0.15", color="#1d3557", lw=0.65), zorder=9)

    ax2.set_xlim(2.5, 2.0e4)
    ax2.set_ylim(1.7, 5.0e6)
    ax2.set_xticks([10, 100, 1000, 10000])
    ax2.set_yticks([10, 1e2, 1e3, 1e4, 1e5, 1e6])
    ax2.set_xlabel(r"Target mass before efficiency $M$ [Mt]")
    ax2.set_ylabel(r"Asimov $3\sigma$ time $T_{3\sigma}$ [yr]")
    ax2.set_title("(b) Mass & exposure roadmap", loc="left", fontweight="bold", fontsize=8.0)
    ax2.grid(alpha=0.25, which="major")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.94, edgecolor="0.82",
               fontsize=5.1, borderpad=0.26, labelspacing=0.22)

    plt.tight_layout(w_pad=1.2)
    save(fig, "fig4_detector_roadmap")


def make_figS2():
    rm = roadmap()
    arch = rm["archetypes"]
    rc = json.loads((OUT / "referee_checks.json").read_text())
    s2 = rc["suite2_ordering_and_cid"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 3.15), gridspec_kw={"width_ratios": [1.02, 1.12]})

    # --- Panel (a): Decluttered 30-yr 3sigma Target Mass comparing NO vs IO & Matched CID ---
    def _fmt(v):
        return f"{v:.1f}" if v >= 10.0 else f"{v:.2f}"

    rows_a = [
        ("ORCA-class (Med.)", arch["ORCA_class_at_ORCA"]["Mton_yr_3sigma"]["llsvp_q2"] / 30e3, None),
        ("Dense ice (S. Pole)", arch["NextGen_Ice_at_SouthPole"]["Mton_yr_3sigma"]["llsvp_q2"] / 30e3, None),
        ("Dense water (S. Pacific)", arch["NextGen_Water_at_SWPac"]["Mton_yr_3sigma"]["llsvp_q2"] / 30e3, None),
        ("Dense water (Somali)", s2["PDG2016_NO"]["DW_noCID"], s2["PDG2016_IO"]["DW_noCID"]),
        ("Dense water + μ-CID", s2["PDG2016_NO"]["DW_muCID"], s2["PDG2016_IO"]["DW_muCID"]),
        ("Dense water + full CID", s2["PDG2016_NO"]["DW_fullCID"], s2["PDG2016_IO"]["DW_fullCID"]),
        ("High-res. + full CID", s2["PDG2016_NO"]["HR_fullCID"], s2["PDG2016_IO"]["HR_fullCID"]),
        ("Perfect in bins, CID", arch["Ideal_0res_CID_at_OptSite"]["Mton_yr_3sigma"]["llsvp_q2"] / 30e3, None),
    ]
    y = np.arange(len(rows_a))
    ax1.axvline(1.0, color="0.55", lw=0.7, ls=":", zorder=1)
    for sep in [2.5, 5.5, 6.5]:
        ax1.axhline(sep, color="0.80", lw=0.55, ls=":", zorder=1)

    for yi, (_, m_no, m_io) in enumerate(rows_a):
        is_floor = (yi == len(rows_a) - 1)
        if m_io is not None:
            ax1.hlines(yi, m_no, m_io, color="#6c757d", lw=1.7, alpha=0.65, zorder=2)
            ax1.scatter([m_io], [yi], marker="D", s=26, facecolors="#e63946", edgecolors="white", linewidths=0.5, zorder=6)
            ax1.text(m_io * 1.15, yi, f"{_fmt(m_no)}→{_fmt(m_io)}", va="center", ha="left",
                     fontsize=5.5, color="#1d3557", fontweight="bold")
        else:
            ax1.text(m_no * 1.15, yi, _fmt(m_no), va="center", ha="left",
                     fontsize=5.5, color="#1d3557", fontweight="bold")
        ax1.scatter([m_no], [yi], marker="o", s=30, facecolors="white" if is_floor else "#1d3557",
                    edgecolors="#1d3557", linewidths=1.1 if is_floor else 0.6, zorder=5)

    leg_a = [
        Line2D([], [], marker="o", ls="none", ms=5.0, mfc="#1d3557", mec="#1d3557", label="Normal ordering (NO)"),
        Line2D([], [], marker="D", ls="none", ms=4.8, mfc="#e63946", mec="white", label="Inverted ordering (IO)"),
    ]
    ax1.set_yticks(y)
    ax1.set_yticklabels([r[0] for r in rows_a], fontsize=6.0)
    ax1.invert_yaxis()
    ax1.set_xscale("log")
    ax1.set_xlim(0.75, 118.0)
    ax1.set_xticks([1, 2, 5, 10, 20, 50])
    ax1.set_xticklabels(["1", "2", "5", "10", "20", "50"])
    ax1.set_xlabel(r"30-yr $3\sigma$ target mass $M$ [Gt] (joint LLSVP)")
    ax1.set_title("(a) 30-yr 3σ mass: NO vs IO & CID", loc="left", fontweight="bold", fontsize=7.8)
    ax1.grid(axis="x", alpha=0.25, which="major")
    ax1.legend(handles=leg_a, loc="lower right", frameon=True, framealpha=0.94, edgecolor="0.82", fontsize=5.5)

    # --- Panel (b): Dual-site mass allocation curve (Indian Ocean + South Pacific, 5-param baseline) ---
    F_som = np.array(rm["special_sites"]["Deep_IO_LLSVP_Peak"]["nextgen_mid"]["F_matrix"])[:5, :5]
    F_pac = np.array(rm["special_sites"]["Pacific_LLSVP_Peak"]["nextgen_mid"]["F_matrix"])[:5, :5]
    c1, c2 = 9.0, rm["thresholds_3sigma"]["2"]
    def _eval_dual(x):
        Fx = x * F_som + (1.0 - x) * F_pac
        invF = np.linalg.inv(Fx)
        S = Fx[:2, :2] - Fx[:2, 2:] @ np.linalg.solve(Fx[2:, 2:], Fx[2:, :2])
        return (
            c2 / (30e3 * float(np.ones(2) @ S @ np.ones(2))),
            c1 / (30e3 * (1.0 / invF[0, 0])),
            c1 / (30e3 * (1.0 / invF[1, 1])),
        )

    # Bisect exact intersection M_Tuzo(x) == M_Jason(x) so the sharp V-cusp is exact
    lo, hi = 0.2, 0.7
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        _, mt_m, mj_m = _eval_dual(mid)
        if mt_m > mj_m:
            lo = mid
        else:
            hi = mid
    x_cusp = 0.5 * (lo + hi)
    xs = np.sort(np.unique(np.concatenate([np.linspace(0.0, 1.0, 501), [x_cusp]])))
    vals = np.array([_eval_dual(x) for x in xs])
    m_j, m_t, m_ja = vals[:, 0], vals[:, 1], vals[:, 2]
    m_both = np.maximum(m_t, m_ja)
    i_opt = int(np.argmin(m_both))
    x_opt = xs[i_opt] * 100.0
    m_opt = m_both[i_opt]
    i_50 = int(np.argmin(np.abs(xs - 0.5)))
    m_lb = rc["suite6_audits"]["single_site_dual_province_lower_bound"]["M30_Gt"]

    xp = xs * 100.0
    ax2.axhspan(m_lb, 260.0, color="#fdecec", alpha=0.35, zorder=0)
    ax2.axhline(m_lb, color="#b5172a", lw=1.05, ls="--", zorder=2)
    ax2.text(44.0, m_lb * 1.18, f"Single-site LB ≥ {m_lb:.2f} Gt\n(5-param fixed nuis.)",
             fontsize=5.1, color="#b5172a", ha="center", va="bottom", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.14", fc="#fff5f5", ec="none", alpha=0.88), zorder=6)

    ax2.semilogy(xp, m_t, color="#c8553d", lw=1.25, ls="-.", label=r"Tuzo alone ($q=1$, 5-param)", zorder=3)
    ax2.semilogy(xp, m_ja, color="#0b7285", lw=1.25, ls=":", label=r"Jason alone ($q=1$, 5-param)", zorder=3)
    ax2.semilogy(xp, m_both, color="#111827", lw=1.85, ls="-", label=r"Both individually ($\max[\mathrm{T,J}]$)", zorder=4)
    ax2.semilogy(xp, m_j, color="#1d3557", lw=1.35, ls="--", label=r"Joint null ($q=2$, 5-param)", zorder=4)

    ax2.scatter([x_opt], [m_opt], marker="*", s=74, facecolors="#ffd166", edgecolors="black", linewidths=0.6, zorder=7)
    ax2.annotate(f"Opt. {x_opt:.0f}/{100-x_opt:.0f}\n({m_opt:.2f} Gt)",
                 xy=(x_opt, m_opt), xytext=(39.0, 4.75),
                 fontsize=5.4, fontweight="bold", color="#111827", ha="center", va="center",
                 bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.85),
                 arrowprops=dict(arrowstyle="-|>,head_length=0.32,head_width=0.16", color="#111827", lw=0.7), zorder=8)
    ax2.scatter([50.0], [m_both[i_50]], marker="D", s=24, facecolors="white", edgecolors="#111827", linewidths=0.9, zorder=7)
    ax2.annotate(f"50/50 ({m_both[i_50]:.2f} Gt)",
                 xy=(50.0, m_both[i_50]), xytext=(76.0, 9.6),
                 fontsize=5.3, color="#111827", ha="center", va="center",
                 arrowprops=dict(arrowstyle="-|>,head_length=0.30,head_width=0.15", color="0.35", lw=0.65), zorder=8)

    ax2.set_xlim(0, 100)
    ax2.set_ylim(3.8, 260.0)
    ax2.set_xlabel("Indian Ocean mass share $x$ [%] (Pacific: $100\\%-x$)")
    ax2.set_ylabel(r"Total 30-yr $3\sigma$ mass $M$ [Gt] (Dense water, NO)")
    ax2.set_title("(b) Dual-site allocation (5-param baseline)", loc="left", fontweight="bold", fontsize=7.8)
    ax2.grid(alpha=0.25, which="major")
    ax2.legend(loc="upper center", frameon=True, framealpha=0.94, edgecolor="0.82",
               fontsize=5.1, ncol=2, columnspacing=0.6, handlelength=1.4, borderpad=0.25)

    plt.tight_layout(w_pad=1.5)
    save(fig, "figS2_ordering_dualsite")


def make_figS3():
    rc = json.loads((OUT / "referee_checks.json").read_text())
    rob = rc["suite6_audits"]["dual_site_robustness"]
    m_lb = rc["suite6_audits"]["single_site_dual_province_lower_bound"]["M30_Gt"]

    fig, ax = plt.subplots(figsize=(5.35, 3.15))

    specs = [
        ("5param_baseline", "#111827", "-", 1.85, "o",
         "5-param baseline"),
        ("plus_shared_basal_shell", "#1d3557", "--", 2.0, "s",
         "+ shared 667 km basal shell"),
        ("plus_shared_shell_and_per_site_7syst", "#c8553d", "-.", 1.4, "^",
         "+ shared shell & per-site 7 syst."),
        ("az_mean_subtracted", "#0b7285", ":", 1.75, "D",
         "Azimuth-mean subtracted (within-ring)"),
    ]

    ax.axhline(m_lb, color="#b5172a", lw=1.0, ls="--", alpha=0.85, zorder=2)
    ax.text(89.2, m_lb * 0.94, f"5-param fixed-nuis. LB ({m_lb:.2f} Gt)",
            fontsize=5.5, color="#b5172a", ha="right", va="top", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.88), zorder=5)

    for key, color, ls, lw, marker, label in specs:
        d = rob[key]
        x = np.asarray(d["curve_x_pct"], dtype=float)
        y = np.asarray(d["curve_M_both_Gt"], dtype=float)
        x_opt = d["x_somali_opt"] * 100.0
        m_opt = d["M30_both_opt_Gt"]
        full_label = f"{label}: {m_opt:.2f} Gt ({x_opt:.0f}/{100-x_opt:.0f})"
        ax.semilogy(x, y, color=color, ls=ls, lw=lw, label=full_label, zorder=4)
        ax.scatter([x_opt], [m_opt], marker=marker, s=30,
                   facecolors="white" if key == "plus_shared_shell_and_per_site_7syst" else color,
                   edgecolors=color, linewidths=1.0, zorder=6)

    # Clean non-overlapping callouts for baseline, shared-shell, and azimuth-mean-subtracted optima
    d0 = rob["5param_baseline"]
    ax.annotate(f"{d0['M30_both_opt_Gt']:.2f} Gt",
                xy=(d0["x_somali_opt"] * 100.0, d0["M30_both_opt_Gt"]),
                xytext=(23.0, 9.6), fontsize=6.0, fontweight="bold", color="#111827",
                ha="center", va="center",
                arrowprops=dict(arrowstyle="-|>,head_length=0.3,head_width=0.16", color="#111827", lw=0.7),
                zorder=8)
    d2 = rob["plus_shared_shell_and_per_site_7syst"]
    ax.annotate("13.43 / 13.54 Gt",
                xy=(d2["x_somali_opt"] * 100.0, d2["M30_both_opt_Gt"]),
                xytext=(73.0, 10.6), fontsize=5.8, fontweight="bold", color="#1d3557",
                ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.88),
                arrowprops=dict(arrowstyle="-|>,head_length=0.3,head_width=0.16", color="#1d3557", lw=0.7),
                zorder=8)
    d3 = rob["az_mean_subtracted"]
    ax.annotate(f"{d3['M30_both_opt_Gt']:.2f} Gt",
                xy=(d3["x_somali_opt"] * 100.0, d3["M30_both_opt_Gt"]),
                xytext=(40.2, 23.8), fontsize=5.8, fontweight="bold", color="#0b7285",
                ha="center", va="bottom",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.88),
                arrowprops=dict(arrowstyle="-|>,head_length=0.3,head_width=0.16", color="#0b7285", lw=0.7),
                zorder=8)

    ax.set_xlim(10, 90)
    ax.set_ylim(8.0, 62.0)
    ax.set_yticks([10, 15, 20, 30, 40, 50])
    ax.set_yticklabels(["10", "15", "20", "30", "40", "50"])
    ax.set_xlabel("Somali Basin mass share $x$ [%] (South Pacific: $100\\%-x$)")
    ax.set_ylabel(r"Total 30-yr nominal $3\sigma$ mass $\max(M_{\rm Tuzo}, M_{\rm Jason})$ [Gt]")
    ax.set_title("Dual-site allocation under radial-shell and systematic nuisances (Dense water, NO)",
                 loc="left", fontweight="bold", fontsize=7.8)
    ax.grid(alpha=0.25, which="major")
    ax.legend(loc="upper center", frameon=True, framealpha=0.95, edgecolor="0.82",
              fontsize=5.6, borderpad=0.3, labelspacing=0.25)

    plt.tight_layout()
    save(fig, "figS3_dualsite_robustness")


if __name__ == "__main__":
    plots = {"2": make_fig2, "3": make_fig3, "4": make_fig4, "S2": make_figS2, "S3": make_figS3}
    for number in sys.argv[1:] or plots:
        plots[number]()
