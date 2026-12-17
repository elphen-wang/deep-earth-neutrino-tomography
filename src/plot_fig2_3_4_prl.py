#!/usr/bin/env python3
"""Generate publication-grade direct-PDF PRL figures (Figs. 2, 3, 4) from the
mainstream SEMUCB-WM1 (+ S40RTS cross-check) 3D Earth tomography outputs.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.interpolate import RectBivariateSpline
from scipy.ndimage import gaussian_filter

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
import earth_model_3d as em3d

OUT = str(REPO_ROOT / "results")
TEX_FIG = str(REPO_ROOT / "figures")
PNG_FIG = str(REPO_ROOT / "figures")
os.makedirs(TEX_FIG, exist_ok=True)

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

CONTINENTS = [
    [(-17,15),(-13,28),(-6,36),(10,37),(12,33),(25,32),(33,31),(43,12),(51,12),
     (41,-2),(40,-15),(35,-26),(28,-33),(18,-35),(14,-22),(12,-6),(9,4),(1,6),
     (-8,5),(-16,11),(-17,15)],
    [(-9,37),(-9,43),(-2,43),(-5,48),(2,51),(8,54),(10,58),(5,61),(15,69),(28,71),
     (42,68),(60,70),(75,73),(105,77),(140,73),(170,66),(162,55),(142,54),(135,44),
     (128,35),(122,40),(121,31),(114,22),(108,16),(103,1),(98,16),(90,22),(80,8),
     (72,21),(66,25),(56,26),(50,30),(48,29),(59,22),(44,13),(35,28),(36,36),
     (27,37),(23,37),(18,40),(14,45),(5,43),(-5,36),(-9,37)],
    [(-6,50),(1,51),(-2,58),(-6,57),(-6,50)],
    [(130,31),(136,34),(141,38),(145,44),(140,42),(135,36),(130,31)],
    [(44,-25),(47,-25),(50,-13),(48,-13),(44,-25)],
    [(-166,60),(-162,70),(-135,70),(-110,69),(-95,68),(-82,63),(-78,52),(-64,59),
     (-55,52),(-66,44),(-75,35),(-81,25),(-83,30),(-97,26),(-96,19),(-87,21),
     (-84,10),(-78,8),(-85,10),(-93,15),(-105,20),(-110,24),(-117,32),(-124,42),
     (-125,49),(-138,59),(-152,60),(-166,60)],
    [(-44,60),(-22,70),(-18,81),(-45,83),(-72,77),(-52,68),(-44,60)],
    [(-78,9),(-71,12),(-60,8),(-50,0),(-35,-6),(-38,-14),(-42,-23),(-53,-34),
     (-65,-42),(-68,-55),(-75,-48),(-72,-35),(-71,-18),(-81,-5),(-78,9)],
    [(114,-22),(122,-18),(131,-12),(136,-12),(142,-11),(146,-18),(153,-28),
     (150,-37),(141,-38),(131,-32),(115,-34),(113,-26),(114,-22)],
    [(-180,-72),(-140,-74),(-90,-73),(-60,-64),(-45,-74),(0,-70),(45,-68),
     (90,-67),(135,-66),(165,-72),(180,-72)],
]


def draw_continents(ax, color="white", alpha=0.55, lw=0.65):
    for poly in CONTINENTS:
        xs, ys = zip(*poly)
        ax.plot(xs, ys, color=color, alpha=alpha, lw=lw, zorder=3)


def make_fig2():
    d = json.load(open(os.path.join(OUT, "semucb_8fac_results.json")))
    per = d["per_facility"]
    jnt = d["joint_8fac"]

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
        ("all13_plumes", "13 Deep\nPlumes"),
    ]

    rows = ["8-facility joint"] + exps
    y_labels = ["8-facility joint"] + [exp_labels[e] for e in exps]
    t_llsvp = [jnt["llsvp_q2"]["T3sigma_yr"]] + [per[e]["llsvp_q2"]["T3sigma_yr"] for e in exps]
    t_plume = [jnt["plumes_q3"]["T3sigma_yr"]] + [per[e]["plumes_q3"]["T3sigma_yr"] for e in exps]
    t_s40 = [jnt["crosscheck_llsvp_q2"]["s40rts_weighted"]["T3sigma_yr"]] + [
        per[e]["crosscheck_llsvp_q2_T3sigma"]["s40rts_weighted"] for e in exps
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 2.60), gridspec_kw={"width_ratios": [1.10, 1.08]})

    y = np.arange(len(rows))
    h = 0.36
    ax1.axvspan(10, 30, color="#2d6a4f", alpha=0.18, zorder=0)
    ax1.axvline(10, color="#2d6a4f", lw=0.8, ls="--", zorder=1)
    ax1.axvline(30, color="#2d6a4f", lw=0.8, ls="--", zorder=1)
    ax1.text(17.5, 4.0, "10–30 yr", color="#1b4332", fontsize=6.0, ha="center", va="center", rotation=90, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#2d6a4f", lw=0.4, alpha=0.92), zorder=8)

    ax1.barh(y - h/2, t_llsvp, height=h, color="#1b4965", label=r"LLSVPs ($q=2$)", zorder=3)
    ax1.barh(y + h/2, t_plume, height=h, color="#c8553d", alpha=0.90, label=r"3 Plumes ($q=3$)", zorder=3)
    ax1.scatter(t_s40, y - h/2, marker="d", s=11, facecolors="#ffd166", edgecolors="#1b4965", linewidths=0.55,
                label="S40RTS", zorder=5)

    for yi, tl, tp in zip(y, t_llsvp, t_plume):
        ax1.text(max(tl, t_s40[yi]) * 1.70, yi - h/2, f"{tl:.1e}".replace("e+0", "e").replace("e+", "e"),
                 va="center", ha="left", fontsize=5.7, color="#1b4965")
        ax1.text(tp * 1.32, yi + h/2, f"{tp:.1e}".replace("e+0", "e").replace("e+", "e"),
                 va="center", ha="left", fontsize=5.7, color="#9e2a2b")

    ax1.axhline(0.5, color="0.55", lw=0.6, ls=":")
    ax1.set_yticks(y)
    ax1.set_yticklabels(y_labels)
    ax1.get_yticklabels()[0].set_fontweight("bold")
    ax1.set_ylim(8.65, -1.65)
    ax1.set_xscale("log")
    ax1.set_xlim(5, 8.0e12)
    ax1.set_xlabel(r"Pure-statistics $3\sigma$ exposure time $T_{3\sigma}$ [yr]")
    ax1.set_title(r"(a) $3\sigma$ discovery timescale", loc="left", fontweight="bold", fontsize=8.3)
    ax1.grid(axis="x", alpha=0.25, which="major")
    ax1.legend(loc="upper center", ncol=3, frameon=False, fontsize=5.15, handlelength=0.95, handletextpad=0.30, columnspacing=0.55, borderaxespad=0.18)

    mat = np.zeros((len(exps), len(structs)))
    for i, e in enumerate(exps):
        for j, (skey, _) in enumerate(structs):
            mat[i, j] = np.log10(max(per[e]["single"][skey]["dchi2_yr"], 1e-12))

    im = ax2.imshow(mat, cmap="viridis", aspect="auto", vmin=-10.2, vmax=-3.7)
    for i in range(len(exps)):
        for j in range(len(structs)):
            val = mat[i, j]
            txt_col = "black" if val > -6.0 else "white"
            ax2.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=6.0, color=txt_col)
    ax2.axvline(1.5, color="white", lw=1.2, ls="--")
    ax2.axvline(4.5, color="white", lw=0.9, ls=":")
    ax2.set_xticks(range(len(structs)))
    ax2.set_xticklabels([s[1] for s in structs], fontsize=5.4)
    ax2.set_yticks(range(len(exps)))
    ax2.set_yticklabels([exp_labels[e] for e in exps], fontsize=6.8)
    ax2.set_title(r"(b) Per-structure $\log_{10}(\Delta\chi^2/\mathrm{yr})$", loc="left", fontweight="bold", fontsize=8.3)
    cb = fig.colorbar(im, ax=ax2, fraction=0.048, pad=0.03)
    cb.ax.tick_params(labelsize=6.6)
    cb.set_label(r"$\log_{10}(\Delta\chi^2/\mathrm{yr})$", fontsize=7.3)

    plt.tight_layout(w_pad=1.0)
    for out_path in [
        os.path.join(TEX_FIG, "fig2_current_facilities.pdf"),
        os.path.join(PNG_FIG, "fig2_current_facilities.png"),
    ]:
        fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("Wrote fig2_current_facilities.pdf/.png")


def _interp_periodic(lat_g, lon_g, Z, n_lat=361, n_lon=721, sigma=0.8):
    lon_ext = np.concatenate([lon_g - 360.0, lon_g, lon_g + 360.0])
    Z_ext = np.concatenate([Z, Z, Z], axis=1)
    logZ = np.log10(np.maximum(Z_ext, 1e-12))
    logZ_s = gaussian_filter(logZ, sigma=sigma)
    spl = RectBivariateSpline(lat_g, lon_ext, logZ_s, kx=3, ky=3)
    lat_f = np.linspace(float(lat_g[0]), float(lat_g[-1]), n_lat)
    lon_f = np.linspace(-180.0, 180.0, n_lon)
    return lat_f, lon_f, spl(lat_f, lon_f)


def make_fig3():
    z = np.load(os.path.join(OUT, "semucb_global_grids.npz"))
    rm = json.load(open(os.path.join(OUT, "semucb_roadmap_results.json")))
    lat_g, lon_g = z["lat_grid"], z["lon_grid"]
    lat_f, lon_f, log_ll = _interp_periodic(lat_g, lon_g, z["grid_llsvp"])
    _, _, log_s40 = _interp_periodic(lat_g, lon_g, z["s40_llsvp"])
    _, _, log_pl13 = _interp_periodic(lat_g, lon_g, z["grid_all13"])

    peak_s = 10.0 ** float(log_ll.max())
    lv85 = np.log10(0.85 * peak_s)

    io_la, io_lo = rm["best_llsvp_coords"]
    pa_la, pa_lo = rm["best_pacific_coords"]

    fig = plt.figure(figsize=(7.15, 3.36))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.068], hspace=0.52, wspace=0.10, bottom=0.22)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1], sharey=ax1)
    cax1 = fig.add_subplot(gs[1, 0])
    cax2 = fig.add_subplot(gs[1, 1])

    ARC_COL = "#22c55e"
    S40_COL = "#00e5ff"

    im1 = ax1.pcolormesh(lon_f, lat_f, log_ll, cmap="inferno", shading="auto", rasterized=True, vmin=-4.85, vmax=-3.78)
    ax1.contour(lon_f, lat_f, log_ll, levels=[-4.3, -4.1, -3.95], colors="white", linewidths=0.42, linestyles="dashed", alpha=0.58)
    ax1.contour(lon_f, lat_f, log_s40, levels=[-3.95], colors=S40_COL, linewidths=0.75, linestyles="--", alpha=0.90, zorder=4)

    # Fine emerald solid >=85% global peak siting arc (100% physics-computed)
    ax1.contour(lon_f, lat_f, log_ll, levels=[lv85], colors="black", linewidths=1.35, linestyles="solid", alpha=0.72, zorder=5)
    ax1.contour(lon_f, lat_f, log_ll, levels=[lv85], colors=ARC_COL, linewidths=0.82, linestyles="solid", alpha=1.0, zorder=6)

    draw_continents(ax1, color="white", alpha=0.52, lw=0.55)

    def _fmt_coord(la, lo):
        ns = "N" if la >= 0 else "S"
        ew = "E" if lo >= 0 else "W"
        return rf"${abs(la):.0f}^\circ${ns}, ${abs(lo):.0f}^\circ${ew}"

    ax1.plot([io_lo], [io_la], marker="*", ls="none", ms=8.5, mfc="#ffd166", mec="black", mew=0.50, zorder=9)
    ax1.plot([pa_lo], [pa_la], marker="*", ls="none", ms=7.6, mfc="#4cc9f0", mec="black", mew=0.50, zorder=9)

    ax1.annotate(
        r"$\geq\!85\%$ peak" + "\n" + r"siting arc",
        xy=(66.0, -24.0), xytext=(80.0, -52.0),
        color="#dcfce7", fontsize=5.0, fontweight="bold", ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.14", fc="black", ec=ARC_COL, lw=0.50, alpha=0.80),
        arrowprops=dict(arrowstyle="->", color=ARC_COL, lw=0.80, connectionstyle="arc3,rad=-0.15"),
        zorder=10,
    )

    facs = [
        ("ORCA", 6.03, 42.80, (-24, 4)),
        (r"ESS$\nu$SB", 15.1, 58.1, (5, 3)),
        ("INO", 77.3, 10.0, (5, 3)),
        ("DUNE", -103.8, 44.4, (4, 4)),
        ("HK/SK", 137.3, 36.4, (-28, 5)),
        ("IceCube", 0.0, -89.2, (6, 6)),
    ]
    for nm, lo, la, (dx, dy) in facs:
        ax1.plot([lo], [la], marker="o", ms=3.0, mfc="white", mec="black", mew=0.50, clip_on=False, zorder=9)
        ax1.annotate(nm, (lo, la), xytext=(dx, dy), textcoords="offset points",
                     color="white", fontsize=5.2, fontweight="bold",
                     bbox=dict(boxstyle="round,pad=0.10", fc="black", ec="none", alpha=0.58), zorder=10)

    ax1.set_xlim(-180, 180)
    ax1.set_ylim(-90, 90)
    ax1.set_xticks([-120, -60, 0, 60, 120])
    ax1.set_yticks([-90, -60, -30, 0, 30, 60, 90])
    ax1.set_xlabel("Longitude [deg]", labelpad=2.0)
    ax1.set_ylabel("Latitude [deg]")
    ax1.set_title(r"(a) LLSVP sensitivity (SEMUCB-WM1)", loc="left", fontweight="bold", fontsize=8.0)
    cb1 = fig.colorbar(im1, cax=cax1, orientation="horizontal")
    cb1.ax.tick_params(labelsize=6.5, pad=1.5)
    cb1.set_label(r"$\log_{10}[\Delta\chi^2 / (\mathrm{Mton\cdot yr})]$ (1 GeV, 12%, $5^\circ$)", fontsize=6.7, labelpad=2.0)

    leg_a_handles = [
        Line2D([], [], marker="*", ls="none", ms=7.0, mfc="#ffd166", mec="black", mew=0.45, label=f"SW IO ({_fmt_coord(io_la, io_lo)})"),
        Line2D([], [], color=ARC_COL, lw=1.05, ls="-", label=r"$\geq 85\%$ peak arc"),
        Line2D([], [], marker="*", ls="none", ms=6.5, mfc="#4cc9f0", mec="black", mew=0.45, label=f"S. Pac. ({_fmt_coord(pa_la, pa_lo)})"),
        Line2D([], [], color="#0097a7", lw=0.95, ls="--", label=r"S40RTS ($10^{-3.95}$)"),
    ]
    cax1.legend(
        handles=leg_a_handles, loc="upper center", bbox_to_anchor=(0.50, -3.25),
        ncol=2, frameon=False, fontsize=6.0, handlelength=1.4, handletextpad=0.38, columnspacing=1.10, labelspacing=0.32,
    )

    im2 = ax2.pcolormesh(lon_f, lat_f, log_pl13, cmap="magma", shading="auto", rasterized=True, vmin=-6.8, vmax=-4.82)
    ax2.contour(lon_f, lat_f, log_pl13, levels=[-6.0, -5.5, -5.0], colors="white", linewidths=0.50, alpha=0.78)
    draw_continents(ax2, color="white", alpha=0.52, lw=0.55)

    for idx, (nm, la0, lo0) in enumerate(em3d.PRIMARY_HOTSPOTS):
        if idx < 3:
            ax2.plot([lo0], [la0], marker="^", ms=4.6, mfc="#4cc9f0", mec="black", mew=0.50, zorder=7)
        else:
            ax2.plot([lo0], [la0], marker="^", ms=3.3, mfc="#90e0ef", mec="black", mew=0.45, zorder=6)

    lbls = [
        ("Hawaii", -155, 19, (6, 4)),
        ("Iceland", -19, 65, (6, -7)),
        ("Afar", 42, 11, (6, 4)),
        ("S. Pac.\ncluster", -132, -29, (18, -20)),
    ]
    for nm, lo, la, (dx, dy) in lbls:
        kw = dict(arrowprops=dict(arrowstyle="-", color="#4cc9f0", lw=0.65, alpha=0.85)) if "cluster" in nm else {}
        ax2.annotate(nm, (lo, la), xytext=(dx, dy), textcoords="offset points",
                     color="#4cc9f0", fontsize=5.7, fontweight="bold",
                     bbox=dict(boxstyle="round,pad=0.11", fc="black", ec="none", alpha=0.60), zorder=8, **kw)

    ax2.set_xlim(-180, 180)
    ax2.set_ylim(-90, 90)
    ax2.set_xticks([-120, -60, 0, 60, 120])
    plt.setp(ax2.get_yticklabels(), visible=False)
    ax2.set_xlabel("Longitude [deg]", labelpad=2.0)
    ax2.set_title(r"(b) Deep-plume network (13 plumes)", loc="left", fontweight="bold", fontsize=8.0)
    cb2 = fig.colorbar(im2, cax=cax2, orientation="horizontal")
    cb2.set_ticks([-6.5, -6.0, -5.5, -5.0])
    cb2.ax.tick_params(labelsize=6.5, pad=1.5)
    cb2.set_label(r"$\log_{10}[\Delta\chi^2 / (\mathrm{Mton\cdot yr})]$ (same detector)", fontsize=6.7, labelpad=2.0)

    leg_b_handles = [
        Line2D([], [], marker="^", ls="none", ms=4.8, mfc="#4cc9f0", mec="black", mew=0.50, label="Iconic plumes (3)"),
        Line2D([], [], color="0.45", lw=0.80, ls="--", label=r"Contours: $-6.0, -5.5, -5.0$"),
        Line2D([], [], marker="^", ls="none", ms=3.6, mfc="#90e0ef", mec="black", mew=0.45, label="Other deep plumes (10)"),
    ]
    cax2.legend(
        handles=leg_b_handles, loc="upper center", bbox_to_anchor=(0.50, -3.25),
        ncol=2, frameon=False, fontsize=6.0, handlelength=1.4, handletextpad=0.38, columnspacing=1.05, labelspacing=0.32,
    )

    for out_path in [
        os.path.join(TEX_FIG, "fig3_global_siting_map.pdf"),
        os.path.join(PNG_FIG, "fig3_global_siting_map.png"),
    ]:
        fig.savefig(out_path, dpi=600 if out_path.endswith(".pdf") else 280, bbox_inches="tight")
    plt.close(fig)
    print("Wrote ultra-smooth 600-dpi fig3_global_siting_map.pdf/.png")


def make_fig4():
    d = json.load(open(os.path.join(OUT, "semucb_roadmap_results.json")))
    arch = d["archetypes"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 2.60), gridspec_kw={"width_ratios": [1.04, 1.12]})

    base = arch["ORCA_class_at_ORCA"]["dchi2_Mt_yr"]["llsvp_group"]
    configs = [
        ("ORCA-class @ ORCA\n(2 GeV, 27.5/30%, 7.5°, e+μ)", arch["ORCA_class_at_ORCA"]["dchi2_Mt_yr"]["llsvp_group"]),
        ("ORCA-class @ SW IO\n(siting gain alone)", arch["ORCA_class_at_OptSite"]["dchi2_Mt_yr"]["llsvp_group"]),
        ("Next-Gen Ice @ South Pole\n(1 GeV, 12%, 5°, e+μ)", arch["NextGen_Ice_at_SouthPole"]["dchi2_Mt_yr"]["llsvp_group"]),
        ("Next-Gen Water @ ORCA\n(1 GeV, 12%, 5°, e+μ)", arch["NextGen_Water_at_ORCA"]["dchi2_Mt_yr"]["llsvp_group"]),
        ("Next-Gen Water @ S. Pac.\n(Pacific Jason peak)", arch["NextGen_Water_at_SWPac"]["dchi2_Mt_yr"]["llsvp_group"]),
        ("Next-Gen Water @ SW IO\n(1 GeV, 12%, 5°, e+μ)", arch["NextGen_Water_at_OptSite"]["dchi2_Mt_yr"]["llsvp_group"]),
        ("High-Res + Full CID @ SW IO\n(1 GeV, 10%, 2°, e±+μ±)", arch["HighRes_CID_at_OptSite"]["dchi2_Mt_yr"]["llsvp_group"]),
        ("Ideal 0-res limit @ SW IO\n(0.3 GeV, 0% res, ε=1)", arch["Ideal_0res_CID_at_OptSite"]["dchi2_Mt_yr"]["llsvp_group"]),
    ]
    labels_a = [c[0] for c in configs]
    gains = [c[1] / base for c in configs]
    bar_cols = ["#8d99ae", "#457b9d", "#52b788", "#4895ef", "#2a9d8f", "#1d3557", "#0b7285", "#495057"]

    y = np.arange(len(configs))
    ax1.axvline(1.0, color="0.4", lw=0.8, ls="--", zorder=1)
    ax1.barh(y, gains, height=0.64, color=bar_cols, zorder=3)
    for yi, g in zip(y, gains):
        ax1.text(g + 0.55, yi, f"{g:.1f}×", va="center", ha="left", fontsize=6.3, fontweight="bold", color="0.15")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels_a, fontsize=6.0)
    ax1.invert_yaxis()
    ax1.set_xlim(0, max(gains) * 1.24)
    ax1.set_xlabel(r"LLSVP $\Delta\chi^2/(\mathrm{Mton\cdot yr})$ vs ORCA-class @ ORCA")
    ax1.set_title("(a) Siting & detector leverage", loc="left", fontweight="bold", fontsize=8.3)
    ax1.grid(axis="x", alpha=0.25)

    M = np.logspace(0.4, 4.3, 200)
    m_orca = arch["ORCA_class_at_ORCA"]["Mton_yr_3sigma"]["llsvp_q2"]
    m_next = arch["NextGen_Water_at_OptSite"]["Mton_yr_3sigma"]["llsvp_q2"]
    m_hcid = arch["HighRes_CID_at_OptSite"]["Mton_yr_3sigma"]["llsvp_q2"]
    m_ideal = arch["Ideal_0res_CID_at_OptSite"]["Mton_yr_3sigma"]["llsvp_q2"]
    m_pl13 = arch["HighRes_CID_at_13Plume"]["Mton_yr_3sigma"]["all13_plumes_q1"]
    m_pl1 = arch["HighRes_CID_at_PlumeOpt"]["Mton_yr_3sigma"]["best_plume_q1"]

    ax2.axhspan(10, 30, color="#2d6a4f", alpha=0.18, zorder=0)
    ax2.axhline(10, color="#2d6a4f", lw=0.75, ls="--", zorder=1)
    ax2.axhline(30, color="#2d6a4f", lw=0.75, ls="--", zorder=1)
    ax2.text(12.5, 17.0, "10–30 yr", color="#1b4332", fontsize=6.3, fontweight="bold", va="center",
             bbox=dict(boxstyle="round,pad=0.10", fc="#eef6f1", ec="none", alpha=0.85), zorder=5)

    ax2.axvline(6.98, color="0.45", lw=0.75, ls=":", zorder=1)
    ax2.text(8.0, 2.0, "ORCA\n(6.98 Mt)", color="0.28", fontsize=5.4, ha="left", va="bottom")
    ax2.axvline(1000.0, color="0.45", lw=0.75, ls=":", zorder=1)
    ax2.text(880.0, 2.0, "1 Gton", color="0.22", fontsize=5.8, ha="right", va="bottom")

    ax2.fill_between(M, (m_next / 16.0) / M, m_next / M, color="#1d3557", alpha=0.14, zorder=2)
    ax2.fill_between(M, (m_hcid / 16.0) / M, m_hcid / M, color="#0b7285", alpha=0.16, zorder=2)

    ax2.loglog(M, m_orca / M, color="#6c757d", lw=1.05, ls=":", label="ORCA-class @ ORCA (+0.5%)")
    ax2.loglog(M, m_next / M, color="#1d3557", lw=1.65, ls="-", label="Next-Gen Water @ SW IO (+0.5%–2%)")
    ax2.loglog(M, m_hcid / M, color="#0b7285", lw=1.65, ls="-", label="High-Res + CID @ SW IO (+0.5%–2%)")
    ax2.loglog(M, m_ideal / M, color="#343a40", lw=1.0, ls="--", label="Ideal 0-res limit (+0.5%)")
    ax2.loglog(M, m_pl13 / M, color="#c8553d", lw=1.35, ls="-.", label="13 Deep Plumes @ S. Pac. (High-Res + CID)")
    ax2.loglog(M, m_pl1 / M, color="#e76f51", lw=1.1, ls=(0, (3, 1.5, 1, 1.5)), label="Best Single Plume @ Hawaii (High-Res + CID)")

    ax2.set_xlim(2.5, 1.5e4)
    ax2.set_ylim(1.7, 5.0e6)
    ax2.set_xlabel(r"Effective GeV target mass $M_{\mathrm{eff}}$ [Mton]")
    ax2.set_ylabel(r"$3\sigma$ discovery exposure time $T_{3\sigma}$ [yr]")
    ax2.set_title("(b) Mass & exposure roadmap", loc="left", fontweight="bold", fontsize=8.3)
    ax2.grid(alpha=0.25, which="major")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.94, edgecolor="0.8", fontsize=5.0, borderpad=0.30, labelspacing=0.25)

    plt.tight_layout(w_pad=1.0)
    for out_path in [
        os.path.join(TEX_FIG, "fig4_detector_roadmap.pdf"),
        os.path.join(PNG_FIG, "fig4_detector_roadmap.png"),
    ]:
        fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("Wrote fig4_detector_roadmap.pdf/.png")


if __name__ == "__main__":
    make_fig2()
    make_fig3()
    make_fig4()
    print("All SEMUCB-WM1 PRL figures generated cleanly!")
