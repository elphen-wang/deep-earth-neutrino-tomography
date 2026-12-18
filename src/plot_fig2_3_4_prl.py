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
    # Public domain Natural Earth 1:50m physical coastline, including offshore islands.
    # https://github.com/nvkelso/natural-earth-vector/blob/master/geojson/ne_50m_coastline.geojson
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


def draw_continents(ax, color="white", alpha=0.68, lw=0.29):
    ax.add_collection(LineCollection(CONTINENTS, colors=color, linewidths=lw,
                                     alpha=alpha, joinstyle="round", zorder=3))


def save(fig, stem):
    for ext, dpi in [("pdf", 600), ("png", 240)]:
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
        ("all13_plumes", "13 linked\nPlumes"),
    ]

    rows = ["7 incl. Upgrade"] + exps
    y_labels = ["7 incl. Upgrade"] + [exp_labels[e] for e in exps]
    t_llsvp = [jnt["llsvp_q2"]["T3sigma_yr"]] + [per[e]["llsvp_q2"]["T3sigma_yr"] for e in exps]
    t_plume = [jnt["plumes_q3"]["T3sigma_yr"]] + [per[e]["plumes_q3"]["T3sigma_yr"] for e in exps]
    matched = [jnt["crosscheck_llsvp_q2"]] + [per[e]["matched_2d_llsvp_q2"] for e in exps]
    t_s40 = [m["s40rts_weighted"]["T3sigma_yr"] for m in matched]
    t_sem = [m["semucb_weighted"]["T3sigma_yr"] for m in matched]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 3.10), gridspec_kw={"width_ratios": [1.10, 1.08]})

    y = np.arange(len(rows))
    h = 0.36
    ax1.axvspan(10, 30, color="#2d6a4f", alpha=0.18, zorder=0)
    ax1.axvline(10, color="#2d6a4f", lw=0.8, ls="--", zorder=1)
    ax1.axvline(30, color="#2d6a4f", lw=0.8, ls="--", zorder=1)
    ax1.text(17.5, 4.0, "10–30 yr", color="#1b4332", fontsize=6.0, ha="center", va="center", rotation=90, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#2d6a4f", lw=0.4, alpha=0.92), zorder=8)

    ax1.barh(y - h/2, t_llsvp, height=h, color="#1b4965", label=r"LLSVPs ($q=2$, 5D)", zorder=3)
    ax1.barh(y + h/2, t_plume, height=h, color="#c8553d", alpha=0.90, label=r"3 plumes ($q=3$, 5D)", zorder=3)
    ax1.scatter(t_sem, y - 0.76*h, marker="o", s=10, c="white", edgecolors="#1b4965", linewidths=0.55, label="SEMUCB (2D)", zorder=5)
    ax1.scatter(t_s40, y - 0.24*h, marker="d", s=11, facecolors="#ffd166", edgecolors="#1b4965", linewidths=0.55,
                label="S40RTS (2D)", zorder=5)

    for yi, tl, tp in zip(y, t_llsvp, t_plume):
        ax1.text(max(tl, t_s40[yi], t_sem[yi]) * 2, yi - h/2, f"{tl:.1e}".replace("e+0", "e").replace("e+", "e"),
                 va="center", ha="left", fontsize=5.7, color="#1b4965")
        ax1.text(tp * 1.32, yi + h/2, f"{tp:.1e}".replace("e+0", "e").replace("e+", "e"),
                 va="center", ha="left", fontsize=5.7, color="#9e2a2b")

    ax1.axhline(0.5, color="0.55", lw=0.6, ls=":")
    ax1.set_yticks(y)
    ax1.set_yticklabels(y_labels)
    ax1.get_yticklabels()[0].set_fontweight("bold")
    ax1.set_ylim(8.65, -2.10)
    ax1.set_xscale("log")
    ax1.set_xlim(5, 8.0e12)
    ax1.set_xlabel(r"Asimov $3\sigma$ exposure time $T_{3\sigma}$ [yr]")
    ax1.set_title(r"(a) $3\sigma$ exposure threshold", loc="left", fontweight="bold", fontsize=8.3)
    ax1.grid(axis="x", alpha=0.25, which="major")
    ax1.legend(loc="upper center", ncol=2, frameon=False, fontsize=5.9, handlelength=0.95, handletextpad=0.30, columnspacing=0.55, borderaxespad=0.18)

    mat = np.zeros((len(exps), len(structs)))
    for i, e in enumerate(exps):
        for j, (skey, _) in enumerate(structs):
            mat[i, j] = np.log10(max(per[e]["single"][skey]["dchi2_yr"], 1e-12))

    im = ax2.imshow(mat, cmap="viridis", aspect="auto", vmin=np.floor(mat.min()), vmax=np.ceil(mat.max()))
    for i in range(len(exps)):
        for j in range(len(structs)):
            val = mat[i, j]
            txt_col = "black" if im.norm(val) > 0.52 else "white"
            ax2.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=6.0, color=txt_col)
    ax2.axvline(1.5, color="white", lw=1.2, ls="--")
    ax2.axvline(4.5, color="white", lw=0.9, ls=":")
    ax2.set_xticks(range(len(structs)))
    ax2.set_xticklabels([s[1] for s in structs], fontsize=5.4)
    ax2.set_yticks(range(len(exps)))
    ax2.set_yticklabels([exp_labels[e] for e in exps], fontsize=6.8)
    ax2.set_title(r"(b) Single-template $\log_{10}(\Delta\chi^2/\mathrm{yr})$", loc="left", fontweight="bold", fontsize=8.3)
    cb = fig.colorbar(im, ax=ax2, fraction=0.048, pad=0.03)
    cb.ax.tick_params(labelsize=6.6)
    cb.set_label(r"$\log_{10}(\Delta\chi^2/\mathrm{yr})$", fontsize=7.3)

    plt.tight_layout(w_pad=1.0)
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
    i, j = np.unravel_index(ll.argmax(), ll.shape)
    if not np.array_equal([lat[i], lon[j]], rm["global_llsvp_coords"]):
        raise ValueError("Global grid peak and roadmap disagree")

    fig, axes = plt.subplots(1, 2, figsize=(7.15, 3.25), sharey=True)
    fig.subplots_adjust(left=.09, right=.98, top=.89, bottom=.46, wspace=.09)
    titles = ["(a) Joint LLSVP test (SEMUCB-WM1)", "(b) Linked 13-plume template"]
    lon_wrap = np.r_[lon, 180.]
    for ax, field, title, cmap in zip(axes, [ll, pl], titles, ["inferno", "magma"]):
        log = np.log10(field)
        im = ax.pcolormesh(lon_wrap, lat, np.c_[log, log[:, 0]], shading="nearest",
                           cmap=cmap, rasterized=True)
        draw_continents(ax)
        ax.set(xlim=(-180, 180), ylim=(-90, 90), xticks=np.arange(-120, 121, 60),
               yticks=np.arange(-90, 91, 30), xlabel="Longitude [deg]")
        ax.set_title(title, loc="left", fontsize=8.1, fontweight="bold")
        cb = fig.colorbar(im, cax=ax.inset_axes([0, -.37, 1, .07]), orientation="horizontal")
        cb.ax.tick_params(labelsize=6.5, pad=1.5)
        cb.set_label(r"$\log_{10}[\Delta\chi^2/(\mathrm{Mt}\,\mathrm{yr})]$", fontsize=7, labelpad=1)
    a, b = axes
    a.set_ylabel("Latitude [deg]")
    handles = []
    for name, key, color in [("Indian Ocean", "llsvp", "#ffd166"), ("Pacific", "pacific", "#63caff")]:
        loc = rm[f"best_{key}_coords"]
        star, = a.plot(loc[1], loc[0], marker="*", ls="none", ms=8, mfc=color, mec="black", mew=.55,
                       label=f"{name} ({coords(loc)})", zorder=9)
        handles.append(star)
    # Threshold the raw samples first. Close the periodic seam before tracing boundaries.
    mask = ll >= .9 * ll.max()
    fields = [(mask, .5, "#00d870", "-", "≥90% of peak (5-param.)"),
              (z["grid_llsvp_2d"], 4e-5, "white", ":", "SEMUCB (2-param.)"),
              (z["s40_llsvp"], 4e-5, "#00deff", "--", "S40RTS (2-param.)")]
    for field, level, color, style, label in fields:
        if not field.min() < level < field.max():
            raise ValueError(f"{label} contour level outside grid range")
        for col, width in [("#24212b", 1.6), (color, .84)]:
            a.contour(lon_wrap, lat, np.c_[field, field[:, 0]], levels=[level], colors=col,
                      linewidths=width, linestyles=style, zorder=5)
        handles.append(Line2D([], [], color="#545454" if color == "white" else color,
                              lw=1.3, ls=style, label=label))
    kw = dict(loc="upper center", bbox_to_anchor=(.5, -.61), frameon=False, fontsize=6,
              handlelength=1.6, columnspacing=.8, handletextpad=.35, ncol=2)
    a.legend(handles=handles, **kw)
    markers = []
    for idx, (name, y, x) in enumerate(em3d.PRIMARY_HOTSPOTS):
        main = idx < 3
        h, = b.plot(x, y, marker="^", ls="none", ms=5 if main else 3.6,
                    mfc="#4cc9f0" if main else "#acecf8", mec="black", mew=.48, zorder=7,
                    label="Individual tests (3)" if main else "Other hotspots (10)")
        if idx in [0, 3]:
            markers.append(h)
        if main:
            b.annotate(name, (x, y), xytext=(5, 3), textcoords="offset points", color="white",
                       fontsize=6, fontweight="bold", bbox=dict(fc="black", ec="none", alpha=.65, pad=1))
    b.legend(handles=markers, **kw)
    save(fig, "fig3_global_siting_map")


def make_fig4():
    d = roadmap()
    arch = d["archetypes"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 3.20), gridspec_kw={"width_ratios": [1, 1.20]})
    io = coords(d["best_llsvp_coords"])
    pac = coords(d["best_pacific_coords"])
    configs = [
        ("ORCA-class at ORCA\n2 GeV, 27.5/30%, 7.5°, ε=0.80", "ORCA_class_at_ORCA"),
        (f"ORCA-class, Indian Ocean\n{io}, ε=0.80", "ORCA_class_at_OptSite"),
        ("Next-gen ice at South Pole\n1 GeV, 12%, 5°, ε=0.80", "NextGen_Ice_at_SouthPole"),
        ("Next-gen water at ORCA\n1 GeV, 12%, 5°, ε=0.80", "NextGen_Water_at_ORCA"),
        (f"Water, Pacific joint peak\n{pac}, ε=0.80", "NextGen_Water_at_SWPac"),
        (f"Water, Indian Ocean\n{io}, ε=0.80", "NextGen_Water_at_OptSite"),
        ("High-res. CID, Indian Ocean\n1 GeV, 10%, 2°, ε=0.80", "HighRes_CID_eff80_OptSite"),
        ("High-res. CID, Indian Ocean\n1 GeV, 10%, 2°, ε=0.85", "HighRes_CID_at_OptSite"),
        ("Perfect within bins, CID\nIndian Ocean, 0.3 GeV, ε=1", "Ideal_0res_CID_at_OptSite"),
    ]
    base = arch["ORCA_class_at_ORCA"]["dchi2_Mt_yr"]["llsvp_group"]
    labels_a = [label for label, _ in configs]
    gains = [arch[key]["dchi2_Mt_yr"]["llsvp_group"] / base for _, key in configs]
    bar_cols = ["#8d99ae", "#457b9d", "#52b788", "#4895ef", "#2a9d8f", "#1d3557", "#55a5b0", "#0b7285", "#495057"]

    y = np.arange(len(configs))
    ax1.axvline(1.0, color="0.4", lw=0.8, ls="--", zorder=1)
    ax1.barh(y, gains, height=0.64, color=bar_cols, zorder=3)
    for yi, g in zip(y, gains):
        ax1.text(g + 0.025*max(gains), yi, f"{g:.1f}×", va="center", ha="left", fontsize=6.3, fontweight="bold", color="0.15")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels_a, fontsize=6.0)
    ax1.invert_yaxis()
    ax1.set_xlim(0, max(gains) * 1.24)
    ax1.set_xlabel(r"LLSVP information gain vs ORCA-class at ORCA")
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
    ax2.loglog(M, m_next / M, color="#1d3557", lw=1.65, ls="-", label="Water, Indian Ocean (+0.5% to +2%)")
    ax2.loglog(M, m_hcid / M, color="#0b7285", lw=1.65, ls="-", label="High-res. CID, Indian Ocean (+0.5% to +2%)")
    ax2.loglog(M, m_ideal / M, color="#343a40", lw=1.0, ls="--", label="Perfect within bins, CID (+0.5%)")
    ax2.loglog(M, m_pl13 / M, color="#c8553d", lw=1.35, ls="-.", label="13 linked plumes, CID (13-plume site)")
    ax2.loglog(M, m_pl1 / M, color="#e76f51", lw=1.1, ls=(0, (3, 1.5, 1, 1.5)), label="Best single plume, CID (3-plume site)")

    ax2.set_xlim(2.5, 1.5e4)
    ax2.set_ylim(1.7, 5.0e6)
    ax2.set_xlabel(r"Target mass before efficiency $M$ [Mt]")
    ax2.set_ylabel(r"$3\sigma$ Asimov exposure $T_{3\sigma}$ [yr]")
    ax2.set_title("(b) Mass & exposure roadmap", loc="left", fontweight="bold", fontsize=8.3)
    ax2.grid(alpha=0.25, which="major")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.94, edgecolor="0.8", fontsize=5.7, borderpad=0.30, labelspacing=0.25)

    plt.tight_layout(w_pad=1.0)
    save(fig, "fig4_detector_roadmap")


if __name__ == "__main__":
    plots = {"2": make_fig2, "3": make_fig3, "4": make_fig4}
    for number in sys.argv[1:] or plots:
        plots[number]()
