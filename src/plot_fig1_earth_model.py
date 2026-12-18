#!/usr/bin/env python3
"""Generate publication-grade Fig. 1 (direct PDF) showing the real 3D
SEMUCB-WM1 Earth density anomaly model (Tuzo + Jason LLSVPs + deep plumes)
with smooth S40RTS contour overlay and an unclipped Cartesian great-circle
mantle cross-section (with atmospheric production shell and radially aligned
surface-straddling detector block).
"""
from __future__ import annotations

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import Polygon
from matplotlib.colors import TwoSlopeNorm
from scipy.io import netcdf_file
from scipy.ndimage import gaussian_filter, label as nd_label

import plot_fig2_3_4_prl as mpf
import earth_model_3d as em3d

FIG_DIR = mpf.FIG_DIR
OUT_PDF = str(FIG_DIR / "fig1_earth_model_3d.pdf")
OUT_PNG = str(FIG_DIR / "fig1_earth_model_3d.png")

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "STIXGeneral"],
    "mathtext.fontset": "stix",
    "font.size": 8.2,
    "axes.titlesize": 8.4,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 6.4,
    "axes.linewidth": 0.7,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def _load_continuous_dvs(fname: str):
    p = str(mpf.DATA / "earth_models" / fname)
    with netcdf_file(p, "r", mmap=False) as f:
        depth = f.variables["depth"][:].astype(np.float64)
        lat = f.variables["latitude"][:].astype(np.float64)
        lon = f.variables["longitude"][:].astype(np.float64)
        v = f.variables["v"][:].astype(np.float64)
    if len(lon) == 360 and lon[-1] < 180.0:
        lon = np.append(lon, 180.0)
        v = np.concatenate([v, v[:, :, :1]], axis=2)
    return depth, lat, lon, v


def make_fig1():
    z = np.load(str(mpf.OUT / "earth_model_3d_templates.npz"), allow_pickle=True)
    dep = z["semucb_depth"].astype(np.float64)
    lat = z["semucb_lat"].astype(np.float64)
    lon = z["semucb_lon"].astype(np.float64)
    tmpl = z["semucb_templates"]  # [6, nz, nlat, nlon]

    dep40 = z["s40rts_depth"].astype(np.float64)
    lat40 = z["s40rts_lat"].astype(np.float64)
    lon40 = z["s40rts_lon"].astype(np.float64)
    tmpl40 = z["s40rts_templates"]
    iz40 = int(np.argmin(np.abs(dep40 - 2800.0)))
    s40_mask = ((tmpl40[0, iz40] + tmpl40[1, iz40]) > 0.0).astype(float)

    iz = int(np.argmin(np.abs(dep - 2800.0)))
    drho_cmb = (tmpl[0, iz] + tmpl[1, iz]) * 100.0

    def sph2vec(la, lo):
        la_r, lo_r = np.deg2rad(la), np.deg2rad(lo)
        return np.array([np.cos(la_r)*np.cos(lo_r), np.cos(la_r)*np.sin(lo_r), np.sin(la_r)])

    u1 = sph2vec(-15.0, 16.0)
    u2 = sph2vec(19.0, -155.0)
    e1 = u1 / np.linalg.norm(u1)
    n_vec = np.cross(e1, u2)
    n_vec /= np.linalg.norm(n_vec)
    e2 = np.cross(n_vec, e1)

    combined_3d = (tmpl[0] + tmpl[1] + tmpl[5])[None, ...]
    mod_vis = em3d.RegularGrid3DModel(dep, lat, lon, combined_3d)

    theta_gc = np.linspace(0.0, 2.0 * np.pi, 361)
    r_grid = np.linspace(3480.0, 6311.0, 150)
    TH, RR = np.meshgrid(theta_gc, r_grid, indexing="ij")
    XX = RR * np.cos(TH)
    YY = RR * np.sin(TH)

    pts = np.cos(TH)[..., None] * e1[None, None, :] + np.sin(TH)[..., None] * e2[None, None, :]
    la_gc = np.rad2deg(np.arcsin(np.clip(pts[..., 2], -1.0, 1.0)))
    lo_gc = np.rad2deg(np.arctan2(pts[..., 1], pts[..., 0]))
    drho_gc = mod_vis.eval_templates(RR, la_gc, lo_gc)[0] * 100.0

    fig = plt.figure(figsize=(7.15, 2.95))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.48, 1.0], height_ratios=[1.0, 0.072],
                          hspace=0.48, wspace=0.10, bottom=0.18)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    cax1 = fig.add_subplot(gs[1, 0])
    cax2 = fig.add_subplot(gs[1, 1])

    # --- Panel (a): CMB Map ---
    im1 = ax1.pcolormesh(lon, lat, drho_cmb, cmap="YlOrRd", vmin=0.0, vmax=2.0, shading="auto", rasterized=True)
    ax1.contour(lon40, lat40, s40_mask, levels=[0.5], colors="#1d3557", linewidths=0.80, linestyles="--", zorder=4)
    mpf.draw_continents(ax1, color="#38424c", alpha=0.70, lw=0.31)

    tr_pts = np.cos(theta_gc)[:, None] * e1 + np.sin(theta_gc)[:, None] * e2
    la_tr = np.rad2deg(np.arcsin(np.clip(tr_pts[:, 2], -1, 1)))
    lo_tr = np.rad2deg(np.arctan2(tr_pts[:, 1], tr_pts[:, 0]))
    jumps = np.where(np.abs(np.diff(lo_tr)) > 180.0)[0] + 1
    for seg_lo, seg_la in zip(np.split(lo_tr, jumps), np.split(la_tr, jumps)):
        ax1.plot(seg_lo, seg_la, color="#2a9d8f", lw=0.90, ls=":", alpha=0.95, zorder=5)

    for idx, (nm, la0, lo0) in enumerate(em3d.PRIMARY_HOTSPOTS):
        if idx < 3:
            ax1.plot([lo0], [la0], marker="^", ms=4.5, mfc="#0077b6", mec="white", mew=0.45, zorder=7)
        else:
            ax1.plot([lo0], [la0], marker="^", ms=3.0, mfc="#48cae4", mec="0.2", mew=0.35, zorder=6)

    halo_light = [pe.withStroke(linewidth=1.5, foreground="#fffef7", alpha=0.78)]
    ax1.annotate("Hawaii", (-155, 19), xytext=(5, 4), textcoords="offset points", fontsize=6.0, fontweight="bold",
                 color="#023e8a", path_effects=halo_light, zorder=8)
    ax1.annotate("Iceland", (-19, 65), xytext=(6, -4), textcoords="offset points", fontsize=6.0, fontweight="bold",
                 color="#023e8a", path_effects=halo_light, zorder=8)
    ax1.annotate("Afar", (42, 11), xytext=(5, 3), textcoords="offset points", fontsize=6.0, fontweight="bold",
                 color="#023e8a", path_effects=halo_light, zorder=8)

    halo_llsvp = [pe.withStroke(linewidth=1.6, foreground="#fff8e6", alpha=0.80)]
    ax1.text(16, -24, "Tuzo\n(Africa)", ha="center", va="center", fontsize=6.6, fontweight="bold",
             color="#111827", path_effects=halo_llsvp, zorder=8)
    ax1.text(-144, -14, "Jason\n(Pacific)", ha="center", va="center", fontsize=6.6, fontweight="bold",
             color="#111827", path_effects=halo_llsvp, zorder=8)

    h1, = ax1.plot([], [], color="#1d3557", lw=0.85, ls="--", label="S40RTS ($-0.5\\%$)")
    h2, = ax1.plot([], [], color="#2a9d8f", lw=0.95, ls=":", label="Section in (b)")
    h3, = ax1.plot([], [], marker="^", ls="none", ms=4.0, mfc="#0077b6", mec="white", label="Selected hotspots (13)")

    ax1.set_xlim(-180, 180)
    ax1.set_ylim(-75, 75)
    ax1.set_xticks([-120, -60, 0, 60, 120])
    ax1.set_yticks([-60, -30, 0, 30, 60])
    ax1.set_xlabel("Longitude [deg]", labelpad=2.0)
    ax1.set_ylabel("Latitude [deg]")
    ax1.set_title(r"(a) Basal LLSVPs at 2800 km (SEMUCB-WM1)", loc="left", fontweight="bold", fontsize=8.2, pad=6)

    cb1 = fig.colorbar(im1, cax=cax1, orientation="horizontal")
    cb1.ax.tick_params(labelsize=6.5, pad=1.5)
    cb1.set_label(r"LLSVP $\delta\rho/\rho$ [%] (mean $+0.5\%$)", fontsize=6.8, labelpad=1.8)
    cax1.legend(handles=[h1, h2, h3], loc="upper center", bbox_to_anchor=(0.50, -3.15),
                ncol=3, frameon=False, fontsize=6.0, handlelength=1.4, columnspacing=1.0, handletextpad=0.35)

    # --- Panel (b): Great-circle section with atmospheric shell & surface-straddling radial cube ---
    tt = np.linspace(0, 2 * np.pi, 360)
    R_E = 6371.0
    R_ATM = 6840.0

    ax2.fill(R_ATM * np.cos(tt), R_ATM * np.sin(tt), color="#bfdbfe", alpha=0.38, zorder=-2)
    ax2.fill(R_E * np.cos(tt), R_E * np.sin(tt), color="#f8fafc", alpha=1.0, zorder=-1)
    ax2.plot(R_ATM * np.cos(tt), R_ATM * np.sin(tt), color="#3b82f6", lw=0.65, ls="--", alpha=0.65, zorder=5)

    ax2.fill(3480.0 * np.cos(tt), 3480.0 * np.sin(tt), color="#f2e8cf", zorder=1)
    ax2.fill(1221.5 * np.cos(tt), 1221.5 * np.sin(tt), color="#e9c46a", zorder=2)

    norm_gc = TwoSlopeNorm(vmin=-0.55, vcenter=0.0, vmax=2.0)
    im2 = ax2.pcolormesh(XX, YY, drho_gc, cmap="RdBu_r", norm=norm_gc, shading="gouraud", rasterized=True, zorder=0)

    ax2.plot(3480.0 * np.cos(tt), 3480.0 * np.sin(tt), color="0.25", lw=0.75, zorder=4)
    ax2.plot(4147.0 * np.cos(tt), 4147.0 * np.sin(tt), color="0.50", lw=0.42, ls=":", alpha=0.65, zorder=4)
    ax2.plot(1221.5 * np.cos(tt), 1221.5 * np.sin(tt), color="0.45", lw=0.50, ls="--", zorder=4)
    ax2.plot(R_E * np.cos(tt), R_E * np.sin(tt), color="0.15", lw=0.90, zorder=5)

    halo_gc = [pe.withStroke(linewidth=1.5, foreground="white", alpha=0.86)]
    ax2.text(0.0, 0.0, "Inner\ncore", ha="center", va="center", fontsize=5.7, color="0.25", zorder=6)
    ax2.text(0.0, 2320.0, "Outer core", ha="center", va="center", fontsize=5.7, color="0.30", zorder=6)

    # Accurate callouts pointing directly to the 667 km basal LLSVPs (Tuzo right, Jason lower-left) and Hawaii plume (upper-left)
    ax2.annotate("Tuzo", xy=(3840.0, 120.0), xytext=(5320.0, 960.0),
                 ha="center", va="center", fontsize=6.3, fontweight="bold", color="#7f0000",
                 path_effects=halo_gc,
                 arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.18", color="#7f0000", lw=0.75),
                 zorder=9)
    th_j = np.deg2rad(212.0)
    ax2.annotate("Jason", xy=(3820.0 * np.cos(th_j), 3820.0 * np.sin(th_j)),
                 xytext=(5580.0 * np.cos(th_j), 5580.0 * np.sin(th_j)),
                 ha="center", va="center", fontsize=6.3, fontweight="bold", color="#7f0000",
                 path_effects=halo_gc,
                 arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.18", color="#7f0000", lw=0.75),
                 zorder=9)
    ang_haw = float(np.arctan2(np.dot(u2, e2), np.dot(u2, e1)))
    ax2.annotate("Hawaii\nplume", xy=(5050.0 * np.cos(ang_haw), 5050.0 * np.sin(ang_haw)),
                 xytext=(-3550.0, 3450.0),
                 ha="center", va="center", fontsize=5.8, fontweight="bold", color="#023e8a",
                 path_effects=halo_gc,
                 arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.18", color="#023e8a", lw=0.75),
                 zorder=9)

    # Detector symbol and atmospheric shell enlarged for legibility.
    ang_det = 0.96
    r_hat = np.array([np.cos(ang_det), np.sin(ang_det)])
    t_hat = np.array([-np.sin(ang_det), np.cos(ang_det)])
    side = 540.0
    c_det = 6368.0 * r_hat
    p_out = c_det + 0.5 * side * r_hat
    p_in = c_det - 0.5 * side * r_hat
    corners = np.array([
        p_out - 0.5 * side * t_hat,
        p_out + 0.5 * side * t_hat,
        p_in  + 0.5 * side * t_hat,
        p_in  - 0.5 * side * t_hat,
    ])
    ax2.add_patch(Polygon(corners, closed=True, facecolor="#0284c7", edgecolor="#0f172a", lw=0.85, zorder=9))

    # Atmospheric neutrino starts IN THE ATMOSPHERE (r = R_ATM, vertical chord x = c_det[0])!
    x_chord = c_det[0]
    y_prod = -np.sqrt(R_ATM**2 - x_chord**2)
    ax2.plot([x_chord], [y_prod], marker="o", ms=3.4, mfc="#2563eb", mec="white", mew=0.45, zorder=9)
    ax2.annotate("", xy=(c_det[0], c_det[1] - 0.48 * side), xytext=(x_chord, y_prod),
                 arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.22", color="#111111", lw=1.0, shrinkA=1.5, shrinkB=0.5),
                 zorder=8)

    ax2.text(p_out[0] + 520.0, p_out[1] + 450.0, r"$\nu$ det.", fontsize=6.0, ha="left", va="center",
             fontweight="bold", color="#0f172a", zorder=9)
    ax2.text(x_chord + 580.0, y_prod - 320.0, r"atm. $\nu$", fontsize=5.5, ha="left", va="top",
             color="#1d4ed8", fontweight="bold", zorder=9)
    ax2.text(x_chord + 820.0, -2850.0, r"grazing $\nu$", fontsize=5.5, color="0.15", rotation=90,
             ha="center", va="center", path_effects=halo_gc, zorder=8)
    ang_a = np.deg2rad(124)
    ax2.text((R_ATM + 380) * np.cos(ang_a), (R_ATM + 380) * np.sin(ang_a), "atm.",
             fontsize=5.2, color="#2563eb", ha="right", va="bottom", style="italic", zorder=8)
    ax2.plot([R_E * np.cos(ang_haw)], [R_E * np.sin(ang_haw)], marker="^", ms=4.2,
             mfc="#0077b6", mec="white", mew=0.45, zorder=9)
    ax2.text((R_ATM + 380.0) * np.cos(ang_haw) - 120.0, (R_ATM + 380.0) * np.sin(ang_haw) + 180.0,
             "Hawaii", fontsize=5.6, fontweight="bold", color="#023e8a", ha="right", va="bottom", zorder=9)

    ax2.set_aspect("equal")
    ax2.set_xlim(-7400.0, 7900.0)
    ax2.set_ylim(-7600.0, 7400.0)
    ax2.set_xticks([])
    ax2.set_yticks([])
    for sp in ax2.spines.values():
        sp.set_visible(False)
    ax2.set_title(r"(b) Great-circle section (schematic)", loc="left", fontweight="bold", fontsize=8.2, pad=6)

    cb2 = fig.colorbar(im2, cax=cax2, orientation="horizontal", ticks=[-0.5, 0.0, 0.5, 1.0, 1.5, 2.0])
    cb2.ax.tick_params(labelsize=6.4, pad=1.5)
    cb2.set_label(r"$\delta\rho/\rho$ [%] (plumes $<0$, LLSVPs $>0$)", fontsize=6.6, labelpad=1.8)

    for out_p in [OUT_PDF, OUT_PNG]:
        fig.savefig(out_p, dpi=600 if out_p.endswith(".pdf") else 280, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {OUT_PDF} and {OUT_PNG}")


if __name__ == "__main__":
    make_fig1()
