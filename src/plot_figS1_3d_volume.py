#!/usr/bin/env python3
"""Generate publication-grade 3D layered translucent Earth density figure
(tex/figs/figS1_earth_3d_volume.pdf) for the Supplementary Material.
Uses 2D screen-projected callouts (proj3d) so labels are never occluded by
3D translucent shells or volumetric scatter clouds.
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from mpl_toolkits.mplot3d import Axes3D, proj3d  # noqa: F401

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
import plot_fig2_3_4_prl as mpf
import earth_model_3d as em3d

FIG_DIR = REPO_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
OUT_PDF = str(FIG_DIR / "figS1_earth_3d_volume.pdf")
OUT_PNG = str(FIG_DIR / "figS1_earth_3d_volume.png")

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "STIXGeneral"],
    "mathtext.fontset": "stix",
    "font.size": 8.2,
    "axes.titlesize": 8.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

R_E = 6371.0
R_660 = 5711.0
R_CMB = 3480.0
R_ICB = 1221.5


def sph_to_xyz(r, lat_deg, lon_deg):
    la = np.deg2rad(lat_deg)
    lo = np.deg2rad(lon_deg)
    return r * np.cos(la) * np.cos(lo), r * np.cos(la) * np.sin(lo), r * np.sin(la)


def plot_sphere(ax, radius, color, alpha, n_u=56, n_v=28, graticule_alpha=0.0):
    u = np.linspace(0, 2 * np.pi, n_u)
    v = np.linspace(-np.pi / 2, np.pi / 2, n_v)
    x = radius * np.outer(np.cos(u), np.cos(v))
    y = radius * np.outer(np.sin(u), np.cos(v))
    z = radius * np.outer(np.ones_like(u), np.sin(v))
    ax.plot_surface(
        x, y, z, color=color, alpha=alpha, linewidth=0.0,
        antialiased=True, shade=True, rstride=1, cstride=1,
    )
    if graticule_alpha > 0:
        for lat_g in [-60, -30, 0, 30, 60]:
            lo = np.linspace(0, 360, 120)
            gx, gy, gz = sph_to_xyz(radius * 1.003, np.full_like(lo, lat_g), lo)
            ax.plot(gx, gy, gz, color="#5c4724", lw=0.35, alpha=graticule_alpha)
        for lon_g in range(0, 360, 45):
            la = np.linspace(-90, 90, 80)
            gx, gy, gz = sph_to_xyz(radius * 1.003, la, np.full_like(la, lon_g))
            ax.plot(gx, gy, gz, color="#5c4724", lw=0.35, alpha=graticule_alpha)


def plot_3d_continents(ax, view_vec):
    for poly in mpf.CONTINENTS:
        lons, lats = zip(*poly)
        lons = np.asarray(lons, dtype=float)
        lats = np.asarray(lats, dtype=float)
        lo_d, la_d = [], []
        for i in range(len(lons) - 1):
            n_sub = max(2, int(np.hypot(lons[i+1] - lons[i], lats[i+1] - lats[i]) / 2.5))
            lo_d.append(np.linspace(lons[i], lons[i+1], n_sub, endpoint=False))
            la_d.append(np.linspace(lats[i], lats[i+1], n_sub, endpoint=False))
        lo_d.append([lons[-1]])
        la_d.append([lats[-1]])
        lo_a = np.concatenate(lo_d)
        la_a = np.concatenate(la_d)
        x, y, z = sph_to_xyz(R_E * 1.002, la_a, lo_a)
        dots = (x * view_vec[0] + y * view_vec[1] + z * view_vec[2]) / (R_E * 1.002)
        front = dots >= -0.02
        for mask, col, lw, alp in [(front, "0.18", 0.72, 0.78), (~front, "0.55", 0.35, 0.14)]:
            idx = np.where(mask)[0]
            if len(idx) < 2:
                continue
            splits = np.where(np.diff(idx) > 1)[0] + 1
            for seg in np.split(idx, splits):
                if len(seg) >= 2:
                    ax.plot(x[seg], y[seg], z[seg], color=col, lw=lw, alpha=alp)


def project_3d_to_2d(ax, x, y, z):
    x2, y2, _ = proj3d.proj_transform(x, y, z, ax.get_proj())
    return x2, y2


def make_figS1():
    z = np.load(str(REPO_ROOT / "results" / "earth_model_3d_templates.npz"), allow_pickle=True)
    dep = z["semucb_depth"].astype(np.float64)
    lat = z["semucb_lat"].astype(np.float64)
    lon = z["semucb_lon"].astype(np.float64)
    tmpl = z["semucb_templates"]  # [6, nz, nlat, nlon]

    llsvp_pct = (tmpl[0] + tmpl[1]) * 100.0
    plume_pct = tmpl[5] * 100.0

    # Fine 2-deg layered sampling for crisp volumetric clouds
    ll_depths_km = np.arange(2240, 2885, 65)
    pl_depths_km = np.arange(350, 2750, 90)
    ll_iz = [int(np.argmin(np.abs(dep - d))) for d in ll_depths_km]
    pl_iz = [int(np.argmin(np.abs(dep - d))) for d in pl_depths_km]
    la_idx = np.arange(5, len(lat) - 5, 2)
    lo_idx = np.arange(0, len(lon) - 1, 2)

    ll_pts, ll_vals = [], []
    for iz in ll_iz:
        r_km = R_E - dep[iz]
        sl = llsvp_pct[iz][np.ix_(la_idx, lo_idx)]
        ii, jj = np.where(sl >= 0.32)
        if len(ii) == 0: continue
        x, y, zc = sph_to_xyz(r_km, lat[la_idx[ii]], lon[lo_idx[jj]])
        ll_pts.append(np.column_stack([x, y, zc]))
        ll_vals.append(sl[ii, jj])
    ll_pts = np.vstack(ll_pts); ll_vals = np.concatenate(ll_vals)

    pl_pts, pl_vals = [], []
    for iz in pl_iz:
        r_km = R_E - dep[iz]
        sl = plume_pct[iz][np.ix_(la_idx, lo_idx)]
        ii, jj = np.where(sl <= -0.18)
        if len(ii) == 0: continue
        x, y, zc = sph_to_xyz(r_km, lat[la_idx[ii]], lon[lo_idx[jj]])
        pl_pts.append(np.column_stack([x, y, zc]))
        pl_vals.append(sl[ii, jj])
    pl_pts = np.vstack(pl_pts); pl_vals = np.concatenate(pl_vals)

    cmap_ll = plt.get_cmap("OrRd")
    norm_ll = Normalize(vmin=0.10, vmax=1.80)
    cmap_pl = plt.get_cmap("YlGnBu_r")
    norm_pl = Normalize(vmin=-0.85, vmax=-0.10)

    fig = plt.figure(figsize=(7.15, 3.25))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.055], hspace=0.02, wspace=0.14)

    views = [
        (gs[0, 0], 14, 24, r"(a) African hemisphere (Tuzo)", True),
        (gs[0, 1], 10, -152, r"(b) Pacific hemisphere (Jason)", False),
    ]

    axes3d = []
    for gspec, elev, azim, title, is_africa in views:
        ax = fig.add_subplot(gspec, projection="3d")
        ax.set_proj_type("ortho")
        axes3d.append((ax, is_africa))

        el_r, az_r = np.deg2rad(elev), np.deg2rad(azim)
        v_vec = np.array([np.cos(el_r) * np.cos(az_r), np.cos(el_r) * np.sin(az_r), np.sin(el_r)])

        # Translucent concentric PREM layers
        plot_sphere(ax, R_ICB, color="#c99700", alpha=0.95, n_u=36, n_v=18)
        plot_sphere(ax, R_CMB, color="#e9c46a", alpha=0.22, n_u=48, n_v=24, graticule_alpha=0.16)
        plot_sphere(ax, R_660, color="#adb5bd", alpha=0.04, n_u=36, n_v=18)
        plot_sphere(ax, R_E, color="#d8ecfa", alpha=0.05, n_u=52, n_v=26)

        # Subtle 660 km mantle discontinuity equator ring
        th = np.linspace(0, 2 * np.pi, 180)
        ax.plot(R_660 * np.cos(th), R_660 * np.sin(th), np.zeros_like(th),
                color="#495057", lw=0.50, ls=":", alpha=0.35)
        # Subtle outer silhouette rim circle perpendicular to view_vec!
        e_right = np.cross(np.array([0.0, 0.0, 1.0]), v_vec)
        e_right /= np.linalg.norm(e_right)
        e_up = np.cross(v_vec, e_right)
        rim = R_E * (np.cos(th)[:, None] * e_right + np.sin(th)[:, None] * e_up)
        ax.plot(rim[:, 0], rim[:, 1], rim[:, 2], color="0.25", lw=0.75, alpha=0.70)

        # 3D LLSVP volumetric cloud (back-to-front depth sorted, strong warm contrast)
        ll_d = ll_pts @ v_vec
        ord_ll = np.argsort(ll_d)
        ps, vs, ds = ll_pts[ord_ll], ll_vals[ord_ll], ll_d[ord_ll]
        rgba_ll = cmap_ll(norm_ll(vs))
        rgba_ll[:, 3] = np.clip(0.22 + 0.56 * (vs / 1.8), 0.22, 0.78) * np.where(ds > -800.0, 1.0, 0.16)
        ax.scatter(ps[:, 0], ps[:, 1], ps[:, 2], c=rgba_ll, s=3.5 + 5.5 * np.clip(vs / 1.8, 0, 1),
                   edgecolors="none", depthshade=False, rasterized=True)

        # 3D Mantle plume volumetric conduits (translucent blue columns)
        pl_d = pl_pts @ v_vec
        ord_pl = np.argsort(pl_d)
        pps, pvs, pds = pl_pts[ord_pl], pl_vals[ord_pl], pl_d[ord_pl]
        rgba_pl = cmap_pl(norm_pl(pvs))
        rgba_pl[:, 3] = np.clip(0.32 + 0.50 * (np.abs(pvs) / 0.75), 0.32, 0.82) * np.where(pds > -400.0, 1.0, 0.14)
        ax.scatter(pps[:, 0], pps[:, 1], pps[:, 2], c=rgba_pl, s=4.5 + 5.5 * np.clip(np.abs(pvs) / 0.75, 0, 1),
                   edgecolors="none", depthshade=False, rasterized=True)

        # Crisp coastlines + hotspot markers
        plot_3d_continents(ax, v_vec)
        for idx, (nm, la0, lo0) in enumerate(em3d.PRIMARY_HOTSPOTS):
            hx, hy, hz = sph_to_xyz(R_E * 1.012, la0, lo0)
            if (hx * v_vec[0] + hy * v_vec[1] + hz * v_vec[2]) / R_E > 0.15:
                ms = 26 if idx < 3 else 14
                ax.scatter([hx], [hy], [hz], marker="^", s=ms, c="#005f99", edgecolors="white", linewidths=0.5, depthshade=False)

        lim = 6050.0
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_zlim(-lim, lim)
        ax.set_box_aspect([1, 1, 1])
        ax.view_init(elev=elev, azim=azim)
        ax.set_axis_off()
        ax.set_title(title, fontsize=8.2, fontweight="bold", pad=-4)

    # Render figure once so 3D projection matrices are finalized, then add crisp 2D projected callouts ON TOP!
    fig.canvas.draw()

    def add_callout(ax, pt3d, text, offset_pts, color="#023e8a", arrow_col="0.35"):
        x2, y2 = project_3d_to_2d(ax, *pt3d)
        ax.annotate(
            text, xy=(x2, y2), xytext=offset_pts, textcoords="offset points",
            fontsize=6.0, fontweight="bold", color=color, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=arrow_col, lw=0.45, alpha=0.92),
            arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.18", color=arrow_col, lw=0.65, shrinkA=1, shrinkB=2),
            zorder=50,
        )

    # Panel (a) callouts: layers + Tuzo + key hotspots
    ax_a = axes3d[0][0]
    add_callout(ax_a, sph_to_xyz(R_E, 65.0, -19.0), "Iceland", (-28, 16), "#005f99")
    add_callout(ax_a, sph_to_xyz(R_E, 11.0, 42.0), "Afar", (46, 14), "#005f99")
    add_callout(ax_a, sph_to_xyz(R_E, 15.0, -24.0), "Cape Verde", (-44, 6), "#005f99")
    add_callout(ax_a, sph_to_xyz(R_E, -21.0, 55.5), "Réunion", (40, -14), "#005f99")
    add_callout(ax_a, sph_to_xyz(R_CMB + 400, -18.0, 18.0), "Tuzo\nLLSVP", (-54, -38), "#8c1d18", "#8c1d18")
    add_callout(ax_a, sph_to_xyz(R_CMB, 52.0, 45.0), "CMB\n(3480 km)", (52, 26), "#6c4d10", "#6c4d10")
    add_callout(ax_a, (0.0, 0.0, 0.0), "Inner core", (-62, 46), "#6c4d10", "#6c4d10")

    # Panel (b) callouts: Jason + key Pacific hotspots + 660 km shell
    ax_b = axes3d[1][0]
    add_callout(ax_b, sph_to_xyz(R_E, 19.0, -155.0), "Hawaii", (44, 24), "#005f99")
    add_callout(ax_b, sph_to_xyz(R_E, -14.5, -169.0), "Samoa", (-48, -14), "#005f99")
    add_callout(ax_b, sph_to_xyz(R_E, -25.0, -130.0), "S. Pacific\nplumes", (48, -24), "#005f99")
    add_callout(ax_b, sph_to_xyz(R_CMB + 400, -10.0, -160.0), "Jason\nLLSVP", (-60, 26), "#8c1d18", "#8c1d18")
    add_callout(ax_b, sph_to_xyz(R_660, 0.0, -82.0), "660 km\ndisc.", (34, 8), "0.30", "0.40")

    # Two cleanly separated horizontal colorbars
    cax1 = fig.add_subplot(gs[1, 0])
    cax2 = fig.add_subplot(gs[1, 1])
    sm1 = ScalarMappable(cmap=cmap_ll, norm=norm_ll); sm1.set_array([])
    cb1 = fig.colorbar(sm1, cax=cax1, orientation="horizontal", ticks=[0.2, 0.6, 1.0, 1.4, 1.8])
    cb1.ax.tick_params(labelsize=6.5, pad=1.5)
    cb1.set_label(r"Basal LLSVP $\delta\rho/\rho$ [%] (mean $+0.5\%$)", fontsize=6.8, labelpad=1.8)

    sm2 = ScalarMappable(cmap=cmap_pl, norm=norm_pl); sm2.set_array([])
    cb2 = fig.colorbar(sm2, cax=cax2, orientation="horizontal", ticks=[-0.8, -0.6, -0.4, -0.2])
    cb2.ax.tick_params(labelsize=6.5, pad=1.5)
    cb2.set_label(r"Deep plumes $\delta\rho/\rho$ [%] ($R_{\rho/s}=+0.25$)", fontsize=6.8, labelpad=1.8)

    for out_p in [OUT_PDF, OUT_PNG]:
        fig.savefig(out_p, dpi=300 if out_p.endswith(".pdf") else 220, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {OUT_PDF} and {OUT_PNG}")


if __name__ == "__main__":
    make_figS1()
