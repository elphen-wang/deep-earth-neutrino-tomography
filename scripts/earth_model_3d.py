#!/usr/bin/env python3
"""Construct prescribed density contrasts on two seismic grids.
The per-province normalization, plume scaling and masks are modeling choices.
"""
from __future__ import annotations

import os
import numpy as np
from scipy.io import netcdf_file

PROJ = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
DATA_DIR = os.path.join(PROJ, "input_data", "earth_models")
CACHE_PATH = os.path.join(PROJ, "outputs", "earth_model_3d_templates.npz")

R_EARTH_KM = 6371.0
R_CMB_KM = 3480.0
D_LLSVP_TOP_KM = 2224.0   # basal 667 km of the mantle
D_PLUME_TOP_KM = 300.0    # below oceanic asthenosphere / lithosphere
DVS_THRESH_PCT = -0.5     # standard -0.5% shear-velocity contour
LLSVP_MEAN_DRHO = 0.005   # +0.5% imposed separately; Lau et al. constrain a combined average
R_RHO_VS_THERMAL = 0.25   # d ln rho / d ln v_S for thermal plumes
PLUME_CORRIDOR_DEG = 8.0  # great-circle corridor around French & Romanowicz (2015) hotspots

PRIMARY_HOTSPOTS = [
    ("Hawaii", 19.0, -155.0),
    ("Iceland", 65.0, -19.0),
    ("Afar", 11.0, 42.0),
    ("Samoa", -14.5, -169.0),
    ("Pitcairn", -25.0, -130.0),
    ("CapeVerde", 15.0, -24.0),
    ("Tahiti", -17.5, -149.5),
    ("Reunion", -21.0, 55.5),
    ("Canary", 28.0, -16.5),
    ("Kerguelen", -49.5, 69.0),
    ("Macdonald", -29.0, -140.0),
    ("Tristan", -37.0, -12.5),
    ("Galapagos", -0.5, -91.5),
]

TEMPLATE_NAMES = [
    "LLSVP Tuzo (Africa)",
    "LLSVP Jason (Pacific)",
    "Plume Hawaii",
    "Plume Iceland",
    "Plume Afar",
]


def _load_nc_regular(fname: str):
    """Load NetCDF-3 tomography grid and normalize lon to [-180, 180] (361 pts, periodic)."""
    p = os.path.join(DATA_DIR, fname)
    with netcdf_file(p, "r", mmap=False) as f:
        depth = f.variables["depth"][:].astype(np.float64)
        lat = f.variables["latitude"][:].astype(np.float64)
        lon = f.variables["longitude"][:].astype(np.float64)
        v = f.variables["v"][:].astype(np.float64)  # dvs in percent
    if len(lon) == 360 and lon[-1] < 180.0:
        lon = np.append(lon, 180.0)
        v = np.concatenate([v, v[:, :, :1]], axis=2)
    return depth, lat, lon, v


def _voxel_volumes(depth, lat, lon):
    r = R_EARTH_KM - depth
    dr = np.abs(np.gradient(depth))
    dlat = np.deg2rad(np.abs(np.gradient(lat)))
    dlon = np.deg2rad(np.abs(np.gradient(lon)))
    coslat = np.maximum(np.cos(np.deg2rad(lat)), 0.0)
    vol = (r**2 * dr)[:, None, None] * (coslat * dlat)[None, :, None] * dlon[None, None, :]
    vol[:, :, -1] = 0.0
    return vol


def _build_llsvp_templates(depth, lat, lon, v, mode="weighted"):
    vol = _voxel_volumes(depth, lat, lon)
    lon360 = np.mod(lon, 360.0)
    af_lon = (lon360 >= 300.0) | (lon360 <= 85.0)
    pa_lon = (lon360 >= 120.0) & (lon360 <= 290.0)
    lat_ok = np.abs(lat) <= 70.0
    m_base = (depth[:, None, None] >= D_LLSVP_TOP_KM) & (v < DVS_THRESH_PCT) & lat_ok[None, :, None]
    m_af = m_base & af_lon[None, None, :]
    m_pa = m_base & pa_lon[None, None, :]

    out = []
    meta = {}
    v_mantle = vol[(depth >= 60.0) & (depth <= 2891.0)].sum()
    for key, m in [("tuzo", m_af), ("jason", m_pa)]:
        arr = np.zeros_like(v, dtype=np.float32)
        if mode == "weighted":
            mean_abs = np.average(np.abs(v[m]), weights=vol[m])
            kappa = (LLSVP_MEAN_DRHO * 100.0) / mean_abs
            arr[m] = (kappa * np.abs(v[m]) * 0.01).astype(np.float32)
            peak = float(arr[m].max())
        elif mode == "uniform":
            arr[m] = np.float32(LLSVP_MEAN_DRHO)
            kappa = 0.0
            peak = LLSVP_MEAN_DRHO
        else:
            raise ValueError(mode)
        out.append(arr)
        meta[key] = {
            "vol_pct_mantle": float(100.0 * vol[m].sum() / v_mantle),
            "mean_drho_pct": float(100.0 * np.average(arr[m], weights=vol[m])),
            "peak_drho_pct": float(100.0 * peak),
            "kappa": float(kappa),
        }
    return out[0], out[1], m_af | m_pa, meta


def _great_circle_deg(lat2, lon2, la0, lo0):
    dlat = np.deg2rad(lat2 - la0)
    dlon = np.deg2rad(((lon2 - lo0 + 180.0) % 360.0) - 180.0)
    a = np.sin(0.5 * dlat) ** 2 + np.cos(np.deg2rad(la0)) * np.cos(np.deg2rad(lat2)) * np.sin(0.5 * dlon) ** 2
    return np.rad2deg(2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0))))


def build_and_cache(force=False):
    if os.path.exists(CACHE_PATH) and not force:
        return np.load(CACHE_PATH, allow_pickle=True)

    d_s, lat_s, lon_s, v_s = _load_nc_regular("SEMUCB-WM1_dvs.nc")
    tuzo_s, jason_s, m_llsvp_s, meta_s = _build_llsvp_templates(d_s, lat_s, lon_s, v_s, mode="weighted")
    tuzo_su, jason_su, _, meta_su = _build_llsvp_templates(d_s, lat_s, lon_s, v_s, mode="uniform")

    vol_s = _voxel_volumes(d_s, lat_s, lon_s)
    v_mantle_s = vol_s[(d_s >= 60.0) & (d_s <= 2891.0)].sum()
    lat2, lon2 = np.meshgrid(lat_s, lon_s, indexing="ij")

    plume_templates = []
    all_plumes_mask = np.zeros_like(m_llsvp_s)
    plume_meta = {}
    for idx, (nm, la0, lo0) in enumerate(PRIMARY_HOTSPOTS):
        dist = _great_circle_deg(lat2, lon2, la0, lo0)
        mp = (d_s[:, None, None] >= D_PLUME_TOP_KM) & (~m_llsvp_s) & (v_s < DVS_THRESH_PCT) & (dist[None, :, :] <= PLUME_CORRIDOR_DEG)
        all_plumes_mask |= mp
        arr = np.zeros_like(v_s, dtype=np.float32)
        arr[mp] = (R_RHO_VS_THERMAL * v_s[mp] * 0.01).astype(np.float32)
        if idx < 3:
            plume_templates.append(arr)
        plume_meta[nm] = {
            "vol_pct_mantle": float(100.0 * vol_s[mp].sum() / v_mantle_s),
            "mean_drho_pct": float(100.0 * np.average(arr[mp], weights=vol_s[mp])) if mp.any() else 0.0,
            "min_drho_pct": float(100.0 * arr[mp].min()) if mp.any() else 0.0,
        }

    all13_plumes = np.zeros_like(v_s, dtype=np.float32)
    all13_plumes[all_plumes_mask] = (R_RHO_VS_THERMAL * v_s[all_plumes_mask] * 0.01).astype(np.float32)
    plume_meta["ALL_13"] = {
        "vol_pct_mantle": float(100.0 * vol_s[all_plumes_mask].sum() / v_mantle_s),
        "mean_drho_pct": float(100.0 * np.average(all13_plumes[all_plumes_mask], weights=vol_s[all_plumes_mask])),
        "min_drho_pct": float(100.0 * all13_plumes[all_plumes_mask].min()),
    }

    templates_semucb = np.stack([tuzo_s, jason_s, plume_templates[0], plume_templates[1], plume_templates[2], all13_plumes], axis=0)
    templates_semucb_unif = np.stack([tuzo_su, jason_su], axis=0)

    d_40, lat_40, lon_40, v_40 = _load_nc_regular("S40RTS_dvs.nc")
    tuzo_40, jason_40, _, meta_40 = _build_llsvp_templates(d_40, lat_40, lon_40, v_40, mode="weighted")
    tuzo_40u, jason_40u, _, meta_40u = _build_llsvp_templates(d_40, lat_40, lon_40, v_40, mode="uniform")
    templates_s40rts = np.stack([tuzo_40, jason_40, tuzo_40u, jason_40u], axis=0)

    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
    np.savez(
        CACHE_PATH,
        semucb_depth=d_s.astype(np.float32),
        semucb_lat=lat_s.astype(np.float32),
        semucb_lon=lon_s.astype(np.float32),
        semucb_templates=templates_semucb,
        semucb_llsvp_unif=templates_semucb_unif,
        s40rts_depth=d_40.astype(np.float32),
        s40rts_lat=lat_40.astype(np.float32),
        s40rts_lon=lon_40.astype(np.float32),
        s40rts_templates=templates_s40rts,
        meta_json=np.array([{"semucb": meta_s, "semucb_unif": meta_su, "plumes": plume_meta, "s40rts": meta_40, "s40rts_unif": meta_40u}], dtype=object),
    )
    print(f"Saved 3D Earth templates to {CACHE_PATH}")
    return np.load(CACHE_PATH, allow_pickle=True)


class RegularGrid3DModel:
    """Fast vectorized trilinear interpolator for regular (depth, lat, lon) 3D templates."""
    def __init__(self, depth, lat, lon, templates):
        self.depth = np.asarray(depth, dtype=np.float64)
        self.lat = np.asarray(lat, dtype=np.float64)
        self.lon = np.asarray(lon, dtype=np.float64)
        self.templates = np.asarray(templates, dtype=np.float32)  # (K, nz, nlat, nlon)
        self.nz, self.nlat, self.nlon = len(self.depth), len(self.lat), len(self.lon)
        self.d_min, self.d_max = float(self.depth[0]), float(self.depth[-1])
        self.lat0, self.dlat = float(self.lat[0]), float(self.lat[1] - self.lat[0])
        self.lon0, self.dlon = float(self.lon[0]), float(self.lon[1] - self.lon[0])
        diffs = np.diff(self.depth)
        self.uniform_depth = bool(np.allclose(diffs, diffs[0], atol=1e-4))
        self.dd = float(diffs[0]) if self.uniform_depth else 0.0

    def eval_templates(self, r_km, lat_deg, lon_deg, indices=None):
        r_arr = np.asarray(r_km, dtype=np.float64)
        la_arr = np.asarray(lat_deg, dtype=np.float64)
        lo_arr = ((np.asarray(lon_deg, dtype=np.float64) + 180.0) % 360.0) - 180.0
        dep = R_EARTH_KM - r_arr
        orig_shape = dep.shape
        dep_f = dep.ravel()
        la_f = np.clip(la_arr.ravel(), -90.0, 90.0)
        lo_f = lo_arr.ravel()

        in_range = (dep_f >= self.d_min) & (dep_f <= self.d_max)
        T = self.templates if indices is None else self.templates[list(indices)]
        K = T.shape[0]
        out = np.zeros((K, dep_f.size), dtype=np.float64)
        if not np.any(in_range):
            return out.reshape((K,) + orig_shape)

        d_v = dep_f[in_range]
        la_v = la_f[in_range]
        lo_v = lo_f[in_range]

        if self.uniform_depth:
            fz = (d_v - self.d_min) / self.dd
            iz0 = np.clip(np.floor(fz).astype(np.int32), 0, self.nz - 2)
            wz = np.clip(fz - iz0, 0.0, 1.0)
        else:
            iz1 = np.clip(np.searchsorted(self.depth, d_v, side="right"), 1, self.nz - 1)
            iz0 = iz1 - 1
            wz = (d_v - self.depth[iz0]) / (self.depth[iz1] - self.depth[iz0])
        iz1 = iz0 + 1

        fy = (la_v - self.lat0) / self.dlat
        iy0 = np.clip(np.floor(fy).astype(np.int32), 0, self.nlat - 2)
        wy = np.clip(fy - iy0, 0.0, 1.0)
        iy1 = iy0 + 1

        fx = (lo_v - self.lon0) / self.dlon
        ix0 = np.clip(np.floor(fx).astype(np.int32), 0, self.nlon - 2)
        wx = np.clip(fx - ix0, 0.0, 1.0)
        ix1 = ix0 + 1

        w000 = (1 - wz) * (1 - wy) * (1 - wx)
        w001 = (1 - wz) * (1 - wy) * wx
        w010 = (1 - wz) * wy * (1 - wx)
        w011 = (1 - wz) * wy * wx
        w100 = wz * (1 - wy) * (1 - wx)
        w101 = wz * (1 - wy) * wx
        w110 = wz * wy * (1 - wx)
        w111 = wz * wy * wx

        for k in range(K):
            Tk = T[k]
            out[k, in_range] = (
                w000 * Tk[iz0, iy0, ix0]
                + w001 * Tk[iz0, iy0, ix1]
                + w010 * Tk[iz0, iy1, ix0]
                + w011 * Tk[iz0, iy1, ix1]
                + w100 * Tk[iz1, iy0, ix0]
                + w101 * Tk[iz1, iy0, ix1]
                + w110 * Tk[iz1, iy1, ix0]
                + w111 * Tk[iz1, iy1, ix1]
            )
        return out.reshape((K,) + orig_shape)


def load_semucb_model():
    z = build_and_cache(force=False)
    return RegularGrid3DModel(z["semucb_depth"], z["semucb_lat"], z["semucb_lon"], z["semucb_templates"])


def load_semucb_uniform_llsvp():
    z = build_and_cache(force=False)
    return RegularGrid3DModel(z["semucb_depth"], z["semucb_lat"], z["semucb_lon"], z["semucb_llsvp_unif"])


def load_s40rts_model():
    z = build_and_cache(force=False)
    return RegularGrid3DModel(z["s40rts_depth"], z["s40rts_lat"], z["s40rts_lon"], z["s40rts_templates"])


if __name__ == "__main__":
    import json
    z = build_and_cache(force=True)
    meta = z["meta_json"][0]
    print(json.dumps(meta, indent=2))
