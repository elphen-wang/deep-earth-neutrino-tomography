"""From project root run OPENBLAS_NUM_THREADS=1 python src/check_response.py
Repeat with --cid after completion to add high-resolution charge identification.
"""

import json
import sys

cid = "--cid" in sys.argv
import numpy as np
import cupy as cp
from scipy.stats import qmc
import facilities as vc
from exact_propagator_gpu import build_prem_tables_ncz, eval_batch_ncz_gpu

sites = [(9, 52), (-28, 61), (-58, -171), (-13, -150)]
out = vc.ROOT / "results"
prem = dict(np.load(vc.ROOT / "data/prem_paths_split_16.npz"))
cz, weights = prem["CZ_SUB"], prem["CZ_W"]
np.testing.assert_allclose(weights.sum(1), 1)
cp.get_default_memory_pool().set_limit(size=4 * 1024**3)
t = np.load(out / "earth_model_3d_templates.npz")
a = t["semucb_templates"][:5]
assert vc.em3d.LLSVP_MEAN_DRHO == 0.005
both = a[:2].sum(axis=0, keepdims=True)
grid = vc.geo.ExactGPUGrid(
    t["semucb_depth"], t["semucb_lat"], t["semucb_lon"], np.concatenate((a, 4 * a[:2], both, 4 * both))
)
flux = vc.scan.load_flux("KM3NeT-ORCA")


def angular(sigma):
    # Same Rayleigh deflections as migZ_uniform, with independent low-discrepancy sampling.
    uniform = vc.migZ_uniform(sigma)
    u, v = qmc.Sobol(2, scramble=True, seed=20260904).random_base2(17).T
    psi = np.deg2rad(sigma) * np.sqrt(-2 * np.log1p(-u))
    x, y = np.cos(psi), np.sin(psi) * np.cos(2 * np.pi * v)
    direct = np.zeros((10, 10, 16))
    for idx, c in np.ndenumerate(cz):
        z = c * x + np.sqrt(1 - c * c) * y
        direct[:, idx[0], idx[1]] = np.histogram(z, vc.CZ_EDGE)[0][::-1] / len(u)
    if sigma == 0:
        assert np.all(direct == uniform[:, :, None])
    return {"uniform": np.broadcast_to(uniform[:, :, None], direct.shape), "node": direct}


def slice_rates(E, dE):
    vc.rega.E_AN = E
    hr, hi, tables = build_prem_tables_ncz(prem, 16)
    # Preserve the parent quadrature weight in dP and apply it explicitly in P0.
    p0 = np.zeros((10, 16, 30, 2, 2, 2))
    dp = np.empty((len(sites), grid.K, 10, 16, 12, 30, 2, 2, 2))
    for j in range(16):
        tabs = {(i, 0): tables[i, j] for i in range(10)}
        for i in range(10):
            prob = tabs[i, 0]["P0_sub"].get().transpose(2, 0, 1).reshape(30, 2, 2, 2)
            p0[i, j] = weights[i, j] * prob
        sub = {"CZ_SUB": cz[:, j : j + 1], "CZ_W": weights[:, j : j + 1]}
        dp[:, :, :, j] = eval_batch_ncz_gpu(*zip(*sites), sub, 1, hr, hi, tabs, grid).get()
    phi = vc.interp_flux_180(flux, E)
    k = vc.MT * (0.85 if cid else 0.8) * vc.NA_PER_G * vc.SEC_PER_YR * vc.dOMEGA * dE
    channels = 4 if cid else 2
    base = np.zeros((10, 16, 30, channels))
    signal = np.zeros(dp.shape[:-3] + (channels,))
    for col, alpha, nb in vc.COL_AB:
        w = phi[:, :, col] * k * vc.xcc_linear(E, bool(nb))
        select = slice(2 * nb, 2 * nb + 2) if cid else slice(None)
        base[..., select] += w[:, None, :, None] * p0[..., nb, alpha, :]
        signal[..., select] += w[:, None, None, :, None] * dp[..., nb, alpha, :]
    m = vc.migE_exact(0.10 if cid else 0.12, E, 1.0)
    return np.einsum("re,ijeb->ijrb", m, base, optimize=True), np.einsum(
        "re,skijpeb->skijprb", m, signal, optimize=True
    )


def score(base, signal, M):
    b = np.tensordot(M, base, axes=([1, 2], [0, 1]))
    d = np.tensordot(M, signal, axes=([1, 2], [2, 3])).transpose(1, 2, 0, 3, 4, 5)
    inv = np.divide(1.0, b, out=np.zeros_like(b), where=b > 1e-30)
    scores = {}
    for site, ds in zip(sites, d):
        D = (ds * np.sqrt(inv[:, None])).reshape(grid.K, -1)
        F = D @ D.T
        r = {"events": float(12 * b.sum()), "jason_single": float(F[1, 1])}
        for label, idx, joint in [("0.5", [0, 1, 2, 3, 4], 7), ("2", [5, 6, 2, 3, 4], 8)]:
            f = F[np.ix_(idx, idx)]
            g = F[np.ix_([joint, 2, 3, 4], [joint, 2, 3, 4])]
            r[label] = dict(
                profiled=vc.scan.group_from_F(f, [0, 1], 5),
                unprofiled=float(f[:2, :2].sum()),
                simultaneous_profiled=vc.scan.group_from_F(g, [0], 4),
                simultaneous_unprofiled=float(g[0, 0]),
            )
        r["ratio_to_16x"] = {k: r["2"][k] / (16 * r["0.5"][k]) for k in r["2"]}
        scores[f"{site[0]},{site[1]}"] = r
    return scores


result = {
    "setup": "SEMUCB weighted 16x16, midlatitude ORCA flux, NextGen 1 Mt, 80%, 1 GeV, 12%, e+mu, linear CC. Zenith PSF only. Fisher per Mt yr with three free plume amplitudes. Density keys give volume mean excess in percent. Simultaneous propagates both provinces together.",
    "peak_density_pct_at_2": float(400 * a[:2].max()),
}
if cid:
    result["setup"] = (
        "SEMUCB weighted 16x16, ORCA flux, 1 Mt, 85%, 1 GeV, 10%, full charge ID, linear CC. Same Fisher definitions as NextGen."
    )
for n in (6,) if cid else (6, 3, 12):
    edges = np.geomspace(0.3, 100.0, 30 * n + 1)
    for j in range(n):
        b, d = slice_rates(np.sqrt(edges[:-1] * edges[1:])[j::n], np.diff(edges)[j::n])
        if j == 0:
            base, signal = b, d
        else:
            base += b
            signal += d
    result[n] = {}
    for sigma in [2, 1, 0] if cid else [5, 0, 1, 2, 7.5, 15] if n == 6 else [5]:
        row = {key: score(base, signal, M) for key, M in angular(sigma).items()}
        result[n][sigma] = row
        print(
            n,
            sigma,
            [(k, [f"{r['0.5']['profiled']:.7g}" for r in scores.values()]) for k, scores in row.items()],
            flush=True,
        )
        if n == 6 and sigma == (2 if cid else 5):
            report = json.loads((out / "semucb_roadmap_results.json").read_text())
            ref = (
                report["archetypes"]["HighRes_CID_at_OptSite"]["dchi2_Mt_yr"]["llsvp_group"]
                if cid
                else report["bathymetry_constraint"]["deployable_semucb_dchi2"]
            )
            result["reference"] = ref
            np.testing.assert_allclose(row["uniform"]["9,52"]["0.5"]["profiled"], ref, rtol=1e-6, atol=0)
        output = out / "response_checks.json"
        if cid and "--stdout" in sys.argv:
            print(json.dumps(result, allow_nan=False))
            continue
        if cid:
            full = json.loads(output.read_text())
            full["high_resolution_cid"] = result
        else:
            full = result
        output.write_text(json.dumps(full, indent=2, allow_nan=False) + "\n")
