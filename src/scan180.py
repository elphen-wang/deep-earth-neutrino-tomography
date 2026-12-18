"""Full grid with energy integration, resumable by longitude blocks."""

from __future__ import annotations
import argparse, time
from concurrent.futures import ThreadPoolExecutor
import queue
from pathlib import Path
import numpy as np
import cupy as cp

ROOT = Path(__file__).resolve().parents[1]
import response as scan
import facilities as vc8

em3d = scan.em3d
geo = scan.geo
rega = scan.rega

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--check", action="store_true", help="Stop after the two-site CPU/GPU comparison")
args = parser.parse_args()
t0 = time.time()
E_EDGE = vc8.E_EDGE
MT = vc8.MT
NA_PER_G = vc8.NA_PER_G
SEC_PER_YR = vc8.SEC_PER_YR
dOMEGA = vc8.dOMEGA
COL_AB = vc8.COL_AB

# Load fixed 16-pt CMB-split cache, templates, ETOPO1
prem16 = np.load(ROOT / "data/prem_paths_split_16.npz")
CZ_W16 = prem16["CZ_W"].reshape(10, 16)
tmpl = em3d.build_and_cache(force=False)
grid_sem = geo.ExactGPUGrid(
    tmpl["semucb_depth"], tmpl["semucb_lat"], tmpl["semucb_lon"], tmpl["semucb_templates"]
)
grid_s40 = geo.ExactGPUGrid(
    tmpl["s40rts_depth"], tmpl["s40rts_lat"], tmpl["s40rts_lon"], tmpl["s40rts_templates"][:2]
)

e_npz = np.load(ROOT / "data/etopo1_1deg.npz")
lat_g, lon_g, elev = e_npz["lat_grid"], e_npz["lon_grid"], e_npz["elevation_m"]

# Build 6 sub-energies per bin (180 total)
n_sub = 6
sub_E = np.zeros((n_sub, 30))
sub_dE = np.zeros((n_sub, 30))
for i in range(30):
    se = np.geomspace(E_EDGE[i], E_EDGE[i + 1], n_sub + 1)
    sub_E[:, i] = np.sqrt(se[:-1] * se[1:])
    sub_dE[:, i] = se[1:] - se[:-1]
E_flat = sub_E.T.reshape(-1)
dE_flat = sub_dE.T.reshape(-1)

flux_mid = vc8.interp_flux_180(scan.load_flux("KM3NeT-ORCA"), E_flat)


cache = ROOT / "results/scan180"
cache.mkdir(exist_ok=True)
assert np.array_equal(lat_g, np.arange(-90, 91)) and np.array_equal(lon_g, np.arange(-180, 180))
np.testing.assert_allclose(CZ_W16.sum(1), 1)
P0_180 = np.zeros((2, 10, 180, 2, 2))
gpu = []
cpu = []
for s, Es in enumerate(sub_E):
    rega.E_AN = Es
    h = rega.build_prem_tables_ncz(prem16, 16)
    gpu.append(h)
    cpu.append(rega.build_cpu_tables(*h))
    for iz in range(10):
        for ic, w in enumerate(CZ_W16[iz] / CZ_W16[iz].sum()):
            P0_180[:, iz, s::6] += w * cpu[-1][2][iz, ic]["P0_sub"].reshape(2, 30, 2, 2)
assert np.all((P0_180 >= 0) & (P0_180 <= 1.0000001))
gpu_grids = [grid_sem, grid_s40]
cpu_grids = [
    rega.ExactCPUGrid(tmpl[m + "_depth"], tmpl[m + "_lat"], tmpl[m + "_lon"], tmpl[m + "_templates"][:k])
    for m, k in [("semucb", 6), ("s40rts", 2)]
]
Z = vc8.migZ_uniform(5.0)
M = vc8.migE_exact(0.12, E_flat, 1.0)
W = np.zeros((10, 180, 2, 2))
for col, a, n in COL_AB:
    W[:, :, n, a] = (
        MT
        * 0.8
        * NA_PER_G
        * SEC_PER_YR
        * dOMEGA
        * dE_flat
        * flux_mid[:, :, col]
        * vc8.xcc_linear(E_flat, bool(n))
    )
N = np.einsum("rz,zena,nzeab,qe->brq", Z, W, P0_180, M, optimize=True)
inv = np.divide(1.0, N, out=np.zeros_like(N), where=N > 1e-30)


def block(la, lo, device):
    out = []
    for grid in gpu_grids if device else cpu_grids:
        R = np.zeros((len(la), grid.K, 10, 12, 180, 2))
        for s, h in enumerate(gpu if device else cpu):
            fun = rega.eval_batch_ncz_gpu if device else rega.eval_batch_ncz_cpu
            dp = fun(la, lo, prem16, 16, *h, grid, ie_start=0)
            if device:
                dp = cp.asnumpy(dp)
            R[:, :, :, :, s::6] = np.einsum("mkzpenab,zena->mkzpeb", dp, W[:, s::6])
        D = np.einsum("mkzpeb,qe,rz->mkbrpq", R, M, Z, optimize=True)
        F = np.einsum("mibrpq,mjbrpq,brq->mij", D, D, inv, optimize=True)
        out.extend([F[:, 0, 0], F[:, 1, 1], F[:, :2, :2].sum((1, 2))])
        if grid.K == 6:
            for indices in ([0, 1], [2, 3, 4]):
                out.append([scan.group_from_F(f[:5, :5], indices, 5) for f in F])
            out.append(F[:, 5, 5])
    return np.array(out).T


keys = [
    "grid_tuzo",
    "grid_jason",
    "grid_llsvp_2d",
    "grid_llsvp",
    "grid_plume",
    "grid_all13",
    "s40_tuzo",
    "s40_jason",
    "s40_llsvp",
]
la = np.repeat(lat_g, len(lon_g))
lo = np.tile(lon_g, len(lat_g))
a = block([9.0, -28.0], [52.0, 61.0], True)
print("GPU check", a, flush=True)
b = block([9.0, -28.0], [52.0, 61.0], False)
print("CPU check", b, flush=True)
np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-14)
np.testing.assert_allclose(a[0, 3], 6.2796e-5, rtol=0.0001)
if args.check:
    raise SystemExit(0)

jobs = queue.Queue()
batch = 90
for i in range(0, len(la), batch):
    if not (cache / f"{i}.npy").exists():
        jobs.put(i)


def worker(device):
    while True:
        try:
            i = jobs.get_nowait()
        except queue.Empty:
            return
        v = block(la[i : i + batch], lo[i : i + batch], device)
        assert np.isfinite(v).all() and (v >= 0).all() and (v[:, 3] > 0).all()
        tmp = cache / f"{i}.part.npy"
        np.save(tmp, v)
        tmp.replace(cache / f"{i}.npy")
        print(
            "gpu" if device else "cpu",
            i,
            "remaining batches",
            jobs.qsize(),
            round(time.time() - t0),
            flush=True,
        )


with ThreadPoolExecutor(2) as pool:
    list(pool.map(worker, [True, False]))
allv = np.vstack([np.load(cache / f"{i}.npy") for i in range(0, len(la), batch)])
assert allv.shape == (65160, len(keys))
assert np.isfinite(allv).all() and (allv >= 0).all() and (allv[:, 3] > 0).all()
grids = {key: v.reshape(elev.shape) for key, v in zip(keys, allv.T)}
np.savez_compressed(ROOT / "results/semucb_global_grids.npz", lat_grid=lat_g, lon_grid=lon_g, **grids)
