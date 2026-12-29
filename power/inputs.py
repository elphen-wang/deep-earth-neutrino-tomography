"""Collect two archived station rate blocks and check the ancillary Earth model scales.
Run from the project root. Output directory must be separate from the frozen data.
"""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np

D = Path(__file__).resolve().parents[1]
C = D / "network/frozen"


def extract_batches(source, dest):
    grid = np.load(C/"grid.npz")
    coords = json.loads((C/"sem.json").read_text())["pair_xy"]
    digests = {row.split()[1]:row.split()[0] for row in (C/"batches.sha256").read_text().splitlines()}
    rates = []
    for xy in coords:
        i = grid["coords"].tolist().index(xy)
        path = source / f"batch_{i//80*80:05d}.npz"
        with path.open("rb") as f:
            assert hashlib.file_digest(f,"sha256").hexdigest() == digests[path.name]
        with np.load(path) as batch:
            np.testing.assert_array_equal(batch["coords"][i%80], xy)
            rates.append(batch["rates"][i%80])
    base = np.load(C/"control.npz")["base"]
    np.savez_compressed(dest/"pair_rates.npz", coords=coords, rates=rates, base=base)


def geophysics(dest):
    from scipy.interpolate import RegularGridInterpolator
    src = np.load("outputs/earth_model_3d_templates.npz")
    depth, lat, lon = [src["semucb_"+k].astype(float) for k in ("depth","lat","lon")]
    fields = src["semucb_templates"][:5]
    radii, rho, ye = np.loadtxt("OscProb/PremTables/prem_425layers.txt").T[:3]
    shell = np.r_[0.,radii[:-1]]
    assert shell[-1] == 6371.
    mass = 4*np.pi/3*(rho[:-1]@np.diff(shell**3))
    inertia = 8*np.pi/15*(rho[:-1]@np.diff(shell**5))
    r, w = 6371.-depth, np.cos(np.radians(lat))
    weight = r**2 * np.gradient(depth) * np.radians(1.)**2 * rho[radii.searchsorted(r)]
    out = {}
    np.testing.assert_array_equal(fields[:,:,:,0], fields[:,:,:,-1])
    a = fields[:,:,:,:-1].sum(axis=-1,dtype=float)
    out["mass_pct"] = (100*((a@w)@weight)/mass).tolist()
    out["inertia_pct"] = (100*((a@(w**3))@(weight*r*r))/inertia).tolist()
    out["peak_H_pct"] = float(100*fields[2].min())
    out["chords"] = {}
    ext = json.loads((D/"outputs/semucb_8fac_results.json").read_text())["global_ray_extrema"]
    for key,k in (("tuzo",0),("afar",4)):
        ref = ext["semucb_"+key]["max_dphi"]
        lat0, lon0, az = np.radians([ref[q] for q in ("turning_lat","turning_lon","az_deg")])
        up = [np.cos(lat0)*np.cos(lon0),np.cos(lat0)*np.sin(lon0),np.sin(lat0)]
        east = np.array([-np.sin(lon0),np.cos(lon0),0.])
        tangent = np.cos(az)*np.cross(up,east)+np.sin(az)*east
        b = ref["b_km"]
        edges = np.linspace(-np.sqrt(6386**2-b*b), np.sqrt(6368**2-b*b), 20001)
        p = b*np.array(up) + .5*(edges[1:]+edges[:-1])[:,None]*tangent
        R = np.linalg.norm(p,axis=1)
        f = RegularGridInterpolator((depth,lat,lon), fields[k],bounds_error=False,fill_value=0.)
        delta = f((6371.-R,np.degrees(np.arcsin(p[:,2]/R)),np.degrees(np.arctan2(p[:,1],p[:,0]))))
        ix = radii.searchsorted(R)
        col = rho[ix]*np.diff(edges)
        values = dict(dtau_tau=delta@col/col.sum(),dphi_rad=3.86793e-4*((col*ye[ix])@delta),
                      L_anom_km=np.diff(edges)[abs(delta)>1e-6].sum())
        for name,val in values.items():
            np.testing.assert_allclose(val,ref[name],rtol=2e-9)
        out["chords"][key] = {**ref, **values}
    (dest/"earth.json").write_text(json.dumps(out,indent=2)+"\n")


if __name__ == "__main__":
    dest = Path(sys.argv[2])
    if sys.argv[1]!='--earth':
        extract_batches(Path(sys.argv[1]),dest)
    geophysics(dest)
