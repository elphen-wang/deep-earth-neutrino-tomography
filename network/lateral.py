"""Subtract the area mean from each province at each depth before propagation."""
import hashlib
from pathlib import Path
import time
import numpy as np


def check_centered_metadata(folder, data):
    """Check both required archive files before fitting or reading any batches."""
    config, control = folder / "config.json", folder / "control.npz"
    missing = [path.name for path in (config, control) if not path.is_file()]
    if missing:
        raise ValueError(f"--centered-batches {folder}: missing {', '.join(missing)}")
    token = str(data["token"])
    if hashlib.sha256(config.read_bytes()).hexdigest() != token:
        raise ValueError(f"{config} does not match archived centered rate tokens")
    with np.load(control) as ctl:
        missing = sorted({"token", "means", "coords"} - set(ctl.files))
        if missing:
            raise ValueError(f"{control}: missing {', '.join(missing)}")
        if str(ctl["token"]) != token:
            raise ValueError(f"{control} token does not match {config}")
        np.testing.assert_array_equal(ctl["means"], data["means"], err_msg=str(control))
        np.testing.assert_array_equal(ctl["coords"], data["controls"], err_msg=str(control))


def province_means(tmpl):
    lat, lon = (tmpl['semucb_'+key].astype(float) for key in ('lat','lon'))
    assert np.isclose(lon[-1]-lon[0],360.) and np.allclose(np.diff(lon),1.)
    assert np.allclose(np.diff(lat),1.)
    a = np.cos(np.deg2rad(lat))[:,None]*np.ones_like(lon)
    a[:,[0,-1]] *= .5
    a /= a.sum()
    t = tmpl['semucb_templates'][:2]
    np.testing.assert_array_equal(t[...,0], t[...,-1])
    mean = np.einsum('kzij,ij->kz', t,a)
    np.testing.assert_allclose(np.einsum('kzij,ij->kz', t-mean[:,:,None,None],a),0.,atol=2.e-14)
    return mean


def save_scan(dest, token, means, base, propagate):
    from design import sites, D
    with np.load(D/'frozen/control.npz') as z:
        np.testing.assert_allclose(base,z['base'],atol=1e-10,rtol=1e-11)
        coords = z['coords']
    np.savez(dest/'control.npz',base=base,means=means,coords=coords,rates=propagate(coords),token=token)
    start = time.monotonic()
    for i in range(0,len(sites),80):
        out = dest/f'batch_{i:05d}.npz'
        xy = sites[i:i+80]
        if out.exists():
            with np.load(out) as z:
                np.testing.assert_array_equal(z['coords'],xy)
                assert str(z['token'])==token and np.isfinite(z['rates']).all()
            continue
        rates = propagate(xy)
        assert np.isfinite(rates).all() and rates.shape==(len(xy),2,len(base))
        tmp = out.with_suffix('.part.npz')
        np.savez(tmp, coords=xy, rates=rates, token=token)
        tmp.replace(out)
        print('lateral',i+len(xy),round(time.monotonic()-start,1),flush=True)
    print('COMPLETE',flush=True)
