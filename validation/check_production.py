"""Run in a prepared project root. Exercise production imports and bad inputs."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np

sys.path.insert(0, str(Path('scripts').resolve()))
import check_cc
import facilities as f

assert check_cc.profile_poisson_lr is f.profile_poisson_lr


def dev(data, prediction):
    return f.profile_poisson_lr([np.array([prediction, 1.])],
                                [np.array([[data-prediction, 0.]])], [0], np.ones(1))


assert dev(0., 1.) == 2 and dev(0., 0.) == 0
np.testing.assert_allclose(dev(1., 1.e-40), 2*(1.e-40-1-np.log(1.e-40)))
for data, pred in ((1., 0.), (-1., 1.), (1., -1.)):
    with np.testing.assert_raises(ValueError):
        dev(data, pred)
for energy in ([0.29], [101.], [], [[1.]]):
    with np.testing.assert_raises(ValueError):
        f.interp_flux_180(np.ones((10, 12, 30, 4)),energy)
for bad in (-1., 0., np.inf, np.nan):
    flux = np.ones((10, 12, 30, 4))
    flux[0, :, 0, 0] = bad
    with np.testing.assert_raises(ValueError):
        f.interp_flux_180(flux, np.array([2.]))
name = 'KM3NeT-ORCA'
folder = Path('input_data/daemonflux') / name
lines = next(folder.glob('*.d')).read_text().splitlines()
with TemporaryDirectory() as tmp, patch.object(f.scan, 'ROOT', Path(tmp)):
    directory = Path(tmp) / folder
    directory.mkdir(parents=True)
    file = directory / 'test.d'
    file.write_text('\n'.join(lines))
    f.scan.load_flux(name)
    for bad in ('-1', '0', 'nan'):
        broken = lines.copy()
        row = lines[2].split()
        row[1] = bad
        broken[2] = ' '.join(row)
        file.write_text('\n'.join(broken))
        with np.testing.assert_raises(ValueError):
            f.scan.load_flux(name)
    file.write_text('\n'.join(lines[:lines.index(next(s for s in lines if s.startswith('average') and s != lines[0]))]))
    with np.testing.assert_raises(ValueError):
        f.scan.load_flux(name)
print('PASS shared Poisson implementation, rate domain and raw/interpolated flux guards')
