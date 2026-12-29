"""From the project root, compare shared reader and reject malformed grids."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path("scripts").resolve()))
import detector as scan
import facilities
from flux_inputs import read_flux

rows = Path("GPU_INPUTS.sha256").read_text().splitlines()
files = [Path(r[66:]) for r in rows if "/daemonflux/" in r]
assert len(files) == 8
for table in files:
    name = table.parent.name
    t=scan.load_flux(name)
    np.testing.assert_array_equal(t, read_flux(Path.cwd(),name,scan.E_AN))
    t[0,1,0,0]+=1
    with np.testing.assert_raises(ValueError):
        facilities.interp_flux_180(t, [1.])
original = table.read_text()
lines = original.splitlines()
with TemporaryDirectory() as tmp:
    target = Path(tmp)/table
    target.parent.mkdir(parents=True)
    for changed in (
        original.replace("0 --   30]", "1 --   30]"),
        original.replace("NuMu ", "NuE "),
        original.replace(lines[0], lines[0] + "\n" + lines[0], 1),
        original.replace(lines[2], lines[3], 1),
        original + "\nmalformed\n",
    ):
        assert changed != original
        target.write_text(changed)
        with np.testing.assert_raises(ValueError):
            read_flux(tmp, name, scan.E_AN)
    target.write_text(original)
    for bad in ([np.nan], [0.], [1e20]):
        with np.testing.assert_raises(ValueError):
            read_flux(tmp, name, bad)
print("PASS shared reader, eight flux tables, malformed grids, columns, energies and rows")
