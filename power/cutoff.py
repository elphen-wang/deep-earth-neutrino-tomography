"""Repeat direct propagation with the outer activity threshold relaxed."""
from pathlib import Path
import sys
import numpy as np

root = Path(__file__).resolve().parents[1] / "network"
sys.path[:0] = [str(root), str(root.parent / "scripts/physics")]
from control import fold, integrate, response

if __name__ == "__main__":
    old = np.load(root / "comparison/step20.npz")
    coords = old["coords"]
    data, ref, cz = integrate(coords, ds=20, cutoff=1e-10)
    F, base, rates = fold(data, ref, response(cz))
    np.testing.assert_allclose(base, old["base"], atol=1e-14, rtol=1e-10)
    np.savez_compressed(sys.argv[1], F=F, coords=coords, base=base, rates=rates)
