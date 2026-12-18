"""Validate the input manifest and detector-relative PREM chord geometry."""

import hashlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
R_DET = 6368.0
R_ATM = 6386.0


def check_paths(n, prem):
    with np.load(DATA / f"prem_paths_split_{n}.npz") as paths:
        cz = paths["CZ_SUB"].reshape(10 * n, 1)
        np.testing.assert_allclose(paths["CZ_W"].sum(axis=1), 1.0, atol=1e-12, rtol=0)
        lengths = paths["L"]
        mask = np.arange(lengths.shape[1]) < paths["nseg"][:, None]
        np.testing.assert_array_equal(lengths > 0.0, mask)
        distance = np.sqrt(R_ATM**2 - R_DET**2 * (1 - cz**2)) - R_DET * cz
        np.testing.assert_allclose(lengths.sum(axis=1, keepdims=True), distance, rtol=0, atol=1e-7)
        mid = paths["s_mid"]
        expected = lengths.cumsum(axis=1) - distance - 0.5 * lengths
        np.testing.assert_allclose(mid[mask], expected[mask], rtol=0, atol=1e-7)
        radii = np.sqrt(R_DET**2 + mid**2 - 2 * R_DET * mid * cz)
        layer = np.searchsorted(prem[:, 0], radii[mask])
        for key, col in [("rho", 1), ("zoa", 2)]:
            np.testing.assert_allclose(paths[key][mask], prem[layer, col], rtol=1e-7, atol=0)
        print(f"{n} nodes per zenith bin, {len(cz)} chords, {mask.sum()} segments verified")


if __name__ == "__main__":
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        # The release manifest also records products that may be regenerated or absent.
        if not name.startswith("data/"):
            continue
        with (ROOT / name).open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != digest:
                raise ValueError(f"SHA-256 mismatch for {name}")
    prem = np.loadtxt(DATA / "prem_425layers.txt")
    for order in (16, 32):
        check_paths(order, prem)
