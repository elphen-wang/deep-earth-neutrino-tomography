"""Mixing matrix and sampling coordinates."""

import math
import numpy as np

E_AN = np.logspace(np.log10(0.3), np.log10(100.0), 30)
PH_AN = np.arange(15.0, 360.0, 30.0)


def build_pmns(th12: float, th13: float, th23: float, dcp: float) -> np.ndarray:
    """Standard PDG 3-flavor PMNS unitary mixing matrix."""
    c12, s12 = math.cos(th12), math.sin(th12)
    c13, s13 = math.cos(th13), math.sin(th13)
    c23, s23 = math.cos(th23), math.sin(th23)
    ed = np.exp(-1j * dcp)
    R23 = np.array([[1.0, 0.0, 0.0], [0.0, c23, s23], [0.0, -s23, c23]], dtype=np.complex128)
    R13 = np.array(
        [[c13, 0.0, s13 * ed], [0.0, 1.0, 0.0], [-s13 * np.conj(ed), 0.0, c13]], dtype=np.complex128
    )
    R12 = np.array([[c12, s12, 0.0], [-s12, c12, 0.0], [0.0, 0.0, 1.0]], dtype=np.complex128)
    return R23 @ R13 @ R12
