"""Keep each site's quantities together when changing the presentation order."""
import json
from pathlib import Path


FROZEN = Path(__file__).resolve().parent / "frozen"


def _permutation(coords, order):
    positions = {tuple(site): i for i, site in enumerate(coords)}
    if len(positions) != len(coords):
        raise ValueError("Repeated coordinate in site allocation")
    target = sorted(positions) if order is None else list(map(tuple, order))
    if len(target) != len(positions) or set(target) != positions.keys():
        raise ValueError(f"Different station support: {coords} vs {order}")
    return [positions[site] for site in target]


def ordered_layout(row, order=None):
    """Sort for comparison, or align to a specified sequence of coordinates."""
    if "pair_xy" in row and "pair" in row:
        first, second = _permutation(row["pair_xy"], order)
        if first == 0:
            return row
        pair = dict(row["pair"])
        pair["x"] = 1. - pair["x"]
        for name in ("p50", "p90"):
            if name in pair:
                pair[name] = dict(pair[name], x=1. - pair[name]["x"])
        return dict(row, pair_xy=[row["pair_xy"][first], row["pair_xy"][second]], pair=pair)
    if {"sites", "Gt", "x"} <= row.keys():
        first, second = _permutation(row["sites"], order)
        if first:
            return dict(row, sites=[row["sites"][first], row["sites"][second]], x=1. - row["x"])
        return row
    if "sites" in row and ("weights" in row or "w" in row):
        keys = ("sites", "weights", "w", "depths_m", "scores_Gt")
    elif "support" in row and isinstance(row.get("weight"), list):
        # A scalar dual weight is not a per-site allocation.
        keys = ("support", "weight")
    else:
        return row
    indices = _permutation(row[keys[0]], order)
    result = dict(row)
    for key in keys:
        if key in row:
            if len(row[key]) != len(indices):
                raise ValueError(f"Wrong number of entries in {key}")
            result[key] = [row[key][i] for i in indices]
    return result


def align_design(result, reference):
    """Use only the reference coordinates, never its fitted values or weights."""
    if result["single_xy"] != reference["single_xy"]:
        raise ValueError("Different single site")
    pair = ordered_layout(result, reference["pair_xy"])
    network = ordered_layout(result["network"], reference["network"]["sites"])
    return dict(pair, network=network)


def read_nominal(folder):
    # The binned rate axes, random draws and reported first-site shares have
    # a fixed convention. Align the solver output before any such operation.
    solved = json.loads((folder / "sem.json").read_text())
    reference = json.loads((FROZEN / "sem.json").read_text())
    return align_design(solved, reference)
