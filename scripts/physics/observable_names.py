"""Physical labels for keyed tables, including the immutable numerical inputs."""


def ordering_cases(report):
    rows = report["suite2_ordering_and_cid"]
    names = {
        "PDG2016_NO": "reference_NO",
        "PDG2016_IO": "reference_IO",
        "PDG2024_NO": "hybrid_NO",
        "PDG2024_IO_dm31_only": "hybrid_IO_dm31_only",
        "PDG2024_IO": "hybrid_IO",
    }
    if rows.keys() == names.keys():
        return {name: rows[field] for field, name in names.items()}
    if rows.keys() != set(names.values()):
        raise ValueError("Unknown ordering and CID table fields")
    return rows


def steep_bin_fraction(design):
    """Fraction in reconstructed bins with cos(theta_z) < -0.8, including mantle paths."""
    bins = design["z_bands_llsvp"]
    if bins.keys() == {"mantle_only", "core_crossing"}:
        steep = bins["core_crossing"]
    elif bins.keys() == {"cosz_ge_minus_0p8", "cosz_lt_minus_0p8"}:
        steep = bins["cosz_lt_minus_0p8"]
    else:
        raise ValueError("Unknown zenith bin fields")
    return steep / sum(bins.values())
