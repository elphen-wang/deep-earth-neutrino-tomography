# Deep-Earth Neutrino Tomography of Mantle Provinces and Plumes

Standalone analysis and verification framework for:

> J. Wang, *Limits on Resolving Mantle Provinces and Plumes with Atmospheric Neutrinos* (2026).

This repository contains the self-contained numerical pipeline, frozen derived grids, global network optimality certificates, statistical power diagnostics, and unit tests underlying the Letter and its Supplemental Material. (A Chinese version of the technical notes is also available in [README_zh.md](README_zh.md).)

## Quick Start (Replay from Frozen Derived Data)

Requirements: Python 3.11+ with `numpy` and `scipy` (verified with Python 3.12.13, NumPy 2.4.6, SciPy 1.18.0). Keep Python assertions enabled (do not pass `-O`).

```sh
python3 -B run.py
python3 -B -m unittest discover -s validation -p 'test_*.py'
```

`python3 -B run.py` performs the following end-to-end checks in an isolated temporary directory without modifying the repository:

1. Verifies fixed reference inputs and baseline designs against `BASELINE.sha256`, the full package manifest `SHA256SUMS`, and the code manifest `program.sha256`.
2. Reconstructs the baseline and constrained observatory network designs (`network/design.py`, `network/constraints.py`), certifies global optimality and runner-up exclusions (`network/verify.py`, `network/runner_up.py`), computes simultaneous multi-site discovery power (`network/power_layout.py`, `power/`), and reproduces the depth-centered lateral-contrast network (`network/lateral.py`).
3. Cross-checks nonlinear refit trajectories, cross-section and oscillation parameter variations, low-energy threshold integrals, and numerical convergence tables.

Floating-point comparisons use `rtol = 1e-7`, `atol = 1e-8`, with a 1e-6 Gt mass-resolution margin for runner-up pair exclusion. When run standalone outside the full manuscript build tree, manuscript text/PDF checks are explicitly skipped and reported as such.

The `unittest` suite (`validation/test_replay.py`) verifies coordinate-permutation invariance of optimal layouts, intentional mismatch rejection, nonlinear endpoint perturbations, and missing-artifact guards entirely in memory/temporary directories without requiring a GPU or external batch archives.

## Replaying Archived Rate Batches

Full per-site 12-sector rate batches (239 files from `batch_00000.npz` to `batch_19040.npz`, stride 80, covering 19,105 ocean grid points) can be verified when supplied locally:

```sh
python3 -B run.py --batches /data/nominal
python3 -B run.py --batches /data/nominal --centered-batches /data/centered
```

| Flag | Required files in archive directory | Verification performed |
|---|---|---|
| `--batches` | Nominal rate batches (optional `config.json`) | Verifies `config.json` SHA-256 if supplied; validates every batch checksum, embedded token, coordinates, 7-template rates, and Fisher matrices against bundled reference controls. |
| `--centered-batches` | Depth-centered batches, `config.json`, and `control.npz` (requires `--batches`) | Checks metadata hashes, control coordinates, and depth-mean subtraction; re-sums centered province rates and plume rates across all 19,105 records. |

Flattened ray-resolved 12-sector rate arrays follow `(zenith, azimuth, energy, final_state)` axis order (last axis fastest).

## Full GPU Propagation, Source Checks, and Figure Regeneration

Full first-principles propagation requires NVIDIA CUDA and `cupy` (verified with CuPy 14.1.1). Figure regeneration additionally requires `matplotlib`, seismic tomography inputs (SEMUCB-WM1 and S40RTS), and Natural Earth coastlines. Place third-party external inputs under `/data/inputs` matching the relative paths and digests in `GPU_INPUTS.sha256` (and `SOURCES.sha256` for raw source verification); the ETOPO1 bathymetry grid (`input_data/etopo1_1deg.npz`) is bundled.

```sh
python3 -B run.py --inputs /data/inputs --sources
python3 -B run.py --inputs /data/inputs --gpu-check
python3 -B run.py --inputs /data/inputs --profiles /data/new_profiles
python3 -B run.py --inputs /data/inputs --scan /data/new_scan
python3 -B run.py --inputs /data/inputs --lateral /data/new_centered --batches /data/nominal
python3 -B run.py --inputs /data/inputs --figures /data/new_figures
```

- `--sources`: Rebuilds SEMUCB-WM1 and S40RTS density templates from NetCDF grids; checks 65,160 ETOPO1 nodes, facility fluxes, and 480 PREM chord intersections, densities, electron fractions, Earth mass, and moment of inertia.
- `--gpu-check`: Performs direct ray evolution at eight control stations and compares against segment interpolation, CPU diagonalization on radial PREM, flux controls, and seven-facility cross-section checks.
- `--profiles`: Re-propagates combined density fields from linear Poisson refit endpoints with fixed sites and mass shares, recomputes 6- and 24-point low-threshold integrals, and checks cross-section, mixing-parameter, and mass-ordering variants.
- `--scan`: Re-propagates both nominal and depth-centered 20 km-step global grids from scratch (requires tens of GB of storage and GPU compute time) and verifies all single-site, dual-site, and global network bounds.
- `--lateral`: Recomputes the depth-centered scan using externally supplied nominal rate batches and independent direct-propagation control checks.
- `--figures`: Regenerates all eight publication PDFs (Figs. 1–4 and Figs. S1–S4) in the target directory.

## Repository Structure

- `run.py` — Unified entry point for checksum validation, frozen-data replay, batch verification, GPU propagation, and figure generation.
- `network/` — Global convex minimax network optimization, dual optimality certificates, runner-up exclusions, simultaneous discovery power, nonlinear refits, and frozen comparison/variant outputs (`network/frozen/`, `network/comparison/`, `network/variants/`).
- `power/` — Simultaneous two-province discovery power, template-mismatch penalties, low-energy cutoff studies, and boundary checks.
- `scripts/` — Three-flavor neutrino evolution (`evolution.py`, `propagation.py`, `gpu_exact_oscprob.py`), 3D Earth density models (`earth_model_3d.py`), facility models (`facilities.py`, `flux_inputs.py`, `roadmap.py`), and plotting/physics utilities (`scripts/physics/`).
- `outputs/` — Frozen derived results for the seven-facility study, global grids, detector response checks, profile endpoints, and lateral/angular controls.
- `validation/` — Delivery consistency checks, ray-rate and bathymetry audits, and unit tests (`test_replay.py`).
- `input_data/` — Bundled 1° ETOPO1 bathymetry grid (`etopo1_1deg.npz`).
- `BASELINE.sha256`, `SHA256SUMS`, `program.sha256`, `GPU_INPUTS.sha256`, `SOURCES.sha256` — Cryptographic manifests for bundled and external artifacts.

## Data Availability & Licensing

The code in this repository is released under the [MIT License](LICENSE). Derived datasets are available from the corresponding author upon reasonable request; third-party seismic, bathymetry, flux, and coastline inputs remain subject to their original licenses.
