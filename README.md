# Deep-Earth Neutrino Tomography of LLSVPs and Mantle Plumes

Analysis pipeline, exact three-flavor propagation routines, and figure generation scripts accompanying:

> J. Wang, *Prospects and Detector Requirements for Neutrino Tomography of Deep Earth LLSVPs and Mantle Plumes* (2026).

## Overview

This repository provides a self-contained implementation of the calculations reported in the Letter and Supplementary Material:

1. **3D Seismic Tomography Density Templates (`src/earth_model_3d.py`)**:
   Constructs basal large low-shear-velocity province (LLSVP) templates (Tuzo and Jason) and 13 deep-rooted mantle plume templates on the 425-layer PREM background directly from `SEMUCB-WM1` (French & Romanowicz 2014, 2015) and `S40RTS` (Ritsema et al. 2011), normalized to the $+0.5\%$ tidal-tomography benchmark (Lau et al. 2017) and thermal mineral-physics scaling $R_{\rho/s} = +0.25$ (Karato & Karki 2001; Simmons et al. 2010).
2. **Exact Nonperturbative Three-Flavor Propagation (`src/exact_propagator_gpu.py`, `src/exact_propagator_cpu.cpp`)**:
   Evaluates double-precision three-flavor neutrino oscillations along 425-layer PREM chords extracted from `OscProb::PremModel` (including its 15 km atmospheric production shell and 3 km detector depth) using exact Cardano eigenvalues, singularity-free Newton divided-difference matrix exponentials, and PREM prefix/suffix unitary factorization. Both GPU (CUDA/CuPy) and multi-core CPU (OpenMP C++) backends reproduce `OscProb::PMNS_Fast` (v2.3.0) to $<10^{-9}$ and agree with each other to machine precision ($<10^{-15}$).
3. **Eight-Facility Likelihood Analysis (`src/run_8facilities.py`)**:
   Computes profiled Poisson likelihood-ratio $\chi^2$ sensitivities with damped Newton-Raphson profiling at CMB-split $16\times 16$ Gauss-Legendre/azimuthal quadrature for KM3NeT-ORCA, IceCube Upgrade, IceCube DeepCore, ESS$\nu$SB, INO-ICAL, Hyper-Kamiokande, DUNE, and Super-Kamiokande.
4. **Full-Globe Siting Scan and Detector Roadmap (`src/run_global_scan.py`)**:
   Scans all $65{,}160$ surface sites ($1^\circ\times 1^\circ$, $\theta\in[-90^\circ,+90^\circ]$, $\phi\in[-180^\circ,+180^\circ)$) concurrently across CUDA GPU and OpenMP CPU workers, applies the NOAA ETOPO1 $2.5$--$4.5$ km deep-ocean bathymetry window (`data/etopo1_1deg.npz`) to select deployable ocean sites, evaluates 20 candidate and existing sites across all 30 energy bins, and performs detector parameter sweeps ($E_{\mathrm{th}}$, $\sigma_E/E$, $\sigma_\theta$, flavor and charge identification).
5. **Direct-PDF Publication Figures (`src/plot_fig1_earth_model.py`, `src/plot_fig2_3_4_prl.py`, `src/plot_figS1_3d_volume.py`)**:
   Reproduces Figs. 1-4 of the Letter and Fig. S1 of the Supplementary Material directly as vector/high-DPI PDFs.

## Repository Layout

```text
.
├── Makefile
├── requirements.txt
├── data/
│   ├── README.md                    # Instructions for downloading SEMUCB-WM1 & S40RTS NetCDF grids
│   ├── etopo1_1deg.npz              # NOAA ETOPO1 1 deg x 1 deg global elevation/bathymetry grid
│   ├── prem_paths_split_16.npz      # 425-layer PREM CMB-split 16-pt Gauss-Legendre chords
│   ├── pbase_refined.npz            # 512-pt Gauss-Legendre 1D PREM baseline probabilities
│   ├── daemonflux_flux_generic.npz  # Generic daemonflux atmospheric neutrino tables
│   ├── daemonflux_site_calib.npz    # HKKM2015 site geomagnetic cutoff calibration factors
│   └── daemonflux/                  # Site-calibrated atmospheric neutrino flux tables (8 sites)
├── results/
│   ├── semucb_8fac_results.json     # 8-facility discovery timescales (SEMUCB-WM1 & S40RTS)
│   ├── semucb_roadmap_results.json  # Candidate sites, parameter sweeps, and detector archetypes
│   └── semucb_global_grids.npz      # Full-globe 65,160-site 1 deg x 1 deg sensitivity grids
└── src/
    ├── earth_model_3d.py
    ├── detector_model.py
    ├── exact_propagator_gpu.py
    ├── exact_propagator_cpu.cpp
    ├── run_8facilities.py
    ├── run_global_scan.py
    ├── plot_fig1_earth_model.py
    ├── plot_fig2_3_4_prl.py
    └── plot_figS1_3d_volume.py
```

## Quick Start

### 1. Environment setup

```bash
pip install -r requirements.txt
make
```

`make` compiles `src/exact_propagator_cpu.cpp` into `src/libexact_prop_cpu.so` with OpenMP support. GPU execution additionally requires a CUDA toolkit and `cupy`.

### 2. Regenerate main figures from precomputed results

All precomputed grids and JSON summaries for Figs. 2, 3, and 4 are included under `results/`:

```bash
python src/plot_fig2_3_4_prl.py
```

Figures are written to `figures/`.

### 3. Full end-to-end reproduction from seismic tomography grids

Download `SEMUCB-WM1_dvs.nc` and `S40RTS_dvs.nc` into `data/earth_models/` following `data/README.md`, then run:

```bash
# Build 3D density anomaly templates
python src/earth_model_3d.py

# Recompute 8-facility likelihood-ratio sensitivities and ORCA LoI site baseline
python src/run_8facilities.py

# Recompute full-globe 65,160-site 1 deg x 1 deg scan and detector roadmap
OMP_NUM_THREADS=16 python src/run_global_scan.py

# Generate all figures (including Fig. 1 and Fig. S1)
python src/plot_fig1_earth_model.py
python src/plot_fig2_3_4_prl.py
python src/plot_figS1_3d_volume.py
```

## Dependencies and External References

- **OscProb v2.3.0**: J. Coelho et al., Zenodo DOI `10.5281/zenodo.17651666` (`https://github.com/joaoabcoelho/OscProb`)
- **SEMUCB-WM1**: S. W. French & B. A. Romanowicz, *Geophys. J. Int.* **199**, 1303 (2014); *Nature* **525**, 95 (2015)
- **S40RTS**: J. Ritsema et al., *Geophys. J. Int.* **184**, 1223 (2011)
- **daemonflux / HKKM2015**: J. P. Yanez & A. Fedynitch, *Phys. Rev. D* **107**, 123037 (2023); M. Honda et al., *Phys. Rev. D* **92**, 023004 (2015)
- **ETOPO1**: C. Amante & B. W. Eakins, *NOAA Technical Memorandum NESDIS NGDC-24* (2009), DOI `10.7289/V5C8276M`

## License

Released under the MIT License (see `LICENSE`).
