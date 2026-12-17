# External Seismic Tomography Inputs

The regular $1^\circ \times 1^\circ \times 10\ \mathrm{km}$ NetCDF shear-velocity perturbation grids (`SEMUCB-WM1_dvs.nc` and `S40RTS_dvs.nc`, ~71 MB and ~76 MB) are excluded from git history to keep the repository lightweight.

To run `src/earth_model_3d.py`, `src/run_8facilities.py`, `src/run_global_scan.py`, `src/plot_fig1_earth_model.py`, or `src/plot_figS1_3d_volume.py`, place the two NetCDF-3 files in `data/earth_models/`:

1. **`SEMUCB-WM1_dvs.nc`** (depth 60-2890 km, 10 km step, Voigt-average $\delta v_S/v_S$ in %):
   - Reference: S. W. French & B. A. Romanowicz, *Geophys. J. Int.* **199**, 1303 (2014), DOI `10.1093/gji/ggu334`.
   - Source distribution: `http://www.seismo.berkeley.edu/~barbara/REPRINTS/UCB_a3d_dist.SEMUCB-WM1.r20151019.tar.gz`
   - Standardized $1^\circ\times 1^\circ\times 10\ \mathrm{km}$ NetCDF conversion: `https://github.com/shuleyu/seismic-tomography-models`

2. **`S40RTS_dvs.nc`** (depth 24.4-2891 km, 10 km step, isotropic $\delta v_S/v_S$ in % relative to PREM):
   - Reference: J. Ritsema et al., *Geophys. J. Int.* **184**, 1223 (2011), DOI `10.1111/j.1365-246X.2010.04884.x`.
   - Source distribution: `https://jritsema.earth.lsa.umich.edu/S40RTS_plotting.tar.gz`
   - Standardized $1^\circ\times 1^\circ\times 10\ \mathrm{km}$ NetCDF conversion: `https://github.com/shuleyu/seismic-tomography-models`

Note that `src/plot_fig2_3_4_prl.py` uses the precomputed files in `results/` directly and does not require the NetCDF grids.
