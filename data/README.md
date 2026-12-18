# Input data

[SHA256SUMS](../SHA256SUMS) identifies the files used for the analysis and maps. Run `make verify` from the repository root to check them.

## Density and geometry

- `earth_models/SEMUCB-WM1_dvs.nc` and `earth_models/S40RTS_dvs.nc` contain shear-wave velocity perturbations in percent. These are [processed seismic grids](https://github.com/shuleyu/seismic-tomography-models) sampled at 1° horizontal spacing. The S40RTS depth endpoints are unevenly spaced. See [French and Romanowicz (2014)](https://doi.org/10.1093/gji/ggu334) and [Ritsema et al. (2011)](https://doi.org/10.1111/j.1365-246X.2010.04884.x).
- [earth_model_3d.py](../src/earth_model_3d.py) selects slow voxels and constructs separate province masks with a +0.5% volume-weighted density excess motivated by [Lau et al. (2017)](https://doi.org/10.1038/nature24452). Plume windows use a thermal scaling of 0.25. Geographic windows and scalings are modeling assumptions.
- `prem_425layers.txt` comes from [OscProb](https://github.com/joaoabcoelho/OscProb), `PremTables/prem_425layers.txt`. Columns give outer radius in km, density in g/cm³, electron fraction and region index.
- `prem_paths_split_16.npz` and `prem_paths_split_32.npz` contain Gauss–Legendre nodes and normalized weights in ten zenith-cosine bins, splitting the bin that spans the core–mantle boundary. `nseg` gives the active segment count. `L`, `rho` and `zoa` give segment length in km, density and electron fraction in source-to-detector order. `s_mid` is measured from the detector and equals `cumsum(L) - sum(L) - L/2` along each ray. The atmospheric production and detector radii are 6386 and 6368 km. Both caches include the atmospheric segment.

## Fluxes, interaction rates and maps

- `daemonflux/` contains eight configuration tables assembled from the [daemonflux model](https://doi.org/10.1103/PhysRevD.107.123037) with site corrections calibrated to [Honda et al. (2015)](https://doi.org/10.1103/PhysRevD.92.023004). These processed inputs use mirrored zenith fluxes and uniform azimuth. ESSnuSB shares the IceCube proxy, and Super-K and Hyper-K use the same flux. The global scan uses the ORCA table. Flux generation is upstream of this release.
- The nominal charged-current cross sections per nucleon in units of 10⁻³⁸ cm² are `0.068 + 0.67 E` for neutrinos and `0.034 + 0.34 E` for antineutrinos, with energy in GeV. These linear proxies are tested against binned inclusive muon-flavor central values from [MINERvA, Tables VI and VII](https://arxiv.org/abs/1610.04746) over 2 ≤ E < 12 GeV, applied to both flavors for this sensitivity check.
- `etopo1_1deg.npz` contains elevations in meters on the 1° scan grid from [ETOPO1](https://doi.org/10.7289/V5C8276M). `ne_50m_coastline.geojson` is the public-domain [Natural Earth 1∶50 million coastline](https://github.com/nvkelso/natural-earth-vector/blob/master/geojson/ne_50m_coastline.geojson).
