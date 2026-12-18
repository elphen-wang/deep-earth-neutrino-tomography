# Deep-Earth neutrino tomography of LLSVPs and mantle plumes

Analysis and figure scripts for J. Wang, *Prospects and Detector Requirements for Neutrino Tomography of Deep Earth LLSVPs and Mantle Plumes* (2026).

The calculation asks how much exposure an atmospheric neutrino detector would need to distinguish selected three-dimensional electron-density templates from a radial Earth model. It assumes a fixed electron fraction within each PREM layer. All quoted sensitivities are statistics-only Asimov projections under the specified detector assumptions.

## Quick start

The five publication PDFs are in [figures/](figures/) and the analysis products in [results/](results/). On a fresh checkout `shasum -a 256 -c SHA256SUMS` verifies the archived inputs and outputs together. Regenerated files can differ at the byte level because of floating-point roundoff or PDF timestamps.

Run commands from the repository root. The numerical inputs are included. See [the input notes](data/README.md) for sources and processing assumptions. For input checks and figure generation, use Python 3.12 with the packages below.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
make verify
make figures
```

`make verify` checks SHA-256 hashes, quadrature normalization, geometric chord lengths, segment midpoints and the density and electron fraction of every sampled layer in the 16- and 32-node tables. `make figures` builds the density templates if needed and renders the PDFs in `figures/` using the saved analysis products in `results/`.

## Numerical reproduction

The propagation pipeline runs on Linux with a CUDA GPU, a compatible NVIDIA driver and toolkit, and CuPy. The global scan also uses a C++ compiler with OpenMP and GNU Make. Even the CPU worker uses PREM evolution tables initialized on the GPU. The reference environment used Python 3.12, NumPy 2.4.6, SciPy 1.18.0, CuPy 14.1.1 and CUDA 13.0. The scan holds layer evolution and prefix and suffix products on both host and device. Use a high-memory system.

For a CUDA 13 installation with the toolkit already available, run

```sh
python -m pip install cupy-cuda13x==14.1.1
make smoke
```

For other CUDA versions use the [matching CuPy installation](https://docs.cupy.dev/en/stable/install.html). `make smoke` builds the OpenMP library, compares CPU and GPU information values at 9° N, 52° E and 28° S, 61° E and checks the first site's profiled LLSVP information against 6.2796 × 10⁻⁵ per Mt yr. It exits before starting the global scan.

To recompute the analysis in a fresh checkout, run

```sh
make reproduce
make validate
make figures
```

These commands replace the corresponding output files. `make reproduce` can start with an empty `results/` directory. Its three stages run in the following order.

| Target | Program | Product in `results/` |
| --- | --- | --- |
| `make facilities` | [facilities.py](src/facilities.py) | `semucb_8fac_results.json` with profiled Poisson fits, sampled chord searches and convergence checks |
| `make scan` | [scan_1b.py](src/scan_1b.py) | `semucb_global_grids.npz` with nine information maps on the 181 × 360 latitude-longitude grid |
| `make roadmap` | [roadmap.py](src/roadmap.py) | `semucb_roadmap_results.json` with site selection from the global grids, detector comparisons and mass projections |

The accelerated scan uses a quadratic approximation for each layer propagator. With fractional density change `f`, it evaluates `U(f) ≈ U(0) + f D1 + f² D2`. Here `D1` is the analytical Fréchet derivative of the matrix exponential with respect to `f` at zero. With `δ = 0.005`, the second coefficient is `D2 = [U(δ) − U(0) − δ D1] / δ²`. The products of these layer matrices retain the ordering along the chord. For the 1 GeV threshold and 12% energy resolution in the map, the largest migration probability for the first three true-energy bins was 4.40 × 10⁻¹⁴. The scan omits those bins below approximately 0.536 GeV and evaluates the remaining 162 sub-energies together.

`make smoke-fast` checks the accelerated path at the two reference sites. `make scan-reference` uses [scan180.py](src/scan180.py) for direct Cardano propagation at all 180 energies. The maximum relative difference in the sampled comparison with the direct calculation was 1.4 × 10⁻⁶. Both scan commands write the same grid filename. Save a copy before comparing the two. They resume separately from completed 90-site blocks in `results/scan_1b/` and `results/scan180/`. Move the relevant checkpoint directory aside before changing model assumptions, code or inputs.

`make roadmap` by itself uses the existing grid file. `make validate` uses both result JSON files and writes `cc_check.json` and `response_checks.json`. It tests the cross-section weights, zenith migration at quadrature nodes, energy subdivision, simultaneous province propagation and larger density amplitudes. Numerical roundoff and the allocation of blocks to CPU and GPU workers can change the last digits.

## Interpreting the results

- The main network includes IceCube Upgrade and excludes DeepCore. The DeepCore-only alternative retains the same six other facilities. Adding both IceCube configurations assumes independent samples and is an idealized comparison.
- The joint LLSVP statistic tests zero amplitudes for both provinces with three plume amplitudes free. Individual province tests have a different null hypothesis. Matched two-template comparisons use only the provinces for both seismic models. The 13-plume template has a single amplitude.
- Facility forecasts and site-level roadmap calculations propagate each template directly. The global scan uses the layer approximation described above. The fit combines the resulting event-rate differences linearly with signed amplitudes. Global maps use Fisher information. The 3σ threshold is a reference exposure criterion, with the number of tested amplitudes setting the chi-square critical value.
- The calculation uses 30 logarithmic bins from 0.3 to 100 GeV with six true-energy subdivisions per bin. Gaussian energy migration is integrated above the reconstructed threshold, with upper overflow in the final bin. The nominal zenith response averages over uniform true cosine within each bin and discards reconstructed downgoing events. Azimuth remains unsmeared.
- The chord search refines selected starting points locally. Its reported extrema are sampled values. The ocean-depth screen uses the sampled bathymetry only. Propagation always places detectors 3 km below the reference surface.

The [MIT license](LICENSE) applies to the project code. The data retain their respective source terms and attribution requirements.
