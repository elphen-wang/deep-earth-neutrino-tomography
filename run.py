"""Reproduce the current Letter in an isolated output directory."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from network.layout import FROZEN, ordered_layout
from network.lateral import check_centered_metadata

ROOT = Path(__file__).resolve().parent
STAGES = ("design", "constraints", "experiment", "diagnostics", "binning", "winners", "verify")


def files(manifest):
    for row in (ROOT / manifest).read_text().splitlines():
        digest, name = row.split("  ", 1)
        yield digest, Path(name)


def validate(base, manifest):
    for digest, name in files(manifest):
        with (base / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Checksum mismatch in {name}")


def run(script, *args, cwd=ROOT, capture=False):
    print("Running", script, flush=True)
    result = subprocess.run([sys.executable, "-B", script, *args], cwd=cwd, text=True,
                            stdout=subprocess.PIPE if capture else None)
    if result.returncode:
        if capture:
            print(result.stdout[-2000:], file=sys.stderr)
        result.check_returncode()
    return result.stdout


def compare(actual, expected, label):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys(), label
        actual, expected = ordered_layout(actual), ordered_layout(expected)
        for key, value in expected.items():
            compare(actual[key], value, f"{label}/{key}")
    elif isinstance(expected, list):
        for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
            compare(a, b, f"{label}/{i}")
    elif isinstance(expected, float):
        np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=1e-8, err_msg=label)
    else:
        assert actual == expected, label


def fit(work, base, gpu=False):
    for stage in STAGES:
        if gpu and stage == "diagnostics":
            run("network/refit.py", work, cwd=base)
        extra = ["--gpu"] if gpu and stage == "winners" else []
        log = run(f"network/{stage}.py", work, *extra, cwd=base, capture=True)
        if gpu:
            (work / (stage + ".log")).write_text(log)
        if stage == "verify":
            print(log.splitlines()[-1])


def check_nominal_configuration(folder):
    if folder is None:
        return
    if not folder.is_dir():
        raise ValueError(f"Missing nominal batch directory: {folder}")
    path = folder / "config.json"
    if not path.is_file():
        print("SKIP nominal generation metadata (config.json not supplied)", folder)
        return
    token = (FROZEN / "batch_token.txt").read_text().strip()
    if hashlib.sha256(path.read_bytes()).hexdigest() != token:
        raise ValueError(f"{path} does not match archived nominal rate tokens")


def replay(work, batches, centered=None):
    if centered is not None:
        if batches is None:
            raise ValueError("--centered-batches also needs --batches")
        with np.load(ROOT / "network/lateral.npz") as data:
            check_centered_metadata(centered, data)
    check_nominal_configuration(batches)
    for path in FROZEN.glob("*.npz"):
        shutil.copyfile(path, work / path.name)
    fit(work, ROOT)
    verify_nominal(work)
    expected = sorted(FROZEN.glob("*.json"))
    for path in expected:
        compare(json.loads((work / path.name).read_text()), json.loads(path.read_text()), path.name)
    print("Matched", len(expected), "network products")
    for script, reference in [
        ("network/runner_up", "network/runner_up"),
        ("network/power_layout", "network/power_layout"),
        ("scripts/physics/network_bounds", "outputs/network_bounds"),
        ("power/design_checks", "power/results"), ("power/boundaries", "power/controls"),
        ("power/paired", "power/paired"), ("validation/rates", "validation/rates"),
        ("validation/depth", "validation/depth"),
    ]:
        extra = []
        if script in ("network/runner_up", "network/power_layout"):
            extra = [work]
        elif batches and script == "validation/rates":
            extra = [batches]
        actual = json.loads(run(script + ".py", *extra, capture=True))
        target = json.loads((ROOT / (reference + ".json")).read_text())
        if script == "validation/rates" and not batches:
            target.pop("batch_check")
        compare(actual, target, reference)
    raw=["--verify-batches",centered,batches] if centered else []
    for script,args,expected in (
        ("network/lateral_design.py",[ROOT/"network/lateral.npz",*raw],"network/lateral.json"),
        ("network/variants.py",[ROOT/"network/variants","--replay"],"network/variants.json"),
        ("network/refit.py",[work,"--replay"],"network/refitted.json"),
        ("scripts/low_energy.py",[ROOT/"outputs/low_energy.npz","--replay"],"outputs/low_energy.json"),
    ):
        got=json.loads(run(script,*args,capture=True))
        reference = json.loads((ROOT / expected).read_text())
        if script == "network/lateral_design.py":
            verify_layout(got["fit"], reference["fit"], "depth-centered")
        compare(got, reference, expected)
    if not batches:
        print("SKIP raw nominal rate batches (provide --batches)")
    if not centered:
        print("SKIP raw centered rate batches (provide --centered-batches with --batches)")
    print("Matched nonlinear profiles, fixed-layout physics variations and signed 6 to 24 point changes")
    controls = work / "comparison"
    controls.mkdir()
    for path in (ROOT / "network/comparison").glob("*.npz"):
        shutil.copyfile(path, controls / path.name)
    run("network/convergence.py", controls)
    compare(json.loads((controls/"controls.json").read_text()),
            json.loads((ROOT/"network/comparison/controls.json").read_text()),"quadrature controls")
    angular = json.loads(run("network/comparison.py", capture=True))
    print("Path-matched designs", angular)
    if (ROOT.parent / "main.tex").is_file():
        for suffix in ("", "_zh"):
            text = (ROOT.parent / f"Supplement{suffix}.tex").read_text()
            for a, b, c, d in angular.values():
                assert f"& {a:.3f} & {b:.3f} & {c:.3f} & ${d:.2f}" in text
        for test in ("network/check_text", "power/check_paper", "scripts/physics/check_manuscript"):
            run(test + ".py")
        if (ROOT.parent / "main.pdf").is_file() and shutil.which("pdftotext") and shutil.which("pdffonts"):
            run("validation/check_delivery.py")
        else:
            print("SKIP PDF validation: documents or Poppler tools unavailable")
    else:
        print("SKIP manuscript and PDF checks: program-only distribution")


def prepare(work, inputs):
    base = work / "model"
    for _, name in files("SHA256SUMS"):
        (base / name.parent).mkdir(exist_ok=True, parents=True)
        shutil.copyfile(ROOT / name, base / name)
    for _, name in files("GPU_INPUTS.sha256"):
        if not (base / name).exists():
            (base / name.parent).mkdir(exist_ok=True, parents=True)
            (base / name).symlink_to((inputs / name).resolve(strict=True))
    validate(base, "GPU_INPUTS.sha256")
    return base


def allocation(sites, weights):
    """Compare coordinates and the mass on each coordinate, independent of order."""
    by_site = dict(zip(map(tuple, sites), weights, strict=True))
    if len(by_site) != len(sites) or not all(0 < x <= 1 for x in weights):
        raise ValueError("Invalid or repeated design point")
    np.testing.assert_allclose(sum(weights), 1., atol=1.e-10, rtol=0.)
    return by_site


def verify_layout(result, reference, label):
    # verify.certify has already computed the two bounds from the site matrices.
    def close(a, b, key):
        np.testing.assert_allclose(a, b, rtol=0., atol=1.e-6, equal_nan=False,
                                   err_msg=f"{label}/{key}")

    def compare_shares(a, b, key):
        if a.keys() != b.keys():
            raise ValueError(f"{label}/{key}: different support {sorted(a)} vs {sorted(b)}")
        for site, share in a.items():
            close(share, b[site], f"{key} at {site}")

    def split(r, name):
        row = r['top'][0] if name == "winner" else r['pair']
        sites = row["sites"] if name == "winner" else r["pair_xy"]
        return allocation(sites, [row['x'], 1. - row['x']])

    if result['single_xy'] != reference['single_xy']:
        raise ValueError(f"{label}: single site changed")
    for key in ('single', 'pair_lower', 'pair_upper', 'excess_pct'):
        close(result[key], reference[key], key)
    for name in ("winner", "pair"):
        compare_shares(split(result, name), split(reference, name), name)
    close(result['pair']['marginal_Gt'], reference['pair']['marginal_Gt'], 'pair/marginal_Gt')
    h, expected = result['network'], reference['network']
    compare_shares(allocation(h['sites'], h['weights']),
                   allocation(expected['sites'], expected['weights']), 'network')
    for key in ('lower_Gt', 'upper_Gt', 'marginal_Gt', 'target_weights'):
        close(h[key], expected[key], key)
    close(h['upper_Gt'], h['lower_Gt'], 'dual gap')
    close(100. * (result['pair_upper'] / h['upper_Gt'] - 1.), result['excess_pct'], 'excess')
    print(f"Verified {label} masses, coordinates, shares, dual bounds and pair excess")


def verify_nominal(folder):
    verify_layout(json.loads((folder/"sem.json").read_text()),
                  json.loads((FROZEN/"sem.json").read_text()), "nominal")


def propagate(work, inputs, destination):
    base=prepare(work,inputs)
    for script in ("validation/check_flux.py", "validation/check_production.py", "scripts/check_cc.py"):
        run(script, cwd=base, capture=True)
    cc = "outputs/cc_check.json"
    compare(json.loads((base / cc).read_text()), json.loads((ROOT / cc).read_text()), cc)
    output = destination or work / "check"
    output.mkdir()
    run("network/control.py", output, "step20", cwd=base)
    scan = output / "scan"
    run("network/scan.py", scan, *([] if destination else ["--check"]), cwd=base)
    run("network/baseline.py", output, cwd=base)
    if destination:
        run("network/merge.py", output, cwd=base)
        fit(scan, base, gpu=True)
        run("network/summary.py", scan, cwd=base)
        verify_nominal(scan)
        centered_scan(base,output,scan,scan)


def centered_scan(base,output,batches,original):
    run("network/scan.py",output/"lateral","--lateral",cwd=base)
    run("network/control.py",output,"lateral_direct",cwd=base)
    log=run("network/lateral_design.py",output/"lateral.npz",output/"lateral",
            batches,output/"lateral_direct.npz",original,cwd=base,capture=True)
    (output/"lateral.json").write_text(log)
    fit=json.loads(log)["fit"]
    frozen=json.loads((ROOT/"network/lateral.json").read_text())["fit"]
    verify_layout(fit, frozen, "depth-centered")


def check_profile_arrays(output, reference):
    """Compare physical endpoints, allowing a different solver iteration history."""
    for name in ("nonlinear.npz", "refitted.npz"):
        with np.load(output / name) as new, np.load(reference / name) as old:
            for key in ("coords", "bin_order", "step_km"):
                np.testing.assert_array_equal(new[key], old[key], err_msg=f"{name}/{key}")
            for key, rtol, atol in (("base", 1e-9, 2e-11), ("params", 2e-5, 2e-6),
                                    ("rates", 2e-5, 2e-10)):
                a, b = new[key], old[key]
                if a.shape != b.shape or not np.isfinite(a).all():
                    raise ValueError(f"Invalid {name}/{key}")
                np.testing.assert_allclose(a, b, rtol=rtol, atol=atol,
                                           equal_nan=False, err_msg=f"{name}/{key}")
            for i in range(6):
                if new["params"][i+1, i % 2] != 0.:
                    raise ValueError(f"{name}: nonzero tested amplitude in null {i}")


def extended_checks(work, inputs, output):
    base=prepare(work,inputs)
    output.mkdir()
    shutil.copyfile(FROZEN/"endpoints.json",output/"endpoints.json")
    run("network/refit.py",output,cwd=base)
    check_profile_arrays(output, FROZEN)
    print("Verified both profile stages, all amplitudes and per-bin rates", flush=True)
    run("scripts/low_energy.py",output/"low_energy.npz",cwd=base)
    run("network/variants.py",output/"variants",cwd=base)
    for script,params,reference in (
        ("network/variants.py",[output/"variants","--replay"],"network/variants.json"),
        ("network/refit.py",[output,"--replay"],"network/refitted.json"),
        ("scripts/low_energy.py",[output/"low_energy.npz","--replay"],"outputs/low_energy.json"),
    ):
        actual=json.loads(run(script,*params,cwd=base,capture=True))
        ref=json.loads((ROOT/reference).read_text())
        if script.endswith("refit.py"):
            # Check physical quantities, not the exact number of solver steps.
            for key,rows in ref.items():
                for q,r in zip(actual[key],rows,strict=True):
                    assert abs(q["local_Gt"]/r["local_Gt"]-1.)<2.e-6
        else:
            compare(actual,ref,reference)


def check_sources(work, inputs):
    validate(inputs,"SOURCES.sha256")
    base=prepare(work,inputs)
    run("validation/sources.py",inputs,cwd=base)
    run("power/inputs.py","--earth",work,cwd=base)
    compare(json.loads((work/"earth.json").read_text()),
            json.loads((ROOT/"power/earth.json").read_text()),"chords and mass")
    print("Verified input grids, geophysics, source flux sums and PREM paths")


def compare_figure(path, reference):
    """Check labels exactly and allow tiny subpixel differences in rasterisation."""
    def text(source):
        return subprocess.check_output(["pdftotext", "-raw", str(source), "-"]).split()

    def pixels(source):
        ppm = subprocess.check_output(["pdftoppm", "-r", "168", "-singlefile", str(source)])
        magic, size, depth, data = ppm.split(b"\n", 3)
        width, height = map(int, size.split())
        assert magic == b"P6" and depth == b"255"
        return np.frombuffer(data, dtype=np.uint8).reshape(height, width, 3)

    assert text(path) == text(reference), f"{path.name}: figure text differs"
    new, old = pixels(path), pixels(reference)
    assert new.shape == old.shape, path.name
    changed = np.any(new != old, axis=-1)
    print(path.name, int(changed.sum()), "changed pixels of", changed.size)
    if changed.mean() > 1.e-4:
        raise ValueError(f"{path.name}: image differs from published figure")


def figures(work, inputs, output):
    base=prepare(work,inputs)
    hashes={path.name:h for h,path in files("SOURCES.sha256")}
    coast=inputs/"input_data/ne_50m_coastline.geojson"
    with coast.open("rb") as stream:
        assert hashlib.file_digest(stream,"sha256").hexdigest()==hashes[coast.name]
    (base/"input_data"/coast.name).symlink_to(coast)
    os.environ["MPLCONFIGDIR"]=str(work/"mpl")
    tmp=base/"figures"
    for script in ("plot_fig1_earth_model","plot_fig2_3_4_prl","plot_figS1_3d_volume"):
        run(f"scripts/physics/{script}.py",cwd=base)
    run("power/plot_power.py",tmp/"figS4_design.pdf",cwd=base)
    pdfs=sorted(tmp.glob("*.pdf"))
    assert len(pdfs)==8
    for path in pdfs:
        assert path.read_bytes().startswith(b"%PDF-") and path.stat().st_size>1000
        if shutil.which("pdfinfo"):
            subprocess.run(["pdfinfo",path],check=True,stdout=subprocess.DEVNULL)
    published = ROOT.parent / "figs"
    if published.is_dir() and all(shutil.which(tool) for tool in ("pdftotext", "pdftoppm")):
        assert {f.name for f in pdfs} == {f.name for f in published.glob("*.pdf")}
        for path in pdfs:
            compare_figure(path, published / path.name)
    else:
        print("SKIP reference figure comparison: published figures or Poppler unavailable")
    shutil.copytree(tmp,output)
    print("Rendered and checked",len(pdfs),"PDF figures in",output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batches", type=Path, help="verify all archived raw rate batches as part of CPU replay")
    p.add_argument("--centered-batches",type=Path,help="verify archived centered batches with --batches")
    p.add_argument("--inputs", type=Path, help="external input root for GPU propagation")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--gpu-check", action="store_true", help="propagate eight control sites")
    mode.add_argument("--scan", type=Path, help="new output directory for a full global GPU scan")
    mode.add_argument("--sources",action="store_true",help="test raw grid and flux preparation")
    mode.add_argument("--figures",type=Path,help="render all figures into a new directory")
    mode.add_argument("--lateral",type=Path,help="scan depth-centered provinces with archived --batches")
    mode.add_argument("--profiles",type=Path,help="repropagate null fits, low-energy and physics controls")
    args = p.parse_args()
    gpu=any((args.gpu_check,args.scan,args.sources,args.figures,args.profiles,args.lateral))
    if bool(args.inputs)!=gpu:
        p.error("--inputs needs exactly one data mode")
    if gpu and (args.centered_batches or bool(args.batches)!=bool(args.lateral)):
        p.error("use --batches with --lateral only in data modes")
    if args.centered_batches and not args.batches:
        p.error("--centered-batches also needs --batches")
    if not __debug__ or os.getenv("PYTHONOPTIMIZE"):
        p.error("disable optimized Python so numerical assertions run")
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    validate(ROOT, "BASELINE.sha256")
    print("Verified the fixed reference data and nominal designs")
    validate(ROOT, "SHA256SUMS")
    validate(ROOT, "program.sha256")
    with TemporaryDirectory() as folder:
        if args.lateral:
            validate(args.batches.resolve(),"network/frozen/batches.sha256")
            base=prepare(Path(folder),args.inputs.resolve())
            output=args.lateral.resolve()
            output.mkdir()
            centered_scan(base,output,args.batches.resolve(),FROZEN)
        elif args.profiles:
            extended_checks(Path(folder),args.inputs.resolve(),args.profiles.resolve())
        elif args.sources:
            check_sources(Path(folder),args.inputs.resolve())
        elif args.figures:
            figures(Path(folder),args.inputs.resolve(),args.figures.resolve())
        elif args.inputs:
            propagate(Path(folder), args.inputs.resolve(), args.scan.resolve() if args.scan else None)
        else:
            replay(Path(folder),args.batches.resolve() if args.batches else None,
                   args.centered_batches.resolve() if args.centered_batches else None)
    print("PASS for executed checks only")


if __name__ == "__main__":
    main()
