"""Regression tests for layouts and nonlinear outputs. No GPU or external data."""
from copy import deepcopy
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
from itertools import permutations
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from network.layout import align_design
from network.lateral import check_centered_metadata
from run import (FROZEN, ROOT, check_nominal_configuration, check_profile_arrays,
                 compare, replay, run, verify_layout)


def permuted(ref, reverse_pair, order):
    result = deepcopy(ref)
    order = tuple(order)
    for key in ("sites", "weights", "scores_Gt", "depths_m"):
        result["network"][key] = [ref["network"][key][i] for i in order]
    if reverse_pair:
        result["pair_xy"].reverse()
        pair = result["pair"]
        for row in (pair, pair["p50"], pair["p90"]):
            row["x"] = 1. - row["x"]
        for row in result["top"]:
            row["sites"].reverse()
            row["x"] = 1. - row["x"]
    return result


class LayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.layouts = {
            "reference": json.loads((FROZEN / "sem.json").read_text()),
            "centered": json.loads((ROOT / "network/lateral.json").read_text())["fit"],
        }

    def test_equivalent_allocations(self):
        for label, ref in self.layouts.items():
            for reverse in (False, True):
                for order in permutations(range(len(ref["network"]["sites"]))):
                    with self.subTest(label=label, reverse=reverse, order=order):
                        got = permuted(ref, reverse, order)
                        verify_layout(got, ref, label)
                        compare(got, ref, label)
                        aligned = align_design(got, ref)
                        self.assertEqual(aligned["pair_xy"], ref["pair_xy"])
                        self.assertEqual(aligned["network"], ref["network"])
                        compare(aligned["pair"], ref["pair"], "aligned shares")

    def test_alignment_uses_computed_values(self):
        ref = self.layouts["reference"]
        got = permuted(ref, True, (2, 0, 1))
        got["pair"]["p90"]["x"] = .25
        got["network"]["weights"] = [.4, .5, .1]
        aligned = align_design(got, ref)
        self.assertEqual(aligned["pair"]["p90"]["x"], .75)
        self.assertEqual(aligned["network"]["weights"], [.5, .1, .4])
        with self.assertRaises(AssertionError):
            compare(aligned, ref, "perturbed")
        for key in ("pair_xy", "network", "single_xy"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                bad = deepcopy(ref)
                sites = bad["network"]["sites"] if key == "network" else bad[key]
                if key == "single_xy":
                    bad[key] = [0, 0]
                else:
                    sites[0] = [0, 0]
                align_design(bad, ref)

    def test_endpoint_sites_keep_their_weights(self):
        info = json.loads((FROZEN / "endpoints.json").read_text())["info"]
        for name in ("pair", "multi"):
            ref = info[name]
            got = deepcopy(ref)
            got["sites"].reverse()
            with self.assertRaises(AssertionError):
                compare(got, ref, name)
            got["w"].reverse()
            compare(got, ref, name)
            with self.assertRaises(ValueError):
                compare(dict(got, w=got["w"][:-1]), ref, name)
            got["sites"][0] = got["sites"][1]
            with self.assertRaises(ValueError):
                compare(got, ref, name)

    def test_replay_permuted_solver_output(self):
        # Exercise the real rate reader, fixed random streams and first-site diagnostic.
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            for name in ("support", "grid", "nonlinear", "refitted", "winners_0"):
                shutil.copyfile(FROZEN / (name + ".npz"), work / (name + ".npz"))
            ref = self.layouts["reference"]
            got = permuted(ref, True, (2, 0, 1))
            (work / "sem.json").write_text(json.dumps(got))
            binnings = json.loads((FROZEN / "binning.json").read_text())
            for key in ("b12_0", "b48_0"):
                row = binnings[key]
                binnings[key] = permuted(row, True, reversed(range(len(row["network"]["sites"]))))
            (work / "binning.json").write_text(json.dumps(binnings))
            run("network/experiment.py", work, capture=True)
            endpoints = work / "endpoints.json"
            records = json.loads(endpoints.read_text())
            # Axis order stays fixed. Per-fit site records can move independently.
            for name in ("pair", "multi"):
                row = records["info"][name]
                row["sites"].reverse()
                row["w"].reverse()
            endpoints.write_text(json.dumps(records))
            for stage in ("diagnostics", "constraints", "winners"):
                run(f"network/{stage}.py", work, capture=True)
            for name in ("endpoints", "simulation", "diagnostics", "constraints", "winners"):
                actual = json.loads((work / (name + ".json")).read_text())
                expected = json.loads((FROZEN / (name + ".json")).read_text())
                compare(actual, expected, name)
            for stage, result, args in (("refit", "refitted", ["--replay"]),
                                        ("power_layout", "power_layout", []),
                                        ("runner_up", "runner_up", [])):
                output = run(f"network/{stage}.py", work, *args, capture=True)
                expected = json.loads((ROOT / "network" / (result + ".json")).read_text())
                compare(json.loads(output), expected, result)

    def test_bound_weight_is_not_a_site_share(self):
        bounds = json.loads((ROOT / "outputs/network_bounds.json").read_text())
        compare(bounds, deepcopy(bounds), "bounds")
        bad = deepcopy(bounds)
        bad["SEMUCB"]["weight"] += .01
        with self.assertRaises(AssertionError):
            compare(bad, bounds, "bounds")

    def test_wrong_linkage_or_wrong_target(self):
        for label, ref in self.layouts.items():
            for key in ("weights", "depths_m", "sites", "target_weights"):
                with self.subTest(label=label, key=key):
                    got = deepcopy(ref)
                    got["network"][key].reverse()
                    with self.assertRaises((ValueError, AssertionError)):
                        compare(got, ref, label)
            got = deepcopy(ref)
            got["pair_xy"].reverse()
            with self.assertRaises(AssertionError):
                compare(got, ref, label)
            got = deepcopy(ref)
            got["network"]["sites"][1] = got["network"]["sites"][0]
            with self.assertRaises(ValueError):
                compare(got, ref, label)


class ArchiveTests(unittest.TestCase):
    def test_only_nominal_configuration_is_optional(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            log = StringIO()
            with redirect_stdout(log):
                check_nominal_configuration(folder)
            self.assertIn("SKIP nominal", log.getvalue())
            with self.assertRaisesRegex(ValueError, r"config\.json.*control\.npz"):
                check_centered_metadata(folder, {})
            (folder / "config.json").write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "config.json"):
                check_nominal_configuration(folder)

    def test_centered_metadata_required_before_replay(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            nominal, centered, work = (base / name for name in ("nominal", "centered", "work"))
            for folder in (nominal, centered, work):
                folder.mkdir()
            for missing in ("config.json", "control.npz"):
                with self.subTest(missing=missing):
                    other = centered / ("control.npz" if missing == "config.json" else "config.json")
                    other.touch()
                    with patch("run.fit", side_effect=AssertionError("started fitting")):
                        with self.assertRaisesRegex(ValueError, missing):
                            replay(work, nominal, centered)
                    self.assertEqual(list(work.iterdir()), [])
                    other.unlink()

    def test_centered_configuration_and_controls(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            cfg = folder / "config.json"
            cfg.write_bytes(b'{"argv":["--lateral"]}')
            token = sha256(cfg.read_bytes()).hexdigest()
            reference = dict(token=token, means=[0.1], controls=[[2, 3]])
            control = dict(token=token, means=[0.1], coords=[[2, 3]])
            file = folder / "control.npz"
            np.savez(file, token=token)
            with self.assertRaisesRegex(ValueError, "control.npz.*coords.*means"):
                check_centered_metadata(folder, reference)
            np.savez(file, **control)
            check_centered_metadata(folder, reference)
            for key, wrong in (("coords", [[3, 2]]), ("means", [0.2]), ("token", "bad")):
                with self.subTest(key=key):
                    np.savez(file, **{**control, key: wrong})
                    with self.assertRaises((AssertionError, ValueError)):
                        check_centered_metadata(folder, reference)
            np.savez(file, **control)
            cfg.write_bytes(b'{}')
            with self.assertRaisesRegex(ValueError, "config.json"):
                check_centered_metadata(folder, reference)


class ProfileTests(unittest.TestCase):
    def test_all_physical_fields(self):
        check_profile_arrays(FROZEN, FROZEN)
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            for name in ("nonlinear.npz", "refitted.npz"):
                with np.load(FROZEN / name) as saved:
                    original = dict(saved)
                for key, index in (("params", (1, 4)), ("base", (12,)),
                                   ("rates", (0, 2, 12)), ("params", (2, 1))):
                    with self.subTest(file=name, field=key, index=index):
                        values = original[key].copy()
                        values[index] += 0.01
                        np.savez(base / name, **{**original, key: values})
                        with self.assertRaises((ValueError, AssertionError)):
                            check_profile_arrays(base, FROZEN)
                np.savez(base / name, **original)
            check_profile_arrays(base, FROZEN)
