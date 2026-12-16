"""Check benchmark conventions without launching GPU reconstructions."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from benchmarks import diffusionpde, matched_pinn, metrics, native, pinn, summarize, timing
from configs import FAMILIES


class GridTests(unittest.TestCase):
    def test_grid_for_every_task(self):
        for external, families in [(True, FAMILIES[:2]), (False, FAMILIES)]:
            for family in families:
                for task in ("inverse", "forward"):
                    for method in ("pinn", "equip"):
                        args = native.parser(external=external).parse_args(
                            ["--task", task, "--family", family, "--method", method, "--data", "example"])
                        with patch.object(native.EQUIP, "from_pretrained") as load:
                            load.return_value.manifest = dict(sha256={})
                            solver = native.Reconstructor(args)
                        self.assertEqual(solver.resolution, 128 if external else 256)
                        self.assertEqual(solver.resolution, args.resolution)
                        if method == "pinn":
                            self.assertEqual(solver.steps, 30000)

    def test_external_reference_and_original_readings(self):
        size = 128
        axis = np.linspace(0, 1, size)
        x, y = np.meshgrid(axis, axis, indexing="ij")
        u = x*(1-x)*y*(1-y)
        a = 2*x + 3*y
        args = SimpleNamespace(data="inputs.mat", cases=10, task="forward", family="poisson")

        def fixture(path, key, rows):
            return np.repeat((a if key == "f_data" else u)[None], len(rows), axis=0)

        with patch.object(diffusionpde, "_read_mat", side_effect=fixture):
            rows, _, xy, values, fields, source = diffusionpde.load(args)
        np.testing.assert_array_equal(rows, [25, 36, 81, 144, 162, 201, 206, 222, 264, 325])
        self.assertEqual(xy.shape, (10, 500, 2))
        np.testing.assert_allclose(xy*(size-1), np.rint(xy*(size-1)), atol=3e-6)
        np.testing.assert_allclose(values, -2*xy[..., 0]-3*xy[..., 1], atol=1e-6)
        self.assertIs(metrics.reference_grid(fields, source, 128), fields)
        np.testing.assert_array_equal(fields[0, 0], u)
        np.testing.assert_array_equal(fields[0, 1], -a)
        with self.assertRaises(ValueError):
            metrics.reference_grid(fields, source, 256)


class TimingTests(unittest.TestCase):
    def test_batches_and_median(self):
        args = SimpleNamespace(cases=None)
        self.assertEqual(timing.workload(args, 1), (10, 1))
        self.assertEqual(timing.workload(args, 10), (10, 2))
        self.assertEqual(timing.workload(args, 50), (100, 1))
        args.cases = 100
        self.assertEqual(timing.workload(args, 1), (100, 1))
        with self.assertRaises(ValueError):
            timing.workload(args, 3)
        inputs = (np.arange(6),)*4
        solver = Mock()
        solver.predict.return_value = {"final": (torch.zeros(2, 128, 128),)*2}
        memory = Mock()
        with patch("torch.cuda.synchronize"), patch.object(timing.time, "perf_counter",
                side_effect=[0, 4, 10, 12, 20, 38]):
            stats = timing.trial(solver, inputs, 2, 1, memory)
        self.assertEqual(stats["median_batch_seconds"], 4.)
        self.assertAlmostEqual(stats["cases_per_second"], 6/24)
        self.assertEqual(solver.predict.call_count, 4)
        self.assertTrue(solver.predict.call_args_list[0].kwargs["warmup"])
        self.assertEqual(memory.sample.call_count, 4)

    def test_matching_reference_and_reporting(self):
        report = dict(kind="timing", dataset="diffusionpde", method="equip",
                      family="poisson", task="inverse", resolution=128, source_grid=128, cases=10, observations=500,
                      device="mock", cohort="sensors", recipe={}, effective_limit_bytes=25*2**30,
                      trials=[dict(status="complete", batch_size=1, median_batch_seconds=3.25,
                                   peak_device_gib=1.5, cases_per_second=.29)])
        self.assertEqual(matched_pinn.target_budget(report), (1, 3.25))
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory/"trial.json").write_text(json.dumps(report), encoding="utf-8")
            output = io.StringIO()
            with redirect_stdout(output):
                summarize.summarize(directory)
            self.assertIn("3.2500", output.getvalue())
            self.assertIn("1.5000", output.getvalue())
        with self.assertRaises(ValueError):
            matched_pinn.target_budget(dict(report, resolution=256))
        report["trials"][0]["status"] = "over_limit"
        with self.assertRaises(ValueError):
            matched_pinn.target_budget(report)

    def test_time_and_final_from_one_fit(self):
        model = Mock()
        model.grid.return_value = (torch.ones(1, 128, 128),)*2
        steps = []

        def predict(*inputs, after_update):
            for step in range(1, 7):
                steps.append(step)
                after_update(step, model)
            return {"final": (torch.zeros(1, 128, 128),)*2}

        solver = SimpleNamespace(device="cpu", predict=predict, resolution=128, steps=6)
        with patch("torch.cuda.synchronize"), patch.object(matched_pinn.time, "perf_counter",
                   side_effect=[0., 1., 2., 2., 2.4, 7.1]):
            match, final = matched_pinn.fit_batch(solver, ([1],), target=2.25, reserve=.25)
        self.assertEqual(match.updates, 2)
        self.assertAlmostEqual(match.seconds, 2.4)
        self.assertAlmostEqual(final.seconds, 6.7)
        self.assertEqual(steps, list(range(1, 7)))
        model.grid.assert_called_once_with(128)
        self.assertEqual(match.fields[0].mean(), 1.)
        self.assertEqual(final.fields[0].mean(), 0.)

    def test_matched_readout_preserves_adam_and_collocation(self):
        cfg = pinn.settings("poisson", "inverse")
        cfg.update(collocation=12, width=8, depth=2)
        xy = np.random.default_rng(42).random((2, 500, 2))
        inputs = dict(coefficients=[[1, 1, 0, 0, 0, 0, 0]]*2, seeds=[17, 18],
                      task="inverse", config=cfg, resolution=16, device="cpu",
                      coordinates=xy, measurements=xy[:, :, 0]**2)
        snapshots = []

        def observe(step, model):
            if step == 2:
                snapshots.append(model.grid(16))

        final = pinn.reconstruct(**inputs, steps=5, after_update=observe)
        self.assertEqual(len(snapshots), 1)
        for step, pair in ((2, snapshots[0]), (5, final)):
            expected = pinn.reconstruct(**inputs, steps=step)
            for x, y in zip(pair, expected):
                torch.testing.assert_close(x, y, rtol=0, atol=0)

    def test_match_coverage_and_no_duplicate_scores(self):
        inputs = (np.arange(2),)*4
        truth = np.ones((2, 2, 128, 128))
        pair = (torch.ones(1, 128, 128),)*2
        solver = Mock(task="inverse", family="poisson")
        solver.predict.return_value = {"final": pair}
        first = matched_pinn.Snapshot(pair, 3, 1.0)
        final = matched_pinn.Snapshot(pair, 5, 1.5)
        early = matched_pinn.Snapshot((2*pair[0], 2*pair[1]), 5, .9)
        with patch("torch.cuda.synchronize"), patch.object(matched_pinn, "readout_cost", return_value=.1), \
             patch.object(matched_pinn, "fit_batch", side_effect=[(first, final), (None, early)]*2):
            run = timing.trial(solver, inputs, 1, 2, Mock(), target=1., truth=truth)
        self.assertEqual(run["timed_cases"], 4)
        stats = run["comparison"]
        self.assertEqual(stats["matched_cases"], 1)
        self.assertEqual(stats["batches_before_target"], 1)
        self.assertEqual(stats["fixed_relative_l2_percent"]["mean"], 50.)
        self.assertEqual(stats["fixed_on_matched_cases_percent"]["mean"], 0.)
        self.assertEqual(stats["matched_relative_l2_percent"]["mean"], 0.)

    def test_match_at_fixed_limit_or_missed(self):
        pair = (torch.zeros(1, 128, 128),)*2
        def predict(*inputs, after_update):
            after_update(1, None)
            return {"final": pair}
        solver = SimpleNamespace(steps=1, device="cpu", predict=predict)
        with patch("torch.cuda.synchronize"), patch.object(matched_pinn.time, "perf_counter",
                   side_effect=[0., 1., 2., 2.5]):
            match, final = matched_pinn.fit_batch(solver, ([1],), target=1., reserve=.1)
            self.assertIs(match, final)
            match, final = matched_pinn.fit_batch(solver, ([1],), target=1., reserve=.1)
            self.assertIsNone(match)
            self.assertEqual(final.seconds, .5)
