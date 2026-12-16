"""CPU contract checks for optional GPU timing adapters, using small stand-ins."""
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from benchmarks import external_timing as external


class ExternalTimingTest(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(method="fundps", family="poisson", task="forward",
                                    external_root=Path.cwd(), checkpoint=None,
                                    device="cpu", trust_external_code=True)
        self.n = 128
        x, y = np.divmod(np.arange(500), self.n)
        self.coords = (np.stack((x, y), -1)[None] / (self.n-1)).astype(np.float32)
        self.values = np.arange(500, dtype=np.float32)[None]
        self.coeff = [[1., 1., 0., 0., 0., 0., 0.]]

    def test_explicit_opt_in(self):
        self.args.trust_external_code = False
        for method in ("fundps", "diffusionpde"):
            self.args.method = method
            with self.assertRaisesRegex(ValueError, "trust-external-code"):
                external.ExternalTiming(self.args, self.n)

    def test_reject_mismatched_grid(self):
        with self.assertRaisesRegex(ValueError, "external grid"):
            external.ExternalTiming(self.args, 256)

    def test_axis_sign_and_source_grid(self):
        for method, task, sampler in (("fundps", "forward", "_FunDPS"),
                                      ("diffusionpde", "inverse", "_DiffusionPDE")):
            self.args.method, self.args.task = method, task
            with patch.object(external, sampler) as factory:
                fake = factory.return_value
                fake.recipe = {}
                a = torch.arange(self.n**2).reshape(self.n, self.n).float()
                fake.run.return_value = torch.stack((a, 2*a))[None]
                adapter = external.ExternalTiming(self.args, self.n)
                pred = adapter.predict([25], self.coeff, self.coords, self.values)
                u, f = pred["final"]
                self.assertEqual(adapter.recipe["output_resampling"], "none")
                self.assertEqual(u.shape, (1, 128, 128))
                torch.testing.assert_close(u[0], 2*a.T, rtol=0, atol=0)
                torch.testing.assert_close(f[0], -a.T, rtol=0, atol=0)
                ids, values, seeds, warmup = fake.run.call_args.args
                self.assertFalse(warmup)
                self.assertEqual(ids[0, 1].item(), self.n)
                self.assertEqual(values[0, 1].item(), -1 if task == "forward" else 1)
                self.assertEqual(seeds, [419901003 if task == "forward" else 3131031081])
                wrong = self.coords.copy()
                wrong[0, 0, 1] = .5
                with self.assertRaisesRegex(ValueError, "grid node"):
                    adapter.predict([25], self.coeff, wrong, self.values)

    def test_fundps_observations(self):
        norm = SimpleNamespace(normalize=lambda tensor: tensor * 3)
        idx = torch.tensor([[2, 0]])
        y = torch.tensor([[4., 1.]])
        obs = external._Observation(idx, y, 1, norm, lambda r, n: r.square().sum()/n)
        pred = torch.tensor([[[[9., 8., 7.]], [[1., 0., 5.]]]])
        self.assertAlmostEqual(obs.get_observation_loss(pred).item(), 4.5)

    def test_fundps_sampling_preserves_rng_and_step_budget(self):
        wrapper = external._FunDPS.__new__(external._FunDPS)
        wrapper.recipe = {"iterations": 500}
        wrapper.channel = 1
        wrapper.dps = SimpleNamespace(tqdm=range)
        wrapper.kernel = SimpleNamespace(sample=lambda n: torch.randn(n, 2, self.n, self.n))
        wrapper.loss, wrapper.physics = None, object()
        solver = wrapper.solver = SimpleNamespace(normalizer=SimpleNamespace(normalize=lambda x: x))
        solver.generate_single_batch = lambda obs: (solver.generate_latents(), None)
        idx, values = external._sensors(self.coords, self.values, 1, self.n, 1, "cpu")
        before = torch.get_rng_state()
        single = wrapper.run(idx, values, [5], True)
        self.assertEqual(solver.num_steps, 4)
        pair = wrapper.run(idx.repeat(2, 1), values.repeat(2, 1), [3, 5], False)
        torch.testing.assert_close(single, pair[1:])
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertEqual(solver.num_steps, 500)
        self.assertIs(wrapper.dps.tqdm, range)
        self.assertFalse(hasattr(solver, "generate_latents"))

    def test_poisson_guidance_is_independent_per_case(self):
        class Denoiser:
            def __call__(self, x, sigma, class_labels):
                return .6*x

            def round_sigma(self, sigma):
                return sigma

        sampler = external._DiffusionPDE.__new__(external._DiffusionPDE)
        sampler.levels = torch.linspace(1., 0., 11, dtype=torch.float64)
        sampler.recipe = dict(iterations=10, observation_weight=.5, pde_weight=.01)
        sampler.net = Denoiser()
        sampler.size = self.n
        sampler.device = torch.device("cpu")
        idx, y = external._sensors(self.coords, self.values, 1, self.n, 0, "cpu")
        for channel in (0, 1):
            sampler.channel = channel
            batched = sampler.run(idx.repeat(2, 1), y.repeat(2, 1), [1, 2], False)
            independent = torch.cat([sampler.run(idx, y, [seed], False) for seed in (1, 2)])
            torch.testing.assert_close(batched, independent)
            self.assertFalse(batched.requires_grad)
