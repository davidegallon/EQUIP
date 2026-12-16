"""Numerical checks for the autoencoder validation table."""
from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np
import torch

from configs import FAMILIES
from equip.data.dataset import fd_denominators
from equip.training.train_autoencoder import format_validation, validate, validation_dataset


class PolynomialDecoder:
    """Physical fields u=3x²+4y² and f=-9, in normalized channels."""

    def encode(self, fields, coefficients):
        return fields

    def prepare_context(self, latent, coefficients):
        return latent

    def decode_context(self, context, coords):
        x, y = coords.unbind(-1)
        return torch.stack(((3*x.square()+4*y.square())/2, torch.full_like(x, -9/4)), dim=-1)


class Validation(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "fields.h5"
        self.cache = Path(temp.name) / "energy.npz"
        n = len(FAMILIES)
        split = np.tile([0, 1, 1, 2], n)
        axis = np.linspace(0, 1, 9)
        self.info = dict(split=split, family=np.repeat(np.arange(n), 4), axis=axis,
                         identity="fixture", fixed=np.zeros(4*n, dtype=bool),
                         scales=np.tile([2., 4.], (n, 1)), gradient_scales=np.ones((n, 2)))
        self.cfg = dict(seed=12345, validation_per_family=1, validation_queries=4,
                        validation_derivative_points=4, validation_chunk=2)
        # A nonfinite test field ensures FD caching never reads test references.
        factors = np.tile([1., 1., 2., np.nan], n)
        x, y = np.meshgrid(axis, axis, indexing="ij")
        u = x**2 + 2*y**2
        f = np.full_like(u, -6.)
        xy = np.array([[.25, .75], [.5, .25], [.75, .5], [.5, .5]])
        x, y = xy.T
        with h5py.File(self.path, "w") as h:
            h["fields"] = (factors[:, None, None, None] * np.stack((u, f))).astype("f4")
            h["coefficients"] = np.tile([1, 1, 0, 0, 0, 0, 0], (4*n, 1))
            h["query_coords"] = np.tile(xy, (4*n, 1, 1))
            h["query_values"] = factors[:, None, None] * np.stack((x**2+2*y**2, -6+0*x), -1)
            h["query_gradients"] = factors[:, None, None] * np.stack((2*x, 4*y), -1)

    def test_derivative_table(self):
        denoms = fd_denominators(self.path, self.info, 1e-4, self.cache)
        data = validation_dataset(self.path, self.info, self.cfg, denoms, full=True)
        self.addCleanup(data.close)
        result = validate(PolynomialDecoder(), "cpu", data, self.cfg)
        for group in result["by_family"].values():
            self.assertEqual(group["count"], 2)
            mean = group["mean"]
            # Per-case relative errors are (2, 1) and (1/2, 0) along x and y.
            for name, expected in (("ux", 1.25), ("uy", .5), ("uxx", 1.25), ("uyy", .5)):
                self.assertAlmostEqual(mean[f"fd_{name}_normalized_rmse"], expected)
            self.assertAlmostEqual(mean["ux_relative_l2"], 1.25)
            self.assertAlmostEqual(mean["uy_relative_l2"], .5)
            self.assertAlmostEqual(mean["f_relative_l2"], .375)
            self.assertAlmostEqual(mean["operator_relative_l2"], .75)
        self.assertAlmostEqual(result["score"], .75)
        self.assertEqual(np.shape(result["gradients"]), (len(FAMILIES), 2))
        self.assertIn("125.0000 | 50.0000 | 125.0000 | 50.0000", format_validation(result))

    def test_training_floors_and_cache(self):
        # The second validation field is twice as large, hence four times the energy.
        with h5py.File(self.path, "r+") as h:
            h["fields"][1, 0] = 0.
        denoms = fd_denominators(self.path, self.info, .1, self.cache)
        np.testing.assert_allclose(denoms[1], .1 * denoms[0])
        np.testing.assert_allclose(denoms[2], 4 * denoms[0])
        np.testing.assert_array_equal(denoms[3], 0.)
        cached = fd_denominators(self.path, self.info, .2, self.cache)
        np.testing.assert_allclose(cached[1], .2 * denoms[0])
        data = validation_dataset(self.path, self.info, self.cfg, denoms)
        self.assertEqual(len(data), len(FAMILIES))
        self.assertTrue((self.info["split"][data.rows] == 1).all())
