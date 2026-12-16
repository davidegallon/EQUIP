import unittest
from pathlib import Path

import torch
import yaml

from data_generation.coefficients import plan, spectral_gap
from equip.physics.derivatives import derivatives_from_predictions
from equip.physics.operators import residual_from_derivatives


class Physics(unittest.TestCase):
    def test_operator_screening_preserves_the_mixture(self):
        config = Path(__file__).resolve().parents[1] / "configs" / "dataset.yaml"
        cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
        cfg["family_counts"] = dict.fromkeys(cfg["family_counts"], 200)
        rows = plan(cfg)
        self.assertEqual(len({r["source_seed"] for r in rows}), 1200)
        for family in cfg["family_counts"]:
            group = [r for r in rows if r["family"] == family]
            self.assertEqual(sum(r["ax"] == r["ay"] for r in group), 50)
            self.assertEqual([sum(r["split"] == n for r in group) for n in range(3)], [180,10,10])
        helm = [r for r in rows if r["family"] == "helmholtz"]
        self.assertEqual(sum(r["c"] == -1 and r["ax"] == r["ay"] == 1 for r in helm), 20)
        for row in helm:
            k = (-row["c"]) ** .5
            self.assertTrue(1 <= k <= 7)
            self.assertGreaterEqual(spectral_gap(row["ax"], row["ay"], k), 1.5*k)

    def test_polynomial_field_in_physical_units(self):
        xy = torch.rand(2, 16, 2, dtype=torch.float64, requires_grad=True)
        x, y = xy.unbind(-1)
        u = 3*x**2 + 5*x*y - 2*y**2
        f = -6 + 4*.75 + .2*(6*x + 5*y) - .3*(5*x - 4*y) + 2*u - u**2 + 8*u**3
        scales = xy.new_tensor([[.2, 3.], [1., .05]])
        data = torch.stack((u, f), -1) / scales[:, None]
        values = derivatives_from_predictions(data, xy, scales)
        coeff = xy.new_tensor([[1., .75, .2, -.3, 2., -1., 8.]]).expand(2, -1)
        error = residual_from_derivatives(values, coeff)
        torch.testing.assert_close(error, torch.zeros_like(u), atol=1e-10, rtol=0)
        torch.testing.assert_close(values["uxx"], torch.full_like(u, 6))
        torch.testing.assert_close(values["uyy"], torch.full_like(u, -4))
