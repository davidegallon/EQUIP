from pathlib import Path
import unittest

import numpy as np
import torch

from equip import EQUIP


ROOT = Path(__file__).resolve().parents[1]


class Inference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not any((ROOT / "pretrained" / name).is_file() for name in ("autoencoder.pt", "diffusion.pt")):
            raise unittest.SkipTest("Inference checks require the exported weight files")
        torch.set_num_threads(min(torch.get_num_threads(), 2))
        cls.model = EQUIP.from_pretrained(ROOT / "pretrained", device="cpu")

    def test_sparse_only_and_frozen_parameters(self):
        solver = self.model
        for family, task in (("poisson", "forward"), ("helmholtz", "inverse")):
            with np.load(ROOT / "examples" / (family + ".npz")) as demo:
                public = dict(family=family, task=task, coefficients=demo["coefficients"],
                              coordinates=demo["xy"], measurements=demo["values"],
                              seeds=[123], resolution=16, quick_check=True)
            result = solver.reconstruct(**public)
            self.assertEqual(tuple(result.u.shape), (16, 16))
            self.assertTrue(torch.isfinite(result.f).all())
            self.assertTrue(torch.all(result.u[[0,-1]] == 0))
            with self.assertRaises(TypeError):
                solver.reconstruct(**public, reference_fields=torch.ones(2, 16, 16))
        for model in (solver.ae, solver.edm):
            self.assertTrue(all(not p.requires_grad and p.grad is None for p in model.parameters()))

    def test_invalid_sensor_count(self):
        with self.assertRaises(ValueError):
            self.model.reconstruct(family="poisson", task="forward", coefficients=[1,1,0,0,0,0,0],
                                   coordinates=[[.1, .2]], measurements=[1,2], quick_check=True)
