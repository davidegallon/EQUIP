import unittest

import torch

from equip.models.autoencoder import Autoencoder
from equip.models.config import ModelConfig
from equip.models.diffusion import EDM, EDMArchitectureConfig


class Models(unittest.TestCase):
    def test_autoencoder_geometry_and_boundary(self):
        config = ModelConfig.tiny()
        model = Autoencoder(config)
        fields = torch.randn(2, 2, 16, 16)
        fields[1] = fields[0]
        coeff = torch.zeros(2, 7)
        coeff[:, :2] = 1
        coeff[1, 4] = -1
        latent = model.encode(fields, coeff)
        self.assertEqual(latent.shape, (2, *config.latent_shape))
        torch.testing.assert_close(latent[0], latent[1])
        xy = torch.tensor([[[0., .3], [.2, .4], [.2, 1.]]]).expand(2, -1, -1)
        decoded = model.decode(latent, xy, coeff)
        self.assertEqual(tuple(decoded.shape), (2, 3, 2))
        self.assertTrue((decoded[:, [0, 2], 0] == 0).all())
        self.assertTrue((decoded[1, [0, 2], 1] == 0).all())
        torch.testing.assert_close(decoded[0, 1], decoded[1, 1])

    def test_equation_vector_can_be_cached(self):
        cfg = ModelConfig.tiny()
        model = EDM(cfg, EDMArchitectureConfig(width=16, heads=2, depth=1))
        torch.nn.init.normal_(model.backbone.output_projection.weight)
        coeff = torch.zeros(2, 7)
        coeff[:, :2] = 1
        coeff[1, 4] = -9
        noisy = torch.randn(2, *cfg.latent_shape)
        sigma = torch.tensor([.1, 2.])
        encoded = model.prepare_equation(coeff)
        self.assertFalse(torch.allclose(encoded[0], encoded[1]))
        torch.testing.assert_close(model(noisy, sigma, coeff), model.denoise_prepared(noisy, sigma, encoded))
