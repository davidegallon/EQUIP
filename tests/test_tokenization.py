import unittest

import torch

from equip.physics.tokenization import EquationTokenizer, parse, evaluate_residual
from equip.physics.operators import residual_from_derivatives
from equip.physics.derivatives import derivatives_from_predictions


class Tokenization(unittest.TestCase):
    def test_decoded_expressions_equal_physical_residual(self):
        coeff = torch.tensor([[1., .75, 0, 0, 0, 0, 0],
                              [1., 1., 0, 0, -9, 0, 0],
                              [.03, .04, 1., -.2, 1, 0, 0],
                              [.01, .003, 0, 0, -0.02, 0, 7],
                              [.02, .014, 0, 0, 2, -1., 3],
                              [.03, .02, -.4, .2, 3, -2, 4]], dtype=torch.float64)
        ids, numbers, mask = EquationTokenizer()(coeff)
        for i in range(len(coeff)):
            xy = torch.rand(1, 8, 2, dtype=torch.float64, requires_grad=True)
            x, y = xy.unbind(-1)
            u, f = x**3 * y + x * torch.sin(y), torch.cos(x + y)
            tree = parse(ids[i], numbers[i], mask[i])
            via_tokens = evaluate_residual(tree, xy, u, f)
            physical = derivatives_from_predictions(torch.stack((u, f), -1), xy, (1., 1.))
            torch.testing.assert_close(via_tokens, residual_from_derivatives(physical, coeff[i:i+1]))
