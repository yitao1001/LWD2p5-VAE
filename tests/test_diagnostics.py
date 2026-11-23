import unittest

import numpy as np
import torch

from lwd_vae.diagnostics.geometry import Geometry
from lwd_vae.diagnostics.latent import directional_change, optimize_codes


class DiagnosticTests(unittest.TestCase):
    def metrics(self, a, b, palette=(0, 1)):
        g = Geometry(dict(nz=16, z_bounds_ft=[0, 16 / 12]))
        g.observe(
            np.repeat(a[:, None], 2, 1),
            np.repeat(b[:, None], 2, 1),
            {
                "sample_id": "val:0",
                "parameters": {
                    "palette_log10rho": list(palette),
                    "visible_layers": [{"palette_index": 0}, {"palette_index": 1}],
                },
            },
        )
        return g.summary()

    def test_physical_interface_and_bed_metrics(self):
        actual = np.zeros(16)
        actual[5:8] = 1
        same = self.metrics(actual, actual)
        self.assertEqual(same["matched"], 4)
        self.assertEqual(same["layers"]["1–3"]["contrast_ratio"]["median"], 1)
        shift = self.metrics(actual, np.roll(actual, 2))
        self.assertAlmostEqual(shift["signed_offset_in"]["median"], 2)
        self.assertAlmostEqual(shift["layers"]["1–3"]["signed_thickness_error_in"]["median"], 0)
        thin = actual.copy()
        thin[7] = 0
        self.assertEqual(
            self.metrics(actual, thin)["layers"]["1–3"]["signed_thickness_error_in"]["median"], -1
        )
        self.assertEqual(self.metrics(actual, actual * 0)["layers"]["1–3"]["missed_fraction"], 1)
        self.assertEqual(self.metrics(actual, actual, (0, 0.5, 1))["eligible"], 0)
        self.assertEqual(self.metrics(actual * 0, actual * 0, ())["true_edges"], 0)

    def test_projection_and_sensitivity_of_linear_decoder(self):
        layer = torch.nn.Linear(3, 3, bias=False)
        with torch.no_grad():
            layer.weight.copy_(torch.eye(3) * 2)
        saved = layer.weight.detach().clone()
        z = torch.zeros(1, 3)
        direction = torch.tensor([[1.0, 0.0, 0.0]])
        change = directional_change(layer, z, direction, 0.01)
        torch.testing.assert_close(change, directional_change(layer, z, direction, 0.5))
        self.assertTrue(torch.equal(change[0], -change[1]))
        best, traces = optimize_codes(layer, torch.ones(1, 3), z, 10)
        self.assertGreater(traces[0, 0], traces[0, -1])
        self.assertGreater(best.norm().item(), 0)
        torch.testing.assert_close(saved, layer.weight)
        self.assertIsNone(layer.weight.grad)
