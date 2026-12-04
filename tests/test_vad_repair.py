"""Checks for the opt-in repair and loss-free inference on fixed clips."""
import unittest

import torch

from model.backbone import build_model


class VadRepairTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(0)
        cls.clips = torch.rand(2, 3, 4, 224, 224)
        cls.config = dict(mode="pred", depths=(1, 1), feature_centers=8, spatial_centers=4)

    def test_residual_head_initially_preserves_input_variation(self):
        model = build_model(dict(self.config, prediction_head="residual")).eval()
        model.encoder_compatness()
        with torch.inference_mode():
            prediction, *_ = model(self.clips, compute_losses=False)
        torch.testing.assert_close(prediction, self.clips[:, :, -1:], rtol=0, atol=0)
        self.assertGreater((prediction[0] - prediction[1]).abs().mean().item(), 0.1)

    def test_loss_free_inference_preserves_prediction(self):
        with torch.inference_mode():
            for query in ("replace", "loss-only", "blend"):
                config = dict(self.config, feature_query=query, loss_profile="balanced")
                model = build_model(config).eval()
                model.encoder_compatness()
                with self.subTest(query=query):
                    expected, feature, spatial, *_ = model(self.clips[:1])
                    self.assertTrue(torch.isfinite(feature) and torch.isfinite(spatial))
                    handle = model.space_cluster.register_forward_pre_hook(
                        lambda *_: self.fail("Spatial clustering ran during prediction-only inference")
                    )
                    try:
                        actual, feature, spatial, *_ = model(self.clips[:1], compute_losses=False)
                    finally:
                        handle.remove()
                    self.assertIsNone(feature)
                    self.assertIsNone(spatial)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_balanced_cluster_loss_is_batch_average(self):
        model = build_model(dict(self.config, loss_profile="balanced"))
        distances = torch.tensor([[[1.0, 2.0]], [[3.0, 4.0]]])
        weights = torch.softmax(-distances, dim=-1)
        separate = torch.stack([
            model._cluster_cost(d, w, 4) for d, w in zip(distances, weights)
        ]).mean()
        together = model._cluster_cost(distances, weights, 4)
        torch.testing.assert_close(together, separate)


if __name__ == "__main__":
    unittest.main()
