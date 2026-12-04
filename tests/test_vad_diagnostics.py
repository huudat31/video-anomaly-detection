import unittest

import torch

from model.backbone import build_model
from model.cluster import EuclidDistance_Assign_Module, Space_EuclidDistance_Assign_Module
from tool.debug_vad import assignment_stats, loss_gradients, mean_pairwise_rmse, spatial_std, split_clip


class ClusteringReferenceTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)

    def test_feature_lookup_matches_euclidean_soft_assignment(self):
        module = EuclidDistance_Assign_Module(feature_dim=3, cluster_num=4, soft_assign_alpha=2.0)
        clips = torch.rand(2, 2, 2, 2, 3)
        distance, assignment, centers, reconstructed, normalized, labels = module(clips)
        tokens = module.norm(clips).reshape(2, 8, 3)
        expected_distances = torch.linalg.vector_norm(
            tokens.unsqueeze(-2) - module.cluster_center, dim=-1,
        )
        expected_assignment = torch.softmax(-2 * expected_distances, dim=-1)
        torch.testing.assert_close(distance.reshape(2, 8, 4), expected_distances)
        torch.testing.assert_close(assignment.reshape(2, 8, 4), expected_assignment)
        torch.testing.assert_close(reconstructed.reshape(2, 8, 3), expected_assignment @ module.cluster_center)
        torch.testing.assert_close(normalized, tokens.flatten(0, 1))
        torch.testing.assert_close(labels, expected_distances.argmin(dim=-1).flatten())
        self.assertEqual(centers.shape, (4, 4))

    def test_spatial_assignment_uses_centers_per_channel(self):
        module = Space_EuclidDistance_Assign_Module(
            feature_dim=3, cluster_num=4, space_size=2, soft_assign_alpha=2.0,
        )
        clips = torch.rand(2, 2, 2, 2, 3)
        distance, assignment, _, _ = module(clips, compute_center_distances=False)
        maps = module.norm(clips).permute(0, 1, 4, 2, 3).flatten(-2)
        expected_distances = torch.linalg.vector_norm(
            maps.unsqueeze(-2) - module.cluster_center, dim=-1,
        )
        self.assertEqual(distance.shape, (2, 2, 3, 4))
        torch.testing.assert_close(distance, expected_distances)
        torch.testing.assert_close(assignment, torch.softmax(-2 * expected_distances, dim=-1))


class DiagnosticTests(unittest.TestCase):
    def test_identical_outputs_can_hide_different_targets(self):
        constant = torch.full((1, 3, 1, 8, 8), 0.4)
        textured = torch.arange(64, dtype=torch.float32).reshape(1, 1, 1, 8, 8) / 63
        self.assertEqual(mean_pairwise_rmse([constant, constant]), 0.0)
        self.assertEqual(spatial_std(constant), 0.0)
        self.assertGreater(mean_pairwise_rmse([textured, 1 - textured]), 0.5)
        self.assertGreater(spatial_std(textured), 0.25)

    def test_assignment_stats_distinguish_single_center_and_uniform_ties(self):
        selected = assignment_stats(torch.tensor([[0.0, 1.0, 0.0]]).repeat(3, 1))
        uniform = assignment_stats(torch.full((3, 3), 1 / 3))
        self.assertEqual(selected["distinct_top1_centers"], 1)
        self.assertEqual(selected["effective_centers_per_token"], 1.0)
        self.assertAlmostEqual(uniform["mean_top1_probability"], 1 / 3)
        self.assertAlmostEqual(uniform["effective_centers_per_token"], 3.0)

    def test_prediction_split_uses_the_unseen_fifth_frame(self):
        frames = torch.arange(5).reshape(1, 1, 5, 1, 1)
        inputs, target = split_clip(frames, "pred")
        self.assertEqual(inputs.flatten().tolist(), [0, 1, 2, 3])
        self.assertEqual(target.item(), 4)


class ModelGradientTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def test_warmup_detaches_clustering_then_joint_reaches_encoder(self):
        torch.manual_seed(3)
        model = build_model({
            "mode": "pred", "loss_profile": "balanced", "depths": [1, 1],
            "feature_centers": 8, "spatial_centers": 3,
        }).eval()
        model.cluster_on()
        clip = torch.rand(1, 3, 5, 224, 224)
        with torch.backends.mkldnn.flags(enabled=False):
            warmup = loss_gradients(model, clip, "pred")
            model.encoder_compatness()
            joint = loss_gradients(model, clip, "pred")
        for kind in ("feature", "spatial"):
            self.assertIsNone(warmup[kind]["grad_l2_by_group"]["encoder"])
            self.assertGreater(joint[kind]["grad_l2_by_group"]["encoder"], 0)
        self.assertGreater(warmup["feature"]["grad_l2_by_group"]["cluster1_centers"], 0)
        self.assertGreater(warmup["spatial"]["grad_l2_by_group"]["space_cluster_centers"], 0)
        self.assertGreater(warmup["pixel"]["grad_l2_by_group"]["encoder"], 0)
        self.assertGreater(joint["pixel"]["grad_l2_by_group"]["encoder"], 0)

    def test_recon_and_pred_keep_their_video_shapes(self):
        torch.manual_seed(3)
        clip = torch.rand(1, 3, 4, 224, 224)
        with torch.inference_mode(), torch.backends.mkldnn.flags(enabled=False):
            for mode, frames in (("recon", 4), ("pred", 1)):
                model = build_model({
                    "mode": mode, "depths": [1, 1], "feature_centers": 8, "spatial_centers": 3,
                }).eval()
                model.encoder_compatness()
                output, feature_loss, spatial_loss, *_ = model(clip)
                self.assertEqual(output.shape, (1, 3, frames, 224, 224))
                self.assertTrue(torch.isfinite(output).all().item())
                self.assertTrue(torch.isfinite(feature_loss).item())
                self.assertTrue(torch.isfinite(spatial_loss).item())


if __name__ == "__main__":
    unittest.main()
