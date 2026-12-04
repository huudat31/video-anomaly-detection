from types import SimpleNamespace

import torch
import torch.nn as nn
from einops import rearrange

from model import swin_decoder_predict, swin_transformer
from model.cluster import EuclidDistance_Assign_Module, Space_EuclidDistance_Assign_Module


class Mymodel(nn.Module):
    def __init__(
        self, args, iscluster=False, ispredict=False, *,
        clustering="dual", branches="both", depths=(3, 6),
        feature_centers=1024, spatial_centers=128, loss_profile="source",
        feature_query="replace", query_weight=0.5, prediction_head="direct",
    ):
        super().__init__()
        self.clustering = clustering
        self.iscluster = iscluster and clustering != "none"
        self.isCompactness = False
        self.loss_profile = loss_profile
        if feature_query not in {"replace", "loss-only", "blend"} or not 0 <= query_weight <= 1:
            raise ValueError("Invalid feature query or query weight")
        if prediction_head not in {"direct", "residual"} or (prediction_head == "residual" and not ispredict):
            raise ValueError("The residual head is available for next-frame prediction")
        self.feature_query = feature_query
        self.query_weight = query_weight
        self.prediction_head = prediction_head
        self.encoder = swin_transformer.SwinTransformer3D(
            patch_size=args.patch_size, depths=depths, branches=branches,
        )
        self.decoder = swin_decoder_predict.SwinDecoder(
            in_chans=192, patch_size=args.patch_size, ispredict=ispredict,
            depths=depths[::-1], branches=branches,
        )
        self.cluster1 = EuclidDistance_Assign_Module(
            feature_dim=192, cluster_num=feature_centers, soft_assign_alpha=16.0,
        )
        self.space_cluster = Space_EuclidDistance_Assign_Module(
            feature_dim=192, cluster_num=spatial_centers,
            soft_assign_alpha=32.0, space_size=28,
        )
        self.cluster1.requires_grad_(False)
        self.space_cluster.requires_grad_(False)
        self.norm = nn.LayerNorm(192)
        if prediction_head == "residual":
            output_layer = self.decoder.patchdebed.proj[-1]
            nn.init.zeros_(output_layer.weight)
            nn.init.zeros_(output_layer.bias)

    def cluster_loss_on(self):
        self.iscluster = self.clustering != "none"

    def cluster_on(self):
        self.cluster_loss_on()
        for name, parameter in self.named_parameters():
            feature = name.startswith("cluster1.") and self.iscluster
            spatial = name.startswith("space_cluster.") and self.clustering == "dual"
            if (feature or spatial) and not name.endswith("identity_matrix"):
                parameter.requires_grad_(True)

    def cluster_center_on(self):
        for name, parameter in self.named_parameters():
            if name.endswith("cluster_center"):
                parameter.requires_grad_(True)

    def cluster_center_off(self):
        for name, parameter in self.named_parameters():
            if name.endswith("cluster_center"):
                parameter.requires_grad_(False)

    def encoder_compatness(self):
        self.isCompactness = True

    def _cluster_cost(self, distance, assignment, vector_dim):
        if self.loss_profile == "balanced":
            return (assignment * distance.square()).sum(dim=-1).mean() / vector_dim
        if self.loss_profile == "paper":
            return (assignment * distance.square()).sum()
        return torch.norm(distance * assignment)

    def forward(self, inputs, *, compute_losses=True):
        x, x_dec, x_drec = self.encoder(inputs)
        x = rearrange(x, "B C D H W -> B D H W C")
        cluster_loss = None
        spatial_loss = None
        use_query = self.iscluster and self.isCompactness and self.feature_query != "loss-only"
        feature = None
        feature_label = None
        if self.iscluster and (compute_losses or use_query):
            latent = x if self.isCompactness else x.detach()
            # Distance, soft assignment, and centroid lookup stay in FP32 under AMP.
            with torch.autocast(device_type=latent.device.type, enabled=False):
                if latent.dtype in (torch.float16, torch.bfloat16):
                    latent = latent.float()
                distance, assign, _, clustered, feature, feature_label = self.cluster1(
                    latent, compute_center_distances=False, compute_labels=compute_losses,
                )
                if compute_losses:
                    cluster_loss = self._cluster_cost(distance, assign, self.cluster1.feature_dim)
                    if self.clustering == "dual":
                        spatial_input = latent if self.loss_profile == "source" else clustered
                        distance, assign, _, _ = self.space_cluster(
                            spatial_input, compute_center_distances=False,
                        )
                        spatial_loss = self._cluster_cost(distance, assign, self.space_cluster.space_size)
            if use_query and self.feature_query == "blend":
                x = torch.lerp(x, clustered.to(x.dtype), self.query_weight)
            elif use_query:
                x = clustered
        elif compute_losses:
            feature = rearrange(x, "B D H W C -> (B D H W) C")
            feature_label = torch.zeros(feature.shape[0], device=x.device)

        output = self.decoder(self.norm(x), x_dec, x_drec)
        if self.prediction_head == "residual":
            output = inputs[:, :, -1:] + output
        return output, cluster_loss, spatial_loss, 0, 0, feature, feature_label


def build_model(config):
    args = SimpleNamespace(patch_size=tuple(config.get("patch_size", (2, 4, 4))))
    return Mymodel(
        args, iscluster=config.get("clustering", "dual") != "none",
        ispredict=config["mode"] == "pred", clustering=config.get("clustering", "dual"),
        branches=config.get("branches", "both"), depths=tuple(config.get("depths", (3, 6))),
        feature_centers=config.get("feature_centers", 1024),
        spatial_centers=config.get("spatial_centers", 128),
        loss_profile=config.get("loss_profile", "source"),
        feature_query=config.get("feature_query", "replace"),
        query_weight=config.get("query_weight", 0.5),
        prediction_head=config.get("prediction_head", "direct"),
    )
