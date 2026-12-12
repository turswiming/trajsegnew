"""Pure-PyTorch dynamic voxelization and pillar/voxel feature encoder."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import torch
import torch.nn as nn
from torch import Tensor

from trajseg.geometry.ops import dynamic_scatter, dynamic_voxelize


class DynamicVoxelizer(nn.Module):
    """Assigns each point cloud in a batch to integer 3D voxel coordinates."""

    def __init__(
        self,
        voxel_size: Sequence[float],
        point_cloud_range: Sequence[float],
    ) -> None:
        super().__init__()
        self.voxel_size = tuple(float(v) for v in voxel_size)
        self.point_cloud_range = tuple(float(v) for v in point_cloud_range)

    def forward(self, points_list: Sequence[Tensor]) -> list[dict[str, Tensor]]:
        results: list[dict[str, Tensor]] = []
        for pts in points_list:
            valid_pts, voxel_coords_zyx, valid_idx = dynamic_voxelize(
                pts, self.voxel_size, self.point_cloud_range
            )
            results.append(
                {
                    "points": valid_pts,
                    "voxel_coords": voxel_coords_zyx,
                    "point_idxes": valid_idx,
                }
            )
        return results


class DynamicPillarFeatureNet(nn.Module):
    """Point-to-voxel feature encoder using native PyTorch `dynamic_scatter`."""

    def __init__(
        self,
        in_channels: int,
        voxel_size: Sequence[float],
        point_cloud_range: Sequence[float],
        feat_channels: Sequence[int] = (16,),
        with_cluster_center: bool = True,
        with_voxel_center: bool = True,
        with_distance: bool = False,
        mode: Literal["mean", "max"] = "mean",
    ) -> None:
        super().__init__()
        self.with_cluster_center = with_cluster_center
        self.with_voxel_center = with_voxel_center
        self.with_distance = with_distance
        self.mode = mode

        self.vx, self.vy, self.vz = (float(v) for v in voxel_size)
        self.x_offset = self.vx / 2.0 + float(point_cloud_range[0])
        self.y_offset = self.vy / 2.0 + float(point_cloud_range[1])
        self.z_offset = self.vz / 2.0 + float(point_cloud_range[2])

        decorated_in = in_channels
        if with_cluster_center:
            decorated_in += 3
        if with_voxel_center:
            decorated_in += 3
        if with_distance:
            decorated_in += 1

        channels = [decorated_in, *feat_channels]
        layers: list[nn.Module] = []
        for i in range(len(channels) - 1):
            in_ch = channels[i] if i == 0 else channels[i] * 2
            out_ch = channels[i + 1]
            layers.append(
                nn.Sequential(
                    nn.Linear(in_ch, out_ch, bias=False),
                    nn.BatchNorm1d(out_ch, eps=1e-3, momentum=0.01),
                    nn.ReLU(inplace=True),
                )
            )
        self.pfn_layers = nn.ModuleList(layers)

    def forward(
        self,
        features: Tensor,
        voxel_coords_zyx: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Encode point features and scatter into unique voxels.

        Returns:
            voxel_feats: `[V, C]`
            unique_coors_zyx: `[V, 3]`
            point_feats: `[M, C]`
            point_to_voxel: `[M]` int64 index mapping each point to its row in `voxel_feats`.
        """
        if features.shape[0] == 0:
            out_ch = self.pfn_layers[-1][0].out_features
            return (
                features.new_empty((0, out_ch)),
                voxel_coords_zyx.new_empty((0, 3)),
                features.new_empty((0, out_ch)),
                torch.empty((0,), dtype=torch.long, device=features.device),
            )

        feat_parts = [features]
        if self.with_cluster_center:
            voxel_mean, _, inv = dynamic_scatter(features[:, :3], voxel_coords_zyx, reduce="mean")
            f_cluster = features[:, :3] - voxel_mean[inv]
            feat_parts.append(f_cluster)

        if self.with_voxel_center:
            f_center = features.new_empty((features.shape[0], 3))
            f_center[:, 0] = features[:, 0] - (
                voxel_coords_zyx[:, 2].to(features.dtype) * self.vx + self.x_offset
            )
            f_center[:, 1] = features[:, 1] - (
                voxel_coords_zyx[:, 1].to(features.dtype) * self.vy + self.y_offset
            )
            f_center[:, 2] = features[:, 2] - (
                voxel_coords_zyx[:, 0].to(features.dtype) * self.vz + self.z_offset
            )
            feat_parts.append(f_center)

        if self.with_distance:
            feat_parts.append(torch.linalg.norm(features[:, :3], dim=1, keepdim=True))

        x = torch.cat(feat_parts, dim=-1)
        voxel_feats = x
        unique_coors = voxel_coords_zyx
        point_feats = x
        point_to_voxel = torch.empty((0,), dtype=torch.long, device=features.device)

        for idx, pfn in enumerate(self.pfn_layers):
            point_feats = pfn(x)
            voxel_feats, unique_coors, point_to_voxel = dynamic_scatter(
                point_feats, voxel_coords_zyx, reduce=self.mode
            )
            if idx != len(self.pfn_layers) - 1:
                x = torch.cat([point_feats, voxel_feats[point_to_voxel]], dim=1)

        return voxel_feats, unique_coors, point_feats, point_to_voxel


class SparseVoxelNet(nn.Module):
    """Combines DynamicVoxelizer and DynamicPillarFeatureNet for batch sparse encoding."""

    def __init__(
        self,
        voxel_size: Sequence[float],
        grid_size_xyz: Sequence[int],
        point_cloud_range: Sequence[float],
        feat_channels: int,
    ) -> None:
        super().__init__()
        self.voxelizer = DynamicVoxelizer(voxel_size, point_cloud_range)
        self.feature_net = DynamicPillarFeatureNet(
            in_channels=3,
            voxel_size=voxel_size,
            point_cloud_range=point_cloud_range,
            feat_channels=(feat_channels,),
            mode="mean",
        )
        self.voxel_spatial_shape = [int(v) for v in grid_size_xyz]
        self.num_feature = feat_channels

    def process_batch(
        self,
        voxel_info_list: Sequence[dict[str, Tensor]],
    ) -> tuple[Tensor, Tensor, list[Tensor], list[Tensor], list[int]]:
        """Encode all samples in a batch into sparse voxel tensors + per-point mappings."""
        voxel_feats_batch: list[Tensor] = []
        coors_batch: list[Tensor] = []
        point_feats_list: list[Tensor] = []
        point_to_voxel_list: list[Tensor] = []
        voxel_counts: list[int] = []

        for b_idx, info in enumerate(voxel_info_list):
            pts = info["points"]
            coords_zyx = info["voxel_coords"]
            v_feats, unique_zyx, p_feats, p2v = self.feature_net(pts, coords_zyx)

            batch_col = torch.full(
                (unique_zyx.shape[0], 1), b_idx, dtype=torch.int32, device=unique_zyx.device
            )
            # spconv expects [batch, x, y, z] matching spatial_shape [nx, ny, nz]
            coors_bxyz = torch.cat([batch_col, unique_zyx[:, [2, 1, 0]].to(torch.int32)], dim=1)

            voxel_feats_batch.append(v_feats)
            coors_batch.append(coors_bxyz)
            point_feats_list.append(p_feats)
            point_to_voxel_list.append(p2v)
            voxel_counts.append(int(v_feats.shape[0]))

        if voxel_feats_batch:
            voxel_feats_sp = torch.cat(voxel_feats_batch, dim=0)
            coors_batch_sp = torch.cat(coors_batch, dim=0)
        else:
            device = next(self.parameters()).device
            voxel_feats_sp = torch.empty((0, self.num_feature), device=device)
            coors_batch_sp = torch.empty((0, 4), dtype=torch.int32, device=device)

        return (
            voxel_feats_sp,
            coors_batch_sp,
            point_feats_list,
            point_to_voxel_list,
            voxel_counts,
        )
