"""Pure-PyTorch dynamic voxelization and pillar/voxel feature encoder."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from trajseg.math import dynamic_scatter, dynamic_voxelize, unique_voxel_indices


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

    @staticmethod
    def _apply_pfn_layer(pfn: nn.Sequential, x: Tensor) -> Tensor:
        linear, bn, act = pfn[0], pfn[1], pfn[2]
        h = linear(x)
        if isinstance(bn, nn.BatchNorm1d) and bn.training and h.shape[0] <= 1:
            h = F.batch_norm(
                h,
                bn.running_mean,
                bn.running_var,
                bn.weight,
                bn.bias,
                training=False,
                momentum=bn.momentum,
                eps=bn.eps,
            )
        else:
            h = bn(h)
        return act(h)

    def _decorate_points(
        self,
        features: Tensor,
        voxel_coords_zyx: Tensor,
        precomputed_unique: tuple[Tensor, Tensor, Tensor],
    ) -> Tensor:
        feat_parts = [features]
        if self.with_cluster_center:
            voxel_mean, _, inv = dynamic_scatter(
                features[:, :3],
                voxel_coords_zyx,
                reduce="mean",
                precomputed_unique=precomputed_unique,
            )
            feat_parts.append(features[:, :3] - voxel_mean[inv])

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

        return torch.cat(feat_parts, dim=-1)

    def forward(
        self,
        features: Tensor,
        voxel_coords_zyx: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        if features.shape[0] == 0:
            out_ch = self.pfn_layers[-1][0].out_features
            return (
                features.new_empty((0, out_ch)),
                voxel_coords_zyx.new_empty((0, 3)),
                features.new_empty((0, out_ch)),
                torch.empty((0,), dtype=torch.long, device=features.device),
            )

        precomputed = unique_voxel_indices(voxel_coords_zyx)
        x = self._decorate_points(features, voxel_coords_zyx, precomputed)
        voxel_feats = x
        unique_coors = voxel_coords_zyx
        point_feats = x
        point_to_voxel = torch.empty((0,), dtype=torch.long, device=features.device)

        for idx, pfn in enumerate(self.pfn_layers):
            point_feats = self._apply_pfn_layer(pfn, x)
            voxel_feats, unique_coors, point_to_voxel = dynamic_scatter(
                point_feats,
                voxel_coords_zyx,
                reduce=self.mode,
                precomputed_unique=precomputed,
            )
            if idx != len(self.pfn_layers) - 1:
                x = torch.cat([point_feats, voxel_feats[point_to_voxel]], dim=1)

        return voxel_feats, unique_coors, point_feats, point_to_voxel

    def forward_batch(
        self,
        features_list: Sequence[Tensor],
        coords_zyx_list: Sequence[Tensor],
    ) -> list[tuple[Tensor, Tensor, Tensor, Tensor]]:
        """Run PFN layers across the concatenated batch so BatchNorm1d aggregates batch-wide stats."""
        out_ch = self.pfn_layers[-1][0].out_features
        counts = [int(f.shape[0]) for f in features_list]
        non_empty = [i for i, n in enumerate(counts) if n > 0]
        if not non_empty:
            return [
                (
                    f.new_empty((0, out_ch)),
                    c.new_empty((0, 3)),
                    f.new_empty((0, out_ch)),
                    torch.empty((0,), dtype=torch.long, device=f.device),
                )
                for f, c in zip(features_list, coords_zyx_list, strict=True)
            ]

        # Compute unique voxel indices ONCE per sample and reuse across cluster_center & scatter.
        precomputed_list = [unique_voxel_indices(coords_zyx_list[i]) for i in non_empty]
        decorated_parts = [
            self._decorate_points(features_list[i], coords_zyx_list[i], pre)
            for i, pre in zip(non_empty, precomputed_list, strict=True)
        ]
        non_empty_counts = [counts[i] for i in non_empty]
        x_cat = torch.cat(decorated_parts, dim=0)

        results_non_empty: list[tuple[Tensor, Tensor, Tensor, Tensor]] = []
        for idx, pfn in enumerate(self.pfn_layers):
            p_cat = self._apply_pfn_layer(pfn, x_cat)
            p_splits = torch.split(p_cat, non_empty_counts, dim=0)
            next_parts: list[Tensor] = []
            results_non_empty = []
            for local_i, sample_i in enumerate(non_empty):
                p_feats = p_splits[local_i]
                v_feats, unique_coors, p2v = dynamic_scatter(
                    p_feats,
                    coords_zyx_list[sample_i],
                    reduce=self.mode,
                    precomputed_unique=precomputed_list[local_i],
                )
                results_non_empty.append((v_feats, unique_coors, p_feats, p2v))
                if idx != len(self.pfn_layers) - 1:
                    next_parts.append(torch.cat([p_feats, v_feats[p2v]], dim=1))
            if idx != len(self.pfn_layers) - 1:
                x_cat = torch.cat(next_parts, dim=0)

        non_empty_map = dict(zip(non_empty, results_non_empty, strict=True))
        out: list[tuple[Tensor, Tensor, Tensor, Tensor]] = []
        for i, (f, c) in enumerate(zip(features_list, coords_zyx_list, strict=True)):
            if i in non_empty_map:
                out.append(non_empty_map[i])
            else:
                out.append(
                    (
                        f.new_empty((0, out_ch)),
                        c.new_empty((0, 3)),
                        f.new_empty((0, out_ch)),
                        torch.empty((0,), dtype=torch.long, device=f.device),
                    )
                )
        return out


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
        voxel_feats_batch: list[Tensor] = []
        coors_batch: list[Tensor] = []
        point_feats_list: list[Tensor] = []
        point_to_voxel_list: list[Tensor] = []
        voxel_counts: list[int] = []

        pts_list = [info["points"] for info in voxel_info_list]
        coords_list = [info["voxel_coords"] for info in voxel_info_list]
        encoded = self.feature_net.forward_batch(pts_list, coords_list)

        for b_idx, (v_feats, unique_zyx, p_feats, p2v) in enumerate(encoded):
            batch_col = torch.full(
                (unique_zyx.shape[0], 1), b_idx, dtype=torch.int32, device=unique_zyx.device
            )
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
