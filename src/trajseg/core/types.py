"""Layer 2: Immutable core tensor containers shared across modeling, metrics, and engine."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class PointBatch:
    """Unified variable-length point cloud batch container (eliminates pack/unpack ping-pong)."""

    points: list[Tensor]
    flows: list[Tensor] | None = None
    multi_flows: list[Tensor] | None = None
    multi_flow_valid: list[Tensor] | None = None
    instance_labels: list[Tensor] | None = None
    eval_masks: list[Tensor] | None = None
    input_masks: list[Tensor] | None = None

    @property
    def batch_size(self) -> int:
        return len(self.points)

    @property
    def total_points(self) -> int:
        return sum(int(p.shape[0]) for p in self.points)

    def pin_memory(self) -> PointBatch:
        def _pin(tensors: list[Tensor] | None) -> list[Tensor] | None:
            if tensors is None:
                return None
            return [t.pin_memory() for t in tensors]

        return PointBatch(
            points=[p.pin_memory() for p in self.points],
            flows=_pin(self.flows),
            multi_flows=_pin(self.multi_flows),
            multi_flow_valid=_pin(self.multi_flow_valid),
            instance_labels=_pin(self.instance_labels),
            eval_masks=_pin(self.eval_masks),
            input_masks=_pin(self.input_masks),
        )

    def to(self, device: torch.device | str, non_blocking: bool = True) -> PointBatch:
        def _move(tensors: list[Tensor] | None) -> list[Tensor] | None:
            if tensors is None:
                return None
            return [t.to(device, non_blocking=non_blocking) for t in tensors]

        return PointBatch(
            points=[p.to(device, non_blocking=non_blocking) for p in self.points],
            flows=_move(self.flows),
            multi_flows=_move(self.multi_flows),
            multi_flow_valid=_move(self.multi_flow_valid),
            instance_labels=_move(self.instance_labels),
            eval_masks=_move(self.eval_masks),
            input_masks=_move(self.input_masks),
        )


@dataclass(frozen=True)
class SegPrediction:
    """Per-sample voxel-level & upsampled full-point segmentation outputs."""

    mask_logits: list[Tensor]        # Full-point logits [K, N_b] (for validation & inference)
    pred_masks: list[Tensor]         # Full-point probabilities [K, N_b]
    valid_masks: list[Tensor]        # Full-point bool in-range mask [N_b]
    voxel_points: list[Tensor]       # Mean 3D coordinates of each occupied voxel [V_b, 3]
    voxel_pred_masks: list[Tensor]   # Per-voxel slot probabilities [K, V_b]
    point_to_voxel: list[Tensor]     # Inverse map from valid points -> voxel index [M_b]
    valid_point_idxes: list[Tensor]  # Indices of valid points inside original cloud [M_b]
    aux_voxel_logits: list[list[Tensor]] | None = None  # Intermediate decoder layers [L-1][B] -> [K, V_b]
    voxel_logits: list[Tensor] | None = None            # Final per-voxel logits [K, V_b] when query_level=='voxel'

    @property
    def batch_size(self) -> int:
        return len(self.pred_masks)

    @property
    def total_voxels(self) -> int:
        return sum(int(v.shape[0]) for v in self.voxel_points)


@dataclass(frozen=True)
class LossOutput:
    """Structured output from `LossComposer` keeping all tensors async on GPU."""

    total: Tensor
    components: dict[str, Tensor]
    scalars: dict[str, float]
