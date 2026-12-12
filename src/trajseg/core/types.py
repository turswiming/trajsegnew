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
    instance_labels: list[Tensor] | None = None
    eval_masks: list[Tensor] | None = None

    @property
    def batch_size(self) -> int:
        return len(self.points)

    @property
    def total_points(self) -> int:
        return sum(int(p.shape[0]) for p in self.points)

    def to(self, device: torch.device | str, non_blocking: bool = True) -> PointBatch:
        def _move(tensors: list[Tensor] | None) -> list[Tensor] | None:
            if tensors is None:
                return None
            return [t.to(device, non_blocking=non_blocking) for t in tensors]

        return PointBatch(
            points=[p.to(device, non_blocking=non_blocking) for p in self.points],
            flows=_move(self.flows),
            multi_flows=_move(self.multi_flows),
            instance_labels=_move(self.instance_labels),
            eval_masks=_move(self.eval_masks),
        )


@dataclass(frozen=True)
class SegPrediction:
    """Per-sample segmentation model output aligned 1-to-1 with input `PointBatch`."""

    mask_logits: list[Tensor]  # Each [K, N_b]
    pred_masks: list[Tensor]   # Each [K, N_b] probabilities summing to 1 over K
    valid_masks: list[Tensor]  # Each [N_b] bool (points inside voxel grid bounds)

    @property
    def batch_size(self) -> int:
        return len(self.pred_masks)


@dataclass(frozen=True)
class LossOutput:
    """Structured output from `LossComposer` keeping all tensors async on GPU."""

    total: Tensor
    components: dict[str, Tensor]
    scalars: dict[str, float]
