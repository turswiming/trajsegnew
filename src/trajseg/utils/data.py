"""Point cloud batch preparation utilities (Single Source of Truth)."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor


def collate_point_batch(batch: Sequence[dict]) -> dict[str, list]:
    """Collate variable-length point cloud samples into lists."""
    if not batch:
        return {}
    keys = batch[0].keys()
    return {k: [ sample[k] for sample in batch if k in sample ] for k in keys}


def prepare_point_dict(
    pcs_list: list[Tensor] | Tensor,
    device: torch.device | str,
) -> dict[str, Tensor]:
    """Pack a list of `[N_i, 3]` point clouds into a flattened batch dictionary."""
    if isinstance(pcs_list, list):
        moved = [pc.to(device) for pc in pcs_list]
        coords = torch.cat(moved, dim=0) if moved else torch.empty((0, 3), device=device)
        batch_indices = [
            torch.full((pc.shape[0],), idx, dtype=torch.long, device=device)
            for idx, pc in enumerate(moved)
        ]
        batch = (
            torch.cat(batch_indices, dim=0)
            if batch_indices
            else torch.empty((0,), dtype=torch.long, device=device)
        )
    else:
        coords = pcs_list.to(device)
        batch = torch.zeros(coords.shape[0], dtype=torch.long, device=device)

    return {
        "coord": coords,
        "feat": coords,
        "batch": batch,
    }
