"""I/O helpers for saving segmentation predictions."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from torch import Tensor


def save_segmentation_results(
    pcs_list: Sequence[Tensor],
    masks_list: Sequence[Tensor],
    flows_list: Sequence[Tensor],
    output_dir: str | Path,
    step: int,
    batch_idx: int = 0,
) -> Path | None:
    """Save point cloud, predicted mask probabilities, argmax labels, and flow as `.npz`."""
    if batch_idx >= len(pcs_list):
        return None

    save_dir = Path(output_dir) / f"step_{step:06d}"
    save_dir.mkdir(parents=True, exist_ok=True)

    pc = pcs_list[batch_idx].detach().cpu().numpy()
    mask = masks_list[batch_idx].detach().cpu().numpy()
    flow = flows_list[batch_idx].detach().cpu().numpy()
    seg_labels = np.argmax(mask, axis=0)

    np.savez(
        save_dir / "sample.npz",
        points=pc,
        mask_probs=mask,
        seg_labels=seg_labels,
        flow=flow,
    )
    return save_dir
