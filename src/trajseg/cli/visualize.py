"""BEV visualization CLI (`trajseg-viz`)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from trajseg.config import load_config  # noqa: E402
from trajseg.datasets import SegValDataset, SyntheticRigidSceneDataset  # noqa: E402


def save_bev_plot(
    points: np.ndarray | torch.Tensor,
    save_path: Path,
    flow: np.ndarray | torch.Tensor | None = None,
    labels: np.ndarray | torch.Tensor | None = None,
    title: str = "BEV",
) -> None:
    pts = points.detach().cpu().numpy() if isinstance(points, torch.Tensor) else points
    fig, ax = plt.subplots(figsize=(10, 10))

    if labels is not None:
        lbl = labels.detach().cpu().numpy() if isinstance(labels, torch.Tensor) else labels
        ax.scatter(pts[:, 0], pts[:, 1], c=lbl, cmap="tab20", s=1.0, alpha=0.8)
    else:
        ax.scatter(pts[:, 0], pts[:, 1], c="steelblue", s=0.8, alpha=0.6)

    if flow is not None:
        fl = flow.detach().cpu().numpy() if isinstance(flow, torch.Tensor) else flow
        step = max(1, len(pts) // 1000)
        mag = np.linalg.norm(fl[::step, :2], axis=1)
        ax.quiver(
            pts[::step, 0],
            pts[::step, 1],
            fl[::step, 0],
            fl[::step, 1],
            mag,
            cmap="hot",
            angles="xy",
            scale_units="xy",
            scale=1.0,
            width=0.002,
            alpha=0.8,
        )

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_title(title)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def cli_main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Save BEV visualizations of dataset samples.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--data_dir", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default="bev_visualizations")
    parser.add_argument("--num_samples", type=int, default=5)
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    if args.synthetic:
        dataset = SyntheticRigidSceneDataset(num_samples=args.num_samples)
    else:
        dataset = SegValDataset(
            data_dir=args.data_dir or config.data.val_dir,
            point_cloud_range=list(config.data.point_cloud_range),
            split_quadrants=False,
            max_samples=args.num_samples,
        )

    out_dir = Path(args.output_dir)
    for i in range(min(args.num_samples, len(dataset))):
        sample = dataset[i]
        save_bev_plot(
            sample["pc"],
            out_dir / f"bev_sample_{i:03d}.png",
            flow=sample.get("flow"),
            labels=sample.get("instance_label"),
            title=f"Sample {i}",
        )
    print(f"Saved BEV plots to {out_dir}")


if __name__ == "__main__":
    cli_main()
