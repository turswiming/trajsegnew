"""Dataset analysis CLI (`trajseg-analyze`): flow magnitudes and instance counts."""

from __future__ import annotations

import argparse
import random
from collections.abc import Sequence

import numpy as np

from trajseg.config import load_config
from trajseg.datasets import SegValDataset, SyntheticRigidSceneDataset


def cli_main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Analyze scene flow magnitudes and instance counts.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--data_dir", type=str, default=None, help="Validation dataset directory.")
    parser.add_argument("--max_samples", type=int, default=100)
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    if args.synthetic:
        dataset = SyntheticRigidSceneDataset(num_samples=min(args.max_samples, 32))
    else:
        data_dir = args.data_dir or config.data.val_dir
        dataset = SegValDataset(
            data_dir=data_dir,
            point_cloud_range=list(config.data.point_cloud_range),
            split_quadrants=False,
        )

    num_samples = min(args.max_samples, len(dataset))
    indices = random.sample(range(len(dataset)), num_samples)

    magnitudes: list[np.ndarray] = []
    instance_counts: list[int] = []
    for idx in indices:
        sample = dataset[idx]
        flow = sample["flow"].numpy()
        magnitudes.append(np.linalg.norm(flow, axis=1))
        if "instance_label" in sample:
            labels = sample["instance_label"].numpy()
            if "eval_mask" in sample:
                labels = labels[sample["eval_mask"].numpy().astype(bool)]
            valid = np.unique(labels[labels >= 0])
            instance_counts.append(int(len(valid)))

    all_mags = np.concatenate(magnitudes) if magnitudes else np.array([0.0])
    print(f"Analyzed {num_samples} samples ({len(all_mags)} points)")
    print(
        f"Flow magnitude (m): mean={all_mags.mean():.4f}, median={np.median(all_mags):.4f}, "
        f"p90={np.percentile(all_mags, 90):.4f}, max={all_mags.max():.4f}"
    )
    if instance_counts:
        counts = np.array(instance_counts)
        print(
            f"Instances/frame: mean={counts.mean():.2f}, median={np.median(counts):.1f}, "
            f"min={counts.min()}, max={counts.max()}"
        )


if __name__ == "__main__":
    cli_main()
