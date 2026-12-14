"""Collation into `PointBatch` and LightningDataModule."""

from __future__ import annotations

import math
from typing import Any

import lightning as L
import torch
from torch.utils.data import DataLoader

from trajseg.core import ExperimentConfig, PointBatch
from trajseg.engine.data.augment import RigidAugment3DDataset
from trajseg.engine.data.av2 import SegTrainDataset, SegValDataset
from trajseg.engine.data.synthetic import SyntheticRigidSceneDataset


def collate_point_batch(samples: list[dict[str, torch.Tensor]]) -> PointBatch:
    """Collate variable-length point cloud sample dicts directly into an immutable `PointBatch`."""
    has_multi_flows = any("multi_flows" in s for s in samples)
    multi_flows: list[torch.Tensor] | None = None
    multi_flow_valid: list[torch.Tensor] | None = None
    if has_multi_flows:
        first_mf = next(s["multi_flows"] for s in samples if "multi_flows" in s)
        n_horizons = int(first_mf.shape[0])
        multi_flows = []
        multi_flow_valid = []
        for s in samples:
            if "multi_flows" in s:
                mf = s["multi_flows"]
                multi_flows.append(mf)
                if "multi_flow_valid" in s:
                    multi_flow_valid.append(s["multi_flow_valid"].bool())
                else:
                    multi_flow_valid.append(torch.ones((int(mf.shape[0]),), dtype=torch.bool))
            else:
                multi_flows.append(s["pc"].new_zeros((n_horizons, s["pc"].shape[0], 3)))
                multi_flow_valid.append(torch.zeros((n_horizons,), dtype=torch.bool))

    return PointBatch(
        points=[s["pc"] for s in samples],
        flows=[s["flow"] for s in samples] if "flow" in samples[0] else None,
        multi_flows=multi_flows,
        multi_flow_valid=multi_flow_valid,
        instance_labels=[s["instance_label"] for s in samples]
        if "instance_label" in samples[0]
        else None,
        eval_masks=[s["eval_mask"] for s in samples] if "eval_mask" in samples[0] else None,
        input_masks=[s["input_mask"] for s in samples] if "input_mask" in samples[0] else None,
    )


class SegmentationDataModule(L.LightningDataModule):
    """LightningDataModule producing `PointBatch` instances for train and validation."""

    def __init__(self, config: ExperimentConfig, use_synthetic: bool = False) -> None:
        super().__init__()
        self.config = config
        self.use_synthetic = use_synthetic
        self.train_dataset: Any = None
        self.val_dataset: Any = None

    def _maybe_wrap_augment(self, dataset: Any) -> Any:
        aug = self.config.data.augment
        if not aug.enabled:
            return dataset
        return RigidAugment3DDataset(
            dataset,
            flip_xy=aug.flip_xy,
            flip_y=aug.flip_y,
            rot_z_rad=math.radians(aug.rot_z_deg),
            scale_jitter=aug.scale_jitter,
            trans_xy=aug.trans_xy,
            trans_z=aug.trans_z,
        )

    def setup(self, stage: str | None = None) -> None:
        data_cfg = self.config.data

        if self.use_synthetic:
            base_train: Any = SyntheticRigidSceneDataset(num_samples=16, seed=self.config.seed)
            self.train_dataset = self._maybe_wrap_augment(base_train)
            self.val_dataset = SyntheticRigidSceneDataset(
                num_samples=4, seed=self.config.seed + 100
            )
            return

        if stage in (None, "fit"):
            traj_steps = (
                list(self.config.loss.trajectory.steps)
                if self.config.loss.trajectory_weight > 0.0
                else []
            )
            base_train = SegTrainDataset(
                data_dir=data_cfg.train_dir,
                point_cloud_range=data_cfg.point_cloud_range,
                max_samples=data_cfg.max_train_samples,
                trajectory_steps=traj_steps,
                h5_cache_size=data_cfg.h5_cache_size,
                remove_ground=data_cfg.remove_ground,
                ground_sensor_height=data_cfg.ground_sensor_height,
                load_instance_label=(self.config.loss.supervised_weight > 0.0),
            )
            if len(base_train) == 0:
                raise FileNotFoundError(
                    f"No training samples found in data.train_dir='{data_cfg.train_dir}'."
                )
            self.train_dataset = self._maybe_wrap_augment(base_train)

        self.val_dataset = SegValDataset(
            data_dir=data_cfg.val_dir,
            point_cloud_range=data_cfg.point_cloud_range,
            max_samples=data_cfg.max_val_samples,
            h5_cache_size=data_cfg.h5_cache_size,
            remove_ground=data_cfg.remove_ground,
            ground_sensor_height=data_cfg.ground_sensor_height,
        )
        if len(self.val_dataset) == 0:
            raise FileNotFoundError(
                f"No validation samples found in data.val_dir='{data_cfg.val_dir}'."
            )

    def transfer_batch_to_device(
        self, batch: Any, device: torch.device, dataloader_idx: int
    ) -> Any:
        del dataloader_idx
        if isinstance(batch, PointBatch):
            return batch.to(device, non_blocking=True)
        return super().transfer_batch_to_device(batch, device, 0)

    def train_dataloader(self) -> DataLoader:
        num_workers = self.config.training.num_workers
        pin_mem = self.config.device == "cuda"
        return DataLoader(
            self.train_dataset,
            batch_size=self.config.training.batch_size,
            shuffle=True,
            num_workers=num_workers,
            persistent_workers=(num_workers > 0),
            pin_memory=pin_mem,
            collate_fn=collate_point_batch,
        )

    def val_dataloader(self) -> DataLoader:
        num_workers = self.config.training.num_workers
        pin_mem = self.config.device == "cuda"
        return DataLoader(
            self.val_dataset,
            batch_size=self.config.training.val_batch_size,
            shuffle=False,
            num_workers=num_workers,
            persistent_workers=(num_workers > 0),
            pin_memory=pin_mem,
            collate_fn=collate_point_batch,
        )
