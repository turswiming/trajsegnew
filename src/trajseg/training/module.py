"""PyTorch Lightning training & data modules for trajseg."""

from __future__ import annotations

import logging
import math
import random
from typing import Any

import lightning as L
import torch
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf
from torch import Tensor
from torch.utils.data import DataLoader, Subset

from trajseg.datasets import (
    FileGroupedShuffleSampler,
    SegTrainDataset,
    SegValDataset,
    SyntheticRigidSceneDataset,
)
from trajseg.losses import FlowSmoothLoss, PointSmoothLoss, TrajectoryLoss3D
from trajseg.models import DeltaFlowSeg
from trajseg.utils import (
    calculate_miou,
    collate_point_batch,
    prepare_point_dict,
    save_segmentation_results,
)

logger = logging.getLogger(__name__)


class SegmentationLightningModule(L.LightningModule):
    """LightningModule orchestrating DeltaFlowSeg training, validation, and logging."""

    def __init__(self, config: DictConfig) -> None:
        super().__init__()
        self.config = config
        self.learning_rate = float(config.training.learning_rate)
        self.save_hyperparameters({"config": OmegaConf.to_container(config, resolve=True)})

        model_cfg = config.model
        data_cfg = config.data
        model_type = str(model_cfg.get("type", "deltaflow_seg"))
        if model_type != "deltaflow_seg":
            raise ValueError(f"Unsupported model type: {model_type}. Expected 'deltaflow_seg'.")

        self.model = DeltaFlowSeg(
            voxel_size=list(model_cfg.voxel_size),
            point_cloud_range=list(data_cfg.point_cloud_range),
            planes=list(model_cfg.planes),
            num_layer=list(model_cfg.num_layer),
            n_slot=int(data_cfg.num_segments),
            transformer_embed_dim=int(model_cfg.transformer_embed_dim),
            n_transformer_layer=int(model_cfg.n_transformer_layer),
            transformer_n_head=int(model_cfg.get("transformer_n_head", 8)),
            input_pos_enc=bool(model_cfg.get("input_pos_enc", True)),
            mask_temperature=float(model_cfg.get("mask_temperature", 0.07)),
            backbone_type=str(model_cfg.get("backbone", "auto")),
            use_padding_mask=bool(model_cfg.get("use_padding_mask", True)),
        )

        flow_cfg = OmegaConf.to_container(config.loss.flow_smooth, resolve=True)
        self.flow_smooth_loss_fn = FlowSmoothLoss(**flow_cfg)

        ps_cfg = config.loss.point_smooth
        self.point_smooth_loss_fn = PointSmoothLoss(
            w_knn=float(ps_cfg.w_knn),
            w_ball_q=float(ps_cfg.w_ball_q),
            knn_loss_params=OmegaConf.to_container(ps_cfg.knn_loss_params, resolve=True),
            ball_q_loss_params=OmegaConf.to_container(ps_cfg.ball_q_loss_params, resolve=True),
        )

        traj_weight = float(config.loss.get("trajectory_weight", 0.0))
        if traj_weight > 0:
            traj_cfg = config.loss.trajectory
            self.trajectory_loss_fn: TrajectoryLoss3D | None = TrajectoryLoss3D(
                r=int(traj_cfg.get("r", 5)),
                criterion=str(traj_cfg.get("criterion", "L2")),
                downsample_ratio=int(traj_cfg.get("downsample_ratio", 4)),
            )
        else:
            self.trajectory_loss_fn = None

        self._total_steps: int | None = None

    def on_fit_start(self) -> None:
        if self.trainer is not None and self.trainer.estimated_stepping_batches:
            self._total_steps = int(self.trainer.estimated_stepping_batches)

    def forward(self, point_dict: dict[str, Tensor]) -> dict[str, Tensor]:
        return self.model(point_dict)

    def _unpack_batch(self, batch: dict[str, Any]) -> tuple[list[Tensor], list[Tensor]]:
        if isinstance(batch["pc"], list):
            pcs = [pc.to(self.device) for pc in batch["pc"]]
            flows = [fl.to(self.device) for fl in batch["flow"]]
        else:
            pc_t = batch["pc"].to(self.device)
            fl_t = batch["flow"].to(self.device)
            pcs = [pc_t[i] for i in range(pc_t.shape[0])]
            flows = [fl_t[i] for i in range(fl_t.shape[0])]
        return pcs, flows

    @staticmethod
    def _split_by_batch(tensor: Tensor, batch_idxs: Tensor, batch_size: int) -> list[Tensor]:
        if tensor.ndim == 2:
            return [tensor[:, batch_idxs == i] for i in range(batch_size)]
        return [tensor[batch_idxs == i] for i in range(batch_size)]

    def _point_smooth_weight(self) -> float:
        base_weight = float(self.config.loss.point_smooth_weight)
        if base_weight <= 0.0:
            return 0.0
        ps_cfg = self.config.loss.point_smooth
        start_step = int(ps_cfg.get("warmup_start_step", ps_cfg.get("enable_after_steps", 500)))
        end_step = int(ps_cfg.get("warmup_end_step", start_step))
        step = int(self.global_step)
        if step < start_step:
            return 0.0
        if end_step <= start_step or step >= end_step:
            return base_weight
        progress = (step - start_step) / float(end_step - start_step)
        return base_weight * progress

    def training_step(self, batch: dict[str, Any], batch_idx: int) -> Tensor:
        del batch_idx
        pcs_list, flows_list = self._unpack_batch(batch)
        batch_size = len(pcs_list)

        point_dict = prepare_point_dict(pcs_list, self.device)
        outputs = self.model(point_dict)
        masks_list = self._split_by_batch(
            outputs["pred_masks"], outputs["upsampled_batch"], batch_size
        )
        valid_masks_list = self._split_by_batch(
            outputs["valid_point_mask"], outputs["upsampled_batch"], batch_size
        )

        total_loss = torch.tensor(0.0, device=self.device)
        metrics: dict[str, float] = {}

        flow_w = float(self.config.loss.flow_smooth_weight)
        if flow_w > 0.0:
            flow_loss = self.flow_smooth_loss_fn(
                pcs_list, masks_list, flows_list, valid_masks=valid_masks_list
            )
            total_loss = total_loss + flow_w * flow_loss
            metrics["flow_smooth"] = float((flow_w * flow_loss).detach().item())

        ps_w = self._point_smooth_weight()
        if ps_w > 0.0:
            ps_loss = self.point_smooth_loss_fn(pcs_list, masks_list)
            total_loss = total_loss + ps_w * ps_loss
            metrics["point_smooth"] = float((ps_w * ps_loss).detach().item())

        traj_w = float(self.config.loss.get("trajectory_weight", 0.0))
        if self.trajectory_loss_fn is not None and traj_w > 0.0 and "trajectories" in batch:
            trajs = batch["trajectories"]
            if not isinstance(trajs, list):
                trajs = [trajs[i] for i in range(trajs.shape[0])]
            traj_loss = self.trajectory_loss_fn(trajs, masks_list, train=True)
            total_loss = total_loss + traj_w * traj_loss
            metrics["trajectory"] = float((traj_w * traj_loss).detach().item())

        metrics["total"] = float(total_loss.detach().item())
        metrics["active_slots"] = self._effective_slot_count(masks_list)
        for name, val in metrics.items():
            self.log(
                f"train/{name}",
                val,
                on_step=True,
                on_epoch=True,
                prog_bar=(name in {"total", "flow_smooth", "active_slots"}),
                batch_size=batch_size,
            )
        return total_loss

    def validation_step(self, batch: dict[str, Any], batch_idx: int) -> dict[str, float | None]:
        del batch_idx
        pcs_list, flows_list = self._unpack_batch(batch)
        batch_size = len(pcs_list)

        point_dict = prepare_point_dict(pcs_list, self.device)
        outputs = self.model(point_dict)
        masks_list = self._split_by_batch(
            outputs["pred_masks"], outputs["upsampled_batch"], batch_size
        )
        valid_masks_list = self._split_by_batch(
            outputs["valid_point_mask"], outputs["upsampled_batch"], batch_size
        )

        flow_w = float(self.config.loss.flow_smooth_weight)
        if flow_w > 0.0:
            flow_loss = self.flow_smooth_loss_fn(
                pcs_list, masks_list, flows_list, valid_masks=valid_masks_list
            )
        else:
            flow_loss = torch.tensor(0.0, device=self.device)

        ps_w = self._point_smooth_weight()
        if ps_w > 0.0:
            ps_loss = self.point_smooth_loss_fn(pcs_list, masks_list)
        else:
            ps_loss = torch.tensor(0.0, device=self.device)

        miou_values: list[float] = []
        if "instance_label" in batch:
            inst_labels_list = batch["instance_label"]
            eval_masks_list = batch.get("eval_mask", [None] * batch_size)
            for i in range(batch_size):
                inst_label = inst_labels_list[i].to(self.device)
                eval_mask = eval_masks_list[i]
                pred_mask_i = masks_list[i]
                if eval_mask is not None:
                    ev = eval_mask.to(self.device).bool().view(-1)
                    if ev.shape[0] == pred_mask_i.shape[1] and ev.any():
                        pred_mask_i = pred_mask_i[:, ev]
                        inst_label = inst_label[ev] if inst_label.ndim == 1 else inst_label[:, ev]

                gt_onehot = self._to_gt_onehot(inst_label)
                if gt_onehot is None:
                    continue
                miou = calculate_miou(pred_mask_i, gt_onehot)
                if miou is not None:
                    miou_values.append(float(miou.item()))

        self.log(
            "val/flow_smooth_loss",
            float(flow_loss.detach().item()),
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=batch_size,
        )
        self.log(
            "val/point_smooth_loss",
            float(ps_loss.detach().item()),
            on_step=False,
            on_epoch=True,
            batch_size=batch_size,
        )
        self.log(
            "val/active_slots",
            self._effective_slot_count(masks_list),
            on_step=False,
            on_epoch=True,
            batch_size=batch_size,
        )
        avg_miou = sum(miou_values) / len(miou_values) if miou_values else None
        if avg_miou is not None:
            self.log(
                "val/miou",
                avg_miou,
                on_step=False,
                on_epoch=True,
                prog_bar=True,
                batch_size=batch_size,
            )

        return {"val_loss": float(flow_loss.detach().item()), "miou": avg_miou}

    @staticmethod
    def _effective_slot_count(masks_list: list[Tensor]) -> float:
        """Compute batch-mean effective slot count exp(H(p_bar)) to monitor slot collapse."""
        vals: list[float] = []
        with torch.no_grad():
            for mask in masks_list:
                if mask.ndim != 2 or mask.shape[1] == 0:
                    continue
                marginal = mask.float().clamp(0.0, 1.0).mean(dim=1)
                marginal = marginal / marginal.sum().clamp_min(1e-8)
                ent = -(marginal * torch.log(marginal.clamp_min(1e-8))).sum()
                vals.append(float(torch.exp(ent).item()))
        return sum(vals) / len(vals) if vals else 0.0

    @staticmethod
    def _to_gt_onehot(instance_label: Tensor) -> Tensor | None:
        if instance_label.ndim != 1:
            return instance_label.float()
        valid_mask = instance_label >= 0
        if not valid_mask.any():
            return None
        unique_labels, remapped = torch.unique(instance_label[valid_mask], return_inverse=True)
        num_instances = int(unique_labels.shape[0])
        if num_instances == 0:
            return None
        full_remapped = torch.zeros_like(instance_label, dtype=torch.long)
        full_remapped[valid_mask] = remapped.long()
        gt_onehot = F.one_hot(full_remapped, num_classes=num_instances).permute(1, 0).float()
        gt_onehot[:, ~valid_mask] = 0.0
        return gt_onehot

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.learning_rate,
            weight_decay=float(self.config.training.weight_decay),
        )
        sched_cfg = self.config.training.get("lr_scheduler", {})
        if str(sched_cfg.get("type", "none")) != "cosine_warmup":
            return optimizer

        warmup_steps = int(sched_cfg.get("warmup_steps", 500))
        warmup_epochs = float(sched_cfg.get("warmup_epochs", 0))
        min_lr_ratio = float(sched_cfg.get("min_lr_ratio", 1e-2))

        def lr_lambda(step: int) -> float:
            eff_warmup = warmup_steps
            total_steps = self._total_steps
            if warmup_epochs > 0 and total_steps and self.trainer and self.trainer.max_epochs:
                eff_warmup = int(warmup_epochs * (total_steps / self.trainer.max_epochs))
            if step < eff_warmup:
                return float(step + 1) / float(max(eff_warmup, 1))
            cosine_step = step - eff_warmup
            cosine_max = max((total_steps or (eff_warmup + 1000)) - eff_warmup, 1)
            progress = min(cosine_step / float(cosine_max), 1.0)
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda),
                "interval": "step",
                "frequency": 1,
            },
        }

    def on_train_batch_end(self, outputs: Any, batch: dict[str, Any], batch_idx: int) -> None:
        del outputs, batch_idx
        save_every = int(self.config.training.get("save_vis_every_n_steps", 0))
        if save_every <= 0 or self.global_step == 0 or self.global_step % save_every != 0:
            return
        try:
            with torch.no_grad():
                pcs_list, flows_list = self._unpack_batch(batch)
                point_dict = prepare_point_dict(pcs_list, self.device)
                pred = self.model(point_dict)
                masks_list = self._split_by_batch(
                    pred["pred_masks"], pred["upsampled_batch"], len(pcs_list)
                )
                save_segmentation_results(
                    pcs_list,
                    masks_list,
                    flows_list,
                    self.config.paths.output_dir,
                    int(self.global_step),
                )
        except Exception as exc:
            logger.warning("Failed to save visualization at step %d: %s", self.global_step, exc)


class SegmentationDataModule(L.LightningDataModule):
    """LightningDataModule managing train/val AV2 or synthetic datasets."""

    def __init__(self, config: DictConfig, use_synthetic: bool = False) -> None:
        super().__init__()
        self.config = config
        self.use_synthetic = use_synthetic
        self.train_dataset: Any = None
        self.val_dataset: Any = None

    def setup(self, stage: str | None = None) -> None:
        del stage
        data_cfg = self.config.data
        pc_range = list(data_cfg.point_cloud_range)

        if self.use_synthetic:
            self.train_dataset = SyntheticRigidSceneDataset(num_samples=16, seed=int(self.config.seed))
            self.val_dataset = SyntheticRigidSceneDataset(num_samples=4, seed=int(self.config.seed) + 100)
            return

        use_debug = bool(data_cfg.get("use_debug_datasets", False))
        train_max = int(data_cfg.get("debug_train_size", 100)) if use_debug else None
        val_max = int(data_cfg.get("debug_val_size", 20)) if use_debug else None

        self.train_dataset = SegTrainDataset(
            data_dir=data_cfg.train_dir,
            point_cloud_range=pc_range,
            split_quadrants=bool(data_cfg.get("train_split_quadrants", True)),
            max_samples=train_max,
        )
        self.val_dataset = SegValDataset(
            data_dir=data_cfg.val_dir,
            point_cloud_range=pc_range,
            split_quadrants=bool(data_cfg.get("val_split_quadrants", False)),
            max_samples=val_max,
        )

        if len(self.val_dataset) == 0 and len(self.train_dataset) > 0:
            rng = random.Random(int(self.config.seed))
            indices = list(range(len(self.train_dataset)))
            rng.shuffle(indices)
            self.val_dataset = Subset(self.train_dataset, indices[: min(len(indices), 200)])

    def train_dataloader(self) -> DataLoader:
        num_workers = int(self.config.training.num_workers)
        use_grouped = bool(self.config.data.get("file_grouped_shuffle", True))
        group_size = int(self.config.data.get("file_group_size", 4))
        sampler = None
        shuffle = True
        if use_grouped and isinstance(self.train_dataset, SegTrainDataset) and self.train_dataset.items:
            sampler = FileGroupedShuffleSampler(
                self.train_dataset.items,
                group_size=group_size,
                seed=int(self.config.get("seed", 42)),
            )
            shuffle = False

        return DataLoader(
            self.train_dataset,
            batch_size=int(self.config.training.batch_size),
            shuffle=shuffle,
            sampler=sampler,
            num_workers=num_workers,
            persistent_workers=(num_workers > 0),
            pin_memory=False,
            collate_fn=collate_point_batch,
        )

    def val_dataloader(self) -> DataLoader:
        num_workers = int(self.config.training.num_workers)
        val_batch_size = int(
            self.config.training.get("val_batch_size", min(int(self.config.training.batch_size), 4))
        )
        return DataLoader(
            self.val_dataset,
            batch_size=max(1, val_batch_size),
            shuffle=False,
            num_workers=num_workers,
            persistent_workers=(num_workers > 0),
            pin_memory=False,
            collate_fn=collate_point_batch,
        )
