"""PyTorch Lightning training & data modules for trajseg."""

from __future__ import annotations

import math
import time
from typing import Any

import lightning as L
import torch
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf
from torch import Tensor
from torch.utils.data import DataLoader

from trajseg.datasets import (
    FileGroupedShuffleSampler,
    SegTrainDataset,
    SegValDataset,
    SyntheticRigidSceneDataset,
)
from trajseg.losses import FlowSmoothLoss, PointSmoothLoss, TrajectoryLoss3D
from trajseg.models import DeltaFlowSeg
from trajseg.utils import (
    calculate_miou_breakdown,
    collate_point_batch,
    prepare_point_dict,
)


class SegmentationLightningModule(L.LightningModule):
    """LightningModule orchestrating DeltaFlowSeg training, validation, and logging."""

    def __init__(self, config: DictConfig) -> None:
        super().__init__()
        self.config = config
        self.learning_rate = float(config.training.learning_rate)
        self.save_hyperparameters({"config": OmegaConf.to_container(config, resolve=True)})

        model_cfg = config.model
        data_cfg = config.data
        if str(model_cfg.type) != "deltaflow_seg":
            raise ValueError(f"Unsupported model.type: {model_cfg.type}. Expected 'deltaflow_seg'.")

        self.model = DeltaFlowSeg(
            voxel_size=list(model_cfg.voxel_size),
            point_cloud_range=list(data_cfg.point_cloud_range),
            planes=list(model_cfg.planes),
            num_layer=list(model_cfg.num_layer),
            n_slot=int(data_cfg.num_segments),
            transformer_embed_dim=int(model_cfg.transformer_embed_dim),
            n_transformer_layer=int(model_cfg.n_transformer_layer),
            transformer_n_head=int(model_cfg.transformer_n_head),
            input_pos_enc=bool(model_cfg.input_pos_enc),
            mask_temperature=float(model_cfg.mask_temperature),
            backbone_type=str(model_cfg.backbone),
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

        traj_weight = float(config.loss.trajectory_weight)
        if traj_weight > 0.0:
            traj_cfg = OmegaConf.to_container(config.loss.trajectory, resolve=True)
            self.trajectory_loss_fn: TrajectoryLoss3D | None = TrajectoryLoss3D(**traj_cfg)
        else:
            self.trajectory_loss_fn = None

        self._total_steps: int | None = None
        self._last_batch_end_t: float | None = None
        self._batch_start_t: float | None = None

    def on_fit_start(self) -> None:
        if self.trainer is not None and self.trainer.estimated_stepping_batches:
            self._total_steps = int(self.trainer.estimated_stepping_batches)
        self._last_batch_end_t = time.perf_counter()

    def on_train_batch_start(self, batch: Any, batch_idx: int) -> None:
        del batch, batch_idx
        now = time.perf_counter()
        self._batch_start_t = now
        if self._last_batch_end_t is not None:
            data_ms = (now - self._last_batch_end_t) * 1000.0
            self.log("perf/data_time_ms", data_ms, on_step=True, on_epoch=True, batch_size=1)

    def on_train_batch_end(self, outputs: Any, batch: Any, batch_idx: int) -> None:
        del outputs, batch_idx
        now = time.perf_counter()
        if self._batch_start_t is not None:
            step_s = max(now - self._batch_start_t, 1e-6)
            batch_size = len(batch["pc"])
            self.log("perf/step_time_ms", step_s * 1000.0, on_step=True, on_epoch=True, batch_size=1)
            self.log(
                "perf/samples_per_sec",
                batch_size / step_s,
                on_step=True,
                on_epoch=True,
                batch_size=1,
            )
        if self.device.type == "cuda":
            # Pure CPU-side allocator counter reads (zero CUDA synchronization).
            self.log(
                "perf/gpu_mem_allocated_gb",
                torch.cuda.memory_allocated(self.device) / (1024**3),
                on_step=True,
                on_epoch=False,
                batch_size=1,
            )
            self.log(
                "perf/gpu_mem_reserved_gb",
                torch.cuda.memory_reserved(self.device) / (1024**3),
                on_step=True,
                on_epoch=False,
                batch_size=1,
            )
        self._last_batch_end_t = now

    def on_before_optimizer_step(self, optimizer: Any) -> None:
        del optimizer
        if self.trainer is None or self.global_step % self.trainer.log_every_n_steps != 0:
            return
        grads = [p.grad for p in self.parameters() if p.grad is not None]
        if grads:
            norms = torch._foreach_norm(grads)
            total_norm = torch.linalg.vector_norm(torch.stack(norms))
            self.log("train/grad_norm", total_norm.detach(), on_step=True, on_epoch=False, batch_size=1)

    def forward(self, point_dict: dict[str, Tensor]) -> dict[str, Tensor]:
        return self.model(point_dict)

    def _unpack_batch(self, batch: dict[str, Any]) -> tuple[list[Tensor], list[Tensor]]:
        pcs = [pc.to(self.device, non_blocking=True) for pc in batch["pc"]]
        flows = [fl.to(self.device, non_blocking=True) for fl in batch["flow"]]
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
        start_step = int(ps_cfg.warmup_start_step)
        end_step = int(ps_cfg.warmup_end_step)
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

        flow_w = float(self.config.loss.flow_smooth_weight)
        if flow_w > 0.0:
            flow_loss = self.flow_smooth_loss_fn(
                pcs_list, masks_list, flows_list, valid_masks=valid_masks_list
            )
            weighted_flow = flow_w * flow_loss
            total_loss = total_loss + weighted_flow
            self.log(
                "train/flow_smooth",
                weighted_flow.detach(),
                on_step=True,
                on_epoch=True,
                prog_bar=True,
                batch_size=batch_size,
            )

        ps_w = self._point_smooth_weight()
        self.log("train/point_smooth_weight", ps_w, on_step=True, on_epoch=False, batch_size=1)
        if ps_w > 0.0:
            ps_loss = self.point_smooth_loss_fn(pcs_list, masks_list)
            weighted_ps = ps_w * ps_loss
            total_loss = total_loss + weighted_ps
            self.log(
                "train/point_smooth",
                weighted_ps.detach(),
                on_step=True,
                on_epoch=True,
                batch_size=batch_size,
            )

        traj_w = float(self.config.loss.trajectory_weight)
        if self.trajectory_loss_fn is not None and traj_w > 0.0 and "multi_flows" in batch:
            multi_flows = [mf.to(self.device, non_blocking=True) for mf in batch["multi_flows"]]
            traj_loss = self.trajectory_loss_fn(
                pcs_list, masks_list, multi_flows, valid_masks=valid_masks_list
            )
            weighted_traj = traj_w * traj_loss
            total_loss = total_loss + weighted_traj
            self.log(
                "train/trajectory",
                weighted_traj.detach(),
                on_step=True,
                on_epoch=True,
                batch_size=batch_size,
            )

        self.log(
            "train/total",
            total_loss.detach(),
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            batch_size=batch_size,
        )

        # Async GPU-tensor health & data-flow stats (zero .item() / CPU-GPU sync)
        total_pts = int(outputs["valid_point_mask"].numel())
        self.log("data/points_per_batch", float(total_pts), on_step=True, on_epoch=True, batch_size=1)
        if total_pts > 0:
            self.log(
                "data/valid_point_ratio",
                outputs["valid_point_mask"].float().mean(),
                on_step=True,
                on_epoch=True,
                batch_size=batch_size,
            )
        active_slots, max_slot_share, mask_conf = self._mask_health_tensors(masks_list)
        self.log(
            "train/active_slots",
            active_slots,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            batch_size=batch_size,
        )
        self.log("train/max_slot_share", max_slot_share, on_step=True, on_epoch=True, batch_size=batch_size)
        self.log("train/mask_confidence", mask_conf, on_step=True, on_epoch=True, batch_size=batch_size)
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
        miou_moving_values: list[float] = []
        miou_static_values: list[float] = []
        if "instance_label" in batch:
            inst_labels_list = batch["instance_label"]
            eval_masks_list = batch.get("eval_mask", [None] * batch_size)
            motion_thresh = float(self.config.loss.flow_smooth.ego_motion_threshold)
            for i in range(batch_size):
                inst_label = inst_labels_list[i].to(self.device)
                eval_mask = eval_masks_list[i]
                pred_mask_i = masks_list[i]
                ego_residual_i = self.flow_smooth_loss_fn.estimate_ego_residual(
                    pcs_list[i], flows_list[i]
                )
                if eval_mask is not None:
                    ev = eval_mask.to(self.device).bool().view(-1)
                    if ev.shape[0] == pred_mask_i.shape[1] and ev.any():
                        pred_mask_i = pred_mask_i[:, ev]
                        inst_label = inst_label[ev] if inst_label.ndim == 1 else inst_label[:, ev]
                        ego_residual_i = ego_residual_i[ev]

                gt_onehot = self._to_gt_onehot(inst_label)
                if gt_onehot is None:
                    continue
                breakdown = calculate_miou_breakdown(
                    pred_mask_i,
                    gt_onehot,
                    point_motion_mag=ego_residual_i,
                    motion_threshold=motion_thresh,
                )
                if breakdown["all"] is not None:
                    miou_values.append(breakdown["all"])
                if breakdown["moving"] is not None:
                    miou_moving_values.append(breakdown["moving"])
                if breakdown["static"] is not None:
                    miou_static_values.append(breakdown["static"])

        val_active_slots, val_max_share, val_conf = self._mask_health_tensors(masks_list)
        self.log(
            "val/flow_smooth_loss",
            flow_loss.detach(),
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=batch_size,
        )
        self.log(
            "val/point_smooth_loss",
            ps_loss.detach(),
            on_step=False,
            on_epoch=True,
            batch_size=batch_size,
        )
        self.log(
            "val/active_slots",
            val_active_slots,
            on_step=False,
            on_epoch=True,
            batch_size=batch_size,
        )
        self.log(
            "val/max_slot_share",
            val_max_share,
            on_step=False,
            on_epoch=True,
            batch_size=batch_size,
        )
        self.log(
            "val/mask_confidence",
            val_conf,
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
        if miou_moving_values:
            self.log(
                "val/miou_moving",
                sum(miou_moving_values) / len(miou_moving_values),
                on_step=False,
                on_epoch=True,
                prog_bar=True,
                batch_size=len(miou_moving_values),
            )
        if miou_static_values:
            self.log(
                "val/miou_static",
                sum(miou_static_values) / len(miou_static_values),
                on_step=False,
                on_epoch=True,
                prog_bar=True,
                batch_size=len(miou_static_values),
            )

        return {"val_loss": flow_loss.detach(), "miou": avg_miou}

    @staticmethod
    def _mask_health_tensors(masks_list: list[Tensor]) -> tuple[Tensor, Tensor, Tensor]:
        """Compute async GPU-tensor mask stats `(active_slots, max_slot_share, mask_confidence)`."""
        device = masks_list[0].device if masks_list else torch.device("cpu")
        zero = torch.tensor(0.0, device=device)
        ent_vals: list[Tensor] = []
        max_share_vals: list[Tensor] = []
        conf_vals: list[Tensor] = []
        with torch.no_grad():
            for mask in masks_list:
                if mask.ndim != 2 or mask.shape[1] == 0:
                    continue
                probs = mask.float().clamp(0.0, 1.0)
                marginal = probs.mean(dim=1)
                marginal = marginal / marginal.sum().clamp_min(1e-8)
                ent = -(marginal * torch.log(marginal.clamp_min(1e-8))).sum()
                ent_vals.append(torch.exp(ent))
                max_share_vals.append(marginal.max())
                conf_vals.append(probs.max(dim=0).values.mean())
        if not ent_vals:
            return zero, zero, zero
        return (
            torch.stack(ent_vals).mean(),
            torch.stack(max_share_vals).mean(),
            torch.stack(conf_vals).mean(),
        )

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
        sched_cfg = self.config.training.lr_scheduler
        sched_type = str(sched_cfg.type)
        if sched_type == "none":
            return optimizer
        if sched_type != "cosine_warmup":
            raise ValueError(
                f"Unsupported training.lr_scheduler.type '{sched_type}'. Expected 'cosine_warmup' or 'none'."
            )

        warmup_steps = int(sched_cfg.warmup_steps)
        warmup_epochs = float(sched_cfg.warmup_epochs)
        min_lr_ratio = float(sched_cfg.min_lr_ratio)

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


class SegmentationDataModule(L.LightningDataModule):
    """LightningDataModule managing train/val AV2 or synthetic datasets."""

    def __init__(self, config: DictConfig, use_synthetic: bool = False) -> None:
        super().__init__()
        self.config = config
        self.use_synthetic = use_synthetic
        self.train_dataset: Any = None
        self.val_dataset: Any = None

    def setup(self, stage: str | None = None) -> None:
        data_cfg = self.config.data
        pc_range = list(data_cfg.point_cloud_range)

        if self.use_synthetic:
            self.train_dataset = SyntheticRigidSceneDataset(
                num_samples=16, seed=int(self.config.seed)
            )
            self.val_dataset = SyntheticRigidSceneDataset(
                num_samples=4, seed=int(self.config.seed) + 100
            )
            return

        train_max = (
            int(data_cfg.max_train_samples) if data_cfg.max_train_samples is not None else None
        )
        val_max = int(data_cfg.max_val_samples) if data_cfg.max_val_samples is not None else None

        if stage in (None, "fit"):
            traj_steps = (
                list(self.config.loss.trajectory.steps)
                if float(self.config.loss.trajectory_weight) > 0.0
                else []
            )
            self.train_dataset = SegTrainDataset(
                data_dir=data_cfg.train_dir,
                point_cloud_range=pc_range,
                split_quadrants=bool(data_cfg.train_split_quadrants),
                max_samples=train_max,
                trajectory_steps=traj_steps,
            )
            if len(self.train_dataset) == 0:
                raise FileNotFoundError(
                    f"No training samples found in data.train_dir='{data_cfg.train_dir}'."
                )

        self.val_dataset = SegValDataset(
            data_dir=data_cfg.val_dir,
            point_cloud_range=pc_range,
            split_quadrants=bool(data_cfg.val_split_quadrants),
            max_samples=val_max,
        )
        if len(self.val_dataset) == 0:
            raise FileNotFoundError(
                f"No validation samples found in data.val_dir='{data_cfg.val_dir}'."
            )

    def train_dataloader(self) -> DataLoader:
        num_workers = int(self.config.training.num_workers)
        sampler = None
        shuffle = True
        if (
            bool(self.config.data.file_grouped_shuffle)
            and isinstance(self.train_dataset, SegTrainDataset)
            and self.train_dataset.items
        ):
            sampler = FileGroupedShuffleSampler(
                self.train_dataset.items,
                group_size=int(self.config.data.file_group_size),
                seed=int(self.config.seed),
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
        return DataLoader(
            self.val_dataset,
            batch_size=int(self.config.training.val_batch_size),
            shuffle=False,
            num_workers=num_workers,
            persistent_workers=(num_workers > 0),
            pin_memory=False,
            collate_fn=collate_point_batch,
        )
