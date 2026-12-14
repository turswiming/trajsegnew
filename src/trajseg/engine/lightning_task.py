"""Thin PyTorch Lightning task orchestrating model, LossComposer, and independent OGC metrics."""

from __future__ import annotations

import math
from typing import Any

import lightning as L
import torch
from torch import Tensor

from trajseg.core import ExperimentConfig, PointBatch, SegPrediction
from trajseg.modeling import DeltaFlowSeg, LossComposer, OGCEvalAccumulator


class SegmentationTask(L.LightningModule):
    """Minimal LightningModule: delegates modeling, loss scheduling, metrics, and monitoring."""

    def __init__(
        self,
        config: ExperimentConfig,
        model: DeltaFlowSeg | None = None,
        loss_composer: LossComposer | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.learning_rate = float(config.training.learning_rate)
        self.save_hyperparameters({"config": config.to_dict()})

        self.model = model if model is not None else self._default_model(config)
        self.loss_composer = (
            loss_composer if loss_composer is not None else LossComposer(config.loss)
        )
        self._total_steps: int | None = None
        self._last_train_pred: SegPrediction | None = None
        self._last_val_pred: SegPrediction | None = None
        self._ogc_eval = OGCEvalAccumulator()

    @staticmethod
    def _default_model(cfg: ExperimentConfig) -> DeltaFlowSeg:
        m = cfg.model
        return DeltaFlowSeg(
            voxel_size=m.voxel_size,
            point_cloud_range=cfg.data.point_cloud_range,
            planes=m.planes,
            num_layer=m.num_layer,
            n_slot=cfg.data.num_segments,
            transformer_embed_dim=m.transformer_embed_dim,
            n_transformer_layer=m.n_transformer_layer,
            transformer_n_head=m.transformer_n_head,
            input_pos_enc=m.input_pos_enc,
            mask_temperature=m.mask_temperature,
            mask_embed_dim=m.mask_embed_dim,
            backbone_type=m.backbone,
            query_level=m.query_level,
            head_type=m.head_type,
            query_init=m.query_init,
            masked_attention=m.masked_attention,
            mask_head_type=m.mask_head_type,
            vfe_mode=m.vfe_mode,
            vfe_layers=m.vfe_layers,
            bottleneck_attn=m.bottleneck_attn,
        )

    def _resolve_total_steps(self) -> int | None:
        if self._total_steps is None and self.trainer is not None and self.trainer.estimated_stepping_batches:
            est = int(self.trainer.estimated_stepping_batches)
            ms = int(self.config.training.max_steps)
            self._total_steps = min(est, ms) if ms > 0 else est
        return self._total_steps

    def on_fit_start(self) -> None:
        self._resolve_total_steps()

    def forward(self, batch: PointBatch) -> SegPrediction:
        return self.model(batch)

    def training_step(self, batch: PointBatch, batch_idx: int) -> Tensor:
        del batch_idx
        pred = self.model(
            batch,
            detach_point_outputs=(
                self.config.loss.loss_level == "voxel"
                and self.config.model.query_level == "voxel"
            ),
        )
        loss_out = self.loss_composer(
            pred, batch, step=int(self.global_step), include_trajectory=True
        )
        self._last_train_pred = pred

        bsz = batch.batch_size
        self.log(
            "train/total", loss_out.total.detach(), on_step=True, on_epoch=True, prog_bar=True, batch_size=bsz
        )
        for name in ("flow_smooth", "point_smooth", "trajectory", "supervised"):
            if name in loss_out.components:
                self.log(
                    f"train/{name}",
                    loss_out.components[name],
                    on_step=True,
                    on_epoch=True,
                    prog_bar=(name in {"flow_smooth", "supervised"}),
                    batch_size=bsz,
                )
        for name, val in loss_out.scalars.items():
            self.log(f"train/{name}", val, on_step=True, on_epoch=False, batch_size=1)
        return loss_out.total

    def on_validation_epoch_start(self) -> None:
        self._ogc_eval.reset()

    def validation_step(self, batch: PointBatch, batch_idx: int) -> dict[str, Any]:
        del batch_idx
        pred = self.model(batch)
        loss_out = self.loss_composer(
            pred, batch, step=int(self.global_step), include_trajectory=False
        )
        self._last_val_pred = pred

        bsz = batch.batch_size
        raw_flow = loss_out.components.get("flow_smooth_raw", torch.tensor(0.0, device=self.device))
        raw_ps = loss_out.components.get("point_smooth_raw", torch.tensor(0.0, device=self.device))
        self.log(
            "val/flow_smooth_loss", raw_flow, on_step=False, on_epoch=True, prog_bar=True, batch_size=bsz
        )
        self.log("val/point_smooth_loss", raw_ps, on_step=False, on_epoch=True, batch_size=bsz)
        if "supervised_raw" in loss_out.components:
            self.log(
                "val/supervised_loss",
                loss_out.components["supervised_raw"],
                on_step=False,
                on_epoch=True,
                prog_bar=True,
                batch_size=bsz,
            )

        ev_cfg = self.config.eval
        batch_summary = self._ogc_eval.update(
            pred,
            batch,
            motion_threshold=ev_cfg.moving_threshold,
            ego_irls_iters=ev_cfg.ego_irls_iters,
            ego_damping=ev_cfg.ego_damping,
            ego_downsample=ev_cfg.ego_downsample_ratio,
            min_points=ev_cfg.min_instance_points,
        )
        avg_miou = (
            sum(batch_summary["all"]) / len(batch_summary["all"]) if batch_summary["all"] else None
        )
        return {"val_loss": raw_flow, "miou": avg_miou}

    def on_validation_epoch_end(self) -> None:
        metrics = self._ogc_eval.compute()
        prog_bar_keys = {"miou", "miou_moving", "miou_static", "pq", "f1", "ap"}
        for key, val in metrics.items():
            self.log(
                f"val/{key}",
                val,
                on_step=False,
                on_epoch=True,
                prog_bar=(key in prog_bar_keys),
                batch_size=1,
            )

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.learning_rate,
            weight_decay=self.config.training.weight_decay,
        )
        sched_cfg = self.config.training.lr_scheduler
        if sched_cfg.type == "none":
            return optimizer

        warmup_steps = sched_cfg.warmup_steps
        warmup_epochs = sched_cfg.warmup_epochs
        min_lr_ratio = sched_cfg.min_lr_ratio

        def lr_lambda(step: int) -> float:
            eff_warmup = warmup_steps
            total_steps = self._resolve_total_steps()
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
