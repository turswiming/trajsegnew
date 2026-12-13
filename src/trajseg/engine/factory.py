"""Single Dependency Injection factory assembling model, losses, data, callbacks, and Trainer."""

from __future__ import annotations

from pathlib import Path

import lightning as L
import torch
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger

from trajseg.core import ExperimentConfig, resolve_accelerator
from trajseg.engine.callbacks import MaskHealthCallback, PerfMonitorCallback
from trajseg.engine.data import SegmentationDataModule
from trajseg.engine.lightning_task import SegmentationTask
from trajseg.modeling import DeltaFlowSeg, LossComposer


def build_model(config: ExperimentConfig) -> DeltaFlowSeg:
    m = config.model
    return DeltaFlowSeg(
        voxel_size=m.voxel_size,
        point_cloud_range=config.data.point_cloud_range,
        planes=m.planes,
        num_layer=m.num_layer,
        n_slot=config.data.num_segments,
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


def build_loss_composer(config: ExperimentConfig) -> LossComposer:
    return LossComposer(config.loss)


def build_task(config: ExperimentConfig) -> SegmentationTask:
    return SegmentationTask(
        config=config,
        model=build_model(config),
        loss_composer=build_loss_composer(config),
    )


def build_datamodule(
    config: ExperimentConfig,
    *,
    use_synthetic: bool = False,
) -> SegmentationDataModule:
    return SegmentationDataModule(config, use_synthetic=use_synthetic)


class _OptionalMonitorCheckpoint(ModelCheckpoint):
    """ModelCheckpoint that cleanly skips ranking when its monitored metric is absent in an epoch."""

    def _save_topk_checkpoint(self, trainer: L.Trainer, monitor_candidates: dict) -> None:
        if self.monitor is not None and self.monitor not in monitor_candidates:
            return
        super()._save_topk_checkpoint(trainer, monitor_candidates)


def build_trainer(
    config: ExperimentConfig,
    *,
    log_dir: Path,
    ckpt_dir: Path,
) -> tuple[L.Trainer, ModelCheckpoint, ModelCheckpoint]:
    accelerator = resolve_accelerator(config.device)
    if accelerator == "gpu":
        torch.set_float32_matmul_precision("high")

    tb_logger = TensorBoardLogger(save_dir=str(log_dir), name="lightning_logs")
    checkpoint_loss_cb = ModelCheckpoint(
        dirpath=str(ckpt_dir),
        filename="best-loss-epoch{epoch:02d}-step{step}",
        monitor="val/flow_smooth_loss",
        mode="min",
        save_top_k=config.training.save_top_k,
        save_last=True,
        auto_insert_metric_name=False,
    )
    checkpoint_miou_cb = _OptionalMonitorCheckpoint(
        dirpath=str(ckpt_dir),
        filename="best-miou-epoch{epoch:02d}-step{step}",
        monitor="val/miou",
        mode="max",
        save_top_k=config.training.save_top_k,
        save_last=False,
        auto_insert_metric_name=False,
    )
    callbacks: list[L.Callback] = [
        checkpoint_loss_cb,
        checkpoint_miou_cb,
        LearningRateMonitor(logging_interval="step"),
        PerfMonitorCallback(),
        MaskHealthCallback(),
    ]

    trainer = L.Trainer(
        max_epochs=config.training.num_epochs,
        accelerator=accelerator,
        devices=1,
        precision=config.training.precision,
        logger=tb_logger,
        callbacks=callbacks,
        gradient_clip_val=config.training.gradient_clip_val,
        accumulate_grad_batches=config.training.gradient_accumulation_steps,
        val_check_interval=config.training.val_check_interval,
        limit_val_batches=config.training.val_max_batches,
        log_every_n_steps=config.training.log_every_n_steps,
    )
    return trainer, checkpoint_loss_cb, checkpoint_miou_cb
