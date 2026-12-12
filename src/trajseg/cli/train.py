"""Training CLI (`trajseg-train`)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path

import lightning as L
import torch
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger
from omegaconf import DictConfig, OmegaConf

from trajseg.config import load_config, resolve_accelerator
from trajseg.training import SegmentationDataModule, SegmentationLightningModule
from trajseg.utils import setup_logger


def run_training(config: DictConfig, use_synthetic: bool = False) -> Path:
    """Execute full PyTorch Lightning training and return path to best checkpoint."""
    L.seed_everything(int(config.seed), workers=True)
    accelerator = resolve_accelerator(str(config.device))
    if accelerator == "gpu":
        torch.set_float32_matmul_precision("high")

    tz_utc8 = timezone(timedelta(hours=8))
    timestamp = datetime.now(tz_utc8).strftime("%Y%m%d_%H%M%S")

    log_dir = Path(config.paths.log_dir) / timestamp
    ckpt_dir = Path(config.paths.checkpoint_dir) / timestamp
    log_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_logger(log_dir, name="train")
    logger.info("Starting trajseg training (timestamp=%s)", timestamp)
    logger.info("Resolved config:\n%s", OmegaConf.to_yaml(config))

    module = SegmentationLightningModule(config)
    datamodule = SegmentationDataModule(config, use_synthetic=use_synthetic)

    tb_logger = TensorBoardLogger(save_dir=str(log_dir), name="lightning_logs")
    checkpoint_loss_cb = ModelCheckpoint(
        dirpath=str(ckpt_dir),
        filename="best-loss-epoch{epoch:02d}-step{step}",
        monitor="val/flow_smooth_loss",
        mode="min",
        save_top_k=2,
        save_last=True,
        auto_insert_metric_name=False,
    )
    checkpoint_miou_cb = ModelCheckpoint(
        dirpath=str(ckpt_dir),
        filename="best-miou-epoch{epoch:02d}-step{step}",
        monitor="val/miou",
        mode="max",
        save_top_k=2,
        save_last=False,
        auto_insert_metric_name=False,
    )
    lr_monitor = LearningRateMonitor(logging_interval="step")

    trainer = L.Trainer(
        max_epochs=int(config.training.num_epochs),
        accelerator=accelerator,
        devices=1,
        precision=str(config.training.precision),
        logger=tb_logger,
        callbacks=[checkpoint_loss_cb, checkpoint_miou_cb, lr_monitor],
        gradient_clip_val=float(config.training.gradient_clip_val),
        accumulate_grad_batches=int(config.training.gradient_accumulation_steps),
        val_check_interval=config.training.val_check_interval,
        limit_val_batches=int(config.training.val_max_batches),
        log_every_n_steps=10,
    )

    resume_ckpt = config.training.resume_checkpoint
    if resume_ckpt is not None and str(resume_ckpt) != "null":
        trainer.fit(module, datamodule=datamodule, ckpt_path=str(resume_ckpt))
    else:
        trainer.fit(module, datamodule=datamodule)

    best_path = checkpoint_miou_cb.best_model_path or checkpoint_loss_cb.best_model_path
    logger.info("Training completed. Best checkpoint: %s", best_path)
    return Path(best_path) if best_path else ckpt_dir


def cli_main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train trajseg 3D instance segmentation model.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config override.")
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint path to resume from.")
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Run on built-in synthetic multi-rigid-body dataset (smoke test).",
    )
    parser.add_argument(
        "overrides",
        nargs="*",
        help="OmegaConf dotlist overrides, e.g. training.batch_size=8 data.train_dir=/data/train",
    )
    args = parser.parse_args(argv)

    config = load_config(args.config, overrides=args.overrides)
    if args.resume:
        config.training.resume_checkpoint = args.resume
    run_training(config, use_synthetic=args.synthetic)


if __name__ == "__main__":
    cli_main()
