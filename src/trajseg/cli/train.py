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

from trajseg.config import load_config
from trajseg.training import SegmentationDataModule, SegmentationLightningModule
from trajseg.utils import setup_logger


def run_training(config: DictConfig, use_synthetic: bool = False) -> Path:
    """Execute full PyTorch Lightning training and return path to best checkpoint."""
    L.seed_everything(int(config.get("seed", 42)), workers=True)

    tz_utc8 = timezone(timedelta(hours=8))
    timestamp = datetime.now(tz_utc8).strftime("%Y%m%d_%H%M%S")

    log_dir = Path(config.paths.log_dir) / timestamp
    ckpt_dir = Path(config.paths.checkpoint_dir) / timestamp
    output_dir = Path(config.paths.output_dir) / timestamp
    for directory in (log_dir, ckpt_dir, output_dir):
        directory.mkdir(parents=True, exist_ok=True)

    config.paths.log_dir = str(log_dir)
    config.paths.checkpoint_dir = str(ckpt_dir)
    config.paths.output_dir = str(output_dir)

    logger = setup_logger(log_dir, name="train")
    logger.info("Starting trajseg training (timestamp=%s)", timestamp)
    logger.info("Resolved config:\n%s", OmegaConf.to_yaml(config))

    module = SegmentationLightningModule(config)
    datamodule = SegmentationDataModule(config, use_synthetic=use_synthetic)

    tb_logger = TensorBoardLogger(save_dir=str(log_dir), name="lightning_logs")
    checkpoint_cb = ModelCheckpoint(
        dirpath=str(ckpt_dir),
        filename="best-{epoch:02d}-{val/flow_smooth_loss:.4f}",
        monitor="val/flow_smooth_loss",
        mode="min",
        save_top_k=3,
        save_last=True,
    )
    lr_monitor = LearningRateMonitor(logging_interval="step")

    use_gpu = str(config.get("device", "cuda")) == "cuda" and torch.cuda.is_available()
    trainer = L.Trainer(
        max_epochs=int(config.training.num_epochs),
        accelerator="gpu" if use_gpu else "cpu",
        devices=1,
        logger=tb_logger,
        callbacks=[checkpoint_cb, lr_monitor],
        gradient_clip_val=float(config.training.get("gradient_clip_val", 1.0)),
        accumulate_grad_batches=int(config.training.get("gradient_accumulation_steps", 1)),
        val_check_interval=config.training.get("val_check_interval", 0.25),
        limit_val_batches=int(config.training.get("val_max_batches", 100)),
        log_every_n_steps=10,
    )

    resume_ckpt = config.training.get("resume_checkpoint", None)
    if resume_ckpt and str(resume_ckpt) != "null":
        trainer.fit(module, datamodule=datamodule, ckpt_path=str(resume_ckpt))
    else:
        trainer.fit(module, datamodule=datamodule)

    logger.info("Training completed. Best checkpoint: %s", checkpoint_cb.best_model_path)
    return Path(checkpoint_cb.best_model_path) if checkpoint_cb.best_model_path else ckpt_dir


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
