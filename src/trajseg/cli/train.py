"""Training CLI (`trajseg-train`)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path

import lightning as L
import torch

from trajseg.core import ExperimentConfig, load_config
from trajseg.engine import build_datamodule, build_task, build_trainer, setup_logger


def run_training(config: ExperimentConfig, use_synthetic: bool = False) -> Path:
    """Execute PyTorch Lightning training and return path to the best checkpoint."""
    L.seed_everything(config.seed, workers=True)

    tz_utc8 = timezone(timedelta(hours=8))
    timestamp = datetime.now(tz_utc8).strftime("%Y%m%d_%H%M%S")

    log_dir = Path(config.paths.log_dir) / timestamp
    ckpt_dir = Path(config.paths.checkpoint_dir) / timestamp
    log_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_logger(log_dir, name="train")
    logger.info("Starting trajseg training (timestamp=%s)", timestamp)
    logger.info("Resolved config:\n%s", config.to_yaml())

    task = build_task(config)
    init_ckpt = config.training.init_checkpoint
    resume_ckpt = config.training.resume_checkpoint
    if init_ckpt is not None and str(init_ckpt) != "null":
        if resume_ckpt is not None and str(resume_ckpt) != "null":
            raise ValueError("Cannot set both training.init_checkpoint and training.resume_checkpoint.")
        ckpt_payload = torch.load(str(init_ckpt), map_location="cpu", weights_only=False)
        state_dict = ckpt_payload["state_dict"] if "state_dict" in ckpt_payload else ckpt_payload
        task.load_state_dict(state_dict, strict=True)
        logger.info("Initialized model weights from %s (fresh optimizer & scheduler)", init_ckpt)

    datamodule = build_datamodule(config, use_synthetic=use_synthetic)
    trainer, ckpt_loss_cb, ckpt_miou_cb = build_trainer(
        config, log_dir=log_dir, ckpt_dir=ckpt_dir
    )

    if resume_ckpt is not None and str(resume_ckpt) != "null":
        trainer.fit(task, datamodule=datamodule, ckpt_path=str(resume_ckpt))
    else:
        trainer.fit(task, datamodule=datamodule)

    best_path = ckpt_miou_cb.best_model_path or ckpt_loss_cb.best_model_path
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
