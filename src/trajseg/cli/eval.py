"""Evaluation CLI (`trajseg-eval`)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

import lightning as L
import torch

from trajseg.core import load_config, load_config_from_dict, resolve_accelerator
from trajseg.engine import MaskHealthCallback, SegmentationTask, build_datamodule


def cli_main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained trajseg Lightning checkpoint.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to `.ckpt` file.")
    parser.add_argument("--config", type=str, default=None, help="Optional YAML config file.")
    parser.add_argument("--data_dir", type=str, default=None, help="Override validation data dir.")
    parser.add_argument("--batch_size", type=int, default=None, help="Override validation batch size.")
    parser.add_argument("--synthetic", action="store_true", help="Evaluate on synthetic dataset.")
    parser.add_argument("overrides", nargs="*", help="OmegaConf dotlist overrides.")
    args = parser.parse_args(argv)

    ckpt_meta = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    saved_cfg = (
        ckpt_meta.get("hyper_parameters", {}).get("config")
        if isinstance(ckpt_meta, dict)
        else None
    )
    if isinstance(saved_cfg, dict):
        config = load_config_from_dict(saved_cfg, config_path=args.config, overrides=args.overrides)
    else:
        config = load_config(args.config, overrides=args.overrides)
    if args.data_dir:
        config.data.val_dir = args.data_dir
    if args.batch_size:
        config.training.val_batch_size = args.batch_size

    accelerator = resolve_accelerator(config.device)
    task = SegmentationTask.load_from_checkpoint(args.checkpoint, config=config)
    datamodule = build_datamodule(config, use_synthetic=args.synthetic)

    trainer = L.Trainer(
        accelerator=accelerator,
        devices=1,
        precision=config.training.precision,
        callbacks=[MaskHealthCallback()],
        logger=False,
    )
    results = trainer.validate(task, datamodule=datamodule)
    print(results)


if __name__ == "__main__":
    cli_main()
