"""Learning rate finder CLI (`trajseg-find-lr`)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

import lightning as L
from lightning.pytorch.tuner import Tuner

from trajseg.core import load_config, resolve_accelerator
from trajseg.engine import build_datamodule, build_task


def cli_main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Find optimal learning rate using Lightning Tuner.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file.")
    parser.add_argument("--min_lr", type=float, default=1e-6)
    parser.add_argument("--max_lr", type=float, default=1e-2)
    parser.add_argument("--num_training", type=int, default=100)
    parser.add_argument("--save_plot", type=str, default=None, help="Optional PNG output path.")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("overrides", nargs="*", help="OmegaConf dotlist overrides.")
    args = parser.parse_args(argv)

    config = load_config(args.config, overrides=args.overrides)
    config.training.lr_scheduler.type = "none"

    L.seed_everything(config.seed, workers=True)
    accelerator = resolve_accelerator(config.device)
    task = build_task(config)
    datamodule = build_datamodule(config, use_synthetic=args.synthetic)

    trainer = L.Trainer(
        accelerator=accelerator,
        devices=1,
        precision=config.training.precision,
        logger=False,
        enable_model_summary=False,
    )
    tuner = Tuner(trainer)
    lr_finder = tuner.lr_find(
        task,
        datamodule=datamodule,
        min_lr=args.min_lr,
        max_lr=args.max_lr,
        num_training=args.num_training,
    )
    if lr_finder is None:
        print("LR finder did not return a result.")
        return

    print(f"Suggested learning rate: {lr_finder.suggestion():.6e}")
    if args.save_plot:
        fig = lr_finder.plot(suggest=True)
        if fig is not None:
            fig.savefig(args.save_plot, dpi=150, bbox_inches="tight")
            print(f"Saved plot to {args.save_plot}")


if __name__ == "__main__":
    cli_main()
