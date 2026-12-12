"""End-to-end model, loss, config SSOT, and Lightning pipeline verification tests."""

from __future__ import annotations

import lightning as L
import pytest
import torch
from omegaconf.errors import ConfigKeyError

from trajseg.config import load_config
from trajseg.datasets import FileGroupedShuffleSampler
from trajseg.losses import PointSmoothLoss, TrajectoryLoss3D
from trajseg.models import DeltaFlowSeg, build_voxel_backbone
from trajseg.training import SegmentationDataModule, SegmentationLightningModule
from trajseg.utils import calculate_miou, calculate_miou_breakdown, prepare_point_dict


def test_config_strict_ssot_and_no_auto_backbone() -> None:
    with pytest.raises(ConfigKeyError):
        load_config(overrides=["loss.flow_smooth.nonexistent_key=123"])

    with pytest.raises(ValueError, match="Unknown model.backbone"):
        build_voxel_backbone((16, 16), (1,), backbone_type="auto")


def test_file_grouped_shuffle_sampler_covers_all_indices() -> None:
    items = [(f"file_{f}.h5", f"frame_{k}") for f in range(10) for k in range(5)]
    sampler = FileGroupedShuffleSampler(items, group_size=3, seed=7)
    epoch0 = list(sampler)
    epoch1 = list(sampler)
    assert sorted(epoch0) == list(range(len(items)))
    assert sorted(epoch1) == list(range(len(items)))
    assert epoch0 != epoch1


def test_deltaflow_seg_padding_mask_isolation_and_grad() -> None:
    torch.manual_seed(42)
    model = DeltaFlowSeg(
        n_slot=8,
        planes=(16, 16),
        num_layer=(1,),
        transformer_embed_dim=32,
        n_transformer_layer=1,
        transformer_n_head=4,
        backbone_type="fallback",
        input_pos_enc=True,
    )
    model.eval()

    pc_small = torch.randn(40, 3) * 3.0
    pc_large = torch.randn(200, 3) * 5.0

    # Run pc_small alone vs batched alongside pc_large (160 zero-padded tokens)
    out_alone = model(prepare_point_dict([pc_small], device="cpu"))
    out_batched = model(prepare_point_dict([pc_small, pc_large], device="cpu"))

    logits_alone = out_alone["mask_logits"]
    logits_batched_small = out_batched["mask_logits"][:, out_batched["upsampled_batch"] == 0]
    assert torch.allclose(logits_alone, logits_batched_small, atol=1e-4)

    # Verify clean gradients on training mode
    model.train()
    out = model(prepare_point_dict([pc_small, pc_large], device="cpu"))
    loss = out["pred_masks"].pow(2).mean()
    loss.backward()
    for name, param in model.named_parameters():
        if param.requires_grad and param.grad is not None:
            assert torch.isfinite(param.grad).all(), f"Non-finite grad in {name}"


def test_auxiliary_losses_and_miou() -> None:
    torch.manual_seed(0)
    pc = torch.randn(64, 3) * 2.0
    masks = torch.softmax(torch.randn(4, 64), dim=0).requires_grad_(True)

    ps_loss = PointSmoothLoss()(pcs=[pc], masks=[masks])
    assert torch.isfinite(ps_loss)

    multi_flows = torch.randn(2, 64, 3) * 0.2
    traj_loss = TrajectoryLoss3D(steps=(2, 4), downsample_ratio=2)([pc], [masks], [multi_flows])
    assert torch.isfinite(traj_loss)
    traj_loss.backward()
    assert masks.grad is not None and torch.isfinite(masks.grad).all()

    gt = torch.zeros(2, 120)
    gt[0, :60] = 1.0
    gt[1, 60:] = 1.0
    pred = torch.zeros(4, 120)
    pred[2, :60] = 10.0
    pred[3, 60:] = 10.0
    miou = calculate_miou(pred, gt, min_points=50)
    assert miou is not None and torch.isclose(miou, torch.tensor(1.0))

    motion = torch.cat([torch.full((60,), 0.4), torch.full((60,), 0.01)])
    breakdown = calculate_miou_breakdown(pred, gt, motion, motion_threshold=0.05, min_points=50)
    assert breakdown["all"] == 1.0
    assert breakdown["moving"] == 1.0
    assert breakdown["static"] == 1.0


def test_lightning_synthetic_fit_and_validate() -> None:
    cfg = load_config(
        overrides=[
            "device=cpu",
            "model.backbone=fallback",
            "model.transformer_embed_dim=32",
            "model.n_transformer_layer=1",
            "model.transformer_n_head=4",
            "data.num_segments=6",
            "training.batch_size=2",
            "training.val_batch_size=2",
            "training.precision=32-true",
            "training.num_epochs=1",
            "training.num_workers=0",
            "loss.flow_smooth.downsample_ratio=2",
        ]
    )
    module = SegmentationLightningModule(cfg)
    datamodule = SegmentationDataModule(cfg, use_synthetic=True)

    trainer = L.Trainer(
        max_epochs=1,
        limit_train_batches=2,
        limit_val_batches=1,
        accelerator="cpu",
        devices=1,
        precision="32-true",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
    )
    trainer.fit(module, datamodule=datamodule)
    val_metrics = trainer.validate(module, datamodule=datamodule, verbose=False)
    assert len(val_metrics) == 1
    assert torch.isfinite(torch.tensor(val_metrics[0]["val/flow_smooth_loss"]))
