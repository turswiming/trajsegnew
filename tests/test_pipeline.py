"""End-to-end architecture boundary, config SSOT, model, loss, and Lightning pipeline tests."""

from __future__ import annotations

import ast
from pathlib import Path

import lightning as L
import pytest
import torch
from omegaconf.errors import ConfigKeyError

from trajseg.core import PointBatch, load_config
from trajseg.engine import (
    FileGroupedShuffleSampler,
    MaskHealthCallback,
    PerfMonitorCallback,
    build_datamodule,
    build_task,
)
from trajseg.modeling import (
    DeltaFlowSeg,
    PointSmoothLoss,
    TrajectoryLoss3D,
    build_voxel_backbone,
    calculate_miou,
    calculate_miou_breakdown,
)


def _imported_roots(py_file: Path) -> set[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"))
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module)
    return roots


def test_unidirectional_layer_dependency_boundaries() -> None:
    """Enforce strict 5-layer architecture: lower layers never import upper layers."""
    src_root = Path(__file__).resolve().parents[1] / "src" / "trajseg"

    rules: dict[str, tuple[str, ...]] = {
        "math": (
            "trajseg.core",
            "trajseg.modeling",
            "trajseg.engine",
            "trajseg.cli",
            "lightning",
            "omegaconf",
            "h5py",
        ),
        "core": (
            "trajseg.modeling",
            "trajseg.engine",
            "trajseg.cli",
            "lightning",
            "h5py",
        ),
        "modeling": (
            "trajseg.engine",
            "trajseg.cli",
            "lightning",
            "omegaconf",
            "h5py",
        ),
        "modeling/metrics": (
            "trajseg.modeling.losses",
        ),
    }

    for subdir, forbidden_prefixes in rules.items():
        for py_file in (src_root / subdir).rglob("*.py"):
            imports = _imported_roots(py_file)
            for imp in imports:
                for forbidden in forbidden_prefixes:
                    assert not (imp == forbidden or imp.startswith(forbidden + ".")), (
                        f"Layer violation: {py_file.relative_to(src_root)} imports '{imp}' "
                        f"(forbidden prefix '{forbidden}')"
                    )


def test_config_strict_ssot_and_typed_validation() -> None:
    with pytest.raises(ConfigKeyError):
        load_config(overrides=["loss.flow_smooth.nonexistent_key=123"])

    with pytest.raises(ValueError, match="Unknown model.backbone"):
        load_config(overrides=["model.backbone=auto"])

    with pytest.raises(ValueError, match="Unknown model.backbone"):
        build_voxel_backbone((16, 16), (1,), backbone_type="auto")

    with pytest.raises(ValueError, match="divisible by transformer_n_head"):
        load_config(overrides=["model.transformer_embed_dim=30", "model.transformer_n_head=8"])


def test_file_grouped_shuffle_sampler_covers_all_indices() -> None:
    items = [(f"file_{f}.h5", f"frame_{k}") for f in range(10) for k in range(5)]
    sampler = FileGroupedShuffleSampler(items, group_size=3, seed=7)
    epoch0 = list(sampler)
    epoch1 = list(sampler)
    assert sorted(epoch0) == list(range(len(items)))
    assert sorted(epoch1) == list(range(len(items)))
    assert epoch0 != epoch1


@pytest.mark.parametrize("query_level", ["voxel", "point"])
def test_deltaflow_seg_padding_mask_isolation_and_grad(query_level: str) -> None:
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
        query_level=query_level,
    )
    model.eval()

    pc_small = torch.randn(40, 3) * 3.0
    pc_large = torch.randn(200, 3) * 5.0

    out_alone = model(PointBatch(points=[pc_small]))
    out_batched = model(PointBatch(points=[pc_small, pc_large]))

    assert torch.allclose(out_alone.mask_logits[0], out_batched.mask_logits[0], atol=1e-4)

    model.train()
    out = model(PointBatch(points=[pc_small, pc_large]))
    loss = sum(m.pow(2).mean() for m in out.pred_masks)
    loss.backward()
    for name, param in model.named_parameters():
        if param.requires_grad and param.grad is not None:
            assert torch.isfinite(param.grad).all(), f"Non-finite grad in {name}"


def test_auxiliary_losses_and_miou_breakdown() -> None:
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
            "loss.point_smooth.knn_backend=chunked",
        ]
    )
    task = build_task(cfg)
    datamodule = build_datamodule(cfg, use_synthetic=True)

    trainer = L.Trainer(
        max_epochs=1,
        limit_train_batches=2,
        limit_val_batches=1,
        accelerator="cpu",
        devices=1,
        precision="32-true",
        callbacks=[PerfMonitorCallback(), MaskHealthCallback()],
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
    )
    trainer.fit(task, datamodule=datamodule)
    val_metrics = trainer.validate(task, datamodule=datamodule, verbose=False)
    assert len(val_metrics) == 1
    assert torch.isfinite(torch.tensor(val_metrics[0]["val/flow_smooth_loss"]))
