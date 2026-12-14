"""End-to-end architecture boundary, config SSOT, model, loss, and Lightning pipeline tests."""

from __future__ import annotations

import ast
from pathlib import Path

import lightning as L
import pytest
import torch
from omegaconf.errors import ConfigKeyError

from trajseg.core import PointBatch, SegPrediction, load_config, load_config_from_dict
from trajseg.engine import (
    MaskHealthCallback,
    PerfMonitorCallback,
    build_datamodule,
    build_task,
    build_trainer,
    collate_point_batch,
)
from trajseg.modeling import (
    DeltaFlowSeg,
    OGCEvalAccumulator,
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

    # Regression (#14): reject zero active loss on step 0
    with pytest.raises(ValueError, match="warmup_start_step must be 0"):
        load_config(overrides=["loss.flow_smooth_weight=0.0", "loss.trajectory_weight=0.0"])

    # Regression (#11): restore saved checkpoint config before applying explicit overrides
    saved_cfg = load_config(overrides=["data.num_segments=8", "device=cpu"]).to_dict()
    restored = load_config_from_dict(saved_cfg, overrides=["training.val_batch_size=2"])
    assert restored.data.num_segments == 8
    assert restored.training.val_batch_size == 2


def test_train_dataloader_uses_pure_iid_global_shuffle() -> None:
    cfg = load_config(overrides=["device=cpu", "training.num_workers=0", "training.batch_size=4"])
    datamodule = build_datamodule(cfg, use_synthetic=True)
    datamodule.setup("fit")
    loader = datamodule.train_dataloader()
    assert isinstance(loader.sampler, torch.utils.data.RandomSampler)


@pytest.mark.parametrize("head_type", ["mask3d", "maskformer"])
@pytest.mark.parametrize("query_level", ["voxel", "point"])
def test_deltaflow_seg_padding_mask_isolation_and_grad(head_type: str, query_level: str) -> None:
    torch.manual_seed(42)
    model = DeltaFlowSeg(
        n_slot=8,
        planes=(16, 16),
        num_layer=(1,),
        transformer_embed_dim=32,
        n_transformer_layer=2,
        transformer_n_head=4,
        backbone_type="fallback",
        input_pos_enc=True,
        query_level=query_level,
        head_type=head_type,
        query_init="fps",
        masked_attention=True,
        mask_head_type="dot" if head_type == "mask3d" else "cosine",
        mask_embed_dim=32,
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
    if out.aux_voxel_logits:
        loss = loss + 0.5 * sum(lg.pow(2).mean() for layer in out.aux_voxel_logits for lg in layer)
    loss.backward()
    for name, param in model.named_parameters():
        if param.requires_grad and param.grad is not None:
            assert torch.isfinite(param.grad).all(), f"Non-finite grad in {name}"

    # Regression (#15): single-point box alongside normal scene AND standalone single-point in train mode
    pc_one = torch.tensor([[1.0, 2.0, 0.5]])
    out_mixed = model(PointBatch(points=[pc_one, pc_large]))
    assert out_mixed.pred_masks[0].shape == (8, 1)
    assert torch.isfinite(out_mixed.pred_masks[0]).all()
    out_solo = model(PointBatch(points=[pc_one]))
    assert out_solo.pred_masks[0].shape == (8, 1)
    assert torch.isfinite(out_solo.pred_masks[0]).all()


def test_deltaflow_seg_signed_mask_embed_dim_projection() -> None:
    """EXP002 unit test: mask_embed_dim=64 adds signed projection head and trains with finite grads."""
    torch.manual_seed(5)
    model = DeltaFlowSeg(
        n_slot=8,
        planes=(16, 16),
        num_layer=(1,),
        transformer_embed_dim=32,
        n_transformer_layer=1,
        transformer_n_head=4,
        mask_embed_dim=64,
        backbone_type="fallback",
        input_pos_enc=True,
        query_level="voxel",
    )
    assert model.mask_feat_proj is not None
    pc = torch.randn(100, 3) * 4.0
    out = model(PointBatch(points=[pc]))
    assert out.pred_masks[0].shape == (8, 100)
    assert out.voxel_pred_masks[0].dtype == torch.float32
    loss = out.voxel_pred_masks[0].pow(2).mean()
    loss.backward()
    for name, p in model.named_parameters():
        if p.requires_grad and p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad in {name}"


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
    assert breakdown["ri"] == 1.0


def test_ogc_metrics_protocol_hungarian_bf16_ignored_and_empty_eval_mask() -> None:
    """Regressions (#1, #2, #9, #10): exact OGC 1-to-1 mIoU, BF16 safety, ignored masking, all-False eval_mask."""
    # #1: Two 100-pt GT instances merged into one predicted slot -> 1-to-1 Hungarian mIoU = 0.25 (NOT 0.50), RI = 0.5
    gt_merged = torch.zeros(2, 200)
    gt_merged[0, :100] = 1.0
    gt_merged[1, 100:] = 1.0
    pred_merged = torch.full((2, 200), -10.0)
    pred_merged[0, :] = 10.0
    miou_merged = calculate_miou(pred_merged, gt_merged, min_points=100)
    assert miou_merged is not None and torch.isclose(miou_merged, torch.tensor(0.25), atol=1e-6)
    bd_merged = calculate_miou_breakdown(
        pred_merged, gt_merged, torch.zeros(200), motion_threshold=0.05, min_points=100
    )
    assert bd_merged["all"] == pytest.approx(0.25, abs=1e-6)
    assert bd_merged["ri"] == pytest.approx(0.5, abs=1e-6)

    # #2: 259-pt perfect mask under BF16 autocast must give exact 1.0 (never > 1.0)
    gt_259 = torch.ones(1, 259)
    pred_259 = torch.zeros(2, 259)
    pred_259[0, :] = 5.0
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        miou_bf16 = calculate_miou(pred_259, gt_259, min_points=100)
    assert miou_bf16 is not None and float(miou_bf16.item()) == pytest.approx(1.0, abs=1e-6)

    # #9: 100-pt valid instance + 50-pt ignored instance sharing a predicted slot -> valid instance IoU = 1.0
    gt_small = torch.zeros(2, 150)
    gt_small[0, :100] = 1.0
    gt_small[1, 100:] = 1.0
    pred_small = torch.zeros(2, 150)
    pred_small[0, :] = 5.0
    miou_ign = calculate_miou(pred_small, gt_small, min_points=100)
    assert miou_ign is not None and torch.isclose(miou_ign, torch.tensor(1.0), atol=1e-6)

    # #10: All-False eval_mask skips frame completely (zero contribution to all metrics)
    pts = torch.randn(100, 3)
    flows = torch.zeros(100, 3)
    inst = torch.zeros(100, dtype=torch.long)
    ev_false = torch.zeros(100, dtype=torch.bool)
    pred_obj = SegPrediction(
        mask_logits=[torch.ones(2, 100)],
        pred_masks=[torch.softmax(torch.ones(2, 100), dim=0)],
        valid_masks=[torch.ones(100, dtype=torch.bool)],
        voxel_points=[pts],
        voxel_pred_masks=[torch.softmax(torch.ones(2, 100), dim=0)],
        point_to_voxel=[torch.arange(100)],
        valid_point_idxes=[torch.arange(100)],
    )
    batch_false = PointBatch(
        points=[pts], flows=[flows], instance_labels=[inst], eval_masks=[ev_false]
    )
    acc = OGCEvalAccumulator()
    acc.update(pred_obj, batch_false, min_points=50)
    assert acc.compute() == {}

    # Dataset-level OGC PQ / F1 / AP on a perfect 2-instance frame
    pred_perf = torch.full((2, 200), -10.0)
    pred_perf[0, :100] = 10.0
    pred_perf[1, 100:] = 10.0
    pred_probs_perf = torch.softmax(pred_perf, dim=0)
    pred_obj2 = SegPrediction(
        mask_logits=[pred_perf],
        pred_masks=[pred_probs_perf],
        valid_masks=[torch.ones(200, dtype=torch.bool)],
        voxel_points=[torch.randn(200, 3)],
        voxel_pred_masks=[pred_probs_perf],
        point_to_voxel=[torch.arange(200)],
        valid_point_idxes=[torch.arange(200)],
    )
    inst2 = torch.cat([torch.zeros(100, dtype=torch.long), torch.ones(100, dtype=torch.long)])
    batch_perf = PointBatch(points=[torch.randn(200, 3)], flows=[torch.zeros(200, 3)], instance_labels=[inst2])
    acc2 = OGCEvalAccumulator()
    acc2.update(pred_obj2, batch_perf, min_points=50)
    res2 = acc2.compute()
    assert res2["miou"] == pytest.approx(1.0, abs=1e-6)
    assert res2["pq"] == pytest.approx(1.0, abs=1e-6)
    assert res2["f1"] == pytest.approx(1.0, abs=1e-6)
    assert res2["ap"] == pytest.approx(1.0, abs=1e-6)


def test_sparse_multi_step_trajectory_order_invariance() -> None:
    """Regression (#5): missing trajectory steps must not KeyError or depend on sample order."""
    torch.manual_seed(11)
    pc_a = torch.randn(40, 3) * 2.0
    pc_b = torch.randn(50, 3) * 2.0
    mf_a = torch.randn(2, 40, 3) * 0.2
    valid_a = torch.tensor([False, True], dtype=torch.bool)  # only step 4 available
    sample_a = {"pc": pc_a, "flow": torch.zeros(40, 3), "multi_flows": mf_a, "multi_flow_valid": valid_a}
    sample_b = {"pc": pc_b, "flow": torch.zeros(50, 3)}  # no multi_flows key at all

    batch_ab = collate_point_batch([sample_a, sample_b])
    batch_ba = collate_point_batch([sample_b, sample_a])

    m_a = torch.softmax(torch.randn(4, 40), dim=0)
    m_b = torch.softmax(torch.randn(4, 50), dim=0)
    traj_loss = TrajectoryLoss3D(steps=(2, 4), downsample_ratio=1)

    loss_ab = traj_loss(batch_ab.points, [m_a, m_b], batch_ab.multi_flows or [], multi_flow_valid=batch_ab.multi_flow_valid)
    loss_ba = traj_loss(batch_ba.points, [m_b, m_a], batch_ba.multi_flows or [], multi_flow_valid=batch_ba.multi_flow_valid)
    assert torch.isfinite(loss_ab) and torch.allclose(loss_ab, loss_ba, atol=1e-6)


def test_optional_miou_checkpoint_does_not_crash_without_eligible_instances(tmp_path: Path) -> None:
    """Regression (#12): build_trainer must survive validation epochs with no eligible GT instances."""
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
            "training.val_check_interval=1.0",
            "training.val_max_batches=1",
            "eval.min_instance_points=99999",
            "loss.flow_smooth.downsample_ratio=2",
            "loss.point_smooth.knn_backend=chunked",
        ]
    )
    task = build_task(cfg)
    datamodule = build_datamodule(cfg, use_synthetic=True)
    trainer, _, _ = build_trainer(cfg, log_dir=tmp_path / "logs", ckpt_dir=tmp_path / "ckpts")
    trainer.limit_train_batches = 1
    trainer.fit(task, datamodule=datamodule)
    assert (tmp_path / "ckpts" / "last.ckpt").exists()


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


def test_deltaflow_seg_input_masks_preserves_full_point_eval_alignment() -> None:
    """Val-time ground masking excludes ground from voxels while preserving full-point eval alignment."""
    torch.manual_seed(7)
    model = DeltaFlowSeg(
        n_slot=6,
        transformer_embed_dim=32,
        n_transformer_layer=1,
        transformer_n_head=4,
        mask_embed_dim=16,
        backbone_type="fallback",
        query_level="voxel",
    )
    pts = torch.randn(120, 3) * 5.0
    in_mask = torch.zeros(120, dtype=torch.bool)
    in_mask[30:] = True  # First 30 points act as ground-filtered points
    batch = PointBatch(points=[pts], input_masks=[in_mask])

    pred = model(batch)
    assert pred.pred_masks[0].shape == (6, 120)
    assert pred.valid_masks[0].shape == (120,)
    assert not pred.valid_masks[0][:30].any()
    assert pred.valid_masks[0][30:].any()
    # Ground-filtered points should be assigned to the dominant non-ground slot
    dom_slot = int(pred.voxel_pred_masks[0].mean(dim=1).argmax().item())
    assert (pred.pred_masks[0][:, :30].argmax(dim=0) == dom_slot).all()


def test_mask3d_spconv_multiscale_gpu_forward_backward() -> None:
    """Verify real 4-scale MinkUNet + Mask3DHead on GPU when spconv + CUDA are available."""
    from trajseg.modeling.backbones import HAS_SPCONV

    if not (HAS_SPCONV and torch.cuda.is_available()):
        pytest.skip("Requires spconv + CUDA")

    torch.manual_seed(9)
    device = torch.device("cuda")
    model = DeltaFlowSeg(
        n_slot=16,
        planes=(16, 32, 64, 128, 256, 256, 128, 96, 64, 64),
        num_layer=(2, 2, 2, 2, 2, 2, 2, 2, 2),
        transformer_embed_dim=128,
        n_transformer_layer=8,
        transformer_n_head=4,
        mask_embed_dim=64,
        backbone_type="spconv",
        head_type="mask3d",
        query_init="fps",
        masked_attention=True,
        mask_head_type="dot",
    ).to(device)
    model.eval()
    pc_a = (torch.randn(500, 3, device=device) * 8.0).clamp(-40.0, 40.0)
    pc_a[:, 2] = pc_a[:, 2].clamp(-2.0, 3.0)
    pc_b = (torch.randn(900, 3, device=device) * 10.0).clamp(-40.0, 40.0)
    pc_b[:, 2] = pc_b[:, 2].clamp(-2.0, 3.0)

    out_alone = model(PointBatch(points=[pc_a]))
    out_batch = model(PointBatch(points=[pc_a, pc_b]))
    assert torch.allclose(out_alone.mask_logits[0], out_batch.mask_logits[0], atol=5e-3)
    assert out_batch.aux_voxel_logits is None  # Eval mode skips auxiliary logits

    model.train()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_tr = model(PointBatch(points=[pc_a, pc_b]))
    assert out_tr.aux_voxel_logits is not None and len(out_tr.aux_voxel_logits) == 7
    loss = sum(m.pow(2).mean() for m in out_tr.voxel_pred_masks) + 0.1 * sum(
        lg.pow(2).mean() for layer in out_tr.aux_voxel_logits for lg in layer
    )
    loss.backward()
    for name, p in model.named_parameters():
        if p.requires_grad and p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite GPU grad in {name}"


def test_ptv3_backbone_cpu_and_gpu_isolation_and_grad() -> None:
    """Verify PTv3 3D Hilbert + Morton serialization, exact per-scene patch isolation, single-point box, and grads."""
    from trajseg.modeling.backbones import (
        HAS_SPCONV,
        PointTransformerV3,
        hilbert_encode_3d,
        morton_encode_3d,
    )

    # 1. Exact mathematical proof of 3D Hilbert curve on an 8x8x8 cube:
    #    bijection onto 0..511 AND every consecutive pair has Manhattan distance == 1!
    grid = torch.stack(
        torch.meshgrid(
            torch.arange(8, dtype=torch.int32),
            torch.arange(8, dtype=torch.int32),
            torch.arange(8, dtype=torch.int32),
            indexing="ij",
        ),
        dim=-1,
    ).reshape(-1, 3)
    b0 = torch.zeros((grid.shape[0], 1), dtype=torch.int32)
    cube_bxyz = torch.cat([b0, grid], dim=1)
    for trans in (False, True):
        h_codes = hilbert_encode_3d(cube_bxyz, transpose_xy=trans, num_bits=3)
        assert torch.unique(h_codes).numel() == 512
        order = torch.argsort(h_codes)
        ordered_xyz = grid[order]
        l1_steps = (ordered_xyz[1:] - ordered_xyz[:-1]).abs().sum(dim=-1)
        assert (l1_steps == 1).all(), f"Hilbert curve continuity violated (trans={trans})"

    # 2. All 4 space-filling orders: uniqueness and strict batch isolation
    coors = torch.tensor(
        [[0, 1, 2, 3], [0, 2, 1, 3], [0, 511, 511, 35], [1, 1, 2, 3]], dtype=torch.int32
    )
    for oid in range(4):
        keys = morton_encode_3d(coors, oid)
        assert torch.unique(keys).numel() == 4
        assert keys[3] > keys[2]  # Batch 1 strictly sorts after Batch 0

    # 2. Pure-PyTorch CPU forward/backward + exact batch isolation (patch_size=16 exercises full+tail!)
    torch.manual_seed(13)
    ptv3_cpu = PointTransformerV3(
        cs=(16, 16, 32, 32, 64, 64, 32, 32, 16, 16),
        enc_depths=(1, 1, 1, 1, 1),
        dec_depths=(1, 1, 1, 1),
        patch_size=16,
        use_spconv=False,
    ).eval()
    c0 = torch.stack(
        [
            torch.zeros(45, dtype=torch.int32),
            torch.randint(0, 64, (45,), dtype=torch.int32),
            torch.randint(0, 64, (45,), dtype=torch.int32),
            torch.randint(0, 16, (45,), dtype=torch.int32),
        ],
        dim=1,
    )
    # Deduplicate coordinates cleanly
    c0 = torch.unique(c0, dim=0)
    f0 = torch.randn(c0.shape[0], 16)
    c1 = torch.stack(
        [
            torch.ones(70, dtype=torch.int32),
            torch.randint(0, 64, (70,), dtype=torch.int32),
            torch.randint(0, 64, (70,), dtype=torch.int32),
            torch.randint(0, 16, (70,), dtype=torch.int32),
        ],
        dim=1,
    )
    c1 = torch.unique(c1, dim=0)
    f1 = torch.randn(c1.shape[0], 16)

    y_alone, pyr_alone = ptv3_cpu(f0, c0, (64, 64, 16), batch_size=1, return_multiscale=True)
    y_batch, pyr_batch = ptv3_cpu(
        torch.cat([f0, f1], dim=0),
        torch.cat([c0, c1], dim=0),
        (64, 64, 16),
        batch_size=2,
        return_multiscale=True,
    )
    assert len(pyr_alone) == 3 and len(pyr_batch) == 3
    assert torch.allclose(y_alone, y_batch[: c0.shape[0]], atol=1e-4)

    # Single-voxel edge case + backward finite grads
    ptv3_cpu.train()
    f_one = torch.randn(1, 16, requires_grad=True)
    c_one = torch.tensor([[0, 5, 6, 2]], dtype=torch.int32)
    y_one = ptv3_cpu(f_one, c_one, (64, 64, 16), batch_size=1)
    assert y_one.shape == (1, 16) and torch.isfinite(y_one).all()
    y_one.pow(2).mean().backward()
    assert f_one.grad is not None and torch.isfinite(f_one.grad).all()

    # 3. Full GPU PTv3 + spconv xCPE + Mask3DHead end-to-end when CUDA + spconv available
    if HAS_SPCONV and torch.cuda.is_available():
        device = torch.device("cuda")
        model = DeltaFlowSeg(
            n_slot=16,
            planes=(16, 32, 64, 128, 256, 256, 128, 96, 64, 64),
            num_layer=(2, 2, 2, 2, 2, 2, 2, 2, 2),
            transformer_embed_dim=128,
            n_transformer_layer=6,
            transformer_n_head=4,
            mask_embed_dim=64,
            backbone_type="ptv3",
            head_type="mask3d",
            query_init="learned",
            masked_attention=False,
            mask_head_type="cosine_bias",
        ).to(device)
        model.eval()
        pc_a = (torch.randn(600, 3, device=device) * 8.0).clamp(-40.0, 40.0)
        pc_a[:, 2] = pc_a[:, 2].clamp(-2.0, 3.0)
        pc_b = (torch.randn(900, 3, device=device) * 10.0).clamp(-40.0, 40.0)
        pc_b[:, 2] = pc_b[:, 2].clamp(-2.0, 3.0)
        out_a = model(PointBatch(points=[pc_a]))
        out_ab = model(PointBatch(points=[pc_a, pc_b]))
        assert torch.allclose(out_a.mask_logits[0], out_ab.mask_logits[0], atol=5e-3)

        model.train()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out_tr = model(PointBatch(points=[pc_a, pc_b]))
        loss = sum(m.pow(2).mean() for m in out_tr.voxel_pred_masks)
        loss.backward()
        for name, p in model.named_parameters():
            if p.requires_grad and p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"Non-finite PTv3 GPU grad in {name}"


def test_vfe_max_mean_two_layer_batch_and_single_point() -> None:
    """Verify 2-layer Cartesian Max+Mean VFE handles empty, single-point, and batched scenes cleanly."""
    from trajseg.modeling.backbones import SparseVoxelNet

    vfe = SparseVoxelNet(
        voxel_size=(0.2, 0.2, 0.2),
        grid_size_xyz=(512, 512, 36),
        point_cloud_range=(-51.2, -51.2, -3.0, 51.2, 51.2, 4.2),
        feat_channels=32,
        vfe_channels=(32, 32),
        vfe_mode="max_mean",
    )
    vfe.train()
    pc_single = torch.tensor([[1.05, -2.15, 0.35]], dtype=torch.float32, requires_grad=True)
    pc_empty = torch.empty((0, 3), dtype=torch.float32)
    pc_multi = torch.randn(120, 3).clamp(-20.0, 20.0)
    pc_multi[:, 2] = pc_multi[:, 2].clamp(-2.0, 3.0)

    # Single-point train-mode pass must not crash BatchNorm1d
    info_single = vfe.voxelizer([pc_single])
    vf_s, co_s, pf_s, p2v_s, vc_s = vfe.process_batch(info_single)
    assert vf_s.shape == (1, 32)
    assert co_s.shape == (1, 4)
    assert pf_s[0].shape == (1, 32)
    assert vc_s == [1]

    # Mixed batch with empty + multi-point scene
    info_batch = vfe.voxelizer([pc_empty, pc_multi, pc_single])
    vf_b, _, _, _, vc_b = vfe.process_batch(info_batch)
    assert vc_b[0] == 0 and vc_b[1] > 0 and vc_b[2] == 1
    loss = vf_b.pow(2).mean()
    loss.backward()
    assert pc_single.grad is not None and torch.isfinite(pc_single.grad).all()
    for name, p in vfe.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad VFE grad in {name}"

    # Eval-mode batch isolation
    vfe.eval()
    vf_m_only, _, _, _, _ = vfe.process_batch(vfe.voxelizer([pc_multi]))
    vf_m_batch, _, _, _, vc_eval = vfe.process_batch(vfe.voxelizer([pc_multi, pc_single]))
    assert torch.allclose(vf_m_only, vf_m_batch[: vc_eval[0]], atol=1e-5)


def test_sparse_global_attention_batch_isolation_and_layerscale_grads() -> None:
    """Verify SparseGlobalAttentionBlock isolates scenes (even interleaved) and propagates step-0 grads."""
    from trajseg.modeling.backbones import SparseGlobalAttentionBlock

    torch.manual_seed(7)
    blk = SparseGlobalAttentionBlock(channels=32, num_heads=8, num_pe_bands=6, layerscale_init=1e-3)
    blk.eval()

    feats_a = torch.randn(18, 32)
    coors_a = torch.stack(
        [
            torch.zeros(18, dtype=torch.int32),
            torch.randint(0, 64, (18,), dtype=torch.int32),
            torch.randint(0, 64, (18,), dtype=torch.int32),
            torch.randint(0, 5, (18,), dtype=torch.int32),
        ],
        dim=1,
    )
    feats_b = torch.randn(25, 32) * 5.0
    coors_b = torch.stack(
        [
            torch.full((25,), 2, dtype=torch.int32),  # batch 1 is empty, batch 2 has 25 tokens
            torch.randint(0, 64, (25,), dtype=torch.int32),
            torch.randint(0, 64, (25,), dtype=torch.int32),
            torch.randint(0, 5, (25,), dtype=torch.int32),
        ],
        dim=1,
    )

    out_a_alone = blk(feats_a, coors_a, spatial_shape=(64, 64, 5), batch_size=1)
    # Interleave tokens from batch 0 and batch 2 in arbitrary permutation
    perm = torch.randperm(18 + 25)
    feats_interleaved = torch.cat([feats_a, feats_b], dim=0)[perm]
    coors_interleaved = torch.cat([coors_a, coors_b], dim=0)[perm]
    out_interleaved = blk(
        feats_interleaved, coors_interleaved, spatial_shape=(64, 64, 5), batch_size=3
    )
    inv_perm = torch.argsort(perm)
    out_a_from_batch = out_interleaved[inv_perm][:18]
    assert torch.allclose(out_a_alone, out_a_from_batch, atol=1e-5)

    # Step-0 LayerScale must allow non-zero gradients into Q, K, V, and 3D positional MLP
    blk.train()
    f_in = feats_a.clone().requires_grad_(True)
    loss = blk(f_in, coors_a, spatial_shape=(64, 64, 5), batch_size=1).pow(2).mean()
    loss.backward()
    for name, p in blk.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Missing/NaN grad in {name}"
        assert p.grad.abs().sum().item() > 0.0, f"Zero step-0 grad in {name}"


def test_minkunet_bottleneck_attn_with_max_mean_vfe_gpu() -> None:
    """Verify EXP014 architecture (2-layer Max+Mean VFE + MinkUNet 1/8 & 1/16 global attn) on CUDA."""
    from trajseg.modeling.backbones import HAS_SPCONV

    if not (HAS_SPCONV and torch.cuda.is_available()):
        pytest.skip("Requires CUDA + spconv")

    device = torch.device("cuda")
    torch.manual_seed(11)
    model = DeltaFlowSeg(
        backbone_type="spconv",
        head_type="mask3d",
        query_init="learned",
        masked_attention=False,
        mask_head_type="cosine_bias",
        vfe_mode="max_mean",
        vfe_layers=2,
        bottleneck_attn=True,
        planes=(32, 32, 64, 128, 256, 256, 128, 96, 64, 64),
        n_slot=16,
        n_transformer_layer=3,
        transformer_embed_dim=128,
        transformer_n_head=4,
    ).to(device)

    pc_a = (torch.randn(700, 3, device=device) * 8.0).clamp(-40.0, 40.0)
    pc_a[:, 2] = pc_a[:, 2].clamp(-2.0, 3.0)
    pc_b = (torch.randn(1000, 3, device=device) * 10.0).clamp(-40.0, 40.0)
    pc_b[:, 2] = pc_b[:, 2].clamp(-2.0, 3.0)

    model.eval()
    out_a = model(PointBatch(points=[pc_a]))
    out_ab = model(PointBatch(points=[pc_a, pc_b]))
    assert torch.allclose(out_a.mask_logits[0], out_ab.mask_logits[0], atol=5e-3)

    model.train()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_tr = model(PointBatch(points=[pc_a, pc_b]))
    loss = sum(m.pow(2).mean() for m in out_tr.voxel_pred_masks)
    loss.backward()
    for name, p in model.named_parameters():
        if p.requires_grad and p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite EXP014 GPU grad in {name}"


def test_rigid_augment_3d_physical_consistency_and_no_in_place_mutation() -> None:
    """Verify RigidAugment3DDataset preserves SE(3)/Sim(3) p_{t+1} = p_t + flow invariance and cache safety."""
    from torch.utils.data import Dataset

    from trajseg.engine import RigidAugment3DDataset

    class _DummyDS(Dataset):
        def __init__(self) -> None:
            self.pc = torch.tensor([[10.0, -5.0, 1.2], [-3.0, 8.0, -0.4]], dtype=torch.float32)
            self.flow = torch.tensor([[1.0, 0.5, 0.0], [-0.2, 0.3, 0.05]], dtype=torch.float32)
            self.mflows = torch.stack([self.flow * 2.0, self.flow * 4.0], dim=0)
            self.labels = torch.tensor([1, -1], dtype=torch.long)

        def __len__(self) -> int:
            return 1

        def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
            del idx
            return {
                "pc": self.pc,
                "flow": self.flow,
                "multi_flows": self.mflows,
                "instance_label": self.labels,
            }

    base = _DummyDS()
    orig_pc = base.pc.clone()
    orig_flow = base.flow.clone()
    aug = RigidAugment3DDataset(
        base, flip_xy=True, rot_z_rad=3.14159, scale_jitter=0.05, trans_xy=0.5, trans_z=0.1
    )

    torch.manual_seed(123)
    for _ in range(10):
        s = aug[0]
        # Underlying base tensors must never be mutated in-place
        assert torch.equal(base.pc, orig_pc)
        assert torch.equal(base.flow, orig_flow)
        assert torch.equal(s["instance_label"], base.labels)

        # Pairwise Euclidean distance scales identically for pc_t and pc_{t+1} = pc_t + flow
        d_orig_t0 = torch.linalg.norm(orig_pc[0] - orig_pc[1])
        d_orig_t1 = torch.linalg.norm((orig_pc[0] + orig_flow[0]) - (orig_pc[1] + orig_flow[1]))
        d_aug_t0 = torch.linalg.norm(s["pc"][0] - s["pc"][1])
        d_aug_t1 = torch.linalg.norm(
            (s["pc"][0] + s["flow"][0]) - (s["pc"][1] + s["flow"][1])
        )
        scale_est = d_aug_t0 / d_orig_t0
        assert 0.94 <= float(scale_est) <= 1.06
        assert torch.allclose(d_aug_t1 / d_orig_t1, scale_est, atol=1e-5)
        assert torch.allclose(s["multi_flows"][0], s["flow"] * 2.0, atol=1e-5)


def test_checkpoint_roundtrip_and_datamodule_augment_toggle(tmp_path: Path) -> None:
    """Ensure SegmentationTask.load_from_checkpoint matches build_model and DataModule toggles augment."""
    from trajseg.engine import RigidAugment3DDataset, SegmentationTask, build_model

    cfg = load_config(
        overrides=[
            "device=cpu",
            "model.backbone=fallback",
            "model.head_type=mask3d",
            "model.query_init=learned",
            "model.masked_attention=false",
            "model.mask_head_type=cosine_bias",
            "model.vfe_mode=max_mean",
            "model.vfe_layers=2",
            "model.bottleneck_attn=true",
            "model.transformer_embed_dim=32",
            "model.n_transformer_layer=2",
            "model.transformer_n_head=4",
            "model.mask_embed_dim=16",
            "data.num_segments=8",
            "data.augment.enabled=true",
            "training.batch_size=2",
            "training.val_batch_size=2",
            "training.precision=32-true",
            "training.num_epochs=1",
            "training.num_workers=0",
            "loss.flow_smooth.downsample_ratio=2",
        ]
    )
    direct_model = build_model(cfg)
    default_model = SegmentationTask._default_model(cfg)
    assert {k: tuple(v.shape) for k, v in direct_model.state_dict().items()} == {
        k: tuple(v.shape) for k, v in default_model.state_dict().items()
    }

    dm = build_datamodule(cfg, use_synthetic=True)
    dm.setup("fit")
    assert isinstance(dm.train_dataset, RigidAugment3DDataset)
    assert not isinstance(dm.val_dataset, RigidAugment3DDataset)

    task = build_task(cfg)
    ckpt_path = tmp_path / "roundtrip.ckpt"
    trainer = L.Trainer(
        max_epochs=1,
        limit_train_batches=1,
        limit_val_batches=1,
        accelerator="cpu",
        devices=1,
        precision="32-true",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
    )
    trainer.fit(task, datamodule=dm)
    trainer.save_checkpoint(str(ckpt_path))

    loaded_task = SegmentationTask.load_from_checkpoint(str(ckpt_path), config=cfg)
    for k, v in task.model.state_dict().items():
        assert torch.allclose(v, loaded_task.model.state_dict()[k], atol=1e-6), f"Mismatch in {k}"


def test_single_frame_h5_ng_packbits_and_memmap_ground_masks(tmp_path: Path) -> None:
    """Verify SegTrainDataset/SegValDataset support single-frame lidar+flow, ng_packbits, and memmap."""
    import h5py
    import numpy as np

    from trajseg.engine import SegTrainDataset, SegValDataset

    train_dir = tmp_path / "train_10hz"
    val_dir = tmp_path / "val_10hz"
    train_dir.mkdir()
    val_dir.mkdir()

    pts = np.array(
        [
            [5.0, 1.0, -1.85],   # ground (filtered out)
            [6.0, -1.0, 0.40],   # valid non-ground
            [7.0, 2.0, 0.80],    # disappearing cuboid (flow_is_valid=False -> NaN flow)
        ],
        dtype=np.float32,
    )
    fl = np.array([[0.1, 0.0, 0.0], [0.5, 0.2, 0.0], [0.9, 0.0, 0.0]], dtype=np.float32)
    valid = np.array([True, True, False], dtype=bool)
    ng = np.array([False, True, True], dtype=bool)

    with h5py.File(train_dir / "log0.h5", "w") as hf:
        g = hf.create_group("100")
        g.create_dataset("lidar", data=pts)
        g.create_dataset("flow", data=fl)
        g.create_dataset("flow_is_valid", data=valid)
        ds = g.create_dataset("ng_packbits", data=np.packbits(ng))
        ds.attrs["n_points"] = 3

    # Pre-baked in-group ng_packbits works without invoking Patchwork++ C++ binary
    ds_tr = SegTrainDataset(train_dir, remove_ground=True)
    assert len(ds_tr) == 1
    s_tr = ds_tr[0]
    assert s_tr["pc"].shape == (2, 3)
    assert torch.allclose(s_tr["pc"][0], torch.tensor([6.0, -1.0, 0.40]))
    assert torch.isfinite(s_tr["flow"][0]).all()
    assert torch.isnan(s_tr["flow"][1]).all()

    # Sidecar ng_masks.bin + ng_offsets.npz memmap on SegValDataset
    with h5py.File(val_dir / "vlog0.h5", "w") as hf:
        g = hf.create_group("200")
        g.create_dataset("lidar", data=pts)
        g.create_dataset("flow", data=fl)
        g.create_dataset("instance_label", data=np.array([-1, 0, 0], dtype=np.int16))
        g.create_dataset("eval_mask", data=np.array([True, True, True], dtype=bool))

    packed = np.packbits(ng).tobytes()
    (val_dir / "ng_masks.bin").write_bytes(packed)
    np.savez(
        val_dir / "ng_offsets.npz",
        offsets=np.array([0, len(packed)], dtype=np.int64),
        counts=np.array([3], dtype=np.int32),
        pc_range=np.array([-51.2, -51.2, -3.0, 51.2, 51.2, 4.2], dtype=np.float64),
        sensor_height=np.array([1.85], dtype=np.float64),
    )

    ds_val = SegValDataset(val_dir, remove_ground=True)
    s_val = ds_val[0]
    assert s_val["pc"].shape == (3, 3)
    assert torch.equal(s_val["input_mask"], torch.tensor([False, True, True]))
