# trajseg

Self-supervised 3D point cloud instance segmentation from scene flow using `DeltaFlowSeg` (Dynamic Voxelization + Sparse 3D UNet + MaskFormer) and **$\mathrm{SE}(3)$ Manifold Optimization**.

## Quick Start (Local with `uv`)

```bash
uv sync --extra dev
pytest
ruff check src tests
```

Run a 1-epoch synthetic multi-rigid-body smoke test (no external dataset required):

```bash
uv run trajseg-train --synthetic training.num_epochs=1 training.batch_size=4
```

Train on real AV2 `.h5` data (override any field via OmegaConf dotlist):

```bash
uv run trajseg-train --config configs/default.yaml \
  data.train_dir=/path/to/av2_seg/seg_train \
  data.val_dir=/path/to/av2_seg/seg_val \
  training.batch_size=12
```

## Google Colab CLI Workflow (AI Ultra)

1. Authenticate once with your Google AI Ultra account:
   ```bash
   colab usage
   ```
2. Launch training on a Colab A100/L4/H100 runtime (automatically installs the CUDA-matching `spconv` wheel — including `spconv-cu130` for Colab CUDA 13.0 — and sets `CUMM_DISABLE_JIT=1` to avoid Debian `dist-packages` JIT bugs):
   ```bash
   ./scripts/colab_train.sh trajseg A100 --synthetic training.num_epochs=2
   ```
3. Always release the VM when finished to save Compute Units:
   ```bash
   colab stop -s trajseg
   ```

## Package Layout

```text
trajsegnew/
├── configs/default.yaml          # Single Source of Truth configuration
├── scripts/colab_train.sh        # One-command Google Colab GPU launcher
├── src/trajseg/
│   ├── config.py                 # Config loader & voxel grid derivation
│   ├── datasets/av2_seg.py       # AV2 H5 datasets + synthetic rigid-scene dataset
│   ├── geometry/
│   │   ├── ops.py                # Native PyTorch dynamic voxelization, scatter, KNN, ball query
│   │   └── se3.py                # SE(3) Lie algebra/group, batched Kabsch & IRLS Gauss-Newton
│   ├── losses/
│   │   ├── flow_smooth.py        # SE(3) rigid-manifold flow smoothness & anti-collapse loss
│   │   ├── point_smooth.py       # KNN + BallQuery spatial smoothness loss
│   │   ├── invariance.py         # Multi-view Hungarian IoU invariance loss
│   │   └── trajectory.py         # Low-rank 3D trajectory SVD loss
│   ├── models/
│   │   ├── voxel_encoder.py      # Pure-PyTorch DynamicVoxelizer + DynamicPillarFeatureNet
│   │   ├── minkunet.py           # spconv MinkUNet + pure-PyTorch fallback backbone
│   │   ├── maskformer.py         # Padding-masked 3D Transformer decoder head
│   │   └── deltaflow_seg.py      # Full DeltaFlowSeg model
│   ├── training/module.py        # PyTorch LightningModule & DataModule
│   ├── utils/                    # Shared metrics, batch packing, logging, I/O
│   └── cli/                      # `trajseg-{train,eval,find-lr,analyze,viz}`
└── tests/                        # Unit & end-to-end stability tests
```
