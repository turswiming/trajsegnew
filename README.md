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

## Package Layout (Strict 5-Layer Unidirectional Architecture)

```text
trajsegnew/
├── configs/default.yaml              # Strict SSOT configuration (typed ExperimentConfig)
├── notebooks/                        # Interactive SE(3) & TrajectoryLoss3D teaching guide
├── scripts/colab_train.sh            # One-command Google Colab GPU launcher (auto spconv)
├── src/trajseg/
│   ├── math/                         # Layer 1: Pure math (zero config/domain/Lightning)
│   │   ├── se3.py                    #   SE(3) Lie algebra/group, Kabsch & damped IRLS GN
│   │   ├── ego_motion.py             #   Shared SE(3) ego-motion estimator
│   │   ├── voxelization.py           #   Pure-PyTorch dynamic voxelization & scatter
│   │   └── neighborhood.py           #   KNN & Ball Query spatial graph ops
│   ├── core/                         # Layer 2: Immutable types & typed config schema
│   │   ├── types.py                  #   PointBatch, SegPrediction, LossOutput
│   │   └── schema.py                 #   Dataclass ExperimentConfig + strict validation
│   ├── modeling/                     # Layer 3: Pure PyTorch models, losses & metrics
│   │   ├── backbones/                #   SparseVoxelNet, spconv MinkUNet, FallbackMLP
│   │   ├── heads/                    #   Padding-masked 3D MaskFormerHead
│   │   ├── segmentor.py              #   DeltaFlowSeg (PointBatch -> SegPrediction)
│   │   ├── losses/                   #   FlowSmoothLoss, PointSmoothLoss, TrajectoryLoss3D, LossComposer
│   │   └── metrics/                  #   OGC all/moving/static mIoU (decoupled from losses)
│   ├── engine/                       # Layer 4: Lightning orchestration, data, callbacks, DI
│   │   ├── data/                     #   AV2 H5 datasets, H5HandleCache, FileGroupedShuffleSampler, DataModule
│   │   ├── callbacks.py              #   Zero-sync PerfMonitorCallback & MaskHealthCallback
│   │   ├── lightning_task.py         #   Minimal SegmentationTask(LightningModule)
│   │   └── factory.py                #   Single dependency-injection assembly entry point
│   └── cli/                          # Layer 5: Thin CLI shells (`trajseg-{train,eval,find-lr,analyze,viz}`)
└── tests/                            # Layer-boundary AST guard, math, SE(3), and pipeline tests
```
