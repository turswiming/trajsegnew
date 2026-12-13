# Research TODO & Open Directions

## 1. PQ50 / F150 与 `PointSmoothLoss` 的相关性及监督学习中的对应平滑项
- **现象**：OGC 官方评测协议（`ogc_miou.py`）只用 `min_points=100` 过滤 GT，对预测槽位按 `pred_sizes_clean > 0` 全部计入，导致 `slot=64` 时哪怕闲置槽只抢到 1–50 个零星噪点也会被计为完整 FP（`EXP011`：`mIoU=0.6543, AP50=0.5150, RI=0.8661`，但 `PQ50=0.2696`）。
- **待验证实验与调研**：
  1. 在 `EXP011` / `EXP012` 上定量统计预测槽位的点数分布（`<10 / <50 / <100 / >=100` 点各占多少 FP），明确 `PQ50` 损失里有多少来自孤立噪点 vs 真实大块背景碎槽。
  2. 测试 `PointSmoothLoss` 权重梯度（自监督与监督两种设定）对 `PQ50` / `F150` / `AP50` / `mIoU` 的相关性与 trade-off。
  3. 调研监督分割文献中与空间平滑/防碎槽等价的经典机制：
     - 显式 `no-object (∅)` 分类头（Mask2Former / Mask3D / MaskPLS）；
     - 空间一致性 / 边界感知平滑正则（DenseCRF / Lovász-Softmax / Spatial Total Variation / Bilateral / Graph Laplacian smoothness）；
     - 超点（Superpoint / VCCS / 连通域）池化与后处理（SPFormer / OneFormer3D）。

## 2. 训练初期多 Loss 冲突（`FlowSmoothLoss` vs `PointSmoothLoss`）
- 排查方向：单向梯度投影（PCGrad / CAGrad 风格，避免 `PointSmooth` 梯度反向抵消 `FlowSmooth`）与更合理的 `PointSmooth` 空间/流感知加权（消融实验）。

## 3. 动态车向静态车的泛化（自监督）
- 排查方向：多轮 Self-Training（MODEST / OYSTER / LISO / UnScene3D 范式）消除静态车负样本冲突，以及 `EXP010` 之后的静态背景碎片合并。

## 4. Backbone 横向对比（进行中）
- `EXP009` (`MinkUNet` + `Mask3D v3`, `slot=32`): `mIoU=0.5793, AP50=0.4680, PQ50=0.3129`
- `EXP011` (`MinkUNet` + `Mask3D v3`, `slot=64`): `mIoU=0.6543, AP50=0.5150, PQ50=0.2696`
- `EXP012` (`PTv3` + `Mask3D v3`, `slot=64`): 运行中
- （可选）`PointNet++`（`pykeops` 均匀体素实现）监督对照
