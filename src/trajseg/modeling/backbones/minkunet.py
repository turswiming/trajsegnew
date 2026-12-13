"""3D sparse UNet backbone (`spconv` MinkUNet) with pure-PyTorch fallback."""

from __future__ import annotations

import os
from collections.abc import Sequence

import torch
import torch.nn as nn
from torch import Tensor

# On Debian/Ubuntu (e.g., Google Colab), wheels live under `dist-packages` instead of
# `site-packages`, which causes `pccm` to misclassify prebuilt `cumm`/`spconv` wheels
# as editable installs and trigger broken JIT recompilation.
os.environ.setdefault("CUMM_DISABLE_JIT", "1")
os.environ.setdefault("SPCONV_DISABLE_JIT", "1")

try:
    import spconv as spconv_core
    import spconv.pytorch as spconv

    spconv_core.constants.SPCONV_ALLOW_TF32 = True
    HAS_SPCONV = True
except ImportError:
    spconv = None
    HAS_SPCONV = False


class FallbackVoxelBackbone(nn.Module):
    """Pure-PyTorch residual voxel encoder used when `spconv` is unavailable (e.g., CPU tests)."""

    def __init__(self, in_channels: int, out_channels: int, hidden_channels: int = 64) -> None:
        super().__init__()
        self.out_channels = int(out_channels)
        self.multiscale_channels: tuple[int, ...] = (self.out_channels,)
        self.net = nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            nn.LayerNorm(hidden_channels),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_channels, hidden_channels),
            nn.LayerNorm(hidden_channels),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_channels, out_channels),
            nn.LayerNorm(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(
        self,
        voxel_feats: Tensor,
        coors_bxyz: Tensor,
        spatial_shape: Sequence[int],
        batch_size: int,
        return_multiscale: bool = False,
    ) -> Tensor | tuple[Tensor, list[tuple[Tensor, Tensor, int]]]:
        del spatial_shape, batch_size
        if voxel_feats.shape[0] == 0:
            empty = voxel_feats.new_empty((0, self.out_channels))
            if return_multiscale:
                return empty, [(empty, coors_bxyz, 1)]
            return empty
        out = self.net(voxel_feats)
        if return_multiscale:
            return out, [(out, coors_bxyz, 1)]
        return out


if HAS_SPCONV:

    class BasicConvolutionBlock(nn.Module):
        def __init__(
            self,
            inc: int,
            outc: int,
            ks: int = 3,
            stride: int = 1,
            dilation: int = 1,
            padding: int = 0,
            indice_key: str | None = None,
        ) -> None:
            super().__init__()
            self.net = spconv.SparseSequential(
                spconv.SparseConv3d(
                    inc,
                    outc,
                    kernel_size=ks,
                    stride=stride,
                    dilation=dilation,
                    padding=padding,
                    bias=False,
                    indice_key=indice_key,
                    algo=spconv.ConvAlgo.Native,
                ),
                nn.BatchNorm1d(outc),
                nn.ReLU(inplace=True),
            )

        def forward(self, x):
            return self.net(x)

    class BasicDeconvolutionBlock(nn.Module):
        def __init__(self, inc: int, outc: int, indice_key: str, ks: int = 3) -> None:
            super().__init__()
            self.net = spconv.SparseSequential(
                spconv.SparseInverseConv3d(
                    inc,
                    outc,
                    kernel_size=ks,
                    indice_key=indice_key,
                    bias=False,
                    algo=spconv.ConvAlgo.Native,
                ),
                nn.BatchNorm1d(outc),
                nn.ReLU(inplace=True),
            )

        def forward(self, x):
            return self.net(x)

    class ResidualBlock(nn.Module):
        expansion = 1

        def __init__(
            self,
            inc: int,
            outc: int,
            ks: int = 3,
            stride: int = 1,
            dilation: int = 1,
            padding: int = 0,
        ) -> None:
            super().__init__()
            self.net = spconv.SparseSequential(
                spconv.SubMConv3d(
                    inc,
                    outc,
                    kernel_size=ks,
                    stride=stride,
                    dilation=dilation,
                    padding=padding,
                    bias=False,
                    algo=spconv.ConvAlgo.Native,
                ),
                nn.BatchNorm1d(outc),
                nn.ReLU(inplace=True),
                spconv.SubMConv3d(
                    outc,
                    outc,
                    kernel_size=ks,
                    stride=stride,
                    dilation=dilation,
                    padding=padding,
                    bias=False,
                    algo=spconv.ConvAlgo.Native,
                ),
                nn.BatchNorm1d(outc),
            )
            if inc == outc * self.expansion and stride == 1:
                self.downsample = None
            else:
                self.downsample = spconv.SparseSequential(
                    spconv.SubMConv3d(
                        inc,
                        outc,
                        kernel_size=1,
                        dilation=1,
                        stride=stride,
                        algo=spconv.ConvAlgo.Native,
                    ),
                    nn.BatchNorm1d(outc),
                )
            self.relu = nn.ReLU(inplace=True)

        def forward(self, x):
            identity = x.features if self.downsample is None else self.downsample(x).features
            out = self.net(x)
            out = out.replace_feature(self.relu(out.features + identity))
            return out

    class MinkUNet(nn.Module):
        """3D Sparse UNet preserving input active-voxel ordering on output."""

        def __init__(
            self,
            cs: Sequence[int] = (16, 32, 64, 128, 256, 256, 128, 64, 32, 16),
            num_layer: Sequence[int] = (2, 2, 2, 2, 2, 2, 2, 2, 2),
        ) -> None:
            super().__init__()
            inc = cs[0]
            cs = list(cs[1:])
            self.block = ResidualBlock

            self.conv_input = spconv.SparseSequential(
                spconv.SubMConv3d(
                    inc, cs[0], kernel_size=3, stride=1, padding=1, bias=False,
                    indice_key="subm0", algo=spconv.ConvAlgo.Native,
                ),
                nn.BatchNorm1d(cs[0]),
                nn.ReLU(inplace=True),
                spconv.SubMConv3d(
                    cs[0], cs[0], kernel_size=3, stride=1, padding=1, bias=False,
                    indice_key="subm0", algo=spconv.ConvAlgo.Native,
                ),
                nn.BatchNorm1d(cs[0]),
                nn.ReLU(inplace=True),
            )
            self.in_channels = cs[0]

            self.stage1 = nn.Sequential(
                BasicConvolutionBlock(self.in_channels, self.in_channels, ks=2, stride=2, indice_key="subm1"),
                *self._make_layer(self.block, cs[1], num_layer[0]),
            )
            self.stage2 = nn.Sequential(
                BasicConvolutionBlock(self.in_channels, self.in_channels, ks=2, stride=2, indice_key="subm2"),
                *self._make_layer(self.block, cs[2], num_layer[1]),
            )
            self.stage3 = nn.Sequential(
                BasicConvolutionBlock(self.in_channels, self.in_channels, ks=2, stride=2, indice_key="subm3"),
                *self._make_layer(self.block, cs[3], num_layer[2]),
            )
            self.stage4 = nn.Sequential(
                BasicConvolutionBlock(self.in_channels, self.in_channels, ks=2, stride=2, indice_key="subm4"),
                *self._make_layer(self.block, cs[4], num_layer[3]),
            )

            self.up1 = nn.ModuleList([BasicDeconvolutionBlock(self.in_channels, cs[5], ks=2, indice_key="subm4")])
            self.in_channels = cs[5] + cs[3] * self.block.expansion
            self.up1.append(nn.Sequential(*self._make_layer(self.block, cs[5], num_layer[4])))

            self.up2 = nn.ModuleList([BasicDeconvolutionBlock(cs[5], cs[6], ks=2, indice_key="subm3")])
            self.in_channels = cs[6] + cs[2] * self.block.expansion
            self.up2.append(nn.Sequential(*self._make_layer(self.block, cs[6], num_layer[5])))

            self.up3 = nn.ModuleList([BasicDeconvolutionBlock(cs[6], cs[7], ks=2, indice_key="subm2")])
            self.in_channels = cs[7] + cs[1] * self.block.expansion
            self.up3.append(nn.Sequential(*self._make_layer(self.block, cs[7], num_layer[6])))

            self.up4 = nn.ModuleList([BasicDeconvolutionBlock(cs[7], cs[8], ks=2, indice_key="subm1")])
            self.in_channels = cs[8] + cs[0] * self.block.expansion
            self.up4.append(nn.Sequential(*self._make_layer(self.block, cs[8], num_layer[7])))
            # Coarse-to-fine multi-scale decoder feature channels: y1 (1/8, 1.6m), y2 (1/4, 0.8m), y3 (1/2, 0.4m)
            # (y1 already fuses x4 1/16 global context while keeping car-scale 1.6m spatial resolution)
            self.multiscale_channels: tuple[int, ...] = (
                int(cs[5]),
                int(cs[6]),
                int(cs[7]),
            )

        def _make_layer(self, block, out_channels: int, num_block: int, stride: int = 1) -> list[nn.Module]:
            layers = [block(self.in_channels, out_channels, stride=stride)]
            self.in_channels = out_channels * block.expansion
            for _ in range(1, num_block):
                layers.append(block(self.in_channels, out_channels))
            return layers

        def forward(
            self,
            voxel_feats: Tensor,
            coors_bxyz: Tensor,
            spatial_shape: Sequence[int],
            batch_size: int,
            return_multiscale: bool = False,
        ) -> Tensor | tuple[Tensor, list[tuple[Tensor, Tensor, int]]]:
            sp_tensor = spconv.SparseConvTensor(
                voxel_feats.contiguous(),
                coors_bxyz.contiguous(),
                list(spatial_shape),
                batch_size,
            )
            x = self.conv_input(sp_tensor)
            x1 = self.stage1(x)
            x2 = self.stage2(x1)
            x3 = self.stage3(x2)
            x4 = self.stage4(x3)

            y1 = self.up1[0](x4)
            y1 = self.up1[1](y1.replace_feature(torch.cat([y1.features, x3.features], dim=1)))

            y2 = self.up2[0](y1)
            y2 = self.up2[1](y2.replace_feature(torch.cat([y2.features, x2.features], dim=1)))

            y3 = self.up3[0](y2)
            y3 = self.up3[1](y3.replace_feature(torch.cat([y3.features, x1.features], dim=1)))

            y4 = self.up4[0](y3)
            y4 = self.up4[1](y4.replace_feature(torch.cat([y4.features, x.features], dim=1)))
            if return_multiscale:
                pyramid = [
                    (y1.features, y1.indices, 8),
                    (y2.features, y2.indices, 4),
                    (y3.features, y3.indices, 2),
                ]
                return y4.features, pyramid
            return y4.features
else:
    MinkUNet = None  # type: ignore[assignment]


def build_voxel_backbone(
    planes: Sequence[int],
    num_layer: Sequence[int],
    backbone_type: str = "spconv",
) -> nn.Module:
    """Strictly instantiate the configured voxel backbone (no silent fallback)."""
    if backbone_type == "spconv":
        if not HAS_SPCONV or MinkUNet is None:
            raise ImportError(
                "model.backbone='spconv' requires `spconv`, which is not importable in this environment."
            )
        return MinkUNet(planes, num_layer)
    if backbone_type == "ptv3":
        if not HAS_SPCONV:
            raise ImportError(
                "model.backbone='ptv3' requires `spconv` for xCPE, which is not importable in this environment."
            )
        from .ptv3 import PointTransformerV3

        return PointTransformerV3(cs=planes)
    if backbone_type == "fallback":
        return FallbackVoxelBackbone(planes[0], planes[-1])
    raise ValueError(
        f"Unknown model.backbone '{backbone_type}'. Expected 'spconv', 'ptv3', or 'fallback'."
    )
