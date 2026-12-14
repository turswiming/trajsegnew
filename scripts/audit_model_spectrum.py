"""SVD weight spectrum (`erank%`, `srank%`, `s1`) and activation covariance effective rank audit.

Evaluates trained `DeltaFlowSeg` checkpoints (`EXP025` 25.8M vs `EXP026` 77.4M on 109k frames) to
diagnose layer-wise effective dimensionality, stable rank, and activation RMS across all stages.
"""

from __future__ import annotations

import argparse
from typing import Any

import numpy as np
import torch

from trajseg.core import load_config, load_config_from_dict
from trajseg.engine import SegmentationTask, build_datamodule


def _svd_stats(mat_2d: torch.Tensor) -> tuple[float, float, float]:
    """Return `(erank_pct, srank_pct, s1)` for a 2D weight matrix `[d_out, d_in]`."""
    m = mat_2d.detach().float()
    min_dim = min(m.shape[0], m.shape[1])
    if min_dim < 2:
        return 100.0, 100.0, float(m.norm().item())
    s = torch.linalg.svdvals(m)
    s1 = float(s[0].item())
    if s1 <= 1e-12:
        return 0.0, 0.0, 0.0
    p = s / s.sum().clamp_min(1e-12)
    ent = -(p * torch.log(p.clamp_min(1e-12))).sum()
    erank = float(torch.exp(ent).item())
    srank = float((s.square().sum() / (s1 * s1)).item())
    return 100.0 * erank / min_dim, 100.0 * srank / min_dim, s1


def _weight_group_spectrum(module: torch.nn.Module) -> dict[str, float]:
    eranks, sranks, s1s = [], [], []
    n_params = sum(p.numel() for p in module.parameters()) / 1e6
    for _, p in module.named_parameters():
        if p.ndim == 2 and min(p.shape) >= 8:
            er, sr, s1 = _svd_stats(p)
            eranks.append(er)
            sranks.append(sr)
            s1s.append(s1)
        elif p.ndim >= 3:
            # spconv weights: `[kX, kY, kZ, C_in, C_out]` or `[C_out, k0, k1, k2, C_in]`
            flat = p.reshape(-1, p.shape[-1])
            if min(flat.shape) >= 8:
                er, sr, s1 = _svd_stats(flat)
                eranks.append(er)
                sranks.append(sr)
                s1s.append(s1)
    return {
        "params_m": n_params,
        "w_erank_pct": float(np.mean(eranks)) if eranks else 0.0,
        "w_srank_pct": float(np.mean(sranks)) if sranks else 0.0,
        "w_s1_max": float(np.max(s1s)) if s1s else 0.0,
    }


def _act_cov_erank_and_rms(feats_list: list[torch.Tensor]) -> tuple[float, float, int]:
    if not feats_list:
        return 0.0, 0.0, 0
    x = torch.cat(feats_list, dim=0).float()
    c_dim = int(x.shape[1])
    rms = float(x.square().mean().sqrt().item())
    if x.shape[0] > 65536:
        idx = torch.randperm(x.shape[0], device=x.device)[:65536]
        x = x[idx]
    xc = x - x.mean(dim=0, keepdim=True)
    cov = (xc.t() @ xc) / max(float(xc.shape[0] - 1), 1.0)
    eig = torch.linalg.eigvalsh(cov).clamp_min(0.0)
    tot = float(eig.sum().item())
    if tot <= 1e-12:
        return 0.0, rms, c_dim
    p = eig / tot
    ent = -(p * torch.log(p.clamp_min(1e-12))).sum()
    erank = float(torch.exp(ent).item())
    return 100.0 * erank / c_dim, rms, c_dim


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--max_batches", type=int, default=30)
    args = parser.parse_args()

    ckpt_meta = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    saved_cfg = ckpt_meta.get("hyper_parameters", {}).get("config")
    config = (
        load_config_from_dict(saved_cfg, overrides=["training.num_workers=4", "training.val_batch_size=8"])
        if isinstance(saved_cfg, dict)
        else load_config(overrides=["training.num_workers=4", "training.val_batch_size=8"])
    )
    config.data.val_dir = args.data_dir
    task = SegmentationTask.load_from_checkpoint(args.checkpoint, config=config).cuda().eval()
    model = task.model
    bb = model.backbone

    stages: list[tuple[str, torch.nn.Module | None]] = [
        ("vfe", model.pc2voxel.feature_net),
        ("conv_in(1/1)", getattr(bb, "conv_input", None)),
        ("stage1(1/2)", getattr(bb, "stage1", None)),
        ("stage2(1/4)", getattr(bb, "stage2", None)),
        ("stage3(1/8)", getattr(bb, "stage3", None)),
        ("attn_x3(1/8)", getattr(bb, "bottleneck_attn_x3", None)),
        ("stage4(1/16)", getattr(bb, "stage4", None)),
        ("attn_x4(1/16)", getattr(bb, "bottleneck_attn_x4", None)),
        ("up1(1/8)", getattr(bb, "up1", None)),
        ("up2(1/4)", getattr(bb, "up2", None)),
        ("up3(1/2)", getattr(bb, "up3", None)),
        ("up4(1/1)", getattr(bb, "up4", None)),
        ("mask3d_head", model.mask3d_head),
    ]

    act_bufs: dict[str, list[torch.Tensor]] = {name: [] for name, m in stages if m is not None}
    handles = []

    def _make_hook(key: str):
        def _hook(_mod: Any, _inp: Any, out: Any) -> None:
            feat = getattr(out, "features", out)
            if isinstance(feat, torch.Tensor) and feat.ndim == 2 and feat.shape[0] > 0:
                sub = feat[:: max(1, feat.shape[0] // 2048)].detach()
                act_bufs[key].append(sub)

        return _hook

    for name, mod in stages:
        if mod is not None:
            target_mod = mod[-1] if isinstance(mod, torch.nn.ModuleList) else mod
            handles.append(target_mod.register_forward_hook(_make_hook(name)))

    dm = build_datamodule(config)
    dm.setup("validate")
    with torch.no_grad():
        for b_i, batch in enumerate(dm.val_dataloader()):
            if b_i >= args.max_batches:
                break
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                model(batch.to("cuda"))

    for h in handles:
        h.remove()

    tot_p = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"\n=== SPECTRAL AUDIT: {args.checkpoint} (Total {tot_p:.2f}M params) ===")
    print(f"{'Stage':15s} | {'Params':>7s} | {'W_erank%':>8s} | {'W_srank%':>8s} | {'W_s1':>7s} | {'ActDim':>6s} | {'ActErank%':>9s} | {'ActRMS':>7s}")
    print("-" * 86)
    for name, mod in stages:
        if mod is None:
            continue
        ws = _weight_group_spectrum(mod)
        act_er, act_rms, c_dim = _act_cov_erank_and_rms(act_bufs[name])
        print(
            f"{name:15s} | {ws['params_m']:6.2f}M | {ws['w_erank_pct']:7.1f}% | {ws['w_srank_pct']:7.1f}% | "
            f"{ws['w_s1_max']:7.2f} | {c_dim:6d} | {act_er:8.1f}% | {act_rms:7.3f}"
        )


if __name__ == "__main__":
    main()
