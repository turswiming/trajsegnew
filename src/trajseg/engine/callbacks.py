"""Decoupled, zero-sync PyTorch Lightning monitoring callbacks."""

from __future__ import annotations

import time
from typing import Any

import lightning as L
import torch
from torch import Tensor

from trajseg.core import PointBatch, SegPrediction


class PerfMonitorCallback(L.Callback):
    """Logs zero-sync throughput, Drive/DataLoader wait time, CUDA allocator memory, and grad norm."""

    def __init__(self) -> None:
        super().__init__()
        self._last_batch_end_t: float | None = None
        self._batch_start_t: float | None = None

    def on_fit_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        del trainer, pl_module
        self._last_batch_end_t = time.perf_counter()

    def on_train_batch_start(
        self, trainer: L.Trainer, pl_module: L.LightningModule, batch: Any, batch_idx: int
    ) -> None:
        del trainer, batch, batch_idx
        now = time.perf_counter()
        self._batch_start_t = now
        if self._last_batch_end_t is not None:
            data_ms = (now - self._last_batch_end_t) * 1000.0
            pl_module.log("perf/data_time_ms", data_ms, on_step=True, on_epoch=True, batch_size=1)

    def on_train_batch_end(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        del trainer, outputs, batch_idx
        now = time.perf_counter()
        if self._batch_start_t is not None:
            step_s = max(now - self._batch_start_t, 1e-6)
            batch_size = batch.batch_size if isinstance(batch, PointBatch) else 1
            pl_module.log(
                "perf/step_time_ms", step_s * 1000.0, on_step=True, on_epoch=True, batch_size=1
            )
            pl_module.log(
                "perf/samples_per_sec", batch_size / step_s, on_step=True, on_epoch=True, batch_size=1
            )
        if pl_module.device.type == "cuda":
            pl_module.log(
                "perf/gpu_mem_allocated_gb",
                torch.cuda.memory_allocated(pl_module.device) / (1024**3),
                on_step=True,
                on_epoch=False,
                batch_size=1,
            )
            pl_module.log(
                "perf/gpu_mem_reserved_gb",
                torch.cuda.memory_reserved(pl_module.device) / (1024**3),
                on_step=True,
                on_epoch=False,
                batch_size=1,
            )
        self._last_batch_end_t = now

    def on_before_optimizer_step(
        self, trainer: L.Trainer, pl_module: L.LightningModule, optimizer: Any
    ) -> None:
        del optimizer
        if pl_module.global_step % max(1, trainer.log_every_n_steps) != 0:
            return
        grads = [p.grad for p in pl_module.parameters() if p.grad is not None]
        if grads:
            norms = torch._foreach_norm(grads)
            total_norm = torch.linalg.vector_norm(torch.stack(norms))
            pl_module.log(
                "train/grad_norm", total_norm.detach(), on_step=True, on_epoch=False, batch_size=1
            )


class MaskHealthCallback(L.Callback):
    """Logs async GPU-tensor slot collapse & point coverage diagnostics without `.item()` syncs."""

    @staticmethod
    def _compute_stats(pred: SegPrediction) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        device = pred.pred_masks[0].device if pred.pred_masks else torch.device("cpu")
        zero = torch.tensor(0.0, device=device)
        ent_vals: list[Tensor] = []
        slot_count_vals: list[Tensor] = []
        max_share_vals: list[Tensor] = []
        conf_vals: list[Tensor] = []
        valid_ratios: list[Tensor] = []

        with torch.no_grad():
            for mask, valid in zip(pred.pred_masks, pred.valid_masks, strict=True):
                if mask.ndim == 2 and mask.shape[1] > 0:
                    probs = mask.float().clamp(0.0, 1.0)
                    marginal = probs.mean(dim=1)
                    marginal = marginal / marginal.sum().clamp_min(1e-8)
                    ent = -(marginal * torch.log(marginal.clamp_min(1e-8))).sum()
                    ent_vals.append(torch.exp(ent))
                    argmax_ids = probs.argmax(dim=0)
                    slot_counts = torch.bincount(argmax_ids, minlength=probs.shape[0])
                    slot_count_vals.append((slot_counts >= 100).float().sum())
                    max_share_vals.append(marginal.max())
                    conf_vals.append(probs.max(dim=0).values.mean())
                if valid.numel() > 0:
                    valid_ratios.append(valid.float().mean())

        active = torch.stack(ent_vals).mean() if ent_vals else zero
        slot_cnt = torch.stack(slot_count_vals).mean() if slot_count_vals else zero
        max_share = torch.stack(max_share_vals).mean() if max_share_vals else zero
        conf = torch.stack(conf_vals).mean() if conf_vals else zero
        valid_ratio = torch.stack(valid_ratios).mean() if valid_ratios else zero
        return active, slot_cnt, max_share, conf, valid_ratio

    def on_train_batch_end(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        del trainer, outputs, batch_idx
        pred: SegPrediction | None = getattr(pl_module, "_last_train_pred", None)
        if pred is None:
            return
        pl_module._last_train_pred = None  # release tensor references immediately
        bsz = pred.batch_size
        active, slot_cnt, max_share, conf, valid_ratio = self._compute_stats(pred)
        if isinstance(batch, PointBatch):
            pl_module.log(
                "data/points_per_batch",
                float(batch.total_points),
                on_step=True,
                on_epoch=True,
                batch_size=1,
            )
        pl_module.log(
            "data/voxels_per_batch",
            float(pred.total_voxels),
            on_step=True,
            on_epoch=True,
            batch_size=1,
        )
        pl_module.log("data/valid_point_ratio", valid_ratio, on_step=True, on_epoch=True, batch_size=bsz)
        pl_module.log(
            "train/active_slots", active, on_step=True, on_epoch=True, prog_bar=True, batch_size=bsz
        )
        pl_module.log(
            "train/active_slot_count", slot_cnt, on_step=True, on_epoch=True, batch_size=bsz
        )
        pl_module.log("train/max_slot_share", max_share, on_step=True, on_epoch=True, batch_size=bsz)
        pl_module.log("train/mask_confidence", conf, on_step=True, on_epoch=True, batch_size=bsz)

    def on_validation_batch_end(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        del trainer, outputs, batch, batch_idx, dataloader_idx
        pred: SegPrediction | None = getattr(pl_module, "_last_val_pred", None)
        if pred is None:
            return
        pl_module._last_val_pred = None
        bsz = pred.batch_size
        active, slot_cnt, max_share, conf, _ = self._compute_stats(pred)
        pl_module.log("val/active_slots", active, on_step=False, on_epoch=True, batch_size=bsz)
        pl_module.log("val/active_slot_count", slot_cnt, on_step=False, on_epoch=True, batch_size=bsz)
        pl_module.log("val/max_slot_share", max_share, on_step=False, on_epoch=True, batch_size=bsz)
        pl_module.log("val/mask_confidence", conf, on_step=False, on_epoch=True, batch_size=bsz)
