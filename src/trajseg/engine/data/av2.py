"""Argoverse 2 HDF5 training and validation datasets."""

from __future__ import annotations

import glob
import os
import pickle
from collections.abc import Sequence
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from trajseg.engine.data.ground import PatchworkGroundFilter
from trajseg.engine.data.h5_cache import H5HandleCache

DEFAULT_POINT_CLOUD_RANGE = (-51.2, -51.2, -3.0, 51.2, 51.2, 4.2)


def _bounding_box_mask(points: np.ndarray, pc_range: Sequence[float]) -> np.ndarray:
    return (
        (points[:, 0] >= pc_range[0])
        & (points[:, 0] < pc_range[3])
        & (points[:, 1] >= pc_range[1])
        & (points[:, 1] < pc_range[4])
        & (points[:, 2] >= pc_range[2])
        & (points[:, 2] < pc_range[5])
    )


class SegTrainDataset(Dataset):
    """Training dataset reading `*_trajectories.h5` pseudo-labeled scene flow files."""

    def __init__(
        self,
        data_dir: str | Path,
        point_cloud_range: Sequence[float] = DEFAULT_POINT_CLOUD_RANGE,
        max_samples: int | None = None,
        trajectory_steps: Sequence[int] = (),
        h5_cache_size: int = 8,
        remove_ground: bool = False,
        ground_sensor_height: float = 1.85,
    ) -> None:
        self.data_dir = str(data_dir)
        self.point_cloud_range = tuple(float(v) for v in point_cloud_range)
        self.trajectory_steps = tuple(int(s) for s in trajectory_steps)
        self.remove_ground = bool(remove_ground)
        self._ground_filter = (
            PatchworkGroundFilter(sensor_height=ground_sensor_height)
            if self.remove_ground
            else None
        )
        self.files = sorted(glob.glob(os.path.join(self.data_dir, "*_trajectories.h5")))
        self.items: list[tuple[str, str]] = []
        self._h5_cache = H5HandleCache(max_open=h5_cache_size)
        self._packed_ng_cache: dict[int, tuple[np.ndarray, int]] = {}

        index_file = os.path.join(self.data_dir, "index_train.pkl")
        if os.path.exists(index_file):
            with open(index_file, "rb") as f:
                cached_items = pickle.load(f)
            for fname, key in cached_items:
                full_path = fname if os.path.isabs(fname) else os.path.join(self.data_dir, fname)
                if os.path.exists(full_path):
                    self.items.append((full_path, key))
                    if max_samples is not None and len(self.items) >= max_samples:
                        return
            if self.items:
                return

        for file_path in self.files:
            with h5py.File(file_path, "r") as hf:
                for key in hf.keys():
                    self.items.append((file_path, key))
                    if max_samples is not None and len(self.items) >= max_samples:
                        return

        if max_samples is None and self.items and not os.path.exists(index_file):
            try:
                rel_items = [(os.path.basename(fp), key) for fp, key in self.items]
                tmp_index = index_file + ".tmp"
                with open(tmp_index, "wb") as f:
                    pickle.dump(rel_items, f)
                os.replace(tmp_index, index_file)
            except OSError:
                pass

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        file_path, group_name = self.items[idx]
        hf = self._h5_cache.get(file_path)
        group = hf[group_name]
        points = group["SSL_trajectory_step_0"][:]
        if "SSL_trajectory_step_1" in group:
            flow = group["SSL_trajectory_step_1"][:] - points
        else:
            flow = np.zeros_like(points)

        multi_flows: np.ndarray | None = None
        multi_flow_valid: np.ndarray | None = None
        if self.trajectory_steps:
            multi_flows_list: list[np.ndarray] = []
            valid_list: list[bool] = []
            for step_idx in self.trajectory_steps:
                step_key = f"SSL_trajectory_step_{step_idx}"
                if step_key in group:
                    multi_flows_list.append(group[step_key][:] - points)
                    valid_list.append(True)
                else:
                    multi_flows_list.append(np.zeros_like(points))
                    valid_list.append(False)
            multi_flows = np.stack(multi_flows_list, axis=0)
            multi_flow_valid = np.asarray(valid_list, dtype=bool)

        bbox_mask = _bounding_box_mask(points, self.point_cloud_range)
        points = points[bbox_mask]
        flow = flow[bbox_mask]
        if multi_flows is not None:
            multi_flows = multi_flows[:, bbox_mask]

        if self._ground_filter is not None:
            cached = self._packed_ng_cache.get(idx)
            if cached is not None and cached[1] == points.shape[0]:
                ng_mask = np.unpackbits(cached[0], count=cached[1]).astype(bool)
            else:
                ng_mask = self._ground_filter.non_ground_mask(points)
                self._packed_ng_cache[idx] = (np.packbits(ng_mask), int(points.shape[0]))
            points = points[ng_mask]
            flow = flow[ng_mask]
            if multi_flows is not None:
                multi_flows = multi_flows[:, ng_mask]

        sample: dict[str, torch.Tensor] = {
            "pc": torch.from_numpy(np.ascontiguousarray(points)).float(),
            "flow": torch.from_numpy(np.ascontiguousarray(flow)).float(),
        }
        if multi_flows is not None and multi_flow_valid is not None:
            sample["multi_flows"] = torch.from_numpy(np.ascontiguousarray(multi_flows)).float()
            sample["multi_flow_valid"] = torch.from_numpy(multi_flow_valid)
        return sample


class SegValDataset(Dataset):
    """Validation dataset reading AV2 `.h5` point clouds, flow, instance labels, and eval masks."""

    def __init__(
        self,
        data_dir: str | Path,
        point_cloud_range: Sequence[float] = DEFAULT_POINT_CLOUD_RANGE,
        max_samples: int | None = None,
        h5_cache_size: int = 8,
        remove_ground: bool = False,
        ground_sensor_height: float = 1.85,
    ) -> None:
        self.data_dir = str(data_dir)
        self.point_cloud_range = tuple(float(v) for v in point_cloud_range)
        self.remove_ground = bool(remove_ground)
        self._ground_filter = (
            PatchworkGroundFilter(sensor_height=ground_sensor_height)
            if self.remove_ground
            else None
        )
        self.items: list[tuple[str, str]] = []
        self._h5_cache = H5HandleCache(max_open=h5_cache_size)
        self._packed_ng_cache: dict[int, tuple[np.ndarray, int]] = {}

        index_file = os.path.join(self.data_dir, "index_eval.pkl")
        if os.path.exists(index_file):
            with open(index_file, "rb") as f:
                index_list = pickle.load(f)
            for stem, key in index_list:
                h5_path = os.path.join(self.data_dir, f"{stem}.h5")
                if os.path.exists(h5_path):
                    self.items.append((h5_path, key))
                    if max_samples is not None and len(self.items) >= max_samples:
                        return
        else:
            for file_path in sorted(glob.glob(os.path.join(self.data_dir, "*.h5"))):
                with h5py.File(file_path, "r") as hf:
                    for key in hf.keys():
                        self.items.append((file_path, key))
                        if max_samples is not None and len(self.items) >= max_samples:
                            return

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        file_path, group_name = self.items[idx]
        hf = self._h5_cache.get(file_path)
        group = hf[group_name]
        points = group["lidar"][:]
        flow = group["flow"][:]
        instance_label = group["instance_label"][:]
        eval_mask = (
            group["eval_mask"][:].reshape(-1).astype(bool)
            if "eval_mask" in group
            else np.ones(points.shape[0], dtype=bool)
        )

        bbox_mask = _bounding_box_mask(points, self.point_cloud_range)
        points = points[bbox_mask]
        flow = flow[bbox_mask]
        instance_label = instance_label[bbox_mask]
        eval_mask = eval_mask[bbox_mask]

        sample: dict[str, torch.Tensor] = {
            "pc": torch.from_numpy(np.ascontiguousarray(points)).float(),
            "flow": torch.from_numpy(np.ascontiguousarray(flow)).float(),
            "instance_label": torch.from_numpy(np.ascontiguousarray(instance_label)).long(),
            "eval_mask": torch.from_numpy(np.ascontiguousarray(eval_mask)).bool(),
        }
        if self._ground_filter is not None:
            # Keep full raw point cloud for 100% fair OGC evaluation on official eval_mask,
            # while passing `input_mask` so the model only voxelizes & attends to non-ground points.
            cached = self._packed_ng_cache.get(idx)
            if cached is not None and cached[1] == points.shape[0]:
                ng_mask = np.unpackbits(cached[0], count=cached[1]).astype(bool)
            else:
                ng_mask = self._ground_filter.non_ground_mask(points)
                self._packed_ng_cache[idx] = (np.packbits(ng_mask), int(points.shape[0]))
            sample["input_mask"] = torch.from_numpy(np.ascontiguousarray(ng_mask)).bool()
        return sample
