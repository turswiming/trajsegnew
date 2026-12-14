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


class _PrebakedGroundMasks:
    """Zero-copy read-only `np.memmap` reader for pre-baked `ng_masks.bin` + `ng_offsets.npz`."""

    def __init__(self, bin_path: Path, meta_path: Path, expected_items: int) -> None:
        meta = np.load(meta_path)
        offsets = np.asarray(meta["offsets"], dtype=np.int64)
        counts = np.asarray(meta["counts"], dtype=np.int32)
        if len(counts) != expected_items or len(offsets) != expected_items + 1:
            raise ValueError(
                f"Prebaked ground mask count mismatch: {len(counts)} vs dataset {expected_items}"
            )
        self.bin_path = str(bin_path)
        self.offsets = offsets
        self.counts = counts
        self._mmap: np.memmap | None = None

    def __getstate__(self) -> dict[str, object]:
        return {
            "bin_path": self.bin_path,
            "offsets": self.offsets,
            "counts": self.counts,
        }

    def __setstate__(self, state: dict[str, object]) -> None:
        self.bin_path = str(state["bin_path"])
        self.offsets = state["offsets"]  # type: ignore[assignment]
        self.counts = state["counts"]  # type: ignore[assignment]
        self._mmap = None

    def get(self, idx: int, expected_n_points: int) -> np.ndarray | None:
        if idx < 0 or idx >= len(self.counts) or int(self.counts[idx]) != expected_n_points:
            return None
        if expected_n_points == 0:
            return np.zeros((0,), dtype=bool)
        if self._mmap is None:
            self._mmap = np.memmap(self.bin_path, dtype=np.uint8, mode="r")
        s = int(self.offsets[idx])
        e = int(self.offsets[idx + 1])
        return np.unpackbits(self._mmap[s:e], count=expected_n_points).astype(bool)


def _try_load_prebaked_ground(
    data_dir: str | Path,
    expected_items: int,
    pc_range: Sequence[float],
    sensor_height: float,
) -> _PrebakedGroundMasks | None:
    d = Path(data_dir)
    bin_p = d / "ng_masks.bin"
    meta_p = d / "ng_offsets.npz"
    if not (bin_p.exists() and meta_p.exists()):
        return None
    try:
        meta = np.load(meta_p)
        if "pc_range" in meta and not np.allclose(meta["pc_range"], np.asarray(pc_range), atol=1e-4):
            return None
        if "sensor_height" in meta and abs(float(meta["sensor_height"][0]) - sensor_height) > 1e-3:
            return None
        return _PrebakedGroundMasks(bin_p, meta_p, expected_items=expected_items)
    except Exception:
        return None


def _bounding_box_mask(points: np.ndarray, pc_range: Sequence[float]) -> np.ndarray:
    return (
        (points[:, 0] >= pc_range[0])
        & (points[:, 0] < pc_range[3])
        & (points[:, 1] >= pc_range[1])
        & (points[:, 1] < pc_range[4])
        & (points[:, 2] >= pc_range[2])
        & (points[:, 2] < pc_range[5])
    )


def _resolve_ng_mask(
    idx: int,
    group: h5py.Group,
    points: np.ndarray,
    prebaked: _PrebakedGroundMasks | None,
    packed_cache: dict[int, tuple[np.ndarray, int]],
    ground_filter: PatchworkGroundFilter | None,
) -> np.ndarray:
    n_pts = int(points.shape[0])
    if "ng_packbits" in group:
        ds = group["ng_packbits"]
        if int(ds.attrs.get("n_points", -1)) == n_pts:
            return np.unpackbits(ds[:], count=n_pts).astype(bool)
    if prebaked is not None:
        mm_mask = prebaked.get(idx, n_pts)
        if mm_mask is not None:
            return mm_mask
    cached = packed_cache.get(idx)
    if cached is not None and cached[1] == n_pts:
        return np.unpackbits(cached[0], count=cached[1]).astype(bool)
    assert ground_filter is not None
    ng_mask = ground_filter.non_ground_mask(points)
    packed_cache[idx] = (np.packbits(ng_mask), n_pts)
    return ng_mask


class SegTrainDataset(Dataset):
    """Training dataset reading single-frame (`lidar` + `flow`) or legacy `*_trajectories.h5` files."""

    def __init__(
        self,
        data_dir: str | Path,
        point_cloud_range: Sequence[float] = DEFAULT_POINT_CLOUD_RANGE,
        max_samples: int | None = None,
        trajectory_steps: Sequence[int] = (),
        h5_cache_size: int = 8,
        remove_ground: bool = False,
        ground_sensor_height: float = 1.85,
        load_instance_label: bool = False,
    ) -> None:
        self.data_dir = str(data_dir)
        self.point_cloud_range = tuple(float(v) for v in point_cloud_range)
        self.trajectory_steps = tuple(int(s) for s in trajectory_steps)
        self.remove_ground = bool(remove_ground)
        self.ground_sensor_height = float(ground_sensor_height)
        self.load_instance_label = bool(load_instance_label)
        self._ground_filter = (
            PatchworkGroundFilter(sensor_height=ground_sensor_height)
            if self.remove_ground
            else None
        )
        traj_files = sorted(glob.glob(os.path.join(self.data_dir, "*_trajectories.h5")))
        self.files = traj_files or sorted(glob.glob(os.path.join(self.data_dir, "*.h5")))
        self.items: list[tuple[str, str]] = []
        self._h5_cache = H5HandleCache(max_open=h5_cache_size)
        self._packed_ng_cache: dict[int, tuple[np.ndarray, int]] = {}
        self._populate_items(max_samples)
        self._prebaked_ground = (
            _try_load_prebaked_ground(
                self.data_dir,
                expected_items=len(self.items),
                pc_range=self.point_cloud_range,
                sensor_height=self.ground_sensor_height,
            )
            if self.remove_ground and max_samples is None
            else None
        )

    def _populate_items(self, max_samples: int | None) -> None:
        index_file = os.path.join(self.data_dir, "index_train.pkl")
        if os.path.exists(index_file):
            with open(index_file, "rb") as f:
                cached_items = pickle.load(f)
            for fname, key in cached_items:
                str_fname = str(fname)
                if not str_fname.endswith(".h5"):
                    str_fname = f"{str_fname}.h5"
                full_path = (
                    str_fname
                    if os.path.isabs(str_fname)
                    else os.path.join(self.data_dir, str_fname)
                )
                if os.path.exists(full_path):
                    self.items.append((full_path, str(key)))
                    if max_samples is not None and len(self.items) >= max_samples:
                        return
            if self.items:
                return

        for file_path in self.files:
            with h5py.File(file_path, "r") as hf:
                for key in hf.keys():
                    grp = hf[key]
                    if "flow" not in grp and "SSL_trajectory_step_0" not in grp:
                        continue
                    self.items.append((file_path, str(key)))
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

        if "lidar" in group:
            points = group["lidar"][:]
            flow = group["flow"][:].copy() if "flow" in group else np.zeros_like(points)
            if "flow_is_valid" in group:
                valid_f = group["flow_is_valid"][:].reshape(-1).astype(bool)
                if not valid_f.all():
                    flow[~valid_f] = np.nan
        else:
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

        instance_label: np.ndarray | None = None
        if self.load_instance_label:
            if "instance_label" not in group:
                raise KeyError(
                    f"load_instance_label=True requires 'instance_label' in {file_path}[{group_name}]"
                )
            instance_label = group["instance_label"][:]

        bbox_mask = _bounding_box_mask(points, self.point_cloud_range)
        if not bbox_mask.all():
            points = points[bbox_mask]
            flow = flow[bbox_mask]
            if instance_label is not None:
                instance_label = instance_label[bbox_mask]
            if multi_flows is not None:
                multi_flows = multi_flows[:, bbox_mask]

        if self.remove_ground:
            ng_mask = _resolve_ng_mask(
                idx=idx,
                group=group,
                points=points,
                prebaked=self._prebaked_ground,
                packed_cache=self._packed_ng_cache,
                ground_filter=self._ground_filter,
            )
            points = points[ng_mask]
            flow = flow[ng_mask]
            if instance_label is not None:
                instance_label = instance_label[ng_mask]
            if multi_flows is not None:
                multi_flows = multi_flows[:, ng_mask]

        sample: dict[str, torch.Tensor] = {
            "pc": torch.from_numpy(np.ascontiguousarray(points)).float(),
            "flow": torch.from_numpy(np.ascontiguousarray(flow)).float(),
        }
        if instance_label is not None:
            sample["instance_label"] = torch.from_numpy(
                np.ascontiguousarray(instance_label)
            ).long()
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
        self.ground_sensor_height = float(ground_sensor_height)
        self._ground_filter = (
            PatchworkGroundFilter(sensor_height=ground_sensor_height)
            if self.remove_ground
            else None
        )
        self.items: list[tuple[str, str]] = []
        self._h5_cache = H5HandleCache(max_open=h5_cache_size)
        self._packed_ng_cache: dict[int, tuple[np.ndarray, int]] = {}
        self._populate_items(max_samples)
        self._prebaked_ground = (
            _try_load_prebaked_ground(
                self.data_dir,
                expected_items=len(self.items),
                pc_range=self.point_cloud_range,
                sensor_height=self.ground_sensor_height,
            )
            if self.remove_ground and max_samples is None
            else None
        )

    def _populate_items(self, max_samples: int | None) -> None:
        index_file = os.path.join(self.data_dir, "index_eval.pkl")
        if os.path.exists(index_file):
            with open(index_file, "rb") as f:
                index_list = pickle.load(f)
            for stem, key in index_list:
                str_stem = str(stem)
                fname = str_stem if str_stem.endswith(".h5") else f"{str_stem}.h5"
                h5_path = fname if os.path.isabs(fname) else os.path.join(self.data_dir, fname)
                if os.path.exists(h5_path):
                    self.items.append((h5_path, str(key)))
                    if max_samples is not None and len(self.items) >= max_samples:
                        return
        else:
            for file_path in sorted(glob.glob(os.path.join(self.data_dir, "*.h5"))):
                with h5py.File(file_path, "r") as hf:
                    for key in hf.keys():
                        if "flow" not in hf[key]:
                            continue
                        self.items.append((file_path, str(key)))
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
        if not bbox_mask.all():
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
        if self.remove_ground:
            # Keep full raw point cloud for 100% fair OGC evaluation on official eval_mask,
            # while passing `input_mask` so the model only voxelizes & attends to non-ground points.
            ng_mask = _resolve_ng_mask(
                idx=idx,
                group=group,
                points=points,
                prebaked=self._prebaked_ground,
                packed_cache=self._packed_ng_cache,
                ground_filter=self._ground_filter,
            )
            sample["input_mask"] = torch.from_numpy(np.ascontiguousarray(ng_mask)).bool()
        return sample
