"""AV2 H5 datasets and synthetic rigid-motion dataset for self-supervised 3D segmentation."""

from __future__ import annotations

import glob
import os
import pickle
import random
from collections import OrderedDict
from collections.abc import Iterator, Sequence
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

DEFAULT_POINT_CLOUD_RANGE = (-51.2, -51.2, -3.0, 51.2, 51.2, 4.2)


class _H5HandleCache:
    """Process-local LRU cache of read-only HDF5 file handles (fork-safe for DataLoader workers)."""

    def __init__(self, max_open: int = 8) -> None:
        self._max_open = max(1, int(max_open))
        self._pid = os.getpid()
        self._handles: OrderedDict[str, h5py.File] = OrderedDict()

    def _reset_if_forked(self) -> None:
        pid = os.getpid()
        if pid != self._pid:
            # Never touch parent HDF5 handles after fork; discard references cleanly.
            self._handles = OrderedDict()
            self._pid = pid

    def get(self, file_path: str) -> h5py.File:
        self._reset_if_forked()
        hf = self._handles.get(file_path)
        if hf is not None:
            self._handles.move_to_end(file_path)
            return hf
        hf = h5py.File(file_path, "r")
        self._handles[file_path] = hf
        while len(self._handles) > self._max_open:
            _, oldest = self._handles.popitem(last=False)
            try:
                oldest.close()
            except Exception:
                pass
        return hf

    def close(self) -> None:
        for hf in self._handles.values():
            try:
                hf.close()
            except Exception:
                pass
        self._handles.clear()

    def __getstate__(self) -> dict[str, int]:
        return {"_max_open": self._max_open}

    def __setstate__(self, state: dict[str, int]) -> None:
        self._max_open = state["_max_open"]
        self._pid = os.getpid()
        self._handles = OrderedDict()


class FileGroupedShuffleSampler(Sampler[int]):
    """Shuffles `.h5` file order per epoch and shuffles frames within small file groups.

    Avoids random-access cache thrashing when reading hundreds of large `.h5` files
    over networked/FUSE filesystems (such as Google Drive FUSE on Colab).
    """

    def __init__(
        self,
        items: Sequence[tuple[str, str]],
        group_size: int = 4,
        seed: int = 42,
    ) -> None:
        self.group_size = max(1, int(group_size))
        self.seed = int(seed)
        self._epoch = 0
        self._length = len(items)

        file_to_indices: OrderedDict[str, list[int]] = OrderedDict()
        for idx, (file_path, _key) in enumerate(items):
            file_to_indices.setdefault(file_path, []).append(idx)
        self._file_groups: list[list[int]] = list(file_to_indices.values())

    def __len__(self) -> int:
        return self._length

    def __iter__(self) -> Iterator[int]:
        rng = random.Random(self.seed + self._epoch)
        self._epoch += 1

        file_order = list(range(len(self._file_groups)))
        rng.shuffle(file_order)

        indices: list[int] = []
        for start in range(0, len(file_order), self.group_size):
            chunk: list[int] = []
            for file_idx in file_order[start : start + self.group_size]:
                chunk.extend(self._file_groups[file_idx])
            rng.shuffle(chunk)
            indices.extend(chunk)
        return iter(indices)


def _select_quadrant_mask(points: np.ndarray, quadrant_idx: int) -> np.ndarray:
    """Split point cloud into 4 XY quadrants around its centroid and return one quadrant mask."""
    if points.shape[0] == 0:
        return np.zeros((0,), dtype=bool)
    centroid = np.mean(points, axis=0)
    x_coords = points[:, 0]
    y_coords = points[:, 1]
    quad = quadrant_idx % 4
    if quad == 0:
        return (x_coords < centroid[0]) & (y_coords < centroid[1])
    if quad == 1:
        return (x_coords >= centroid[0]) & (y_coords < centroid[1])
    if quad == 2:
        return (x_coords < centroid[0]) & (y_coords >= centroid[1])
    return (x_coords >= centroid[0]) & (y_coords >= centroid[1])


def _bounding_box_mask(points: np.ndarray, pc_range: Sequence[float]) -> np.ndarray:
    """Return boolean mask for points strictly inside `[min_xyz, max_xyz)`."""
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
        split_quadrants: bool = True,
        max_samples: int | None = None,
    ) -> None:
        self.data_dir = str(data_dir)
        self.point_cloud_range = tuple(float(v) for v in point_cloud_range)
        self.split_quadrants = split_quadrants
        self.files = sorted(glob.glob(os.path.join(self.data_dir, "*_trajectories.h5")))
        self.items: list[tuple[str, str]] = []
        self._h5_cache = _H5HandleCache(max_open=8)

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

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | int]:
        file_path, group_name = self.items[idx]
        hf = self._h5_cache.get(file_path)
        group = hf[group_name]
        points = group["SSL_trajectory_step_0"][:]
        if "SSL_trajectory_step_1" in group:
            flow = group["SSL_trajectory_step_1"][:] - points
        else:
            flow = np.zeros_like(points)
        trajectory = (
            group["SSL_long_term_trajectory"][:]
            if "SSL_long_term_trajectory" in group
            else None
        )

        if self.split_quadrants:
            q_mask = _select_quadrant_mask(points, idx)
            points = points[q_mask]
            flow = flow[q_mask]
            if trajectory is not None:
                trajectory = _slice_trajectory_points(trajectory, q_mask)

        bbox_mask = _bounding_box_mask(points, self.point_cloud_range)
        points = points[bbox_mask]
        flow = flow[bbox_mask]

        sample: dict[str, torch.Tensor | int] = {
            "pc": torch.from_numpy(np.ascontiguousarray(points)).float(),
            "flow": torch.from_numpy(np.ascontiguousarray(flow)).float(),
        }
        if trajectory is not None:
            trajectory = _slice_trajectory_points(trajectory, bbox_mask)
            sample["trajectories"] = torch.from_numpy(np.ascontiguousarray(trajectory)).float()
        if self.split_quadrants:
            sample["part"] = idx % 4
        return sample


def _slice_trajectory_points(trajectory: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Slice trajectory array supporting both `[T, N, 3]` and `[N, T, 3]` layouts."""
    if trajectory.ndim == 3 and trajectory.shape[1] == mask.shape[0]:
        return trajectory[:, mask]
    if trajectory.ndim >= 2 and trajectory.shape[0] == mask.shape[0]:
        return trajectory[mask]
    return trajectory


class SegValDataset(Dataset):
    """Validation dataset reading AV2 `.h5` point clouds, flow, instance labels, and eval masks."""

    def __init__(
        self,
        data_dir: str | Path,
        point_cloud_range: Sequence[float] = DEFAULT_POINT_CLOUD_RANGE,
        split_quadrants: bool = False,
        max_samples: int | None = None,
    ) -> None:
        self.data_dir = str(data_dir)
        self.point_cloud_range = tuple(float(v) for v in point_cloud_range)
        self.split_quadrants = split_quadrants
        self.items: list[tuple[str, str]] = []
        self._h5_cache = _H5HandleCache(max_open=8)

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

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | int]:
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

        if self.split_quadrants:
            q_mask = _select_quadrant_mask(points, idx)
            points = points[q_mask]
            flow = flow[q_mask]
            instance_label = instance_label[q_mask]
            eval_mask = eval_mask[q_mask]

        bbox_mask = _bounding_box_mask(points, self.point_cloud_range)
        points = points[bbox_mask]
        flow = flow[bbox_mask]
        instance_label = instance_label[bbox_mask]
        eval_mask = eval_mask[bbox_mask]

        sample: dict[str, torch.Tensor | int] = {
            "pc": torch.from_numpy(np.ascontiguousarray(points)).float(),
            "flow": torch.from_numpy(np.ascontiguousarray(flow)).float(),
            "instance_label": torch.from_numpy(np.ascontiguousarray(instance_label)).long(),
            "eval_mask": torch.from_numpy(np.ascontiguousarray(eval_mask)).bool(),
        }
        if self.split_quadrants:
            sample["part"] = idx % 4
        return sample


class SyntheticRigidSceneDataset(Dataset):
    """Deterministic multi-rigid-body synthetic dataset for fast verification & unit tests."""

    def __init__(
        self,
        num_samples: int = 8,
        num_bg_points: int = 256,
        num_objects: int = 3,
        points_per_object: int = 64,
        seed: int = 42,
    ) -> None:
        self.num_samples = num_samples
        self.num_bg_points = num_bg_points
        self.num_objects = num_objects
        self.points_per_object = points_per_object
        self.seed = seed

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        rng = np.random.default_rng(self.seed + idx)

        # Static ground plane undergoing small ego-motion
        bg_xy = rng.uniform(-15.0, 15.0, size=(self.num_bg_points, 2))
        bg_z = rng.normal(-1.5, 0.03, size=(self.num_bg_points, 1))
        bg_pts = np.concatenate([bg_xy, bg_z], axis=1)

        ego_yaw = rng.uniform(-0.02, 0.02)
        c, s = np.cos(ego_yaw), np.sin(ego_yaw)
        r_ego = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        t_ego = np.array([rng.uniform(-0.3, 0.3), rng.uniform(-0.1, 0.1), 0.0])
        bg_flow = (bg_pts @ r_ego.T + t_ego) - bg_pts

        pts_list = [bg_pts]
        flow_list = [bg_flow]
        labels_list = [np.zeros(self.num_bg_points, dtype=np.int64)]

        for obj_id in range(1, self.num_objects + 1):
            center = np.array([
                rng.uniform(-10.0, 10.0),
                rng.uniform(-10.0, 10.0),
                rng.uniform(-0.5, 0.5),
            ])
            local = rng.uniform([-1.8, -0.8, -0.6], [1.8, 0.8, 0.6], size=(self.points_per_object, 3))
            obj_pts = local + center

            yaw = rng.uniform(-0.15, 0.15)
            co, so = np.cos(yaw), np.sin(yaw)
            r_obj = np.array([[co, -so, 0.0], [so, co, 0.0], [0.0, 0.0, 1.0]])
            t_obj = np.array([rng.uniform(0.4, 1.2), rng.uniform(-0.6, 0.6), 0.0])
            obj_next = (local @ r_obj.T) + center + t_obj
            obj_flow = obj_next - obj_pts

            pts_list.append(obj_pts)
            flow_list.append(obj_flow)
            labels_list.append(np.full(self.points_per_object, obj_id, dtype=np.int64))

        pts = np.concatenate(pts_list, axis=0)
        flow = np.concatenate(flow_list, axis=0)
        labels = np.concatenate(labels_list, axis=0)
        eval_mask = np.ones(pts.shape[0], dtype=bool)

        return {
            "pc": torch.from_numpy(pts).float(),
            "flow": torch.from_numpy(flow).float(),
            "instance_label": torch.from_numpy(labels).long(),
            "eval_mask": torch.from_numpy(eval_mask).bool(),
        }
