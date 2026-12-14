"""Pre-bake memory-mapped Patchwork++ non-ground bitmasks (`ng_masks.bin` + `ng_offsets.npy`).

Eliminates per-process Epoch-1 C++ Patchwork++ recomputation across training runs and full-dataset
evaluations while allowing DataLoader workers to share a single OS page-cache `np.memmap`.
"""

from __future__ import annotations

import argparse
import glob
import os
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np

DEFAULT_POINT_CLOUD_RANGE = (-51.2, -51.2, -3.0, 51.2, 51.2, 4.2)


def _bounding_box_mask(points: np.ndarray, pc_range: tuple[float, ...]) -> np.ndarray:
    return (
        (points[:, 0] >= pc_range[0])
        & (points[:, 0] < pc_range[3])
        & (points[:, 1] >= pc_range[1])
        & (points[:, 1] < pc_range[4])
        & (points[:, 2] >= pc_range[2])
        & (points[:, 2] < pc_range[5])
    )


class _StandaloneGroundFilter:
    def __init__(self, sensor_height: float = 1.85, min_nonground_points: int = 16) -> None:
        import pypatchworkpp

        self.min_nonground_points = min_nonground_points
        params = pypatchworkpp.Parameters()
        params.verbose = False
        params.enable_RNR = False
        params.sensor_height = float(sensor_height)
        self._est = pypatchworkpp.patchworkpp(params)

    def non_ground_mask(self, points: np.ndarray) -> np.ndarray:
        n_pts = int(points.shape[0])
        if n_pts == 0:
            return np.zeros((0,), dtype=bool)
        if n_pts < self.min_nonground_points:
            return np.ones((n_pts,), dtype=bool)
        self._est.estimateGround(np.ascontiguousarray(points[:, :3], dtype=np.float64))
        ng_idx = self._est.getNongroundIndices()
        mask = np.zeros((n_pts,), dtype=bool)
        if len(ng_idx) > 0:
            mask[ng_idx] = True
        if int(mask.sum()) < self.min_nonground_points:
            return np.ones((n_pts,), dtype=bool)
        return mask


_WORKER_FILTER: _StandaloneGroundFilter | None = None
_WORKER_PC_RANGE: tuple[float, ...] = DEFAULT_POINT_CLOUD_RANGE


def _init_worker(sensor_height: float, pc_range: tuple[float, ...]) -> None:
    global _WORKER_FILTER, _WORKER_PC_RANGE
    _WORKER_FILTER = _StandaloneGroundFilter(sensor_height=sensor_height)
    _WORKER_PC_RANGE = pc_range


def _bake_file_chunk(task: tuple[str, list[tuple[int, str]]]) -> list[tuple[int, bytes, int]]:
    """Process all indexed frames belonging to a single `.h5` file in one open handle."""
    assert _WORKER_FILTER is not None
    file_path, idx_and_keys = task
    results: list[tuple[int, bytes, int]] = []
    with h5py.File(file_path, "r") as hf:
        for global_idx, key in idx_and_keys:
            grp = hf[key]
            pts = grp["lidar"][:] if "lidar" in grp else grp["SSL_trajectory_step_0"][:]
            bbox = _bounding_box_mask(pts, _WORKER_PC_RANGE)
            pts_crop = pts[bbox]
            ng_mask = _WORKER_FILTER.non_ground_mask(pts_crop)
            packed = np.packbits(ng_mask).tobytes()
            results.append((global_idx, packed, int(pts_crop.shape[0])))
    return results


def resolve_dataset_items(data_dir: Path, split: str) -> list[tuple[str, str]]:
    """Return exact `(full_h5_path, group_key)` sequence matching SegTrainDataset / SegValDataset."""
    items: list[tuple[str, str]] = []
    if split == "val":
        idx_file = data_dir / "index_eval.pkl"
        if idx_file.exists():
            with open(idx_file, "rb") as f:
                for stem, key in pickle.load(f):
                    p = data_dir / f"{stem}.h5"
                    if p.exists():
                        items.append((str(p), str(key)))
            if items:
                return items
        for fp in sorted(glob.glob(str(data_dir / "*.h5"))):
            with h5py.File(fp, "r") as hf:
                for k in hf.keys():
                    items.append((fp, str(k)))
        return items

    idx_file = data_dir / "index_train.pkl"
    if idx_file.exists():
        with open(idx_file, "rb") as f:
            for fname, key in pickle.load(f):
                full_p = fname if os.path.isabs(fname) else str(data_dir / fname)
                if os.path.exists(full_p):
                    items.append((full_p, str(key)))
        if items:
            return items

    traj_files = sorted(glob.glob(str(data_dir / "*_trajectories.h5")))
    h5_files = traj_files or sorted(glob.glob(str(data_dir / "*.h5")))
    for fp in h5_files:
        with h5py.File(fp, "r") as hf:
            for k in hf.keys():
                items.append((fp, str(k)))
    return items


def bake_directory(
    data_dir: Path,
    *,
    split: str,
    sensor_height: float = 1.85,
    pc_range: tuple[float, ...] = DEFAULT_POINT_CLOUD_RANGE,
    workers: int = 16,
) -> tuple[Path, Path]:
    items = resolve_dataset_items(data_dir, split=split)
    if not items:
        raise FileNotFoundError(f"No HDF5 items found in {data_dir} (split={split})")

    by_file: dict[str, list[tuple[int, str]]] = {}
    for idx, (fp, key) in enumerate(items):
        by_file.setdefault(fp, []).append((idx, key))

    tasks = sorted(by_file.items())
    packed_by_idx: list[bytes] = [b""] * len(items)
    counts = np.zeros((len(items),), dtype=np.int32)

    eff_workers = max(1, min(int(workers), len(tasks)))
    if eff_workers == 1:
        _init_worker(sensor_height, pc_range)
        for t in tasks:
            for g_idx, packed, n_pts in _bake_file_chunk(t):
                packed_by_idx[g_idx] = packed
                counts[g_idx] = n_pts
    else:
        with ProcessPoolExecutor(
            max_workers=eff_workers,
            initializer=_init_worker,
            initargs=(sensor_height, pc_range),
        ) as pool:
            for chunk_res in pool.map(_bake_file_chunk, tasks, chunksize=2):
                for g_idx, packed, n_pts in chunk_res:
                    packed_by_idx[g_idx] = packed
                    counts[g_idx] = n_pts

    offsets = np.zeros((len(items) + 1,), dtype=np.int64)
    for i, b in enumerate(packed_by_idx):
        offsets[i + 1] = offsets[i] + len(b)

    bin_path = data_dir / "ng_masks.bin"
    meta_path = data_dir / "ng_offsets.npz"
    tmp_bin = data_dir / "ng_masks.bin.tmp"
    tmp_meta = data_dir / "ng_offsets.tmp.npz"

    with open(tmp_bin, "wb") as bf:
        for b in packed_by_idx:
            bf.write(b)
    np.savez(
        tmp_meta,
        offsets=offsets,
        counts=counts,
        pc_range=np.asarray(pc_range, dtype=np.float64),
        sensor_height=np.asarray([sensor_height], dtype=np.float64),
    )
    os.replace(tmp_bin, bin_path)
    os.replace(tmp_meta, meta_path)
    return bin_path, meta_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-bake Patchwork++ bitmasks for AV2 HDF5 splits.")
    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "val"], required=True)
    parser.add_argument("--sensor_height", type=float, default=1.85)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    args = parser.parse_args()

    bin_p, meta_p = bake_directory(
        args.data_dir,
        split=args.split,
        sensor_height=args.sensor_height,
        workers=args.workers,
    )
    print(f"Baked {bin_p} ({bin_p.stat().st_size / (1024**2):.2f} MiB) and {meta_p}", flush=True)


if __name__ == "__main__":
    main()
