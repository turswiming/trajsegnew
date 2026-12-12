"""Unsupervised LiDAR ground segmentation via Patchwork++ (`pypatchworkpp`)."""

from __future__ import annotations

import numpy as np


class PatchworkGroundFilter:
    """Lazy per-worker Patchwork++ ground segmenter (safe across DataLoader worker forks)."""

    def __init__(self, sensor_height: float = 1.85, min_nonground_points: int = 16) -> None:
        self.sensor_height = float(sensor_height)
        self.min_nonground_points = max(1, int(min_nonground_points))
        self._estimator: object | None = None

    def _get_estimator(self):
        if self._estimator is None:
            try:
                import pypatchworkpp
            except ImportError as exc:
                raise RuntimeError(
                    "data.remove_ground=true requires `pypatchworkpp` to be installed."
                ) from exc
            params = pypatchworkpp.Parameters()
            params.verbose = False
            params.enable_RNR = False
            params.sensor_height = self.sensor_height
            self._estimator = pypatchworkpp.patchworkpp(params)
        return self._estimator

    def __getstate__(self) -> dict[str, object]:
        # Never pickle C++ pybind11 objects across DataLoader workers; re-init lazily per worker.
        return {
            "sensor_height": self.sensor_height,
            "min_nonground_points": self.min_nonground_points,
        }

    def __setstate__(self, state: dict[str, object]) -> None:
        self.sensor_height = float(state["sensor_height"])
        self.min_nonground_points = int(state["min_nonground_points"])
        self._estimator = None

    def non_ground_mask(self, points: np.ndarray) -> np.ndarray:
        """Return bool mask `[N]` where `True` indicates non-ground points."""
        n_pts = int(points.shape[0])
        if n_pts == 0:
            return np.zeros((0,), dtype=bool)
        if n_pts < self.min_nonground_points:
            return np.ones((n_pts,), dtype=bool)

        estimator = self._get_estimator()
        pts64 = np.ascontiguousarray(points[:, :3], dtype=np.float64)
        estimator.estimateGround(pts64)
        ng_idx = estimator.getNongroundIndices()
        mask = np.zeros((n_pts,), dtype=bool)
        if len(ng_idx) > 0:
            mask[ng_idx] = True
        if int(mask.sum()) < self.min_nonground_points:
            return np.ones((n_pts,), dtype=bool)
        return mask
