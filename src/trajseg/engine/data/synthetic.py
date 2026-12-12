"""Deterministic multi-rigid-body synthetic dataset for fast unit tests & smoke tests."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset


class SyntheticRigidSceneDataset(Dataset):
    """Generates deterministic rigid-body scenes with ground ego-motion + moving vehicles."""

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

        bg_xy = rng.uniform(-15.0, 15.0, size=(self.num_bg_points, 2))
        bg_z = rng.normal(-1.5, 0.03, size=(self.num_bg_points, 1))
        bg_pts = np.concatenate([bg_xy, bg_z], axis=1)

        ego_yaw = rng.uniform(-0.02, 0.02)
        c, s = np.cos(ego_yaw), np.sin(ego_yaw)
        r_ego = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        t_ego = np.array([rng.uniform(-0.2, 0.2), rng.uniform(-0.1, 0.1), 0.0], dtype=np.float64)
        bg_flow = (bg_pts @ r_ego.T + t_ego) - bg_pts

        pts_list = [bg_pts]
        flow_list = [bg_flow]
        labels_list = [np.zeros(self.num_bg_points, dtype=np.int64)]

        for obj_id in range(1, self.num_objects + 1):
            center = np.array(
                [rng.uniform(-10.0, 10.0), rng.uniform(-10.0, 10.0), rng.uniform(-0.8, 0.5)],
                dtype=np.float64,
            )
            local = rng.uniform([-1.5, -0.8, -0.6], [1.5, 0.8, 0.6], size=(self.points_per_object, 3))
            obj_pts = local + center

            yaw = rng.uniform(-0.15, 0.15)
            co, so = np.cos(yaw), np.sin(yaw)
            r_obj = np.array([[co, -so, 0.0], [so, co, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            t_obj = rng.uniform([-0.8, -0.8, -0.05], [0.8, 0.8, 0.05])
            obj_target = (local @ r_obj.T) + center + t_obj
            obj_flow = obj_target - obj_pts

            pts_list.append(obj_pts)
            flow_list.append(obj_flow)
            labels_list.append(np.full(self.points_per_object, obj_id, dtype=np.int64))

        points = np.concatenate(pts_list, axis=0).astype(np.float32)
        flow = np.concatenate(flow_list, axis=0).astype(np.float32)
        labels = np.concatenate(labels_list, axis=0)
        eval_mask = np.ones(points.shape[0], dtype=bool)

        return {
            "pc": torch.from_numpy(points),
            "flow": torch.from_numpy(flow),
            "instance_label": torch.from_numpy(labels),
            "eval_mask": torch.from_numpy(eval_mask),
        }
