"""Synthesize full 10Hz single-frame AV2 Sensor Scene Flow GT + pre-baked Patchwork++ ground masks.

Streams directly from AWS Open Data (`https://argoverse.s3.amazonaws.com/datasets/av2/sensor/`),
skipping all camera JPEGs (85% of raw dataset bytes), reproduces OpenSceneFlow/HiMo rigid cuboid +
ego-motion scene flow in `up_lidar` sensor coordinates (`< 7 um` max point/flow error vs `seg_val`),
crops to `point_cloud_range`, pre-bakes `ng_packbits` per frame, and compresses losslessly with
HDF5 `shuffle + lzf` (`~167 GiB` across all ~109,200 10Hz training frames).
"""

from __future__ import annotations

import argparse
import io
import os
import pickle
import random
import tempfile
import time
import urllib.parse
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import h5py
import numpy as np
import pyarrow.feather as feather
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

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


S3_BASE = "https://argoverse.s3.amazonaws.com"
S3_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
BOX_EXPANSION = 0.2

_PROC_GROUND: _StandaloneGroundFilter | None = None
_PROC_RANGE: tuple[float, ...] = DEFAULT_POINT_CLOUD_RANGE


def _make_http_session(pool_size: int = 32) -> requests.Session:
    sess = requests.Session()
    retry = Retry(total=4, backoff_factor=0.4, status_forcelist=(429, 500, 502, 503, 504))
    adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size, max_retries=retry)
    sess.mount("https://", adapter)
    sess.mount("http://", adapter)
    return sess


def list_s3_log_ids(sess: requests.Session, split: str) -> list[str]:
    prefix = f"datasets/av2/sensor/{split}/"
    logs: list[str] = []
    token: str | None = None
    while True:
        params: dict[str, str] = {"list-type": "2", "prefix": prefix, "delimiter": "/", "max-keys": "1000"}
        if token:
            params["continuation-token"] = token
        url = f"{S3_BASE}/?{urllib.parse.urlencode(params)}"
        resp = sess.get(url, timeout=30)
        resp.raise_for_status()
        root = ET.fromstring(resp.text)
        for el in root.findall(".//s3:CommonPrefixes/s3:Prefix", S3_NS):
            if el.text:
                lid = el.text[len(prefix) :].strip("/")
                if lid:
                    logs.append(lid)
        is_trunc = root.findtext("s3:IsTruncated", default="false", namespaces=S3_NS)
        if is_trunc.lower() != "true":
            break
        token = root.findtext("s3:NextContinuationToken", default=None, namespaces=S3_NS)
        if not token:
            break
    return sorted(set(logs))


def list_s3_lidar_sweeps(sess: requests.Session, split: str, log_id: str) -> list[tuple[int, str]]:
    prefix = f"datasets/av2/sensor/{split}/{log_id}/sensors/lidar/"
    sweeps: list[tuple[int, str]] = []
    token: str | None = None
    while True:
        params: dict[str, str] = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
        if token:
            params["continuation-token"] = token
        url = f"{S3_BASE}/?{urllib.parse.urlencode(params)}"
        resp = sess.get(url, timeout=30)
        resp.raise_for_status()
        root = ET.fromstring(resp.text)
        for el in root.findall(".//s3:Contents", S3_NS):
            key_el = el.find("s3:Key", S3_NS)
            if key_el is not None and key_el.text and key_el.text.endswith(".feather"):
                stem = key_el.text.rsplit("/", 1)[-1][: -len(".feather")]
                if stem.isdigit():
                    sweeps.append((int(stem), key_el.text))
        is_trunc = root.findtext("s3:IsTruncated", default="false", namespaces=S3_NS)
        if is_trunc.lower() != "true":
            break
        token = root.findtext("s3:NextContinuationToken", default=None, namespaces=S3_NS)
        if not token:
            break
    sweeps.sort(key=lambda x: x[0])
    return sweeps


def _quat_to_rot(w: float, x: float, y: float, z: float) -> np.ndarray:
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _make_se3(rot: np.ndarray, trans: np.ndarray) -> np.ndarray:
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot
    mat[:3, 3] = trans
    return mat


def _init_proc_worker(sensor_height: float, pc_range: tuple[float, ...]) -> None:
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_MAX_THREADS"):
        os.environ[k] = "1"
    global _PROC_GROUND, _PROC_RANGE
    _PROC_GROUND = _StandaloneGroundFilter(sensor_height=sensor_height)
    _PROC_RANGE = pc_range


def _synthesize_single_pair(
    args: tuple[
        int,
        bytes,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        dict[str, tuple[np.ndarray, np.ndarray, int]],
        dict[str, tuple[np.ndarray, np.ndarray, int]],
    ],
) -> tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Compute cropped `lidar`, `flow`, `flow_is_valid`, `instance_label`, `ng_packbits` for 1 pair."""
    assert _PROC_GROUND is not None
    ts0, sw0_bytes, rot_e_s, trans_e_s, t_e1_e0, cub0, cub1 = args

    sw_tbl = feather.read_table(io.BytesIO(sw0_bytes), columns=["x", "y", "z"])
    raw_xyz = np.column_stack(
        [sw_tbl["x"].to_numpy(), sw_tbl["y"].to_numpy(), sw_tbl["z"].to_numpy()]
    ).astype(np.float32)
    if raw_xyz.shape[0] < 256:
        return None

    sensor_xyz = ((raw_xyz.astype(np.float64) - trans_e_s) @ rot_e_s).astype(np.float32)
    bbox_mask = _bounding_box_mask(sensor_xyz, _PROC_RANGE)
    if int(bbox_mask.sum()) < 64:
        return None

    rot_e1_e0 = t_e1_e0[:3, :3].astype(np.float32)
    tr_e1_e0 = t_e1_e0[:3, 3].astype(np.float32)
    flow = (raw_xyz @ rot_e1_e0.T + tr_e1_e0) - raw_xyz
    valid = np.ones((raw_xyz.shape[0],), dtype=bool)
    inst = np.full((raw_xyz.shape[0],), -1, dtype=np.int16)

    inv_t_e1_e0 = np.linalg.inv(t_e1_e0)
    raw64 = raw_xyz.astype(np.float64)

    for uid, (t0, lwh0, inst_id) in cub0.items():
        local = (raw64 - t0[:3, 3]) @ t0[:3, :3]
        inside0 = (np.abs(local) <= (lwh0 * 0.5)).all(axis=1)
        if uid in cub1:
            t1, _, _ = cub1[uid]
            t_1_0 = t1 @ np.linalg.inv(t0)
            lwh = lwh0.copy()
            if inside0.any():
                t_rel = inv_t_e1_e0 @ t_1_0
                pts0 = raw_xyz[inside0]
                rel_f = (
                    pts0 @ t_rel[:3, :3].astype(np.float32).T + t_rel[:3, 3].astype(np.float32)
                ) - pts0
                delta_move = float(np.abs(np.linalg.norm(rel_f, axis=0).mean()))
            else:
                delta_move = 0.0
            if delta_move > 0.04:
                lwh[0] += BOX_EXPANSION + min(delta_move / 2.0, 2.0)
                lwh[1] += BOX_EXPANSION
                lwh[2] += BOX_EXPANSION
            inside = (np.abs(local) <= (lwh * 0.5)).all(axis=1)
            if inside.any():
                pts_obj = raw_xyz[inside]
                flow[inside] = (
                    pts_obj @ t_1_0[:3, :3].astype(np.float32).T
                    + t_1_0[:3, 3].astype(np.float32)
                ) - pts_obj
                inst[inside] = np.int16(inst_id)
        else:
            lwh = lwh0.copy()
            lwh[0] += BOX_EXPANSION
            lwh[1] += BOX_EXPANSION
            inside = (np.abs(local) <= (lwh * 0.5)).all(axis=1)
            valid[inside] = False
            inst[inside] = np.int16(inst_id)

    pc_crop = np.ascontiguousarray(sensor_xyz[bbox_mask], dtype=np.float32)
    flow_crop = np.ascontiguousarray(flow[bbox_mask], dtype=np.float32)
    valid_crop = np.ascontiguousarray(valid[bbox_mask], dtype=bool)
    inst_crop = np.ascontiguousarray(inst[bbox_mask], dtype=np.int16)
    ng_mask = _PROC_GROUND.non_ground_mask(pc_crop)
    ng_packed = np.packbits(ng_mask)
    return str(ts0), pc_crop, flow_crop, valid_crop, inst_crop, ng_packed


def process_one_log(
    sess: requests.Session,
    pool: ProcessPoolExecutor,
    split: str,
    log_id: str,
    out_h5_path: Path,
) -> list[str]:
    base_prefix = f"datasets/av2/sensor/{split}/{log_id}"
    sweeps = list_s3_lidar_sweeps(sess, split, log_id)
    if len(sweeps) < 2:
        return []

    meta_keys = {
        "cal": f"{base_prefix}/calibration/egovehicle_SE3_sensor.feather",
        "pose": f"{base_prefix}/city_SE3_egovehicle.feather",
        "ann": f"{base_prefix}/annotations.feather",
    }

    def _fetch(s3_key: str) -> bytes | None:
        r = sess.get(f"{S3_BASE}/{s3_key}", timeout=30)
        if r.status_code == 404:
            return None
        r.raise_for_status()
        return r.content

    with ThreadPoolExecutor(max_workers=20) as dl_pool:
        meta_futs = {k: dl_pool.submit(_fetch, v) for k, v in meta_keys.items()}
        # Only need sweeps[0 .. len-2] point clouds (ts1 only uses pose + cuboid annotation!)
        sw_futs = {ts: dl_pool.submit(_fetch, key) for ts, key in sweeps[:-1]}
        cal_bytes = meta_futs["cal"].result()
        pose_bytes = meta_futs["pose"].result()
        ann_bytes = meta_futs["ann"].result()
        sweep_bytes = {ts: fut.result() for ts, fut in sw_futs.items()}

    if cal_bytes is None or pose_bytes is None:
        return []

    cal_tbl = feather.read_table(io.BytesIO(cal_bytes))
    names = cal_tbl["sensor_name"].to_pylist()
    idx_up = names.index("up_lidar")
    rot_e_s = _quat_to_rot(*[cal_tbl[c][idx_up].as_py() for c in ("qw", "qx", "qy", "qz")])
    trans_e_s = np.array(
        [cal_tbl[c][idx_up].as_py() for c in ("tx_m", "ty_m", "tz_m")], dtype=np.float64
    )

    pose_tbl = feather.read_table(io.BytesIO(pose_bytes))
    pose_map: dict[int, np.ndarray] = {}
    p_ts = pose_tbl["timestamp_ns"].to_pylist()
    p_qw, p_qx, p_qy, p_qz = [pose_tbl[c].to_pylist() for c in ("qw", "qx", "qy", "qz")]
    p_tx, p_ty, p_tz = [pose_tbl[c].to_pylist() for c in ("tx_m", "ty_m", "tz_m")]
    for i, ts in enumerate(p_ts):
        pose_map[int(ts)] = _make_se3(
            _quat_to_rot(p_qw[i], p_qx[i], p_qy[i], p_qz[i]),
            np.array([p_tx[i], p_ty[i], p_tz[i]], dtype=np.float64),
        )

    cuboids_by_ts: dict[int, dict[str, tuple[np.ndarray, np.ndarray, int]]] = {}
    track_to_int: dict[str, int] = {}
    if ann_bytes is not None:
        ann_tbl = feather.read_table(io.BytesIO(ann_bytes))
        a_ts = ann_tbl["timestamp_ns"].to_pylist()
        a_uid = ann_tbl["track_uuid"].to_pylist()
        a_qw, a_qx, a_qy, a_qz = [ann_tbl[c].to_pylist() for c in ("qw", "qx", "qy", "qz")]
        a_tx, a_ty, a_tz = [ann_tbl[c].to_pylist() for c in ("tx_m", "ty_m", "tz_m")]
        a_l, a_w, a_h = [ann_tbl[c].to_pylist() for c in ("length_m", "width_m", "height_m")]
        for i, ts in enumerate(a_ts):
            uid = str(a_uid[i])
            if uid not in track_to_int:
                track_to_int[uid] = len(track_to_int)
            t_mat = _make_se3(
                _quat_to_rot(a_qw[i], a_qx[i], a_qy[i], a_qz[i]),
                np.array([a_tx[i], a_ty[i], a_tz[i]], dtype=np.float64),
            )
            lwh = np.array([a_l[i], a_w[i], a_h[i]], dtype=np.float64)
            cuboids_by_ts.setdefault(int(ts), {})[uid] = (t_mat, lwh, track_to_int[uid])

    pair_tasks = []
    for idx in range(len(sweeps) - 1):
        ts0 = sweeps[idx][0]
        ts1 = sweeps[idx + 1][0]
        b0 = sweep_bytes.get(ts0)
        if b0 is None or ts0 not in pose_map or ts1 not in pose_map:
            continue
        t_e1_e0 = np.linalg.inv(pose_map[ts1]) @ pose_map[ts0]
        pair_tasks.append(
            (
                ts0,
                b0,
                rot_e_s,
                trans_e_s,
                t_e1_e0,
                cuboids_by_ts.get(ts0, {}),
                cuboids_by_ts.get(ts1, {}),
            )
        )

    out_h5_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_h5_path.with_suffix(".h5.tmp")
    written_keys: list[str] = []
    with h5py.File(tmp_path, "w") as hf:
        for res in pool.map(_synthesize_single_pair, pair_tasks, chunksize=8):
            if res is None:
                continue
            key, pc_crop, flow_crop, valid_crop, inst_crop, ng_packed = res
            grp = hf.create_group(key)
            grp.create_dataset("lidar", data=pc_crop, compression="lzf", shuffle=True)
            grp.create_dataset("flow", data=flow_crop, compression="lzf", shuffle=True)
            grp.create_dataset("flow_is_valid", data=valid_crop, compression="lzf")
            grp.create_dataset("instance_label", data=inst_crop, compression="lzf", shuffle=True)
            ng_ds = grp.create_dataset("ng_packbits", data=ng_packed)
            ng_ds.attrs["n_points"] = int(pc_crop.shape[0])
            written_keys.append(key)

    if written_keys:
        os.replace(tmp_path, out_h5_path)
    elif tmp_path.exists():
        tmp_path.unlink()
    return sorted(written_keys)


def build_gcs_index(gcs_bucket: str, gcs_prefix: str, gcs_sa: str, index_name: str = "index_train.pkl") -> int:
    from google.cloud import storage

    client = storage.Client.from_service_account_json(os.path.expanduser(gcs_sa))
    bucket = client.bucket(gcs_bucket)
    prefix = gcs_prefix.rstrip("/") + "/"
    h5_blobs = sorted(
        [b for b in bucket.list_blobs(prefix=prefix) if b.name.endswith(".h5")],
        key=lambda x: x.name,
    )
    items: list[tuple[str, str]] = []

    def _inspect_one(blob: storage.Blob) -> list[tuple[str, str]]:
        fname = blob.name[len(prefix) :]
        raw = blob.download_as_bytes()
        with h5py.File(io.BytesIO(raw), "r") as hf:
            return [(fname, k) for k in sorted(hf.keys())]

    with ThreadPoolExecutor(max_workers=16) as pool:
        for sub in pool.map(_inspect_one, h5_blobs):
            items.extend(sub)

    payload = pickle.dumps(items)
    bucket.blob(f"{prefix}{index_name}").upload_from_string(payload)
    return len(items)


def _hf_commit_with_retry(
    api,
    repo_id: str,
    operations: list,
    commit_message: str,
    max_retries: int = 6,
) -> None:
    for attempt in range(max_retries):
        try:
            api.create_commit(
                repo_id=repo_id,
                repo_type="dataset",
                operations=operations,
                commit_message=commit_message,
            )
            return
        except Exception as exc:
            if attempt == max_retries - 1:
                raise
            wait_s = (2.0 ** attempt) + random.uniform(0.5, 3.0)
            print(f"[HF-RETRY] attempt={attempt + 1}/{max_retries} err={exc} sleep={wait_s:.1f}s", flush=True)
            time.sleep(wait_s)


def build_hf_index(hf_repo: str, hf_prefix: str, index_name: str = "index_train.pkl") -> int:
    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

    api = HfApi()
    pref = hf_prefix.strip("/")
    repo_files = api.list_repo_files(repo_id=hf_repo, repo_type="dataset")
    shard_pkls = sorted(
        f for f in repo_files if f.startswith(f"{pref}/shard_index_") and f.endswith(".pkl")
    )
    existing_h5 = {
        f[len(pref) + 1 :] for f in repo_files if f.startswith(f"{pref}/") and f.endswith(".h5")
    }
    merged_map: dict[tuple[str, str], None] = {}
    for sp in shard_pkls:
        local_p = hf_hub_download(repo_id=hf_repo, repo_type="dataset", filename=sp)
        with open(local_p, "rb") as pf:
            for fname, key in pickle.load(pf):
                if fname in existing_h5:
                    merged_map[(fname, str(key))] = None

    items = sorted(merged_map.keys())
    payload = pickle.dumps(items)
    _hf_commit_with_retry(
        api,
        hf_repo,
        [CommitOperationAdd(path_in_repo=f"{pref}/{index_name}", path_or_fileobj=payload)],
        commit_message=f"data({pref}): publish merged {index_name} ({len(items)} frames across {len(existing_h5)} logs)",
    )
    return len(items)


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthesize full 10Hz AV2 Sensor Scene Flow GT.")
    parser.add_argument("--split", choices=["train", "val"], default="train")
    parser.add_argument("--output_dir", type=Path, default=None, help="Local output dir (if keeping local).")
    parser.add_argument("--hf_repo", type=str, default="", help="Optional HF Dataset repo, e.g. floatshell/av2-trajseg-compact")
    parser.add_argument("--hf_prefix", type=str, default="", help="Subfolder in HF repo, e.g. seg_train")
    parser.add_argument("--hf_batch_size", type=int, default=35, help="Logs per batched HF commit (avoids 128 commits/hr limit)")
    parser.add_argument("--build_hf_index_only", action="store_true")
    parser.add_argument("--gcs_bucket", type=str, default="", help="Optional GCS bucket for streaming upload.")
    parser.add_argument("--gcs_prefix", type=str, default="", help="GCS prefix, e.g. av2_full_10hz_gt/seg_train")
    parser.add_argument("--gcs_sa", type=str, default="/content/gcs-sa.json")
    parser.add_argument("--shard_idx", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--start_idx", type=int, default=-1, help="Explicit slice start (overrides num_shards).")
    parser.add_argument("--end_idx", type=int, default=-1, help="Explicit slice end (overrides num_shards).")
    parser.add_argument("--max_logs", type=int, default=0, help="Optional cap for smoke testing.")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 1))
    parser.add_argument("--sensor_height", type=float, default=1.85)
    parser.add_argument("--build_gcs_index_only", action="store_true")
    args = parser.parse_args()

    if args.build_hf_index_only:
        idx_name = "index_train.pkl" if args.split == "train" else "index_total.pkl"
        pref = args.hf_prefix or f"seg_{args.split}"
        n_total = build_hf_index(args.hf_repo, pref, index_name=idx_name)
        print(f"[HF-INDEX] Uploaded {pref}/{idx_name} with {n_total} frames to {args.hf_repo}", flush=True)
        return

    if args.build_gcs_index_only:
        idx_name = "index_train.pkl" if args.split == "train" else "index_total.pkl"
        n_total = build_gcs_index(args.gcs_bucket, args.gcs_prefix, args.gcs_sa, index_name=idx_name)
        print(f"[INDEX] Uploaded {idx_name} with {n_total} frames to gs://{args.gcs_bucket}/{args.gcs_prefix}", flush=True)
        return

    sess = _make_http_session()
    all_logs = list_s3_log_ids(sess, args.split)
    if args.start_idx >= 0 and args.end_idx > args.start_idx:
        shard_logs = all_logs[args.start_idx : args.end_idx]
    else:
        shard_logs = all_logs[args.shard_idx :: args.num_shards]
    if args.max_logs > 0:
        shard_logs = shard_logs[: args.max_logs]

    hf_api = None
    hf_pref = (args.hf_prefix or f"seg_{args.split}").strip("/")
    existing_remote: set[str] = set()
    if args.hf_repo:
        from huggingface_hub import HfApi

        hf_api = HfApi()
        for f in hf_api.list_repo_files(repo_id=args.hf_repo, repo_type="dataset"):
            if f.startswith(f"{hf_pref}/") and f.endswith(".h5"):
                existing_remote.add(f[len(hf_pref) + 1 : -len(".h5")])

    gcs_bucket_obj = None
    if args.gcs_bucket and args.gcs_prefix:
        from google.cloud import storage

        client = storage.Client.from_service_account_json(os.path.expanduser(args.gcs_sa))
        gcs_bucket_obj = client.bucket(args.gcs_bucket)
        pref = args.gcs_prefix.rstrip("/") + "/"
        for b in gcs_bucket_obj.list_blobs(prefix=pref):
            rel = b.name[len(pref) :]
            if rel.endswith(".h5") and int(b.size or 0) > 1024:
                existing_remote.add(rel[: -len(".h5")])

    print(
        f"[SYNTH] split={args.split} total_s3_logs={len(all_logs)} shard={args.shard_idx}/{args.num_shards} "
        f"assigned={len(shard_logs)} already_remote={len(existing_remote & set(shard_logs))} workers={args.workers}",
        flush=True,
    )

    t0 = time.time()
    done_logs = 0
    total_frames = 0
    local_index_entries: list[tuple[str, str]] = []
    hf_staged_files: list[tuple[str, Path]] = []
    hf_upload_pool = ThreadPoolExecutor(max_workers=1) if hf_api is not None else None
    hf_upload_futs: list = []

    def _upload_batch_job(batch_files: list[tuple[str, Path]], idx_snapshot: bytes | None) -> None:
        assert hf_api is not None
        from huggingface_hub import CommitOperationAdd

        t_up = time.time()
        ops = [
            CommitOperationAdd(path_in_repo=f"{hf_pref}/{lid}.h5", path_or_fileobj=str(p))
            for lid, p in batch_files
        ]
        if idx_snapshot is not None:
            ops.append(
                CommitOperationAdd(
                    path_in_repo=f"{hf_pref}/shard_index_{args.shard_idx:02d}.pkl",
                    path_or_fileobj=idx_snapshot,
                )
            )
        _hf_commit_with_retry(
            hf_api,
            args.hf_repo,
            ops,
            commit_message=f"data({hf_pref}): shard {args.shard_idx}/{args.num_shards} +{len(batch_files)} logs",
        )
        bytes_up = sum(p.stat().st_size for _, p in batch_files if p.exists())
        print(
            f"[HF-UPLOAD shard={args.shard_idx}] Committed {len(batch_files)} logs "
            f"({bytes_up / (1024**3):.2f} GiB) in {time.time() - t_up:.1f}s",
            flush=True,
        )
        if args.output_dir is None:
            for _, p in batch_files:
                p.unlink(missing_ok=True)

    def _flush_hf_batch() -> None:
        if hf_api is None or hf_upload_pool is None or not hf_staged_files:
            return
        # Backpressure: keep at most 2 upload batches in flight so temp disk stays bounded
        while len(hf_upload_futs) >= 2:
            hf_upload_futs.pop(0).result()
        batch_copy = list(hf_staged_files)
        hf_staged_files.clear()
        snap = pickle.dumps(local_index_entries) if local_index_entries else None
        hf_upload_futs.append(hf_upload_pool.submit(_upload_batch_job, batch_copy, snap))

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_proc_worker,
        initargs=(args.sensor_height, DEFAULT_POINT_CLOUD_RANGE),
    ) as pool:
        for lid in shard_logs:
            if lid in existing_remote:
                done_logs += 1
                continue
            if args.output_dir is not None:
                out_p = args.output_dir / f"{lid}.h5"
                if out_p.exists() and out_p.stat().st_size > 1024:
                    with h5py.File(out_p, "r") as hf:
                        local_index_entries.extend((f"{lid}.h5", k) for k in sorted(hf.keys()))
                    done_logs += 1
                    continue
            else:
                out_p = Path(tempfile.gettempdir()) / f"av2_synth_{args.shard_idx}_{lid}.h5"

            t_log = time.time()
            keys = process_one_log(sess, pool, args.split, lid, out_p)
            n_fr = len(keys)
            total_frames += n_fr
            done_logs += 1

            if n_fr > 0 and out_p.exists():
                local_index_entries.extend((f"{lid}.h5", k) for k in keys)

                if gcs_bucket_obj is not None:
                    pref = args.gcs_prefix.rstrip("/")
                    gcs_bucket_obj.blob(f"{pref}/{lid}.h5").upload_from_filename(str(out_p))
                if hf_api is not None:
                    hf_staged_files.append((lid, out_p))
                    if len(hf_staged_files) >= max(1, args.hf_batch_size):
                        _flush_hf_batch()
                elif gcs_bucket_obj is not None and args.output_dir is None:
                    out_p.unlink(missing_ok=True)

            if done_logs % 5 == 0 or done_logs == len(shard_logs):
                elapsed = max(time.time() - t0, 1e-3)
                print(
                    f"[SYNTH shard={args.shard_idx}] {done_logs}/{len(shard_logs)} logs "
                    f"(+{n_fr} fr in {time.time() - t_log:.1f}s, cum_frames={total_frames}, "
                    f"rate={done_logs / (elapsed / 60.0):.1f} logs/min)",
                    flush=True,
                )

    if hf_api is not None:
        if hf_staged_files:
            _flush_hf_batch()
        for fut in hf_upload_futs:
            fut.result()
        if hf_upload_pool is not None:
            hf_upload_pool.shutdown(wait=True)
        if local_index_entries and not existing_remote:
            pass
    if gcs_bucket_obj is not None and local_index_entries:
        pref = args.gcs_prefix.rstrip("/")
        gcs_bucket_obj.blob(f"{pref}/shard_index_{args.shard_idx:02d}.pkl").upload_from_string(
            pickle.dumps(local_index_entries)
        )
    elif args.output_dir is not None and args.num_shards == 1 and local_index_entries:
        idx_p = args.output_dir / ("index_train.pkl" if args.split == "train" else "index_total.pkl")
        with open(idx_p, "wb") as f:
            pickle.dump(local_index_entries, f)

    print(
        f"[SYNTH shard={args.shard_idx}] DONE: {done_logs} logs, {total_frames} new frames in {time.time() - t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
