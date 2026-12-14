"""Cursor-based incremental TensorBoard + Aim dashboard sync (Hugging Face Hub & GCS compatible).

Never deletes `.aim` and never requires restarting `aim up`: tracks `(exp_id -> run_hash, tag_max_step)`
in `aim_cursor.json` and appends only newly arrived `(tag, step)` scalar events.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

TB_DEFAULT_ROOT = Path("/Users/liziqi-txm/.gemini/antigravity/scratch/trajseg_aim")


def pull_from_hf(hf_repo: str, exp_names: list[str] | None, tb_logs_dir: Path) -> int:
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    files = api.list_repo_files(repo_id=hf_repo, repo_type="dataset")
    updated = 0
    for rel in files:
        if not rel.startswith("runs/"):
            continue
        if rel.endswith(".ckpt"):
            continue
        parts = rel.split("/")
        if len(parts) < 3:
            continue
        exp_id = parts[1]
        if exp_names and exp_id not in exp_names:
            continue
        sub_rel = "/".join(parts[2:])
        dst = tb_logs_dir / exp_id / sub_rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        cached = hf_hub_download(repo_id=hf_repo, repo_type="dataset", filename=rel)
        c_size = os.path.getsize(cached)
        if dst.exists() and dst.stat().st_size == c_size:
            continue
        tmp = dst.with_suffix(dst.suffix + ".tmp")
        with open(cached, "rb") as sf, open(tmp, "wb") as df:
            df.write(sf.read())
        os.replace(tmp, dst)
        updated += 1
    return updated


def pull_from_gcs(
    bucket_name: str,
    sa_json: str,
    exp_names: list[str],
    tb_logs_dir: Path,
) -> int:
    from google.cloud import storage

    client = storage.Client.from_service_account_json(os.path.expanduser(sa_json))
    bucket = client.bucket(bucket_name)
    updated = 0
    for exp_id in exp_names:
        prefix = f"runs/{exp_id}/"
        for blob in bucket.list_blobs(prefix=prefix):
            rel = blob.name[len(prefix) :]
            if not rel or rel.endswith("/") or rel.endswith(".ckpt"):
                continue
            dst = tb_logs_dir / exp_id / rel
            sz = int(blob.size or 0)
            if dst.exists() and dst.stat().st_size == sz:
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_suffix(dst.suffix + ".tmp")
            blob.download_to_filename(str(tmp))
            os.replace(tmp, dst)
            updated += 1
    return updated


def incremental_sync_aim(aim_repo_dir: Path, exp_filter: list[str] | None = None) -> int:
    from aim import Run
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    tb_root = aim_repo_dir / "tb_logs"
    cursor_path = aim_repo_dir / "aim_cursor.json"
    if not tb_root.exists():
        return 0

    cursor: dict[str, dict[str, object]] = {}
    if cursor_path.exists():
        try:
            cursor = json.loads(cursor_path.read_text(encoding="utf-8"))
        except Exception:
            cursor = {}

    total_new_points = 0
    for exp_dir in sorted(p for p in tb_root.iterdir() if p.is_dir()):
        exp_name = exp_dir.name
        if exp_filter and exp_name not in exp_filter:
            continue
        event_files = sorted(exp_dir.rglob("events.out.tfevents.*"))
        if not event_files:
            continue

        entry = cursor.setdefault(exp_name, {"run_hash": None, "max_steps": {}})
        max_steps: dict[str, int] = dict(entry.get("max_steps", {}))  # type: ignore[arg-type]

        pending: dict[str, dict[int, float]] = {}
        for ef in event_files:
            ea = EventAccumulator(str(ef), size_guidance={"scalars": 0})
            ea.Reload()
            for tag in ea.Tags().get("scalars", []):
                prev_max = max_steps.get(tag, -1)
                for ev in ea.Scalars(tag):
                    st = int(ev.step)
                    if st > prev_max:
                        pending.setdefault(tag, {})[st] = float(ev.value)

        if not pending:
            continue

        run_hash = entry.get("run_hash")
        if isinstance(run_hash, str) and run_hash:
            try:
                run = Run(run_hash=run_hash, repo=str(aim_repo_dir))
            except Exception:
                run = Run(repo=str(aim_repo_dir), experiment=exp_name)
        else:
            run = Run(repo=str(aim_repo_dir), experiment=exp_name)
        run.name = exp_name
        entry["run_hash"] = run.hash

        for tag, step_map in sorted(pending.items()):
            if "/" in tag:
                prefix, metric_name = tag.split("/", 1)
                ctx = {"subset": prefix}
            else:
                metric_name = tag
                ctx = {}
            for st in sorted(step_map):
                run.track(step_map[st], name=metric_name, step=st, context=ctx)
                total_new_points += 1
            max_steps[tag] = max(max_steps.get(tag, -1), max(step_map))
        run.close()
        entry["max_steps"] = max_steps

    tmp_cursor = cursor_path.with_suffix(".json.tmp")
    tmp_cursor.write_text(json.dumps(cursor, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp_cursor, cursor_path)
    return total_new_points


def main() -> None:
    parser = argparse.ArgumentParser(description="Incremental HF/GCS -> TensorBoard + Aim sync.")
    parser.add_argument("--aim_dir", type=Path, default=TB_DEFAULT_ROOT)
    parser.add_argument("--hf_repo", type=str, default=os.environ.get("TRAJSEG_HF_RUNS_REPO", ""))
    parser.add_argument("--gcs_bucket", type=str, default="paper-seg-av2")
    parser.add_argument("--gcs_sa", type=str, default="~/.config/trajseg/paper-seg-gcs-sa.json")
    parser.add_argument("--interval", type=int, default=0, help="Loop interval in seconds (0 = one-shot).")
    parser.add_argument("--sync_aim", action="store_true", help="Also append new points to Aim.")
    parser.add_argument("experiments", nargs="*", help="Experiment IDs to sync.")
    args = parser.parse_args()

    tb_logs = args.aim_dir / "tb_logs"
    tb_logs.mkdir(parents=True, exist_ok=True)

    while True:
        try:
            n_files = 0
            if args.hf_repo:
                n_files += pull_from_hf(args.hf_repo, args.experiments or None, tb_logs)
            elif args.experiments and os.path.exists(os.path.expanduser(args.gcs_sa)):
                n_files += pull_from_gcs(args.gcs_bucket, args.gcs_sa, args.experiments, tb_logs)
            n_aim = incremental_sync_aim(args.aim_dir, args.experiments or None) if args.sync_aim else 0
            print(f"[DASH-SYNC] files={n_files}, new_aim_points={n_aim}", flush=True)
        except Exception as exc:
            if args.interval <= 0:
                raise
            print(f"[DASH-SYNC] Transient network warning (will retry): {exc}", flush=True)
        if args.interval <= 0:
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
