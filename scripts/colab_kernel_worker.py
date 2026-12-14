"""Persistent Colab Jupyter Kernel Worker (`BUSY` anti-reclamation + HF Private Repo sync).

Runs inside the remote Colab IPython Kernel (`colab exec --timeout 0`) so the kernel stays self-
sustainingly `BUSY` across local Mac sleep/Wi-Fi disconnects, while accepting out-of-band commands
via `/content/ctl/command.json` written over `colab ssh` (`scripts/trajctl.py`).
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

CTL_DIR = Path("/content/ctl")
CMD_FILE = CTL_DIR / "command.json"
STATUS_FILE = CTL_DIR / "status.json"
RUNS_ROOT = Path("/content/runs")
DEFAULT_HF_RUNS_REPO = os.environ.get("TRAJSEG_HF_RUNS_REPO", "floatshell/trajseg-runs")
MIN_HF_COMMIT_INTERVAL_SEC = 150.0


def _write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def _gpu_name() -> str:
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return res.stdout.strip().splitlines()[0] if res.stdout.strip() else "unknown"
    except Exception:
        return "unknown"


class HfRunSyncer:
    """Batches manifest + logs + checkpoints into validation-aligned atomic HF Hub commits."""

    def __init__(self, repo_id: str) -> None:
        self.repo_id = repo_id.strip()
        self.uploaded_sigs: dict[str, tuple[int, int]] = {}
        self.last_commit_ts: float = 0.0

    def sync(self, exp_id: str, run_dir: Path, *, force: bool = False) -> int:
        if not self.repo_id or not run_dir.exists():
            return 0
        now = time.time()
        if not force and (now - self.last_commit_ts) < MIN_HF_COMMIT_INTERVAL_SEC:
            return 0

        try:
            from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi
        except ImportError:
            return 0

        ops: list[Any] = []
        current_ckpts: set[str] = set()
        pending_sigs: dict[str, tuple[int, int]] = {}

        for p in sorted(run_dir.rglob("*")):
            if not p.is_file() or p.name.endswith(".tmp") or ".part." in p.name:
                continue
            try:
                st = p.stat()
            except FileNotFoundError:
                continue
            rel = p.relative_to(run_dir).as_posix()
            if rel.endswith(".ckpt"):
                current_ckpts.add(rel)
            sig = (int(st.st_mtime_ns), int(st.st_size))
            if self.uploaded_sigs.get(rel) == sig:
                continue
            ops.append(
                CommitOperationAdd(
                    path_in_repo=f"runs/{exp_id}/{rel}",
                    path_or_fileobj=str(p),
                )
            )
            pending_sigs[rel] = sig

        deleted_ckpts: list[str] = []
        for prev_rel in list(self.uploaded_sigs.keys()):
            if prev_rel.endswith(".ckpt") and prev_rel not in current_ckpts:
                ops.append(CommitOperationDelete(path_in_repo=f"runs/{exp_id}/{prev_rel}"))
                deleted_ckpts.append(prev_rel)

        if not ops:
            return 0

        api = HfApi()
        api.create_commit(
            repo_id=self.repo_id,
            repo_type="dataset",
            operations=ops,
            commit_message=f"run({exp_id}): sync {len(pending_sigs)} artifact(s)",
        )
        self.uploaded_sigs.update(pending_sigs)
        for d_rel in deleted_ckpts:
            self.uploaded_sigs.pop(d_rel, None)
        self.last_commit_ts = time.time()
        return len(ops)


def main() -> None:
    CTL_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_ROOT.mkdir(parents=True, exist_ok=True)
    gpu_info = _gpu_name()
    print(f"[WORKER] Persistent Kernel Supervisor started on {gpu_info}", flush=True)

    active_proc: subprocess.Popen[str] | None = None
    active_job: dict[str, Any] | None = None
    active_log_fh: Any = None
    active_syncer: HfRunSyncer | None = None
    job_queue: list[dict[str, Any]] = []
    last_cmd_id: str = ""
    last_heartbeat = time.time()
    last_status_write = 0.0
    latest_line = ""
    needs_sync = False

    def _stop_active(reason: str) -> None:
        nonlocal active_proc, active_job, active_log_fh, active_syncer, needs_sync
        if active_proc is not None and active_proc.poll() is None:
            print(f"[WORKER] Stopping {active_job['exp_id'] if active_job else '?'} ({reason}) ...", flush=True)
            active_proc.send_signal(signal.SIGTERM)
            try:
                active_proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                active_proc.kill()
                active_proc.wait(timeout=5)
        if active_log_fh is not None:
            active_log_fh.flush()
            active_log_fh.close()
            active_log_fh = None
        if active_job is not None and active_syncer is not None:
            exp_id = active_job["exp_id"]
            rdir = RUNS_ROOT / exp_id
            manifest_p = rdir / "manifest.json"
            if manifest_p.exists():
                m = json.loads(manifest_p.read_text(encoding="utf-8"))
                m["ended_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                m["exit_code"] = active_proc.returncode if active_proc else None
                m["stop_reason"] = reason
                _write_json_atomic(manifest_p, m)
            try:
                n_up = active_syncer.sync(exp_id, rdir, force=True)
                print(f"[WORKER] Final HF sync for {exp_id}: {n_up} op(s)", flush=True)
            except Exception as exc:
                print(f"[WORKER] Final HF sync warning: {exc}", flush=True)
        active_proc = None
        active_job = None
        active_syncer = None
        needs_sync = False

    def _start_job(job: dict[str, Any]) -> None:
        nonlocal active_proc, active_job, active_log_fh, active_syncer, latest_line
        exp_id = str(job["exp_id"])
        git_commit = str(job["git_commit"])
        src_root = str(job.get("src_root", f"/content/trajsegnew_releases/{git_commit}/src"))
        overrides: list[str] = [str(x) for x in job.get("overrides", [])]
        hf_repo = str(job.get("hf_runs_repo", DEFAULT_HF_RUNS_REPO))

        rdir = RUNS_ROOT / exp_id
        rdir.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            "-m",
            "trajseg.cli.train",
            *overrides,
            f"paths.log_dir={rdir / 'logs'}",
            f"paths.checkpoint_dir={rdir / 'checkpoints'}",
        ]
        manifest = {
            "exp_id": exp_id,
            "git_commit": git_commit,
            "git_tag": job.get("git_tag", f"exp/{exp_id}"),
            "command": cmd,
            "overrides": overrides,
            "gpu": gpu_info,
            "hf_runs_repo": hf_repo,
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        _write_json_atomic(rdir / "manifest.json", manifest)

        env = os.environ.copy()
        env["PYTHONPATH"] = src_root
        env["PYTHONUNBUFFERED"] = "1"

        active_log_fh = open(rdir / "train.log", "a", encoding="utf-8")
        active_proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=env,
            text=True,
            bufsize=1,
        )
        if active_proc.stdout is not None:
            os.set_blocking(active_proc.stdout.fileno(), False)
        active_job = job
        active_syncer = HfRunSyncer(hf_repo)
        latest_line = f"Started {exp_id} (pid={active_proc.pid}, commit={git_commit[:8]})"
        print(f"[WORKER] {latest_line}", flush=True)

    while True:
        now = time.time()
        # 1. Check out-of-band command mailbox
        if CMD_FILE.exists():
            try:
                cmd_data = json.loads(CMD_FILE.read_text(encoding="utf-8"))
                cid = str(cmd_data.get("cmd_id", ""))
                if cid and cid != last_cmd_id:
                    last_cmd_id = cid
                    action = str(cmd_data.get("action", ""))
                    if action in {"run", "switch"}:
                        job_queue.clear()
                        _stop_active("switch")
                        _start_job(cmd_data)
                    elif action == "enqueue":
                        if active_proc is None:
                            _start_job(cmd_data)
                        else:
                            job_queue.append(cmd_data)
                            print(
                                f"[WORKER] Queued {cmd_data.get('exp_id')} (queue_len={len(job_queue)})",
                                flush=True,
                            )
                    elif action == "stop":
                        job_queue.clear()
                        _stop_active("user_stop")
                    elif action == "sync_now" and active_job and active_syncer:
                        n_s = active_syncer.sync(active_job["exp_id"], RUNS_ROOT / active_job["exp_id"], force=True)
                        print(f"[WORKER] Manual HF sync: {n_s} op(s)", flush=True)
                    elif action == "unassign":
                        _stop_active("unassign")
                        print("[WORKER] Releasing Colab runtime via runtime.unassign()...", flush=True)
                        from google.colab import runtime  # type: ignore[import-not-found]

                        runtime.unassign()
                        return
            except Exception as exc:
                print(f"[WORKER] Command read error: {exc}", flush=True)

        # 2. Drain non-blocking child stdout & detect validation milestones
        if active_proc is not None and active_proc.stdout is not None:
            try:
                chunk = active_proc.stdout.read()
            except Exception:
                chunk = ""
            if chunk:
                active_log_fh.write(chunk)
                active_log_fh.flush()
                for ln in chunk.splitlines():
                    clean = ln.replace("\r", "\n").strip()
                    if clean:
                        latest_line = clean[-220:]
                    if "val/miou" in ln or "Saving latest checkpoint" in ln or "Best checkpoint" in ln:
                        needs_sync = True

            if active_proc.poll() is not None:
                rc = active_proc.returncode
                print(f"[WORKER] Job {active_job['exp_id'] if active_job else '?'} exited rc={rc}", flush=True)
                _stop_active(f"exited_{rc}")
                if job_queue:
                    next_job = job_queue.pop(0)
                    print(
                        f"[WORKER] Auto-starting queued job {next_job.get('exp_id')} (remaining={len(job_queue)})",
                        flush=True,
                    )
                    _start_job(next_job)

        # 3. Validation-aligned HF commit (debounced >= 150s)
        if active_job is not None and active_syncer is not None and (
            needs_sync or (now - active_syncer.last_commit_ts >= 300.0)
        ):
            try:
                n_up = active_syncer.sync(active_job["exp_id"], RUNS_ROOT / active_job["exp_id"], force=False)
                if n_up > 0:
                    needs_sync = False
                    print(f"[HF-SYNC] {active_job['exp_id']}: committed {n_up} op(s)", flush=True)
            except Exception as exc:
                print(f"[HF-SYNC] Warning: {exc}", flush=True)

        # 4. Refresh status.json & emit 25s Kernel anti-idle heartbeat
        if now - last_status_write >= 5.0:
            _write_json_atomic(
                STATUS_FILE,
                {
                    "state": "RUNNING" if active_proc is not None else "STANDBY_BUSY",
                    "exp_id": active_job["exp_id"] if active_job else None,
                    "git_commit": active_job["git_commit"] if active_job else None,
                    "pid": active_proc.pid if active_proc else None,
                    "queued_exps": [str(j.get("exp_id", "")) for j in job_queue],
                    "gpu": gpu_info,
                    "latest_line": latest_line,
                    "last_hf_sync": active_syncer.last_commit_ts if active_syncer else None,
                    "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                },
            )
            last_status_write = now

        if now - last_heartbeat >= 25.0:
            exp_lbl = active_job["exp_id"] if active_job else "STANDBY"
            print(f"[HEARTBEAT {exp_lbl}] {latest_line[:160]}", flush=True)
            last_heartbeat = now

        time.sleep(1.0)


if __name__ == "__main__":
    main()
