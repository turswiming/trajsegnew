"""Out-of-band Colab SSH Control Plane + Git-Commit Versioning CLI (`trajctl`).

Decouples control operations (`status`, `tail`, `deploy`, `submit`, `stop`, `sync-now`, `unassign`)
from the `BUSY` Jupyter Kernel by routing through `colab ssh` (with automatic `--force` recovery on
HTTP 429) and `colab upload` (Jupyter Contents REST API), while enforcing clean Git-commit releases
via `git archive` and historical evaluation via `git worktree`.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
COLAB_BIN = os.environ.get("COLAB_BIN", os.path.expanduser("~/.local/bin/colab"))
DEFAULT_SESSION = "trajseg-gpu"
DEFAULT_HF_RUNS_REPO = "floatshell/trajseg-runs"


def _run_git(*args: str, cwd: Path = REPO_ROOT) -> str:
    res = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout.strip()


def ensure_clean_commit(*, allow_dirty: bool = False, tag_exp: str | None = None) -> str:
    dirty = _run_git("status", "--porcelain")
    if dirty and not allow_dirty:
        raise RuntimeError(
            "Working tree has uncommitted changes. Commit your changes first so every experiment "
            f"maps 1:1 to an immutable Git SHA:\n{dirty}"
        )
    sha = _run_git("rev-parse", "HEAD")
    if tag_exp:
        _run_git("tag", "-f", f"exp/{tag_exp}", sha)
    return sha


def build_git_archive(sha: str, out_tar_gz: Path) -> Path:
    subprocess.run(
        ["git", "archive", "--format=tar.gz", "-o", str(out_tar_gz), sha],
        cwd=str(REPO_ROOT),
        check=True,
    )
    return out_tar_gz


def colab_ssh(session: str, remote_shell_cmd: str, *, config_path: str | None = None) -> subprocess.CompletedProcess[str]:
    base = [COLAB_BIN]
    if config_path:
        base.extend(["--config", config_path])
    cmd = [*base, "ssh", "-s", session, "--", remote_shell_cmd]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 and ("429" in res.stderr or "429" in res.stdout or "Too Many Requests" in res.stderr):
        cmd_force = [*base, "ssh", "--force", "-s", session, "--", remote_shell_cmd]
        res = subprocess.run(cmd_force, capture_output=True, text=True)
    return res


def colab_upload(session: str, local_path: Path, remote_path: str, *, config_path: str | None = None) -> None:
    base = [COLAB_BIN]
    if config_path:
        base.extend(["--config", config_path])
    subprocess.run([*base, "upload", "-s", session, str(local_path), remote_path], check=True)


def cmd_deploy(args: argparse.Namespace) -> str:
    sha = ensure_clean_commit(allow_dirty=args.allow_dirty, tag_exp=getattr(args, "exp_id", None))
    with tempfile.TemporaryDirectory() as td:
        tar_p = build_git_archive(sha, Path(td) / f"release_{sha[:12]}.tar.gz")
        remote_tar = f"/content/release_{sha[:12]}.tar.gz"
        colab_upload(args.session, tar_p, remote_tar, config_path=args.colab_config)

        tok_local = Path.home() / ".cache/huggingface/token"
        if tok_local.exists():
            colab_upload(args.session, tok_local, "/content/.hf_token_staged", config_path=args.colab_config)

    release_dir = f"/content/trajsegnew_releases/{sha}"
    setup_sh = (
        f"mkdir -p {release_dir} /root/.cache/huggingface && "
        f"tar -xzf /content/release_{sha[:12]}.tar.gz -C {release_dir} && "
        f"rm -f /content/release_{sha[:12]}.tar.gz && "
        f"if [ -f /content/.hf_token_staged ]; then mv /content/.hf_token_staged /root/.cache/huggingface/token && chmod 600 /root/.cache/huggingface/token; fi && "
        f"echo DEPLOYED:{sha}"
    )
    res = colab_ssh(args.session, setup_sh, config_path=args.colab_config)
    if res.returncode != 0:
        raise RuntimeError(f"Remote deploy failed:\nSTDOUT: {res.stdout}\nSTDERR: {res.stderr}")
    print(f"[trajctl] Deployed commit {sha[:12]} -> {release_dir}", flush=True)
    return sha


def _send_ctl_command(session: str, payload: dict[str, object], *, config_path: str | None = None) -> None:
    payload = {"cmd_id": uuid.uuid4().hex, "issued_at": time.time(), **payload}
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "command.json"
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        colab_upload(session, p, "/content/ctl_command.tmp.json", config_path=config_path)
    res = colab_ssh(
        session,
        "mkdir -p /content/ctl && mv /content/ctl_command.tmp.json /content/ctl/command.json",
        config_path=config_path,
    )
    if res.returncode != 0:
        raise RuntimeError(f"Failed to deliver command.json:\n{res.stderr}")


def cmd_submit(args: argparse.Namespace, *, action: str = "switch") -> None:
    sha = cmd_deploy(args)
    _send_ctl_command(
        args.session,
        {
            "action": action,
            "exp_id": args.exp_id,
            "git_commit": sha,
            "git_tag": f"exp/{args.exp_id}",
            "src_root": f"/content/trajsegnew_releases/{sha}/src",
            "hf_runs_repo": args.hf_runs_repo,
            "overrides": list(args.overrides),
        },
        config_path=args.colab_config,
    )
    verb = "Enqueued" if action == "enqueue" else "Submitted"
    print(f"[trajctl] {verb} {args.exp_id} (commit={sha[:12]}) to {args.session}", flush=True)


def cmd_status(args: argparse.Namespace) -> None:
    sh = (
        "cat /content/ctl/status.json 2>/dev/null || echo '{\"state\": \"NO_WORKER_STATUS\"}'; "
        "echo '--- GPU ---'; "
        "nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader 2>/dev/null || true; "
        "echo '--- DISK ---'; "
        "df -h /content | tail -n 1"
    )
    res = colab_ssh(args.session, sh, config_path=args.colab_config)
    print(res.stdout.strip() or res.stderr.strip(), flush=True)


def cmd_tail(args: argparse.Namespace) -> None:
    if args.exp_id:
        target = f"/content/runs/{args.exp_id}/train.log"
    else:
        target = "$(ls -1t /content/runs/*/train.log 2>/dev/null | head -n 1)"
    res = colab_ssh(args.session, f"tail -n {int(args.lines)} {target}", config_path=args.colab_config)
    print(res.stdout.strip() or res.stderr.strip(), flush=True)


def cmd_simple_action(args: argparse.Namespace, action: str) -> None:
    _send_ctl_command(args.session, {"action": action}, config_path=args.colab_config)
    print(f"[trajctl] Sent '{action}' to {args.session}", flush=True)


def cmd_eval_history(args: argparse.Namespace) -> None:
    sha = _run_git("rev-parse", args.commit)
    wt_dir = Path(tempfile.mkdtemp(prefix=f"trajseg_wt_{sha[:8]}_"))
    try:
        _run_git("worktree", "add", "--detach", str(wt_dir), sha)
        env = os.environ.copy()
        env["PYTHONPATH"] = str(wt_dir / "src")
        cmd = [
            sys.executable,
            "-m",
            "trajseg.cli.eval",
            "--checkpoint",
            str(Path(args.checkpoint).resolve()),
            *args.overrides,
        ]
        subprocess.run(cmd, cwd=str(wt_dir), env=env, check=True)
    finally:
        subprocess.run(["git", "worktree", "remove", "--force", str(wt_dir)], cwd=str(REPO_ROOT), check=False)
        shutil.rmtree(wt_dir, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="trajseg out-of-band Colab SSH & Git release controller.")
    parser.add_argument("-s", "--session", default=DEFAULT_SESSION)
    parser.add_argument("--colab-config", default=None)
    sub = parser.add_subparsers(dest="subcmd", required=True)

    p_dep = sub.add_parser("deploy", help="Deploy clean git archive HEAD to remote session.")
    p_dep.add_argument("--allow-dirty", action="store_true")

    p_sub = sub.add_parser("submit", help="Deploy clean git commit and start/switch experiment.")
    p_sub.add_argument("exp_id")
    p_sub.add_argument("--hf-runs-repo", default=DEFAULT_HF_RUNS_REPO)
    p_sub.add_argument("--allow-dirty", action="store_true")
    p_sub.add_argument("overrides", nargs="*")

    p_enq = sub.add_parser("enqueue", help="Deploy clean git commit and queue experiment to auto-start after active run.")
    p_enq.add_argument("exp_id")
    p_enq.add_argument("--hf-runs-repo", default=DEFAULT_HF_RUNS_REPO)
    p_enq.add_argument("--allow-dirty", action="store_true")
    p_enq.add_argument("overrides", nargs="*")

    sub.add_parser("status", help="Read worker status, GPU VRAM/utilization, and disk via SSH.")

    p_tail = sub.add_parser("tail", help="Tail active or named experiment train.log via SSH.")
    p_tail.add_argument("--exp-id", default="")
    p_tail.add_argument("-n", "--lines", type=int, default=40)

    sub.add_parser("stop", help="Gracefully SIGTERM active experiment and sync final artifacts.")
    sub.add_parser("sync-now", help="Trigger immediate HF Private Repo sync on active experiment.")
    sub.add_parser("unassign", help="Stop active experiment, sync, and release Colab VM billing.")

    p_ev = sub.add_parser("eval-history", help="Evaluate checkpoint at its exact historical Git commit via git worktree.")
    p_ev.add_argument("--commit", required=True, help="Git commit SHA or exp/<EXP_ID> tag.")
    p_ev.add_argument("--checkpoint", required=True)
    p_ev.add_argument("overrides", nargs="*")

    args = parser.parse_args()
    if args.subcmd == "deploy":
        cmd_deploy(args)
    elif args.subcmd == "submit":
        cmd_submit(args, action="switch")
    elif args.subcmd == "enqueue":
        cmd_submit(args, action="enqueue")
    elif args.subcmd == "status":
        cmd_status(args)
    elif args.subcmd == "tail":
        cmd_tail(args)
    elif args.subcmd == "stop":
        cmd_simple_action(args, "stop")
    elif args.subcmd == "sync-now":
        cmd_simple_action(args, "sync_now")
    elif args.subcmd == "unassign":
        cmd_simple_action(args, "unassign")
    elif args.subcmd == "eval-history":
        cmd_eval_history(args)


if __name__ == "__main__":
    main()
