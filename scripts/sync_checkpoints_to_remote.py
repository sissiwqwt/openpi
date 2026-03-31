#!/usr/bin/env python3
from __future__ import annotations

import argparse
import dataclasses
import logging
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Sequence


LOGGER = logging.getLogger("sync_checkpoints_to_remote")


@dataclasses.dataclass(frozen=True)
class RemoteTarget:
    host: str
    directory: str
    user: str | None
    port: int
    identity_file: str | None
    ssh_options: tuple[str, ...]

    @property
    def ssh_host(self) -> str:
        if self.user:
            return f"{self.user}@{self.host}"
        return self.host


@dataclasses.dataclass(frozen=True)
class LocalSourceTarget:
    host: str
    user: str | None
    port: int
    identity_file: str | None
    ssh_options: tuple[str, ...]

    @property
    def ssh_host(self) -> str:
        if self.user:
            return f"{self.user}@{self.host}"
        return self.host


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Continuously watch an OpenPI experiment checkpoint directory and push the newest stable "
            "checkpoint step to a remote server over rsync+ssh."
        )
    )
    parser.add_argument(
        "--checkpoint-dir",
        required=True,
        help="Local experiment checkpoint directory, e.g. ./checkpoints/<config>/<exp>.",
    )
    parser.add_argument("--remote-host", required=True, help="Remote server hostname or IP.")
    parser.add_argument(
        "--remote-dir",
        required=True,
        help="Remote destination directory. Synced step folders will be created under this directory.",
    )
    parser.add_argument(
        "--remote-user",
        default=os.environ.get("USER"),
        help="Remote SSH username. Defaults to the current local username.",
    )
    parser.add_argument("--ssh-port", type=int, default=22, help="Remote SSH port. Default: 22.")
    parser.add_argument("--identity-file", help="Optional SSH private key path.")
    parser.add_argument(
        "--ssh-option",
        action="append",
        default=[],
        help=(
            "Additional ssh -o option. Repeat this flag if needed, for example "
            "--ssh-option StrictHostKeyChecking=no."
        ),
    )
    parser.add_argument(
        "--run-rsync-on-remote",
        action="store_true",
        help=(
            "Run rsync on the remote machine (remote pulls from local over SSH) instead of running "
            "rsync locally."
        ),
    )
    parser.add_argument(
        "--local-host-for-remote-pull",
        help=(
            "Local host/IP reachable from remote, used only when --run-rsync-on-remote is enabled. "
            "For example, a public IP."
        ),
    )
    parser.add_argument(
        "--local-user-for-remote-pull",
        default=os.environ.get("USER"),
        help="Local SSH username used by remote pull mode. Defaults to current local username.",
    )
    parser.add_argument(
        "--local-ssh-port-for-remote-pull",
        type=int,
        default=22,
        help="Local SSH port used by remote pull mode. Default: 22.",
    )
    parser.add_argument(
        "--local-identity-file-for-remote-pull",
        help="Optional SSH private key path used by remote to SSH into local machine.",
    )
    parser.add_argument(
        "--local-ssh-option-for-remote-pull",
        action="append",
        default=[],
        help=(
            "Additional ssh -o option for remote pull mode when remote connects to local. "
            "Repeat this flag if needed."
        ),
    )
    parser.add_argument(
        "--interval-seconds",
        type=int,
        default=300,
        help="How often to scan and sync. Default: 300 seconds (5 minutes).",
    )
    parser.add_argument(
        "--stability-seconds",
        type=int,
        default=120,
        help=(
            "Only checkpoint steps whose newest file has not changed for at least this many seconds "
            "will be considered safe to sync."
        ),
    )
    parser.add_argument(
        "--latest-marker-name",
        default="LATEST_CHECKPOINT",
        help="Name of the marker file written to the remote root after a successful sync.",
    )
    parser.add_argument(
        "--sync-root-file",
        action="append",
        default=[],
        help=(
            "Top-level file under checkpoint-dir to copy to the remote root each cycle. "
            "If omitted, wandb_id.txt is synced when present."
        ),
    )
    parser.add_argument(
        "--rsync-bin",
        default=shutil.which("rsync") or "rsync",
        help="Path to rsync executable. Default: rsync from PATH.",
    )
    parser.add_argument(
        "--ssh-bin",
        default=shutil.which("ssh") or "ssh",
        help="Path to ssh executable. Default: ssh from PATH.",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run one sync cycle and exit instead of looping forever.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging and print the full rsync/ssh commands.",
    )
    return parser.parse_args()


def configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def ensure_executable_exists(path_or_name: str) -> None:
    if "/" in path_or_name:
        if not Path(path_or_name).exists():
            raise FileNotFoundError(f"Command not found: {path_or_name}")
        return
    if shutil.which(path_or_name) is None:
        raise FileNotFoundError(f"Command not found in PATH: {path_or_name}")


def build_ssh_base_command(target: RemoteTarget, ssh_bin: str) -> list[str]:
    command = [ssh_bin, "-p", str(target.port)]
    if target.identity_file:
        command.extend(["-i", target.identity_file])
    for option in target.ssh_options:
        command.extend(["-o", option])
    command.append(target.ssh_host)
    return command


def build_ssh_client_command(
    *,
    ssh_bin: str,
    port: int,
    identity_file: str | None,
    ssh_options: Sequence[str],
) -> list[str]:
    command = [ssh_bin, "-p", str(port)]
    if identity_file:
        command.extend(["-i", identity_file])
    for option in ssh_options:
        command.extend(["-o", option])
    return command


def run_command(command: Sequence[str], *, verbose: bool, capture_output: bool = False) -> str:
    if verbose:
        LOGGER.debug("Running command: %s", shlex.join(command))
    result = subprocess.run(
        list(command),
        check=True,
        text=True,
        capture_output=capture_output,
    )
    if capture_output:
        return result.stdout.strip()
    return ""


def run_ssh(
    target: RemoteTarget,
    ssh_bin: str,
    remote_command: str,
    *,
    verbose: bool,
    capture_output: bool = False,
) -> str:
    command = build_ssh_base_command(target, ssh_bin)
    command.append(remote_command)
    return run_command(command, verbose=verbose, capture_output=capture_output)


def ensure_remote_root(target: RemoteTarget, ssh_bin: str, *, verbose: bool) -> None:
    remote_root = shlex.quote(target.directory)
    run_ssh(target, ssh_bin, f"mkdir -p {remote_root}", verbose=verbose)


def rsync_to_remote(
    local_source: Path,
    target: RemoteTarget,
    remote_path: str,
    rsync_bin: str,
    ssh_bin: str,
    *,
    run_rsync_on_remote: bool,
    local_source_target: LocalSourceTarget | None,
    verbose: bool,
    is_directory: bool,
) -> None:
    if run_rsync_on_remote:
        if local_source_target is None:
            raise ValueError("local_source_target is required when run_rsync_on_remote is enabled.")
        remote_ssh_command = build_ssh_client_command(
            ssh_bin="ssh",
            port=local_source_target.port,
            identity_file=local_source_target.identity_file,
            ssh_options=local_source_target.ssh_options,
        )
        remote_ssh_command_string = shlex.join(remote_ssh_command)
        remote_destination = shlex.quote(remote_path)
        if is_directory:
            source_path = local_source.as_posix().rstrip("/") + "/"
            source = f"{local_source_target.ssh_host}:{shlex.quote(source_path)}"
            remote_command = (
                f"{shlex.quote(rsync_bin)} -az --partial --info=progress2 --human-readable --delete "
                f"-e {shlex.quote(remote_ssh_command_string)} {source} {remote_destination}/"
            )
        else:
            source = f"{local_source_target.ssh_host}:{shlex.quote(local_source.as_posix())}"
            remote_command = (
                f"{shlex.quote(rsync_bin)} -az --partial --info=progress2 --human-readable "
                f"-e {shlex.quote(remote_ssh_command_string)} {source} {remote_destination}"
            )
        run_ssh(target, ssh_bin, remote_command, verbose=verbose)
        return

    ssh_command = build_ssh_base_command(target, ssh_bin)
    ssh_command_string = shlex.join(ssh_command[:-1])
    destination = f"{target.ssh_host}:{shlex.quote(remote_path)}"

    command = [rsync_bin, "-az", "--partial", "--info=progress2", "--human-readable", "-e", ssh_command_string]
    if is_directory:
        command.append("--delete")
        command.append(f"{local_source.as_posix().rstrip('/')}/")
        command.append(f"{destination.rstrip('/')}/")
    else:
        command.append(str(local_source))
        command.append(destination)
    run_command(command, verbose=verbose)


def iter_step_directories(checkpoint_dir: Path) -> list[Path]:
    if not checkpoint_dir.exists():
        return []
    return sorted(path for path in checkpoint_dir.iterdir() if path.is_dir() and path.name.isdigit())


def newest_tree_mtime(path: Path) -> float:
    newest = path.stat().st_mtime
    try:
        for child in path.rglob("*"):
            newest = max(newest, child.stat().st_mtime)
    except FileNotFoundError:
        # The training process may still be writing into this directory. Treat it as unstable for this cycle.
        return time.time()
    return newest


def latest_stable_step(checkpoint_dir: Path, stability_seconds: int) -> tuple[int, Path] | None:
    now = time.time()
    candidates: list[tuple[int, Path]] = []
    for step_dir in iter_step_directories(checkpoint_dir):
        age = now - newest_tree_mtime(step_dir)
        if age >= stability_seconds:
            candidates.append((int(step_dir.name), step_dir))
    if not candidates:
        return None
    return max(candidates, key=lambda item: item[0])


def write_latest_marker(step: int, checkpoint_name: str) -> Path:
    temp_dir = Path(tempfile.mkdtemp(prefix="openpi-latest-marker-"))
    marker_path = temp_dir / "LATEST_CHECKPOINT"
    marker_path.write_text(
        "\n".join(
            [
                f"step={step}",
                f"checkpoint_dir={checkpoint_name}",
                f"synced_at={int(time.time())}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return marker_path


def read_remote_latest_marker(
    target: RemoteTarget,
    ssh_bin: str,
    marker_name: str,
    *,
    verbose: bool,
) -> int | None:
    remote_marker = shlex.quote(f"{target.directory.rstrip('/')}/{marker_name}")
    command = (
        f"if [ -f {remote_marker} ]; then "
        f"grep '^step=' {remote_marker} | head -n 1 | cut -d '=' -f 2; "
        f"fi"
    )
    try:
        output = run_ssh(target, ssh_bin, command, verbose=verbose, capture_output=True)
    except subprocess.CalledProcessError:
        return None
    if not output:
        return None
    try:
        return int(output.strip())
    except ValueError:
        LOGGER.warning("Remote marker exists but could not parse step from it: %s", output)
        return None


def sync_root_files(
    checkpoint_dir: Path,
    target: RemoteTarget,
    rsync_bin: str,
    ssh_bin: str,
    root_files: Sequence[str],
    *,
    run_rsync_on_remote: bool,
    local_source_target: LocalSourceTarget | None,
    verbose: bool,
) -> None:
    for relative_name in root_files:
        path = checkpoint_dir / relative_name
        if path.is_file():
            remote_path = f"{target.directory.rstrip('/')}/{path.name}"
            LOGGER.info("Syncing root file: %s", path)
            rsync_to_remote(
                path,
                target,
                remote_path,
                rsync_bin,
                ssh_bin,
                run_rsync_on_remote=run_rsync_on_remote,
                local_source_target=local_source_target,
                verbose=verbose,
                is_directory=False,
            )


def promote_remote_step(
    target: RemoteTarget,
    rsync_bin: str,
    ssh_bin: str,
    step: int,
    marker_name: str,
    *,
    run_rsync_on_remote: bool,
    local_source_target: LocalSourceTarget | None,
    verbose: bool,
) -> None:
    remote_root = target.directory.rstrip("/")
    remote_step = shlex.quote(f"{remote_root}/{step}")
    remote_stage = shlex.quote(f"{remote_root}/.incoming_step_{step}")
    remote_marker = f"{remote_root}/{marker_name}"
    remote_command = (
        f"rm -rf {remote_step} && "
        f"mv {remote_stage} {remote_step} && "
        f"test -d {remote_step}"
    )
    run_ssh(target, ssh_bin, remote_command, verbose=verbose)
    LOGGER.info("Promoted remote checkpoint step %s", step)

    marker_path = write_latest_marker(step, str(step))
    try:
        rsync_to_remote(
            marker_path,
            target,
            remote_marker,
            rsync_bin=rsync_bin,
            ssh_bin=ssh_bin,
            run_rsync_on_remote=run_rsync_on_remote,
            local_source_target=local_source_target,
            verbose=verbose,
            is_directory=False,
        )
    finally:
        marker_path.unlink(missing_ok=True)
        marker_path.parent.rmdir()


def sync_latest_step(
    step: int,
    step_dir: Path,
    target: RemoteTarget,
    rsync_bin: str,
    ssh_bin: str,
    marker_name: str,
    *,
    run_rsync_on_remote: bool,
    local_source_target: LocalSourceTarget | None,
    verbose: bool,
) -> None:
    remote_root = target.directory.rstrip("/")
    remote_stage = f"{remote_root}/.incoming_step_{step}"
    quoted_remote_stage = shlex.quote(remote_stage)

    run_ssh(
        target,
        ssh_bin,
        f"mkdir -p {shlex.quote(remote_root)} && rm -rf {quoted_remote_stage} && mkdir -p {quoted_remote_stage}",
        verbose=verbose,
    )
    LOGGER.info("Syncing checkpoint step %s from %s", step, step_dir)
    rsync_to_remote(
        step_dir,
        target,
        remote_stage,
        rsync_bin,
        ssh_bin,
        run_rsync_on_remote=run_rsync_on_remote,
        local_source_target=local_source_target,
        verbose=verbose,
        is_directory=True,
    )
    promote_remote_step(
        target,
        rsync_bin,
        ssh_bin,
        step,
        marker_name,
        run_rsync_on_remote=run_rsync_on_remote,
        local_source_target=local_source_target,
        verbose=verbose,
    )


def main() -> int:
    args = parse_args()
    configure_logging(args.verbose)

    if args.interval_seconds <= 0:
        raise ValueError("--interval-seconds must be greater than 0.")
    if args.stability_seconds < 0:
        raise ValueError("--stability-seconds must be at least 0.")
    if args.run_rsync_on_remote and not args.local_host_for_remote_pull:
        raise ValueError("--local-host-for-remote-pull is required when --run-rsync-on-remote is enabled.")

    ensure_executable_exists(args.rsync_bin)
    ensure_executable_exists(args.ssh_bin)

    checkpoint_dir = Path(args.checkpoint_dir).expanduser().resolve()
    root_files = tuple(args.sync_root_file or ["wandb_id.txt"])
    target = RemoteTarget(
        host=args.remote_host,
        directory=args.remote_dir.rstrip("/"),
        user=args.remote_user,
        port=args.ssh_port,
        identity_file=args.identity_file,
        ssh_options=tuple(args.ssh_option),
    )
    local_source_target = (
        LocalSourceTarget(
            host=args.local_host_for_remote_pull,
            user=args.local_user_for_remote_pull,
            port=args.local_ssh_port_for_remote_pull,
            identity_file=args.local_identity_file_for_remote_pull,
            ssh_options=tuple(args.local_ssh_option_for_remote_pull),
        )
        if args.run_rsync_on_remote
        else None
    )

    LOGGER.info("Watching local checkpoint dir: %s", checkpoint_dir)
    LOGGER.info("Remote target: %s:%s", target.ssh_host, target.directory)
    if args.run_rsync_on_remote and local_source_target is not None:
        LOGGER.info("Rsync execution mode: remote pull from %s", local_source_target.ssh_host)
    else:
        LOGGER.info("Rsync execution mode: local push")
    LOGGER.info("Sync interval: %ss, stability window: %ss", args.interval_seconds, args.stability_seconds)

    remote_ready = False
    last_synced_step: int | None = None

    while True:
        cycle_start = time.time()
        try:
            if not remote_ready:
                ensure_remote_root(target, args.ssh_bin, verbose=args.verbose)
                last_synced_step = read_remote_latest_marker(
                    target,
                    args.ssh_bin,
                    args.latest_marker_name,
                    verbose=args.verbose,
                )
                if last_synced_step is not None:
                    LOGGER.info("Remote already reports latest synced step: %s", last_synced_step)
                remote_ready = True

            if checkpoint_dir.exists():
                sync_root_files(
                    checkpoint_dir,
                    target,
                    args.rsync_bin,
                    args.ssh_bin,
                    root_files,
                    run_rsync_on_remote=args.run_rsync_on_remote,
                    local_source_target=local_source_target,
                    verbose=args.verbose,
                )
                stable = latest_stable_step(checkpoint_dir, args.stability_seconds)
                if stable is None:
                    LOGGER.info("No stable checkpoint step found yet under %s", checkpoint_dir)
                else:
                    step, step_dir = stable
                    if last_synced_step is None or step > last_synced_step:
                        sync_latest_step(
                            step,
                            step_dir,
                            target,
                            args.rsync_bin,
                            args.ssh_bin,
                            args.latest_marker_name,
                            run_rsync_on_remote=args.run_rsync_on_remote,
                            local_source_target=local_source_target,
                            verbose=args.verbose,
                        )
                        last_synced_step = step
                    else:
                        LOGGER.info("Latest stable checkpoint step is %s; nothing new to sync.", step)
            else:
                LOGGER.info("Checkpoint directory does not exist yet: %s", checkpoint_dir)
        except subprocess.CalledProcessError as exc:
            remote_ready = False
            LOGGER.error("Sync cycle failed with exit code %s", exc.returncode)
        except Exception:
            remote_ready = False
            LOGGER.exception("Unexpected error during sync cycle")

        if args.once:
            return 0

        elapsed = time.time() - cycle_start
        sleep_seconds = max(1.0, args.interval_seconds - elapsed)
        LOGGER.info("Sleeping for %.1f seconds before the next sync cycle", sleep_seconds)
        time.sleep(sleep_seconds)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        LOGGER.info("Interrupted, exiting.")
        raise SystemExit(130) from None
