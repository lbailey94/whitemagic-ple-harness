#!/usr/bin/env python3
# Copyright 2026 WhiteMagic Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Rootless Podman healthcheck watcher and Harbor environment wrapper.

Rootless Podman 4.9.x over ``podman.sock`` does not schedule container
healthcheck timers automatically, leaving sidecars such as
``harbor-docker-egress-control-sidecar`` stuck in ``(starting)``. This tool
polls ``podman ps -q --filter health=starting`` and executes
``podman healthcheck run <cid>`` until the sidecar transitions to ``healthy``.

It can run standalone (``--once`` or polling daemon) or wrap an evaluation
command (``--wrap -- uv run python eval/run.py ...``) while configuring
``PATH`` with ``scripts/podman_docker_shim``, ``DOCKER_HOST``,
``DOCKER_BUILDKIT=0``, ``COMPOSE_BAKE=false``, and clean proxy variables.
"""

from __future__ import annotations

import argparse
import logging
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Mapping
from pathlib import Path

LOGGER = logging.getLogger("podman_healthcheck_watcher")

PROXY_ENV_KEYS = ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY")
DEFAULT_SHIM_DIR = Path(__file__).resolve().parent / "podman_docker_shim"


def default_podman_sock(
    uid: int | None = None,
    runtime_dir: str | None = None,
) -> str:
    """Return the default rootless Podman UNIX socket URI."""
    resolved_uid = os.getuid() if uid is None else uid
    base = runtime_dir or os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{resolved_uid}"
    return f"unix://{base.rstrip('/')}/podman/podman.sock"


def build_harbor_podman_env(
    base_env: Mapping[str, str] | None = None,
    shim_dir: Path | None = None,
    podman_sock: str | None = None,
    clean_proxy: bool = True,
    uv_offline: bool = False,
) -> dict[str, str]:
    """Return a subprocess environment configured for Harbor over rootless Podman."""
    env = dict(os.environ if base_env is None else base_env)
    resolved_shim = str((shim_dir or DEFAULT_SHIM_DIR).resolve())
    path_parts = [p for p in env.get("PATH", "").split(os.pathsep) if p and p != resolved_shim]
    env["PATH"] = os.pathsep.join([resolved_shim, *path_parts])

    sock_uri = podman_sock or env.get("DOCKER_HOST") or default_podman_sock(
        runtime_dir=env.get("XDG_RUNTIME_DIR")
    )
    env["DOCKER_HOST"] = sock_uri
    env["DOCKER_BUILDKIT"] = "0"
    env["COMPOSE_BAKE"] = "false"

    if clean_proxy:
        for key in PROXY_ENV_KEYS:
            env.pop(key, None)

    if uv_offline:
        env["UV_OFFLINE"] = "1"

    return env


def list_starting_containers(
    podman_bin: str = "podman",
    timeout: float = 10.0,
) -> list[str]:
    """Return container IDs currently reported as ``health=starting``."""
    try:
        proc = subprocess.run(
            [podman_bin, "ps", "-q", "--filter", "health=starting"],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        LOGGER.warning("podman ps failed: %s", exc)
        return []

    if proc.returncode != 0:
        err = proc.stderr.strip()
        if err:
            LOGGER.debug("podman ps exited %d: %s", proc.returncode, err)
        return []

    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def run_healthchecks_once(
    podman_bin: str = "podman",
    timeout: float = 15.0,
) -> dict[str, int]:
    """Trigger ``podman healthcheck run`` for every starting container."""
    results: dict[str, int] = {}
    for cid in list_starting_containers(podman_bin=podman_bin, timeout=timeout):
        try:
            proc = subprocess.run(
                [podman_bin, "healthcheck", "run", cid],
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
            results[cid] = int(proc.returncode)
            LOGGER.info("healthcheck run %s -> rc=%d", cid, proc.returncode)
        except (OSError, subprocess.SubprocessError) as exc:
            LOGGER.warning("healthcheck run %s failed: %s", cid, exc)
            results[cid] = -1
    return results


def watch_loop(
    interval: float = 1.0,
    podman_bin: str = "podman",
    stop_event: threading.Event | None = None,
    max_iterations: int | None = None,
) -> int:
    """Poll starting containers until stopped or ``max_iterations`` is reached."""
    iterations = 0
    while stop_event is None or not stop_event.is_set():
        run_healthchecks_once(podman_bin=podman_bin)
        iterations += 1
        if max_iterations is not None and iterations >= max_iterations:
            break
        if stop_event is not None:
            if stop_event.wait(interval):
                break
        else:
            time.sleep(interval)
    return 0


def run_with_watcher(
    cmd: list[str],
    env: dict[str, str],
    interval: float = 1.0,
    podman_bin: str = "podman",
) -> int:
    """Run ``cmd`` with ``env`` while polling Podman healthchecks in the background."""
    if not cmd:
        raise ValueError("Wrapped command must not be empty")

    stop_event = threading.Event()
    watcher = threading.Thread(
        target=watch_loop,
        kwargs={
            "interval": interval,
            "podman_bin": podman_bin,
            "stop_event": stop_event,
        },
        name="podman-healthcheck-watcher",
        daemon=True,
    )
    watcher.start()

    proc = subprocess.Popen(cmd, env=env)
    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM)

    def _forward_signal(signum: int, _frame: object) -> None:
        if proc.poll() is None:
            proc.send_signal(signum)

    signal.signal(signal.SIGINT, _forward_signal)
    signal.signal(signal.SIGTERM, _forward_signal)

    try:
        return int(proc.wait())
    finally:
        stop_event.set()
        watcher.join(timeout=max(2.0, interval + 1.0))
        signal.signal(signal.SIGINT, prev_sigint)
        signal.signal(signal.SIGTERM, prev_sigterm)


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI parser for ``podman_healthcheck_watcher.py``."""
    parser = argparse.ArgumentParser(
        description="Poll rootless Podman healthchecks and optionally wrap Harbor commands.",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=1.0,
        help="Polling interval in seconds (default: 1.0)",
    )
    parser.add_argument(
        "--podman-bin",
        default="podman",
        help="Podman binary path/name (default: podman)",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run a single healthcheck sweep and exit",
    )
    parser.add_argument(
        "--wrap",
        action="store_true",
        help="Run the trailing command with Podman shim env + live healthcheck watcher",
    )
    parser.add_argument(
        "--clean-proxy",
        action="store_true",
        help="Unset http_proxy/https_proxy/HTTP_PROXY/HTTPS_PROXY when wrapping a command",
    )
    parser.add_argument(
        "--uv-offline",
        action="store_true",
        help="Export UV_OFFLINE=1 when wrapping a command",
    )
    parser.add_argument(
        "--podman-sock",
        default=None,
        help="Override DOCKER_HOST socket URI when wrapping a command",
    )
    parser.add_argument(
        "cmd",
        nargs=argparse.REMAINDER,
        help="Wrapped command (prefix with `--` when using --wrap)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    logging.basicConfig(
        level=os.environ.get("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = build_arg_parser().parse_args(argv)

    if args.wrap:
        cmd = list(args.cmd)
        if cmd and cmd[0] == "--":
            cmd = cmd[1:]
        if not cmd:
            print("podman_healthcheck_watcher: --wrap requires a command after `--`", file=sys.stderr)
            return 2
        env = build_harbor_podman_env(
            podman_sock=args.podman_sock,
            clean_proxy=args.clean_proxy,
            uv_offline=args.uv_offline,
        )
        return run_with_watcher(
            cmd=cmd,
            env=env,
            interval=max(0.1, float(args.interval)),
            podman_bin=args.podman_bin,
        )

    if args.once:
        run_healthchecks_once(podman_bin=args.podman_bin)
        return 0

    stop_event = threading.Event()

    def _stop(_signum: int, _frame: object) -> None:
        stop_event.set()

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)
    return watch_loop(
        interval=max(0.1, float(args.interval)),
        podman_bin=args.podman_bin,
        stop_event=stop_event,
    )


if __name__ == "__main__":
    sys.exit(main())
