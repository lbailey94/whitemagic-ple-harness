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

from __future__ import annotations

import os
import re
import stat
import subprocess
import sys
from pathlib import Path

from scripts.podman_healthcheck_watcher import (
    build_harbor_podman_env,
    default_podman_sock,
    list_starting_containers,
    run_healthchecks_once,
    run_with_watcher,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SHIM_PATH = REPO_ROOT / "scripts" / "podman_docker_shim" / "docker"
WATCHER_PATH = REPO_ROOT / "scripts" / "podman_healthcheck_watcher.py"


def _write_executable(path: Path, body: str) -> Path:
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def test_podman_docker_shim_compose_version_info_buildx_and_tmpfs(tmp_path: Path) -> None:
    assert SHIM_PATH.exists()
    assert os.access(SHIM_PATH, os.X_OK)

    log_file = tmp_path / "calls.log"
    mock_podman = _write_executable(
        tmp_path / "mock-podman",
        f"""#!/usr/bin/env bash
printf 'podman|%s|%s|%s|%s\\n' "$DOCKER_BUILDKIT" "$COMPOSE_BAKE" "$DOCKER_HOST" "$*" >> "{log_file}"
""",
    )
    mock_compose = _write_executable(
        tmp_path / "mock-compose",
        f"""#!/usr/bin/env bash
printf 'compose|%s|%s|%s|%s\\n' "$DOCKER_BUILDKIT" "$COMPOSE_BAKE" "$DOCKER_HOST" "$*" >> "{log_file}"
""",
    )

    env = dict(os.environ)
    env.pop("DOCKER_HOST", None)
    env["PODMAN_BIN"] = str(mock_podman)
    env["DOCKER_COMPOSE_BIN"] = str(mock_compose)
    env["XDG_RUNTIME_DIR"] = "/run/user/1234"

    ver = subprocess.run(
        [str(SHIM_PATH), "version", "--format", "{{.Server.Os}}/{{.Server.Arch}}"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert re.fullmatch(r"linux/(amd64|arm64|[a-z0-9_]+)", ver.stdout.strip())

    info = subprocess.run(
        [str(SHIM_PATH), "info", "--format", "{{.OSType}}"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert info.stdout.strip() == "linux"

    subprocess.run([str(SHIM_PATH), "compose", "up", "-d"], env=env, check=True)
    subprocess.run(
        [
            str(SHIM_PATH),
            "buildx",
            "build",
            "--output=type=docker,name=plebench-task-demo:v1",
            ".",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            str(SHIM_PATH),
            "buildx",
            "build",
            "-o",
            "type=docker,name=plebench-task-demo:v2",
            ".",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            str(SHIM_PATH),
            "run",
            "--tmpfs",
            "/home/harness:rw,exec,nosuid,size=1g,uid=1000,gid=1000",
            "--tmpfs=/tmp/scratch:uid=1000,gid=1000",
            "alpine",
        ],
        env=env,
        check=True,
    )

    lines = log_file.read_text(encoding="utf-8").splitlines()
    assert lines == [
        "compose|0|false|unix:///run/user/1234/podman/podman.sock|up -d",
        "podman|0|false|unix:///run/user/1234/podman/podman.sock|buildx build -t plebench-task-demo:v1 .",
        "podman|0|false|unix:///run/user/1234/podman/podman.sock|buildx build -t plebench-task-demo:v2 .",
        "podman|0|false|unix:///run/user/1234/podman/podman.sock|run --tmpfs /home/harness:rw,exec,nosuid,size=1g,mode=1777 --tmpfs=/tmp/scratch:mode=1777 alpine",
    ]


def test_build_harbor_podman_env_cleans_proxy_and_prepends_shim() -> None:
    base = {
        "PATH": "/usr/local/bin:/usr/bin",
        "XDG_RUNTIME_DIR": "/run/user/2000",
        "http_proxy": "http://127.0.0.1:38045",
        "HTTPS_PROXY": "http://127.0.0.1:38045",
    }
    env = build_harbor_podman_env(base_env=base, clean_proxy=True, uv_offline=True)
    assert env["PATH"].split(os.pathsep)[0] == str(SHIM_PATH.parent.resolve())
    assert env["DOCKER_HOST"] == "unix:///run/user/2000/podman/podman.sock"
    assert env["DOCKER_BUILDKIT"] == "0"
    assert env["COMPOSE_BAKE"] == "false"
    assert env["UV_OFFLINE"] == "1"
    assert "http_proxy" not in env
    assert "HTTPS_PROXY" not in env
    assert default_podman_sock(uid=1000, runtime_dir="/run/user/1000") == (
        "unix:///run/user/1000/podman/podman.sock"
    )


def test_healthcheck_watcher_once_and_wrap(tmp_path: Path) -> None:
    hc_log = tmp_path / "hc.log"
    mock_podman = _write_executable(
        tmp_path / "podman",
        f"""#!/usr/bin/env bash
if [[ "$1" == "ps" ]]; then
  printf 'cid_aaa111\\ncid_bbb222\\n'
  exit 0
fi
if [[ "$1" == "healthcheck" && "$2" == "run" ]]; then
  printf '%s\\n' "$3" >> "{hc_log}"
  if [[ "$3" == "cid_bbb222" ]]; then
    exit 1
  fi
  exit 0
fi
exit 0
""",
    )

    assert list_starting_containers(podman_bin=str(mock_podman)) == ["cid_aaa111", "cid_bbb222"]
    outcomes = run_healthchecks_once(podman_bin=str(mock_podman))
    assert outcomes == {"cid_aaa111": 0, "cid_bbb222": 1}

    hc_log.unlink()
    env = build_harbor_podman_env(base_env={"PATH": os.environ["PATH"]}, clean_proxy=True)
    rc = run_with_watcher(
        cmd=[sys.executable, "-c", "import time; time.sleep(0.25)"],
        env=env,
        interval=0.1,
        podman_bin=str(mock_podman),
    )
    assert rc == 0
    recorded = hc_log.read_text(encoding="utf-8").splitlines()
    assert "cid_aaa111" in recorded
    assert "cid_bbb222" in recorded


def test_podman_tooling_contains_no_hardcoded_user_home_paths() -> None:
    forbidden_home = "/home/" + "lucas"
    for path in (SHIM_PATH, WATCHER_PATH):
        text = path.read_text(encoding="utf-8")
        assert forbidden_home not in text
        assert "/Users/" not in text
