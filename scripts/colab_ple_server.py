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

"""Self-contained Colab / Local GPU server launcher for PLE Harbor runs.

Designed to run inside Google Colab (L4/A100 via `colab` MCP or Jupyter) or on
a local workstation GPU. Starts `vllm serve` (default `google/gemma-4-26b-a4b-it`
with `--enable-auto-tool-choice`) or `ollama serve` on `127.0.0.1:8000`, optionally
starts `scripts/local_auth_gate.py` on `0.0.0.0:4000`, and prints the exact tunnel
(`cloudflared` or SSH reverse forward) and `eval/run.py` commands.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

DEFAULT_VLLM_MODEL = "google/gemma-4-26b-a4b-it"
DEFAULT_OLLAMA_MODEL = "gemma4:26b"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
DEFAULT_GATE_PORT = 4000


def detect_gpu_summary() -> str:
    """Return GPU name/VRAM summary via nvidia-smi if available."""
    if not shutil.which("nvidia-smi"):
        return "nvidia-smi not found (CPU or non-NVIDIA environment)"
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        out = proc.stdout.strip()
        return out if out else "nvidia-smi returned no GPU rows"
    except OSError as exc:
        return f"nvidia-smi unavailable ({type(exc).__name__})"


def build_vllm_command(
    model: str = DEFAULT_VLLM_MODEL,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    served_model_name: str | None = None,
    tool_call_parser: str | None = None,
    max_model_len: int | None = None,
    gpu_memory_utilization: float | None = None,
    tensor_parallel_size: int = 1,
) -> list[str]:
    """Build the `vllm serve` CLI command with auto tool calling enabled."""
    cmd = [
        "vllm",
        "serve",
        model,
        "--host",
        host,
        "--port",
        str(port),
        "--enable-auto-tool-choice",
    ]
    if served_model_name:
        cmd.extend(["--served-model-name", served_model_name])
    if tool_call_parser:
        cmd.extend(["--tool-call-parser", tool_call_parser])
    if max_model_len is not None:
        cmd.extend(["--max-model-len", str(max_model_len)])
    if gpu_memory_utilization is not None:
        cmd.extend(["--gpu-memory-utilization", f"{gpu_memory_utilization:.2f}"])
    if tensor_parallel_size > 1:
        cmd.extend(["--tensor-parallel-size", str(tensor_parallel_size)])
    return cmd


def build_ollama_env(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    context_length: int = 65536,
    num_parallel: int = 4,
) -> dict[str, str]:
    """Build environment variables for `ollama serve`."""
    env = dict(os.environ)
    env["OLLAMA_HOST"] = f"{host}:{port}"
    env["OLLAMA_CONTEXT_LENGTH"] = str(context_length)
    env["OLLAMA_NUM_PARALLEL"] = str(num_parallel)
    env["OLLAMA_KEEP_ALIVE"] = "-1"
    return env


def build_tunnel_commands(
    gate_port: int = DEFAULT_GATE_PORT,
    upstream_port: int = DEFAULT_PORT,
    ssh_target: str = "<user>@<workstation-host>",
) -> dict[str, str]:
    """Return exact cloudflared and SSH reverse-tunnel commands."""
    return {
        "cloudflared_quick": (
            f"cloudflared tunnel --url http://127.0.0.1:{gate_port} "
            f"--http-host-header localhost:{gate_port}"
        ),
        "cloudflared_ollama": (
            f"cloudflared tunnel --url http://127.0.0.1:{upstream_port} "
            f"--http-host-header localhost:{upstream_port}"
        ),
        "ssh_reverse": f"ssh -N -R {upstream_port}:127.0.0.1:{upstream_port} {ssh_target}",
        "ssh_reverse_gate": f"ssh -N -R {gate_port}:127.0.0.1:{gate_port} {ssh_target}",
    }


def build_local_eval_commands(
    model: str,
    gate_port: int = DEFAULT_GATE_PORT,
    staging_dir: str = "/tmp/ple-local-entry",
    max_turns: int = 100,
) -> list[str]:
    """Return the exact workstation commands for staging, validating, and running eval/run.py."""
    base_url = f"http://localhost:{gate_port}/v1"
    return [
        f"python3 scripts/prep_local_entry.py --model {shlex.quote(model)} --max-turns {max_turns} --out {shlex.quote(staging_dir)}",
        f"uv run python -m kit validate {shlex.quote(staging_dir)}",
        (
            f"uv run python eval/run.py {shlex.quote(staging_dir)} "
            f"--env-file local.env --model-base-url {base_url}"
        ),
    ]


def print_bridge_instructions(
    backend: str,
    model: str,
    host: str,
    port: int,
    gate_port: int,
    server_cmd: list[str],
    ssh_target: str,
    max_turns: int,
) -> None:
    """Print launch summary, tunnel commands, and local eval/run.py commands."""
    tunnels = build_tunnel_commands(gate_port=gate_port, upstream_port=port, ssh_target=ssh_target)
    eval_cmds = build_local_eval_commands(model=model, gate_port=gate_port, max_turns=max_turns)

    print("=== WhiteMagic PLE Colab/Local Bridge ===")
    print(f"GPU:      {detect_gpu_summary()}")
    print(f"Backend:  {backend}")
    print(f"Model:    {model}")
    print(f"Upstream: http://{host}:{port}")
    print(f"Server:   {shlex.join(server_cmd)}")
    if backend == "ollama":
        print(f"Pull:     OLLAMA_HOST={host}:{port} ollama pull {shlex.quote(model)}")
    print("\n--- 1. Auth Gate (run on workstation or Colab alongside server) ---")
    print(f"export MODEL_API_KEY=$(openssl rand -hex 24)")
    print(f"UPSTREAM_URL=http://{host}:{port} GATE_PORT={gate_port} python3 scripts/local_auth_gate.py")
    print("\n--- 2. Tunnel Options (when GPU is remote / Colab) ---")
    print(f"Cloudflared:        {tunnels['cloudflared_quick']}")
    if backend == "ollama":
        print(f"Cloudflared Ollama: {tunnels['cloudflared_ollama']}")
    print(f"SSH Reverse (GPU):  {tunnels['ssh_reverse']}")
    print(f"SSH Reverse (Gate): {tunnels['ssh_reverse_gate']}")
    print("\n--- 3. Local Harbor Evaluation (run in google-research-ple) ---")
    for cmd in eval_cmds:
        print(cmd)
    print(f"\nDirect eval/run.py flag: eval/run.py --model-base-url http://localhost:{gate_port}/v1")
    print("\n--- 4. Colab Keep-Alive (prevent ~35 min headless idle reap) ---")
    print(
        f"while true; do curl -fsS http://{host}:{port}/v1/models >/dev/null && date; sleep 300; done"
    )


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for colab_ple_server.py."""
    parser = argparse.ArgumentParser(
        description="Start vLLM or Ollama on 127.0.0.1:8000 for PLE Colab/local runs."
    )
    parser.add_argument(
        "--backend",
        choices=("vllm", "ollama"),
        default="vllm",
        help="Model server backend (default: vllm)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=f"Model ID/tag (default: {DEFAULT_VLLM_MODEL} for vllm, {DEFAULT_OLLAMA_MODEL} for ollama)",
    )
    parser.add_argument(
        "--served-model-name",
        default=None,
        help="Optional --served-model-name passed to vllm serve",
    )
    parser.add_argument("--host", default=DEFAULT_HOST, help="Server bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Server port (default: 8000)")
    parser.add_argument(
        "--gate-port",
        type=int,
        default=DEFAULT_GATE_PORT,
        help="Auth gate port printed in bridge commands (default: 4000)",
    )
    parser.add_argument(
        "--tool-call-parser",
        default=None,
        help="Optional vLLM --tool-call-parser (e.g. hermes, openai, qwen3_coder)",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=None,
        help="Optional context window length for vLLM or OLLAMA_CONTEXT_LENGTH",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=None,
        help="Optional vLLM --gpu-memory-utilization (e.g. 0.90)",
    )
    parser.add_argument(
        "--tensor-parallel-size",
        type=int,
        default=1,
        help="Optional vLLM --tensor-parallel-size (default: 1)",
    )
    parser.add_argument(
        "--ssh-target",
        default="<user>@<workstation-host>",
        help="Workstation SSH target printed in reverse-tunnel helper",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=100,
        help="MAX_TURNS value printed in prep_local_entry.py helper (default: 100)",
    )
    parser.add_argument(
        "--with-gate",
        action="store_true",
        help="Also spawn scripts/local_auth_gate.py in front of the model server",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands and exit without spawning server processes",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    args = build_arg_parser().parse_args(argv)
    model = args.model or (DEFAULT_VLLM_MODEL if args.backend == "vllm" else DEFAULT_OLLAMA_MODEL)

    if args.backend == "vllm":
        server_cmd = build_vllm_command(
            model=model,
            host=args.host,
            port=args.port,
            served_model_name=args.served_model_name,
            tool_call_parser=args.tool_call_parser,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            tensor_parallel_size=args.tensor_parallel_size,
        )
        server_env = dict(os.environ)
    else:
        server_cmd = ["ollama", "serve"]
        server_env = build_ollama_env(
            host=args.host,
            port=args.port,
            context_length=args.max_model_len or 65536,
        )

    print_bridge_instructions(
        backend=args.backend,
        model=args.served_model_name or model,
        host=args.host,
        port=args.port,
        gate_port=args.gate_port,
        server_cmd=server_cmd,
        ssh_target=args.ssh_target,
        max_turns=args.max_turns,
    )

    if args.dry_run:
        return 0

    gate_proc: subprocess.Popen[bytes] | None = None
    if args.with_gate:
        gate_script = Path(__file__).resolve().parent / "local_auth_gate.py"
        gate_env = dict(os.environ)
        gate_env["GATE_HOST"] = "0.0.0.0"
        gate_env["GATE_PORT"] = str(args.gate_port)
        gate_env["UPSTREAM_URL"] = f"http://{args.host}:{args.port}"
        gate_proc = subprocess.Popen([sys.executable, str(gate_script)], env=gate_env)

    try:
        proc = subprocess.run(server_cmd, env=server_env, check=False)
        return int(proc.returncode)
    except KeyboardInterrupt:
        return 0
    finally:
        if gate_proc is not None and gate_proc.poll() is None:
            gate_proc.terminate()
            gate_proc.wait(timeout=5)


if __name__ == "__main__":
    sys.exit(main())
