# whitemagic-ple-harness

Standalone **Apache-2.0** engineering agent harness for **Physical-Engineering's Last Exam (PLE)** across Structural, Civil, Electrical, and Mechanical workflows, aligned to the official `google-research/ple` submission contract (`submission.yaml`, `taskbridge.py`, `serve.py`).

## Architecture Overview

1. **Official PLE WebSocket Server & Bridge (`submission.yaml`, `taskbridge.py`, `serve.py`)**
   - `submission.yaml` targets sponsored `google-cloud/gemini-4-hydrogen` via `uv venv --python 3.12 /opt/harness/venv` and serves on `$PORT`.
   - `taskbridge.py` + `serve.py` implement the official PLE v1 WebSocket server (`exec`, `read_file`, `write_file`, `http` MCP Streamable-HTTP, `usage`, `log`, `cancel` -> `done`), streaming Chat Completions & Responses API support, and context compaction.
2. **Multi-File Workspace Indexer & DAG Planner (`harness/planner.py`)**
   - `WorkspaceIndexer` scans heterogeneous ~60+ file engineering directories (`.pdf`, `.eml`, `.csv`, `.tsv`, `.xlsx`, `.dxf`, `.json`, `.yaml`, `.txt`, `.docx`) with graceful stdlib fallbacks when optional packages (`pypdf`, `openpyxl`, `ezdxf`, `pyyaml`) are absent.
   - `EngineeringPlanner` builds a dependency-checked `ExecutionDAG` aligned with `s = 0.4*p + 0.6*G*O'`.
3. **Hard-Constraint Gate (`G=1`) & Early-Write Checkpointing (`harness/verifier.py`)**
   - Deterministic SI/Imperial unit & dimensional consistency checker, AST-sandboxed equation checker, deliverable schema & file verifier, `evaluate_constraints` (`G=1` gate), exact `compute_ple_score(p, G, O, O_naive)` (`s = 0.4*p + 0.6*G*O'`), and blind Skeptic adversarial verification.
   - `EarlyWriteCheckpoint` persists a verified `G=1` deliverable snapshot (and tracked container files) as soon as `G=1` passes, before optimization or timeout.
4. **Iterative Objective Optimizer (`harness/optimizer.py`)**
   - `ObjectiveOptimizer` refines `O' -> 1` using SciPy (`Powell` when available) and deterministic coordinate pattern search or candidate evaluation.
   - Re-verifies `G=1` on every step and **automatically rolls back** to the last verified `G=1` checkpoint if any hard constraint regresses (`G=0`).
5. **Crystal Waterfall v3 (`harness/context_waterfall.py`)**
   - Immutable `Pin(key, value, unit, source_clause, pinned_at)` invariants preserved across compaction, NOOA-style span folding, and unused-lesson pruning.
6. **Typed Code Mode Sandbox (`harness/code_mode.py`) & ZDR Router (`harness/config.py`, `harness/router.py`)**
   - Bounded Python subprocess execution (`<=8 KiB` inline output + spill files), Pareto tier routing, hard USD/token caps, and Zero-Data-Retention (ZDR) endpoint guards.
7. **Canonical Merkle SHA-256 Receipts (`harness/receipts.py`)**
   - Timestamp-independent `receipt_sha256 == sha256(canonical_json(hashes))` over task spec, pins, code runs, verifier verdicts, cost summary, and deliverable state.

## Switching Models (`gemini-4-neon` or `local-model`)

`submission.yaml` ships configured for the sponsored **`google-cloud/gemini-4-hydrogen`** model:

```yaml
model_api: google-cloud/gemini-4-hydrogen
```

- **Switch to Gemini 4 Neon (sponsored):** change `model_api` in `submission.yaml` to:
  ```yaml
  model_api: google-cloud/gemini-4-neon
  ```
- **Switch to a self-hosted / local OpenAI-compatible model (local dev runs only):** follow `sample_submissions/local-model/` in `google-research/ple`:
  ```yaml
  model_api: openai-compatible/gpt-oss-120b
  model_base_url: https://llm.example.org/v1
  env:
    MAX_OUTPUT_TOKENS: "16000"
    COMPACT_AT_TOKENS: "90000"
  ```
  Then pass `--env-file local.env --model-base-url http://localhost:8090/v1` (with `MODEL_API_KEY` inside `local.env`, never inside the repo) to `kit check` or `eval/run.py`. Note that competition submissions accept only `google-cloud/<id>` models.

## Validation & Local Runs

### 1. Python Unit & Protocol Tests

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -v
```

### 2. Official PLE Kit Validation (`google-research/ple`)

From your checkout of `google-research/ple`:

```bash
# Schema check (no Docker required)
uv run python -m kit validate ../whitemagic-ple-harness

# Full container build, model probe, WebSocket listen, smoke & MCP tasks
export MODEL_PROXY_URL=http://localhost:4000
export MODEL_PROXY_KEY="<your-local-proxy-key>"
uv run python -m kit check ../whitemagic-ple-harness --cancel-test

# Run the 29-task dev set (requires Docker, Harbor==0.20.0, HF access, and proxy/judge)
uv run python eval/run.py ../whitemagic-ple-harness --env-file local.env

# Rootless Podman wrapper (shims buildx/compose/--tmpfs, cleans host proxies, runs healthcheck watcher)
python3 ../whitemagic-ple-harness/scripts/podman_healthcheck_watcher.py --clean-proxy --uv-offline --wrap -- \
  uv run python eval/run.py /tmp/ple-local-entry --env-file local.env --no-export
```

### 3. Offline Deterministic Pareto & Ablation Scripts

```bash
python3 scripts/run_dev29.py --tasks-dir ./dev_tasks --models fast-mock,frontier-mock --mock --output-dir ./runs/dev29_mock
python3 scripts/eval_pareto.py --runs-dir ./runs/dev29_mock --min-reward 0.138
python3 scripts/ablate.py --tasks-dir ./dev_tasks --mock --output-dir ./runs/ablation_mock
```

## ZDR & Fair-Play Policy

- Never commit API keys, `.env*` files, or local absolute user paths.
- Never read dev-set graders/answers or branch on task IDs.
- `runs/`, `dev_tasks/`, and `.env*` are ignored in `.gitignore`.

---

## Links

Docs & ecosystem: [whitemagic.dev](https://www.whitemagic.dev) · [`whitemagic`](https://github.com/lbailey94/whitemagic) · [`continuity-receipt`](https://github.com/lbailey94/continuity-receipt)
