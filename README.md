# whitemagic-ple-harness

Standalone **Apache-2.0** engineering agent harness for **Physical-Engineering's Last Exam (PLE)** across Structural, Civil, Electrical, and Mechanical workflows.

## Architecture Overview

1. **ZDR-Safe Config & Budget Controls (`harness/config.py`)**
   - `HarnessConfig` & `ModelEndpoint` with `enforce_zdr=True` by default to reject known free/training-retention endpoints unless explicitly overridden for local inference (`is_local=True`).
   - Enforces per-task and run-wide USD and token caps, plus Pareto routing knobs.
2. **Crystal Waterfall v3 (`harness/context_waterfall.py`)**
   - **Immutable Invariant Pins**: `Pin(key, value, unit, source_clause, pinned_at)` lock project units (SI/Imperial), load factors, safety factors, and code clauses so they are never overwritten or dropped during compaction.
   - **NOOA-Style Span Folding**: Compresses verbose file-index/search/tool spans into compact typed summaries while leaving pinned invariants untouched.
   - **Unused-Lesson Pruning**: Tracks `use_count` and turn age per heuristic/lesson and evicts stale/unused lessons cleanly under token pressure.
3. **Typed Code Mode Sandbox (`harness/code_mode.py`)**
   - Subprocess Python sandbox with wall-clock timeout, `<=8 KiB` inline output cap with automatic spill-to-file pointers, and stdlib engineering file inspectors (CSV, JSON, text/tables) plus graceful optional hooks for `pypdf`, `openpyxl`, `ezdxf`, `scipy`, and `sympy`.
4. **ComputeWise + Delegent Pareto Router (`harness/router.py`)**
   - Routes mechanical phases (`index`, `extract`, `unit_check`) to fast/low-cost endpoints and reserves frontier reasoning budget for `core_calc` and `adversarial_verify` escalations when verifier confidence is low, strictly enforcing hard USD caps.
5. **Deterministic + Adversarial Verifier (`harness/verifier.py`)**
   - Deterministic SI/Imperial unit & dimensional consistency checker (`N`, `kN`, `MN`, `Pa`, `kPa`, `MPa`, `GPa`, `psi`, `ksi`, `kip`, `mm`, `cm`, `m`, `in`, `ft`, `kN*m`, `kip*ft`, `W`, `kW`, `V`, `A`, `Ohm`), numerical equation/tolerance checker, deliverable schema & required-file checker, and blind Skeptic/Solver adversarial clause verification (`SURVIVED` / `WEAKENED` / `FALSIFIED`) with concrete repair directives.
6. **Canonical Merkle SHA-256 Receipts (`harness/receipts.py`)**
   - Timestamp-independent `receipt_sha256 == sha256(canonical_json(hashes))` over task specification, pinned invariants, code-mode runs, verifier verdicts, and cost summary.
7. **Long-Horizon Orchestrator (`harness/runner.py`)**
   - Per-task checkpoint/resume, bounded verifier-guided repair loop, and pluggable `ModelAdapter` (`MockModelAdapter` for deterministic offline tests + OpenAI-compatible/Gemini ZDR HTTP adapter).

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
# Optional CAD/PDF/spreadsheet/symbolic math extras:
# pip install -e ".[engineering,dev]"

pytest -v
```

## Dual-Model 29-Task Repro Commands

### Offline Deterministic Mock Benchmark

```bash
python3 scripts/run_dev29.py \
  --tasks-dir ./dev_tasks \
  --models fast-mock,frontier-mock \
  --mock \
  --output-dir ./runs/dev29_mock

python3 scripts/eval_pareto.py \
  --runs-dir ./runs/dev29_mock \
  --min-reward 0.138

python3 scripts/ablate.py \
  --tasks-dir ./dev_tasks \
  --mock \
  --output-dir ./runs/ablation_mock
```

### Live ZDR Endpoint Benchmark

Configure ZDR-compliant API keys via environment variables (never commit `.env*` files):

```bash
export PLE_FAST_API_KEY="..."
export PLE_FRONTIER_API_KEY="..."

python3 scripts/run_dev29.py \
  --tasks-dir ./dev_tasks \
  --models gemini-2.5-flash,gemini-2.5-pro \
  --resume \
  --output-dir ./runs/dev29_live

python3 scripts/eval_pareto.py --runs-dir ./runs/dev29_live --min-reward 0.138
```

## ZDR & Data Hygiene Note

- Competition task payloads **must not** be sent to free-tier or data-retaining third-party APIs.
- `HarnessConfig(enforce_zdr=True)` blocks known free/training endpoints (`:free`, known training-retention hosts/tiers) by default unless `is_local=True` is explicitly configured for self-hosted/local inference.
- `runs/`, `dev_tasks/`, and `.env*` are excluded in `.gitignore`.
