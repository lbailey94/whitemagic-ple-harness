# WhiteMagic PLE Harness — Stage 1 Technical Write-Up (Draft)

**Competition:** Physical-Engineering's Last Exam (PLE) — Kaggle ($400K)  
**Repository:** `whitemagic-ple-harness` (Apache-2.0, `google-cloud/gemini-4-hydrogen`)  
**Status:** Harness `v2.6` (`93fb7c2` base), `435/435` unit/integration tests passing, `kit validate` passing (`egress none`).

---

## 1. Problem Statement & Design Thesis

Physical-Engineering's Last Exam (PLE) evaluates engineering agents across 85 real-world tasks (29 public dev, 56 hidden test) spanning structural, civil, electrical, and mechanical engineering. Each task executes inside an isolated container with no external network access and scores deliverables under:

$$s = 0.4\,p + 0.6\,G\,O'$$

where $p$ is the fraction of constraints met, $G \in \{0, 1\}$ is a binary hard-constraint gate (any safety or feasibility violation caps item score at $0.4$), and $O' = \mathrm{clip}((O - O_{\text{naive}}) / (1 - O_{\text{naive}}), 0, 1)$ measures normalized design objective optimization against a compliant baseline.

Our key empirical observation from local mechanical-gate evaluations on `gemma4:26b` (`colab-gemma4-v21` through `v25`) is that general-purpose agent loops fail on PLE for mechanical and structural reasons before objective optimization even begins:
1. **Context-window cliff starvation:** Multi-file workspace exploration (~60+ PDFs, DXFs, CSVs, EMLs, XLSXs) triggers passive compaction too late or strips critical numeric pins, causing truncated final turns or turn-cutoff hallucinations (`ERR_NO_SUBMISSION`).
2. **Untested late edits & empty deliverables:** An unverified `.py` edit near the turn cap overwrites a previously working generator (`ERR_EXEC`), or produces 1-row stub XLSX sheets / empty IFC files (`ERR_CONNECTIVITY`) that pass naive file-existence checks while failing downstream engineering graders.
3. **Hard-constraint regression during optimization:** Optimizing cost or routing length without rollback breaks $G=1$ feasibility and collapses $0.6\,G\,O'$ to zero.

`whitemagic-ple-harness` addresses all three failure modes with deterministic local engineering infrastructure around the sponsored `google-cloud/gemini-4-hydrogen` model.

---

## 2. Harness Architecture (`v2.6`)

### 2.1 Official PLE Protocol & ZDR Isolation (`submission.yaml`, `serve.py`, `taskbridge.py`)
- Implements the full PLE v1 WebSocket protocol (`exec`, `read_file`, `write_file`, `http` MCP Streamable-HTTP, `usage`, `log`, `cancel` -> `done`) with streaming Chat Completions and Responses API support.
- Enforces Zero-Data-Retention (ZDR) endpoint validation (`validate_zdr_runtime`) permitting internal Docker/egress proxy hosts while rejecting unencrypted public `http://` endpoints.

### 2.2 Workspace Indexing & DAG Planning (`harness/planner.py`)
- `WorkspaceIndexer` inventories heterogeneous task directories (`.pdf`, `.eml`, `.csv`, `.tsv`, `.xlsx`, `.dxf`, `.json`, `.yaml`, `.txt`, `.docx`) with stdlib fallbacks when optional parsers are absent, preventing turn-wasting 1-by-1 file discovery.
- `EngineeringPlanner` builds a dependency-checked `ExecutionDAG` aligned with `s = 0.4*p + 0.6*G*O'`.

### 2.3 Hard-Constraint Gate, Domain Verifiers & Early-Write Checkpointing (`harness/verifier.py`, `harness/deliverables.py`, `harness/domain_verifiers/`)
- **29 Apache-2.0 domain verifiers** (`harness/domain_verifiers/`) validate structural, civil, electrical, and mechanical deliverables via `EngineeringVerifier.verify_domain()` wired into `serve.py` (`verify_and_checkpoint`, mid-run/pre-finish steering, and remote staging).
- **Turn-15 runnable baseline gate & `_last_runnable_py` rollback:** Requires a verified runnable generator early and rolls back to the last verified runnable script if a late edit fails smoke execution or `check_ifc` geometry checks.
- **Deliverable integrity gates (`check_xlsx_bytes`, `check_ifc`):** Rejects `inf`/`nan` cells, 1-row placeholder sheets (`>=50%` stub gate, `>=8` constraint register rows), and empty IFC stubs lacking geometric representations (`IFCSHAPEREPRESENTATION`).
- **`EarlyWriteCheckpoint` & `ObjectiveOptimizer` (`harness/optimizer.py`):** Persists a verified $G=1$ snapshot before optimization (`Powell` / coordinate pattern search) and automatically rolls back if any optimization step violates $G=1$.

### 2.4 Crystal Waterfall v3 & NOOA Span Folding (`harness/context_waterfall.py`, `harness/nooa_folding.py`)
- Preserves immutable typed `Pin(key, value, unit, source_clause, pinned_at)` invariants across context compaction.
- Applies NOOA-style span folding (`fold_span`) and HKUST unused-lesson pruning to eliminate passive rolling-compaction cliffs while keeping prompt prefixes stable for KV-cache reuse.

### 2.5 Typed Code Mode & Canonical Merkle Receipts (`harness/code_mode.py`, `harness/receipts.py`)
- Executes bounded Python subprocesses (`<=8 KiB` inline output + spill files) and computes timestamp-independent canonical SHA-256 receipts (`receipt_sha256`) over task specs, pins, code runs, verifier verdicts, and deliverable state.

---

## 3. Empirical Evaluation & Trace Telemetry (Local $0.00 CU Gates)

### 3.1 Unit, Protocol & Kit Validation (`v2.6`)
- **Test suite:** `435/435` `pytest` tests passing across protocol, deliverables, verifier, optimizer, context waterfall, and 29 domain verifiers.
- **Official PLE validation:** `uv run python -m kit validate ../whitemagic-ple-harness` passes (`ok: whitemagic-ple-harness, google-cloud/gemini-4-hydrogen (Gemini 4 Hydrogen); egress none`).

### 3.2 Mechanical Gate Progression (`gemma4:26b` on 3 PLE Checks)
Using local `gemma4:26b` strictly as a $0.00 USD mechanical harness gate (`data-hall-mep-routing`, `wind-diaphragm-shear`, `roof-deck-design`):
- **`v2.2` (`colab-gemma4-v22-checks-01`):** `valid=1.0`, `0` drops, `score=0.0` (surfaced stub XLSX & late `.py` edit failure).
- **`v2.3` (`colab-gemma4-v23-checks-01`):** `valid=1.0`, `0` drops, `roof-deck-design=0.029`, overall `0.009524` (after `v2.3` stub checks + runnable `.py` rollback).
- **`v2.5` (`colab-gemma4-v25-checks-01`):** `valid=1.0`, `0` drops, `0 ERR_EXEC`, `0 ERR_NO_SUBMISSION`, `roof-deck-design=0.042857`, overall `0.014286` (`data-hall-mep-routing` remained `0.0` due to `ERR_CONNECTIVITY` with `routed_length.total_mm=0.0`, motivating the `v2.6` `check_ifc` empty-IFC gate).
- **Measured KV-cache reuse in `v2.5`:** Across the 3 tasks (`3,463,724` input tokens total), cached tokens totaled `2,489,634` (`71.88%` aggregate: `70.22%` MEP routing, `71.33%` wind diaphragm, `74.67%` roof deck).

### 3.3 AutoFA Failure Taxonomy & Context-Waterfall Simulation
Running `scripts/autofa_trace_miner.py` over `colab-gemma4-v25-checks-01` (`63` files, `190` failure events) quantifies the remaining local bottlenecks:
- `exec_runtime_error`: `91` (`46.19%`)
- `turn_cutoff_hallucination`: `49` (`24.87%`)
- `pdf_dxf_parse_miss`: `46` (`23.35%`)
- `stub_deliverable`: `10` (`5.08%`)
- `context_cliff_32k`: `1` (`0.51%`)

In deterministic 24-turn, 32,768-token Turn-22 cliff simulation (`harness/nooa_folding.py`), NOOA `fold_span` + HKUST pruning reduces peak context from `30,891` to `17,261` tokens (`-44.12%`), survives `24/24` turns (vs `20/24` passive), and achieves `97.50%` simulated suffix-KV reuse (design target above the `71.88%` observed on `gemma4:26b` in `v2.5`).

### 3.4 Adjacent Safe-Rust Liquid Crystal Caching (LCC) R&D
Complementary `#![forbid(unsafe_code)]` Rust work (`lcc-proto` + `muninn_engine.rs`) validates WY8 delta-rule folding and TurboE8 L2 anchors with RebaseKV SO(2) RoPE rebasing (`0.0%` cross-context bleed on synthetic PatchKV suites and `1.85x`–`3.24x` KV RAM reduction with NoPE preservation on looped Safe-Rust engines), informing our prefix-preserving compaction design.

---

## 4. Next Milestones Toward Submission (Jan 5 Deadline)
1. Re-run the 3-check mechanical gate on `v2.6` (`93fb7c2`) to confirm `data-hall-mep-routing` IFC geometry lift via `check_ifc` + `verify_domain`.
2. Execute the full 29-task dev-set run on `google-cloud/gemini-4-hydrogen` (`eval/run.py`) to generate and validate `artifacts/`.
3. Verify `artifacts/` and full submission readiness with `kit artifacts` and `kit check --cancel-test`, then finalize Stage 1 write-up (<=2,000 words) from 29-task dev metrics.
