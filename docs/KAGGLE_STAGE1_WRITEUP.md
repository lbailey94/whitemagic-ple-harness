# WhiteMagic PLE Harness — Stage 1 Technical Write-Up (Draft)

**Competition:** Physical-Engineering's Last Exam (PLE) — Kaggle ($400K)  
**Repository:** `whitemagic-ple-harness` (Apache-2.0, `google-cloud/gemini-4-hydrogen`)  
**Status:** Harness `v2.7` (`b3b12bd` base), `476` unit/integration tests collected (`tests/test_exec_recovery_v27.py` `41/41` verified; full `476/476` suite gated on `v2.7`), `kit validate` passing (`egress none` verified on `v2.6` `93fb7c2`, ready to re-validate on `v2.7`).

---

## 1. Problem Statement & Design Thesis

Physical-Engineering's Last Exam (PLE) evaluates engineering agents across 85 real-world tasks (29 public dev, 56 hidden test) spanning structural, civil, electrical, and mechanical engineering. Each task executes inside an isolated container with no external network access and scores deliverables under:

$$s = 0.4\,p + 0.6\,G\,O'$$

where $p$ is the fraction of constraints met, $G \in \{0, 1\}$ is a binary hard-constraint gate (any safety or feasibility violation caps item score at $0.4$), and $O' = \mathrm{clip}((O - O_{\text{naive}}) / (1 - O_{\text{naive}}), 0, 1)$ measures normalized design objective optimization against a compliant baseline.

Our key empirical observation from local mechanical-gate evaluations on `gemma4:26b` (`colab-gemma4-v21` through `v25`) is that general-purpose agent loops fail on PLE for mechanical and runtime reasons before objective optimization even begins:
1. **Context-window cliff starvation:** Multi-file workspace exploration (~60+ PDFs, DXFs, CSVs, EMLs, XLSXs) triggers passive compaction too late or strips critical numeric pins, causing truncated final turns or turn-cutoff hallucinations (`ERR_NO_SUBMISSION`).
2. **Library/API mismatch & shell quoting traps:** Agents import absent packages (`pandas`, `pypdf`, `fitz`), hit `ifcopenshell` v0.8 / `ezdxf` v1.3+ / `openpyxl` API errors (`ERR_EXEC`), or fail shell quoting on adversarial paths and `.eml` subjects.
3. **Untested late edits & empty deliverables:** An unverified `.py` edit near the turn cap overwrites a previously working generator, or produces 1-row stub XLSX sheets / empty IFC files (`ERR_CONNECTIVITY`) that pass naive file-existence checks while failing downstream engineering graders.
4. **Hard-constraint regression during optimization:** Optimizing cost or routing length without rollback breaks $G=1$ feasibility and collapses $0.6\,G\,O'$ to zero.

`whitemagic-ple-harness` addresses all four failure modes with deterministic local engineering infrastructure around the sponsored `google-cloud/gemini-4-hydrogen` model.

---

## 2. Harness Architecture (`v2.7`)

### 2.1 Official PLE Protocol & ZDR Isolation (`submission.yaml`, `serve.py`, `taskbridge.py`)
- Implements the full PLE v1 WebSocket protocol (`exec`, `read_file`, `write_file`, `http` MCP Streamable-HTTP, `usage`, `log`, `cancel` -> `done`) with streaming Chat Completions and Responses API support.
- Enforces Zero-Data-Retention (ZDR) endpoint validation (`validate_zdr_runtime`) permitting internal Docker/egress proxy hosts while rejecting unencrypted public `http://` endpoints.

### 2.2 Base64 Quote Safety & Workspace Indexing (`harness/deliverables.py`, `harness/planner.py`)
- **Base64 Quote Safety:** `_wrap_python3_script` (`harness/deliverables.py`) and `build_remote_index_command` (`harness/planner.py`) encode multiline Python payloads with `base64.b64encode`/`b64decode` so adversarial directory names (`'`, `"`, `$HOME`, `;`, `&`) and `.eml` subjects cannot break container shell execution.
- `WorkspaceIndexer` inventories heterogeneous task directories (`.pdf`, `.eml`, `.csv`, `.tsv`, `.xlsx`, `.dxf`, `.json`, `.yaml`, `.txt`, `.docx`) while `EngineeringPlanner` builds a dependency-checked `ExecutionDAG` aligned with `s = 0.4*p + 0.6*G*O'`.

### 2.3 Turn-0 Package/Tool Probe, `pymupdf` Fallback & API Quickrefs (`harness/deliverables.py`, `harness/code_mode.py`, `serve.py`)
- **Turn-0 Environment Manifest:** `build_turn0_manifest_command` probes 13 `KEY_PACKAGES` (`openpyxl`, `ezdxf`, `ifcopenshell`, `pymupdf`, `fitz`, `pypdf`, `pdfplumber`, `pandas`, `numpy`, `scipy`, `reportlab`, `shapely`, `trimesh`) using `DIST_ALIAS` (`PyMuPDF`) with warning suppression, plus 3 `KEY_TOOLS` (`pdftotext`, `pdftoppm`, `libreoffice`), storing `turn0_installed_packages`, `turn0_missing_packages`, and `turn0_extensions` in `serve.py`.
- **Targeted API Quickrefs:** `format_turn0_api_reminders()` injects concise `[API-QUICKREF]` blocks for `ifcopenshell`, `ezdxf`, and `openpyxl` only when relevant to task extensions/deliverables and installed in the container.
- **Multi-tier PDF Fallback:** `WorkspaceIndexer._index_pdf`, `CodeSandbox._inspect_pdf`, and Turn-0 `inspect_pdf` fall back cleanly across `pymupdf`/`fitz` -> `pypdf` -> `pdfinfo`/`pdftotext` -> stdlib `/Type /Page` regex.

### 2.4 CodeSandbox, Exec Recovery & Deliverable Gates (`harness/exec_recovery.py`, `harness/code_mode.py`, `harness/verifier.py`, `serve.py`)
- **Bounded Exec Recovery (`diagnose_exec_error`):** Emits bounded `<=600`-char `[EXEC-RECOVERY-HINT]` diagnostics (idempotent guard preventing double-annotation; triggers even on `exit_code == 0` when tracebacks or schema errors appear) across `Agent.bash()`, `CodeSandbox.run_python()`, `_smoke_check_dirty_py()` smoke-run failures, and `Agent.index_workspace()` failures. Covers missing `pandas`/`pypdf`/`fitz`, `ImportError: cannot import ...`, inline `python3 -c` syntax traps, 10 `ifcopenshell` v0.8/IFC4 rules (`products=[elem]`, `geometry.assign_representation`, `unit.add_si_unit`, 4x4 matrix `edit_object_placement`, `IfcProfileType`, `IfcArbitraryClosedProfileDef`, `IfcRectangleProfileDef`, `IfcExtrudedAreaSolid`, `IfcCartesianPoint`, `ContainsElements`), 5 `ezdxf`/`openpyxl` rules (`wb.save`, `set_placement`, `doc.layers.add`, `LayerTable` iteration, `e.dxftype()`), `FileNotFoundError`, and generic runtime `inspect.signature`/`dir` hints.
- **29 Apache-2.0 Domain Verifiers & Early-Write Checkpointing:** `EngineeringVerifier.verify_domain()` is wired into `serve.py` (`verify_and_checkpoint`, mid-run/pre-finish steering, and remote staging), backed by `_last_runnable_py` rollback, `check_xlsx_bytes` / `check_ifc` integrity gates, and `EarlyWriteCheckpoint` + `ObjectiveOptimizer` (`harness/optimizer.py`) rollback if any $O'$ step breaks $G=1$.

### 2.5 Crystal Waterfall v3, NOOA Folding & Merkle Receipts (`harness/context_waterfall.py`, `harness/nooa_folding.py`, `harness/receipts.py`)
- Preserves immutable typed `Pin(key, value, unit, source_clause, pinned_at)` invariants across compaction, applies NOOA `fold_span` + HKUST pruning to stabilize KV-cache prefixes, and computes canonical SHA-256 receipts (`receipt_sha256`).

---

## 3. Empirical Evaluation & Trace Telemetry (Local $0.00 CU Gates)

### 3.1 Unit, Protocol & Kit Validation (`v2.6` -> `v2.7`)
- **Test suite:** `476` tests collected (`nice -n 15 pytest --collect-only -q`), with `41/41` passing in `tests/test_exec_recovery_v27.py` on `v2.7` (`b3b12bd`), extending the `435/435` `v2.6` (`93fb7c2`) baseline.
- **Official PLE validation:** `uv run python -m kit validate ../whitemagic-ple-harness` passed on `v2.6` (`ok: whitemagic-ple-harness, google-cloud/gemini-4-hydrogen (Gemini 4 Hydrogen); egress none`) and is ready for re-validation on `v2.7`.

### 3.2 Mechanical Gate Progression (`gemma4:26b` on 3 PLE Checks)
Using local `gemma4:26b` strictly at `$0.00 CU` across 3 dev checks (`data-hall-mep-routing`, `wind-diaphragm-shear`, `roof-deck-design`):
- **`v2.1` (`colab-gemma4-v21-checks-01`):** `score=0.0`, `complete=true` (`ERR_NO_SUBMISSION` on wind/roof; `ERR_CONNECTIVITY` `routed_mm=0.0` on MEP); `76.62%` KV-cache reuse (`3,792,615 / 4,949,697` input tokens).
- **`v2.2` (`colab-gemma4-v22-checks-01`):** `score=0.0`, `complete=true` (`ERR_EXEC` `IfcFace` aggregate TypeError on MEP; stub XLSX `mean_p=0.0` on roof; `ERR_NO_SUBMISSION` on wind); `77.98%` KV-cache reuse (`2,335,000 / 2,994,229`).
- **`v2.3` (`colab-gemma4-v23-checks-01`):** `score=0.009524`, `roof-deck-design=0.028571` (`mean_p=0.071429`, 9 register rows), MEP `ERR_EXEC` (`ContainsElements` on `IfcBuildingElementProxy`); `78.64%` KV-cache reuse (`3,443,339 / 4,378,890`).
- **`v2.5` (`colab-gemma4-v25-checks-01`):** `score=0.014286`, `0 ERR_EXEC`, `0 ERR_NO_SUBMISSION`, `roof-deck-design=0.042857` (`mean_p=0.107143`, 4 register rows), `wind-diaphragm-shear=0.0` (`0` register rows, `35` failed checks in `W02`), `data-hall-mep-routing=0.0` (`valid=1.0`, `routed_mm=0.0` `ERR_CONNECTIVITY`, `22` unreached CRAH consumers); `71.88%` KV-cache reuse (`2,489,634 / 3,463,724`).

### 3.3 AutoFA Failure Taxonomy & Context-Waterfall Simulation
Running `scripts/autofa_trace_miner.py` across `v2.3`+`v2.5` (`123` files, `404` failure events) and `v2.5` alone (`63` files, `190` failure events) quantifies the exact runtime traps targeted by `v2.6` and `v2.7`:
- **`v2.3` + `v2.5` aggregate (`123` files, `404` events):** `exec_runtime_error` `44.55%` (`188`), `turn_cutoff_hallucination` `31.28%` (`132`), `pdf_dxf_parse_miss` `19.91%` (`84`), `stub_deliverable` `3.79%` (`16`), `context_cliff_32k` `0.47%` (`2`).
- **`v2.5` single-run (`63` files, `190` events):** `exec_runtime_error` `46.19%` (`91`), `turn_cutoff_hallucination` `24.87%` (`49`), `pdf_dxf_parse_miss` `23.35%` (`46`), `stub_deliverable` `5.08%` (`10`), `context_cliff_32k` `0.51%` (`1`).

Both `v2.6` (empty-IFC `check_ifc` runnable gate + `verify_domain()` wiring) and `v2.7` (Base64 quote safety, Turn-0 package/tool probe + `pymupdf` fallback + `[API-QUICKREF]`, and `diagnose_exec_error()` `[EXEC-RECOVERY-HINT]` injection) directly remediate these observed runtime traps and await live Harbor gate validation (`0.00 CU` currently). In deterministic 24-turn, 32,768-token Turn-22 cliff simulation (`harness/nooa_folding.py`), NOOA `fold_span` + HKUST pruning cuts peak context from `30,891` to `17,261` tokens (`-44.12%`) and survives `24/24` turns (`97.50%` simulated suffix-KV reuse).

---

## 4. Next Milestones Toward Submission (Jan 5 Deadline)
1. Re-validate `kit validate ../whitemagic-ple-harness` on `v2.7` (`b3b12bd`) and execute the `v2.7` 3-check local Harbor gate (`0.00 CU`) to confirm lift on `data-hall-mep-routing` (`ERR_CONNECTIVITY`) and `wind-diaphragm-shear`.
2. Execute the `v2.8` hillclimb plan ([PLE_V28_HILLCLIMB_PLAN.md](file:///home/lucas/Desktop/front%20burner/repos/whitemagic-ple-harness/docs/PLE_V28_HILLCLIMB_PLAN.md)) via the staged 29-task benchmark runner (`scripts/run_v27_benchmark.py` / `scripts/run_dev29.py`) on `google-cloud/gemini-4-hydrogen` to push `G=0 -> G=1` and optimize $O'$ under safe rollback.
3. Verify `artifacts/` and submission readiness with `kit artifacts` and `kit check --cancel-test`, then finalize Stage 1 write-up (`<=2,000` words) from full 29-task dev metrics.
