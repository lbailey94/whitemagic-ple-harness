# PLE v2.8 Hillclimb Plan (`whitemagic-ple-harness`)

- **Branch:** `blitz2/p3-race1-race2-guards` (`bcb4a30` + Wave 1B 46-file commit)
- **Objective:** Lift dev-set score $s = 0.4\,p + 0.6\,G\,O'$ by systematically converting `G=0` failures into verified `G=1` baselines, then hillclimbing $O'$ without regressing $G=1$.
- **Scope:** Strictly evidence-grounded in `google-research-ple/runs/colab-gemma4-*`, `google-research-ple/runs/wave4-ple-v28-*`, `google-research-ple/runs/gate2-ple-v28-curr`, `google-research-ple/eval/dev_set.yaml`, and `whitemagic-ple-harness` (`v2.6`–`v2.8` / Blitz II Wave 1B).

---

## 1. Executive Summary & Telemetry Baseline (`v2.1`–`v2.8` Gate 2)

### 1.1 Local Mechanical Gate Runs (`gemma4:26b`, 3-Check Dev Subset, `$0.00 CU`)
Tasks tested: `data-hall-mep-routing` (`MEP`), `wind-diaphragm-shear` (`Wind`), `roof-deck-design` (`Roof`).

| Run | Overall `score` | `MEP` | `Wind` | `Roof` | Input Tokens | Cache Tokens (`%`) | Output Tokens | Key Observed Bottleneck |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `colab-gemma4-checks-01` (pre-v2.1) | `0.000000` | `0.0` (`ERR_NO_SUBMISSION`) | `not started` | `not started` | `158,364` | `108,132` (`68.28%`) | `64,328` | Pre-init harness exit; starter stub not replaced |
| `colab-gemma4-v21-checks-01` | `0.000000` | `0.0` (`routed_mm=0.0`) | `0.0` (`ERR_NO_SUBMISSION`) | `0.0` (`ERR_NO_SUBMISSION`) | `4,949,697` | `3,792,615` (`76.62%`) | `423,823` | Turn-cutoff hallucination; missing zip deliverables; empty MEP IFC |
| `colab-gemma4-v22-checks-01` | `0.000000` | `0.0` (`ERR_EXEC`) | `0.0` (`ERR_NO_SUBMISSION`) | `0.0` (`mean_p=0.0`, `reg=0`) | `2,994,229` | `2,335,000` (`77.98%`) | `260,587` | `IfcFace` aggregate `TypeError`; Roof stub workbook (`cost=inf`) |
| `colab-gemma4-v23-checks-01` | `0.009524` | `0.0` (`ERR_EXEC`) | `0.0` (`ERR_NO_SUBMISSION`) | `0.028571` (`mean_p=0.0714`, `reg=9`) | `4,378,890` | `3,443,339` (`78.64%`) | `334,773` | `ContainsElements` on `IfcBuildingElementProxy`; Wind cutoff |
| `colab-gemma4-v25-checks-01` | `0.014286` | `0.0` (`valid=1.0`, `routed_mm=0.0`) | `0.0` (`mean_p=0.0`, `reg=0`, `35` fails) | `0.042857` (`mean_p=0.1071`, `reg=4`) | `3,463,724` | `2,489,634` (`71.88%`) | `358,451` | `0 ERR_EXEC` / `0 ERR_NO_SUBMISSION`, but `ERR_CONNECTIVITY` (MEP), empty register & `DesignBasis` mismatch (Wind/Roof) |

*(Note: In `roof-deck-design`, `verifier/metrics.json` reports `combined_score=0.002041` in `v2.3` and `0.004592` in `v2.5`, while Harbor `results.json` scores `0.4 * mean_p` = `0.4 * 0.071429 = 0.028571` and `0.4 * 0.107143 = 0.042857`, with `G=0` / `feasible_all_scenarios=false` and `O'=0.0`.)*

### 1.2 Gate 1 (`grok-4.7-low`, `MAX_TURNS=16`, `$0.00 CU`) & Gate 2 (`google-cloud/gemini-4-hydrogen`, `MAX_TURNS=100`)

| Run | Model / Turns | Overall `score` | `Roof` | `MEP` | `Wind` | Tokens (`in` / `cache` / `out`) | Observed Diagnostics |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| `wave4-ple-v28-g1-wind-roof` | `grok-4.7-low` (`16`) | `0.028571` (2-task) | `0.057143` (`mean_p=0.1429`, `reg=7`, `prec=1.0`, `cost=inf`) | — | `0.0` (`reg=14`, `prec=0.2857`) | `598,659` / `781,824` / `88,457` | `100%` `parse_ok=True`, `0 ERR_NO_SUBMISSION` on structural tasks |
| `wave4-ple-v28-g1-wind-rc2` | `grok-4.7-low` (`16`) | `0.000000` (1-task) | — | — | `0.0` (`1731s`) | `357,240` / `218,496` / `31,181` | RC-A..E wind guard validation run |
| `gate2-ple-v28-curr` | `google-cloud/gemini-4-hydrogen` (`100`) | **`0.135714`** (2-task) | **`0.271429`** (`2811s`, `ok`) | `0.0` (`4257s`, `ERR_EXEC`) | — | `12,689,780` / `8,312,822` (`65.5%`) / `681,754` | **`Roof` +375% vs Gate 1 / +533% vs `v2.5`** (`mean_p=0.6786`, `reg=76`, `cost=218215.6`); `MEP` hit turn-100 `ifcopenshell` `assign_system` `TypeError` |

#### Gate 2 (`gate2-ple-v28-curr`) Trial-Level Root-Cause Findings
1. **`roof-deck-design` (`0.271429`, `trial=attempt1/jobs/dev/roof-deck-design__rD5ehyk`, `2811s`, `100/100` turns):**
   - `parse_ok=true`, `exec_status="ok"`, `valid=1`, `combined_score=0.184184`, `mean_p=0.6785714` (`19/28` families per heldout scenario `S02,S03,S04,S06,S08,S10` vs `3/28` in `v2.5`).
   - Register quality jumped to `register_filed=76`, `register_wrong=2`, `register_recall_hard=0.8148`, `register_recall_all=0.8776`, `register_precision=0.9737`.
   - Finite cost achieved (`cost=218,215.60` vs `cost_bound=167,227.56`, `objective_raw=0.766341`), eliminating the `cost=inf` stub failure mode.
   - **Remaining `G=0` blockers (`9/28` families in `S02..S10`):** `H01, H08, H11, H12, H15, H19, H21, S06, S07`. Concrete `_fail_detail`: `H19` uplift demand discrepancy (`Z3` reported `74.2` vs `67.92` psf; `Z4` `47.3` vs `41.8` psf), `S06` missing `SCR-N` resolved position (`grid 164 ft`), ground snow load, and risk category, and `S07` governing scenario mismatch (`Z3` reported `S02` vs `S08`).
2. **`data-hall-mep-routing` (`0.0`, `trial=attempt1/jobs/dev/data-hall-mep-routing__gT3EJw7`, `4257s`, `100/100` turns):**
   - `exec_status="ERR_EXEC"` (`script_seconds=2.0`, `valid=0.0`): `ifcopenshell.api.run("system.assign_system", ..., [elem], relating_system=sys_map[svc])` raised `TypeError: assign_system() got an unexpected keyword argument 'relating_system'` (correct signature uses `system=...`).
   - **Process bottleneck in `serve.log`:** The model spent turns 67–97 iterating on `view_image` + `bash`, wrote `solution.py` at turn 98, ran `bash` at turn 99, and issued a final `edit_file` at turn 100 **without executing `_smoke_check_dirty_py()` or `python3 solution.py` after the turn-100 edit**, leaving an untested API kwarg typo at container exit.

### 1.3 AutoFA Failure Taxonomy & `v2.6`–`v2.8` Remediation Mapping
`scripts/autofa_trace_miner.py` across `v2.3`+`v2.5` (`123` files, `404` events) and `v2.5` alone (`63` files, `190` events), updated with Gate 2 telemetry:

| AutoFA Cluster | `v2.3`+`v2.5` Share (`n=404`) | `v2.5` Share (`n=190`) | Remediated by `v2.6`–`v2.8` | Remaining Open for `v2.9` |
| :--- | :---: | :---: | :--- | :--- |
| `exec_runtime_error` | `44.55%` (`188`) | `46.19%` (`91`) | `diagnose_exec_error()` (`harness/exec_recovery.py`), Base64 quote safety, `_last_runnable_py` rollback, `[API-QUICKREF]` | Enforce post-`edit_file` py-smoke check on final turn (`MAX_TURNS` guard) + add `system.assign_system(..., system=...)` to `ifcopenshell` v0.8 quickref |
| `turn_cutoff_hallucination` | `31.28%` (`132`) | `24.87%` (`49`) | `verify_and_checkpoint`, `_last_runnable_py` rollback, mid-run disk checks, `pin_invariant` + `nooa_folding` compaction | Late-turn image-inspection budget cap on `data-hall-mep-routing` so `solution.py` is synthesized & smoke-checked before turn 85 |
| `pdf_dxf_parse_miss` | `19.91%` (`84`) | `23.35%` (`46`) | Turn-0 13-package / 3-tool probe, `pymupdf`->`pypdf`->`pdfinfo`/`pdftotext` fallback, `xlsx_utils.py` stdlib fallback | Roof `H19` wind-uplift zone derivation & `S06` snow/risk-category text extraction precision |
| `stub_deliverable` | `3.79%` (`16`) | `5.08%` (`10`) | `check_ifc` empty-geometry gate, `check_xlsx_bytes` register gate, Wave 1B `NaN`/`Inf` fail-closed guards across all 29 verifiers | Close remaining `9/28` `roof-deck-design` families (`H01,H08,H11,H12,H15,H19,H21,S06,S07`) and optimize `cost < 167,227.56` |
| `context_cliff_32k` | `0.47%` (`2`) | `0.51%` (`1`) | `CrystalWaterfall` + `nooa_folding.py` (`serve.py` Gate 2 `in=126k->30k` compaction observed cleanly at turn 80) | Preserve exact `ifcopenshell` v0.8 API quickref across compaction boundaries |

---

## 2. Ranked `G=0 -> G=1` Failure-Mode & Remediation Table (`v2.8` Landed + `v2.9` Targets)

| Rank | Failure Mode & Observed Evidence | Affected Tasks / Grading | Exact Harness Touchpoints | Status (`v2.8` Wave 1B) & Next Action | Verification Test |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **P0** | **`ERR_CONNECTIVITY` / Zero-Length Geometry & Unverified Turn-100 `edit_file`:** `v2.5` `data-hall-mep-routing` had `routed_mm=0.0`; Gate 2 hit `assign_system(..., relating_system=...)` `TypeError` on turn-100 `edit_file`. | `data-hall-mep-routing`, `data-hall-mep-routing-offset`, `data-center-site-model` (`checks`) | `serve.py` (`_ifc_snapshot_block_reason`, `_smoke_check_dirty_py`), `harness/deliverables.py`, `verifier_data_hall_mep_routing*.py`, `verifier_data_center_site_model.py` | **Landed (Race 1/2 + Wave 1B):** Non-zero segment length & consumer connectivity gates + non-finite guards. **Next (`v2.9`):** Force `_smoke_check_dirty_py` on turn `MAX_TURNS` + add `assign_system(..., system=...)` signature hint. | `test_verifier_data_hall_mep_routing*.py`, `test_v28_g1_hillclimb.py`, `test_ple080_presubmission_guard.py` |
| **P0** | **`DesignBasis` / Multi-Scenario Parameter Mismatch & `cost=Infinity`:** `v2.5`/`Gate 1` `roof-deck-design` had `cost=inf`; Gate 2 fixed `cost` (`218,215.60`) and lifted `mean_p` to `0.6786`, leaving `9/28` families (`H01,H08,H11,H12,H15,H19,H21,S06,S07`). | `wind-diaphragm-shear`, `seismic-diaphragm-shear`, `roof-deck-design` (`checks`) | `serve.py`, `harness/deliverables.py`, `verifier_{wind,seismic}_diaphragm_shear.py`, `verifier_roof_deck_design.py` | **Landed (RC-A..E + `bcb4a30` + Wave 1B):** Finite-cost & non-finite JSON/scalar rejection, scenario coverage, basis cross-checks. **Next (`v2.9`):** Uplift zone (`H19`) & governing scenario (`S07`) self-check hints. | `test_verifier_{wind,seismic}_diaphragm_shear.py`, `test_verifier_roof_deck_design.py`, `test_wind_rc_fixes_v28.py` |
| **P0** | **Empty / Sparse Constraint Registers (`register_recall=0.0`):** `v2.5` `wind-diaphragm-shear` had `rows_filed=0`; Gate 2 `roof-deck-design` jumped to `register_filed=76`, `recall_hard=0.8148`, `prec=0.9737`. | All `submission.zip` multi-artifact tasks | `harness/deliverables.py`, `harness/verifier.py`, `serve.py` | **Landed (`7f469f5` + Wave 1B):** Register completeness floor (`rows_filed`, precision) + dual-path zip lookup in `verifier.py`. | `test_deliverables.py`, `test_v28_g1_hillclimb.py` |
| **P1** | **Zone / Opening / DXF-PDF-Schedule Cross-Artifact Drift:** Generated DXF, PDF, and XLSX disagreed or were omitted. | `wind`, `seismic`, `roof-deck`, `frame-extension`, `data-center-site-model` | `harness/deliverables.py`, `verifier_*.py` | **Landed (Wave 1B):** Cross-artifact consistency & finite numeric parsing across structural/civil verifiers. | `test_verifier_*.py`, `test_v28_g1_hillclimb.py` |
| **P1** | **`checks-judge` Multi-Package Completeness & Unit-Conversion Traps:** Missing bid packages (`eor`), `psf` vs `ksf` / `FS<3.0` (`foundation`), `2` vs `sqrt(3)` / Al `K=21.2` / `L-N` vs `L-L` (`lv-cable-sizing`). | `eor-review-corrections`, `foundation-strategy`, `lv-cable-sizing` (`checks-judge`) | `harness/verifier.py`, `verifier_{eor_review_corrections,foundation_strategy,lv_cable_sizing}.py` | **Landed (Wave 1B):** `verifier.py` adds dual-zip lookup, `psf` scale trap, finite `bearing_fs`/`q_*`, `1-phase`/Al `K=21.2` VD checks, and fail-closed manifest parsing. | `test_v28_g1_hillclimb.py`, `test_verifier_{eor_review_corrections,foundation_strategy,lv_cable_sizing}.py` |
| **P2** | **`rubric` Non-Finite, Code-Basis, Temperature/Log-Base & Sign Traps:** `13` rubric tasks prone to `NaN`/`Inf`, `D698` vs `D1557`, `ln` vs `log10`, `°C` vs `K`, `E119` vs `ISO 834`, NEC `690.7` / `1.56x`, Manning `k`. | All `13` `rubric` tasks (`dev_set.yaml`) | `harness/domain_verifiers/verifier_*.py`, `serve.py` | **Landed (Wave 1B):** All 13 rubric verifiers hardened with `parse_constant`-based non-finite JSON rejection, finite scalar guards, and negative-control tests. | `tests/domain_verifiers/` (`501 passed`) |
| **P3** | **Dual-Path Deliverable Sync (`/filesystem/...` vs `/filesystem/filesystem/...`):** 4 tasks list dual candidate zip paths. | `eor`, `foundation`, `frame-extension`, `lv-cable-sizing` | `harness/deliverables.py`, `harness/verifier.py`, `serve.py` | **Landed (Wave 1B):** Explicit dual-candidate zip paths added in `EngineeringVerifier` (`harness/verifier.py`). | `test_v28_g1_hillclimb.py`, `test_deliverables.py` |

---

## 3. Safe-Rollback `O'` Optimization Table (`v2.8`)

### 3.1 How the Harness Enforces `G=1` Before & During `O'` Hillclimbing
1. **`verify_and_checkpoint()` (`serve.py`):** Runs `EngineeringVerifier.verify()`, `_snapshot_container_files()`, `_run_deliverable_self_check()`, and `_run_domain_verifier()`. Only when `G == 1` and `file_errors == []` does `EarlyWriteCheckpoint.persist_g1()` (`harness/verifier.py`) save `g1_checkpoint.json` + tracked workspace files. If `G == 0`, `_restore_container_g1()` immediately restores the prior `G=1` container snapshot.
2. **`ObjectiveOptimizer` (`harness/optimizer.py`):** Both `optimize_candidates()` and `optimize_parametric()` call `_step_and_guard()` on every iteration:
   - If `sc.G != 1`, `self.checkpoint.restore_g1()` immediately rolls back workspace files and logs `hard_constraint_regression_G0_rolled_back`.
   - If `G == 1` and `sc.s` / `sc.O_prime` strictly improves (`> 1e-9`), `persist_g1()` advances the checkpoint.
   - If `G == 1` without improvement, `restore_g1()` restores the best checkpoint (`no_score_improvement`).
3. **`_last_runnable_py` & `_smoke_check_dirty_py(rollback_on_fail=True)` (`serve.py`):** Protects `.py` generators (`data-hall-mep-routing*`) against late-turn syntax/runtime/empty-IFC regressions by restoring the last `check_ifc`-clean exit-0 script. *(Gap observed in Gate 2: enforce a mandatory final-turn smoke/rollback before loop exit when turn `MAX_TURNS` ends on `edit_file`.)*

### 3.2 `O'` Applicability & Safe-Rollback Criteria Across Task Types

| Task ID | `O'` Applicable? | Primary Optimization Objective ($O$) | Safe-Rollback Guardrail (`G=1` Invariant) | Optimization Risk & Guard |
| :--- | :---: | :--- | :--- | :--- |
| `data-hall-mep-routing` | **Yes** (`checks`) | Minimize total routed MEP length (`total_mm` vs `l_opt_mm=260,601.6`) | `gate_1_no_hard_clash=True`, `gate_2_connectivity.passed=True` (`>=80%` row coverage, 22 CRAH consumers), `check_ifc` valid | **High:** Routing shortening breaks clearance or disconnects CRAH endpoints. Require `_ifc_snapshot_block_reason` + connectivity check on every step. |
| `data-hall-mep-routing-offset` | **Yes** (`checks`) | Minimize total routed MEP length on offset structural grid | Zero grid-column/beam clashes, full row/consumer connectivity, `check_ifc` valid | **High:** Snapping to architectural grid causes column clashes; enforce offset-grid clearance bounds in `ParamBound`. |
| `data-center-site-model` | **Yes** (`checks`) | Site/foundation layout efficiency within grading/cut-fill/area bounds | Static bearing `FS >= 3.0` (permanent pads), setback/drainage/IFC schema validity, `check_ifc` valid | **Medium:** Reducing footing footprint violates bearing `FS >= 3.0` or settlement limits; lock `FS >= 3.0` as hard gate. |
| `heat-rejection-life-cycle-cost` | **Yes** (`checks`) | Minimize 20-yr real-dollar NPV life-cycle cost (CAPEX + energy/water OPEX) | Required cooling capacity (`kW`/`GPM`), approach temp, `N+1` redundancy, consistent real discount rate | **Medium:** Cheaper equipment increases pump/fan power NPV or drops `N+1`; verify full cash-flow equation consistency. |
| `roof-deck-design` | **Yes** (`checks`) | Minimize installed roof-deck + chord + embed + tiedown cost (`cost < 167,227.56`) | All scenarios (`S02..S10`) pass `ASD` deck/chord/embed/drift/diaphragm checks (`28/28`) + register recall/precision | **High:** Gate 2 hit `cost=218,215.60` (`19/28`); optimize gauge/fastener schedule only after closing `H01,H08,H11,H12,H15,H19,H21,S06,S07`. |
| `wind-diaphragm-shear` | **Yes** (`checks`) | Minimize installed diaphragm + chord + embed + tiedown cost (`cost < bound`) | All scenarios (`W02..W06`) pass `G1..G15`, `F1..F13`, `D1..D8` + DXF/PDF/XLSX cross-agreement | **High:** Multi-scenario coupling (`W02..W06`) + register recall floor (`>=0.6`). Snapshot full `submission.zip` before tuning. |
| `seismic-diaphragm-shear` | **Yes** (`checks`) | Minimize diaphragm/collector/shear-wall installed cost | ASCE 7-22 $F_{px}$ min/max clamp compliance, diaphragm unit shear & drift limits across all scenarios | **High:** Unclamped $F_{px}$ or wrong load-direction width breaks `G=1` instantly. |
| `foundation-strategy` | **Yes** (`checks-judge`) | Minimize foundation CAPEX/schedule across 6 building pads (spread vs aggregate piers) | Static bearing `FS >= 3.0`, total/differential settlement limits, consistent `psf`/`ksf` units | **Medium:** Switching piers -> spread footings to cut cost can violate clay/settlement gate; judge checks rationale + calcs. |
| `mv-conveyance-study` | **Yes** (`checks`) | Minimize 13.8 kV trench/duct-bank/conductor life-cycle/installed cost | Ampacity derating, 3-phase voltage drop ($\sqrt{3}$), short-circuit/thermal limits, trench separation | **Medium:** Downsizing conductor cuts cost but fails voltage drop or duct-bank mutual heating derating. |
| `data-hall-device-takeoff` | **Yes** (`checks`) | Minimize priced BOM cost / conductor waste while matching drawings | 100% device count parity, NEC 125% continuous load sizing, 3-phase voltage drop compliance | **Low-Medium:** BOM pruning breaks device-count completeness; lock BOM line-item parity before pricing optimization. |
| `lv-cable-sizing` | **Yes** (`checks-judge`) | Minimize LV feeder/branch copper & conduit cost | NEC duct-bank ampacity derating + 3-phase L-L `%VD` limit across all circuits | **Medium:** Downsizing wire gauge on long runs fails `%VD` or ampacity; evaluate all circuits in batch before committing. |
| `eor-review-corrections`, `frame-extension-method`, `division-26-specifications`, `cooling-water-flush-plan` | **Compliance-First** (`checks` / `checks-judge`) | Primarily constraint satisfaction ($p=1, G=1$); minor schedule/sequence efficiency only if `O'` defined | Complete 2-bid EOR coverage / floor shoring deflection & load capacity / NEC & Army spec compliance / BSRIA flush velocity & volume parity | **Low:** Do not perturb numeric design parameters without explicit objective; prioritize `p=1, G=1` checkpoint. |
| **13 `rubric` tasks** | **No** (`rubric`) | Pure $p, G$ compliance & engineering memo/artifact accuracy ($O'$ N/A) | `EarlyWriteCheckpoint` locks `G=1` verified calculations, units, and code-basis claims | **N/A:** No `ObjectiveOptimizer` perturbation; focus 100% on eliminating `fatal_traps` and verifying every calculation claim. |

---

## 4. Full 29-Domain-Verifier Synthesis & Wave 1B Hardening Matrix

**Verification Receipt (`fresh-verifier`, read-only across 46-file diff on `bcb4a30`):**
- **Pytest (`659 passed, 0 failed`):** `501 passed` in `tests/domain_verifiers/` (`5.93s`) + `158 passed` across 22 core split suites (`v22-28`, `v26-28`, `deliverables`, `verifier`, `exec_recovery`, `shim`).
- **Fail-Closed Empty-Dir Gate (`29/29`):** Every `harness/domain_verifiers/verifier_*.py` module returns `passed=False` with `>=1` `blocking_errors` on an empty workspace.
- **Static Hygiene:** `46/46` AST parse clean; `git diff --check` clean; `ruff --select E9,F63,F7,F82` `0` errors; `0` silent `except ...: pass` additions across all 22 modified domain verifiers.
- **Wave 1B Rollout Split:** `7` verifiers landed in `bcb4a30` (`[W1B-bcb4a30]`) + `22` verifiers hardened in the Wave 1B completion commit (`[W1B-46diff]`) = **`29/29` domain verifiers hardened**.

| # | `task_id` | Domain | Grading | Batch | Key `G=1` Gates & Wave 1B Hardening | `Stds`/`Traps` | `O'` |
| :---: | :--- | :--- | :--- | :---: | :--- | :---: | :---: |
| 1 | `backfeed-energization-reply` | Elec | `rubric` | `W1B-46diff` | `kW` vs `kVA` (PF), `V_LL` vs `V_LN` 3-ph rise, post-relay date; non-finite JSON/float & ISO calendar guards (`+579L`) | `6`/`9` | No |
| 2 | `cooling-water-flush-plan` | Mech | `checks` | `W1B-46diff` | BSRIA BG 29 flush velocity (`m/s`), `mm`->`m`, `L/s`->`m^3/s`, nitric prohibition; non-finite JSON & velocity bounds (`+137L`) | `8`/`11` | Comp |
| 3 | `data-center-site-model` | Civil | `checks` | `W1B-46diff` | Permanent pad `FS >= 3.0`, exact integral Terzaghi `phi_deg`, valid IFC; `audit_declared_site_invariants` & finite guards (`+271L`) | `11`/`10` | Yes |
| 4 | `data-hall-device-takeoff` | Elec | `checks` | `W1B-46diff` | NEC `125%` continuous sizing, 3-ph $\sqrt{3}KIL$ VD, BOM parity; `Decimal` BOM/circuit audit & non-finite JSON guards (`+387L`) | `9`/`8` | Yes |
| 5 | `data-hall-mep-routing` | Mech | `checks` | `W1B-46diff` | Zero clashes, `>=80%` row coverage, 22 CRAH connectivity, valid IFC; finite clearance/band guards (`+60L`, Race 1/2 in `55cc205`) | `8`/`10` | Yes |
| 6 | `data-hall-mep-routing-offset` | Mech | `checks` | `W1B-46diff` | Offset-grid clearance, full connectivity, valid IFC; standalone IFC routing import & `_check_ifc_entries` (`+250L`) | `11`/`10` | Yes |
| 7 | `division-26-specifications` | Elec | `checks` | `W1B-46diff` | 3-ph VD multiplier, `K=12.9` Cu vs `21.2` Al, spec completeness; `check_calc_record` & finite basis guards (`+239L`) | `10`/`8` | Comp |
| 8 | `emergency-spillway-check` | Civil | `rubric` | `W1B-46diff` | Manning `k=1.486` (US) vs `1.0` (SI), broad-crested weir coeff; `check_report_hydraulics` & non-finite JSON guards (`+253L`) | `6`/`8` | No |
| 9 | `engineers-estimate-check` | Civil | `rubric` | `W1B-46diff` | AACE estimate class accuracy range & bid-check basis; `_directory_estimate_state` & finite JSON guards (`+400L`) | `8`/`8` | No |
| 10 | `eor-review-corrections` | Struct | `checks-judge` | `W1B-46diff` | Both bid packages corrected, ASCE 7-22 LRFD combos; `check_diaphragm_unit_shear` & finite/integral guards (`+365L`) | `7`/`10` | Comp |
| 11 | `fill-compaction-acceptance` | Civil | `rubric` | `W1B-bcb4a30` | ASTM D1557 modified Proctor, dry unit weight (`gamma_d`) comparison; negative-control density/Proctor guards (`+64L`) | `10`/`10` | No |
| 12 | `fire-solve-convergence` | Mech | `rubric` | `W1B-bcb4a30` | Reject diverged FDS/CFD solve, $D^*$ HRR in `kW`; `_has_unnegated_divergence` & `_log_crosscheck` (`+51L`) | `8`/`8` | No |
| 13 | `fire-test-validation-memo` | Mech | `rubric` | `W1B-bcb4a30` | ASTM E119 vs ISO 834 curve & `250°F`/`325°F` rise limits; `_finite_number` & curve-confusion guards (`+94L`) | `7`/`8` | No |
| 14 | `footing-settlement-verification` | Civil | `rubric` | `W1B-bcb4a30` | Unfactored service loads, `log10` consolidation; `_find_settlement_register` & `_apply_settlement_register` (`+214L`) | `8`/`8` | No |
| 15 | `foundation-strategy` | Civil | `checks-judge` | `W1B-46diff` | 6 pads evaluated, static `FS >= 3.0`, settlement limits, `psf`/`ksf`; `_to_ksf`, non-finite scan & dual-zip sync (`+467L`) | `6`/`8` | Yes |
| 16 | `frame-extension-method` | Civil | `checks` | `W1B-46diff` | Residual frame capacity over occupied floor, `5wL^4/384EI` units; `_evaluate_method` & finite JSON guards (`+401L`) | `6`/`8` | Comp |
| 17 | `heat-rejection-life-cycle-cost` | Mech | `checks` | `W1B-46diff` | Real vs nominal discount rate, decimal (`0.03`) vs `%` (`3`); `_finite_number` / `_opt_finite` (`+247L`) | `8`/`10` | Yes |
| 18 | `landscape-sheet-revision` | Civil | `rubric` | `W1B-46diff` | Soil volume unit consistency, crown diameter vs radius; `_is_finite` & negative-control ratio/unit checks (`+131L`) | `6`/`9` | No |
| 19 | `les-mesh-resolution` | Mech | `rubric` | `W1B-46diff` | Ambient `T` in Kelvin (`293.15 K`), consistent `cp` & `Q` units; `_require_finite_field` & mesh bounds (`+206L`) | `7`/`13` | No |
| 20 | `lv-cable-sizing` | Elec | `checks-judge` | `W1B-46diff` | 3-ph $\sqrt{3}$ / 1-ph `2`, L-L `%VD`, NEC duct-bank derating, Al `K=21.2`; `_extract_schedule_rows` & finite guards (`+352L`) | `10`/`8` | Yes |
| 21 | `mv-conveyance-study` | Elec | `checks` | `W1B-46diff` | 3-ph $I=S/(\sqrt{3}V)$, `13.8 kV` unit consistency, `%VD`/ampacity; `_inspect_xlsx_member` & finite JSON (`+366L`) | `7`/`8` | Yes |
| 22 | `permission-to-operate-memo` | Elec | `rubric` | `W1B-46diff` | NEC 690.7 cold `Voc`, `1.25 * 1.25 = 1.56` `Isc` conductor sizing; `_inspect_json_tree` & finite guards (`+406L`) | `7`/`8` | No |
| 23 | `pre-application-capacity-response` | Elec | `rubric` | `W1B-bcb4a30` | 3-ph $\sqrt{3}$ kVA->A & $\sqrt{3}I(R\cos\phi+X\sin\phi)L$ VD; `_claims_check_results` & non-finite JSON (`+194L`) | `6`/`8` | No |
| 24 | `roof-deck-design` | Struct | `checks` | `W1B-bcb4a30` | ASD vs LRFD (`Omega` vs `phi=0.90`), `S02..S10`, `cost < bound`; `_evaluate_deck_claims` & finite bounds (`+206L`) | `6`/`8` | Yes |
| 25 | `seismic-diaphragm-shear` | Struct | `checks` | `W1B-46diff` | ASCE 7-22 $F_{px}$ clamp `[0.2 Sds I w_px, 0.4 Sds I w_px]`, depth; `_run_basis_checks` & `_register_gaps` (`+492L`) | `7`/`8` | Yes |
| 26 | `shoring-design-verification` | Civil | `rubric` | `W1B-46diff` | Multi-level braced apparent pressure vs Rankine, groundwater embedment; `_parse_finite_json` & `_strut_force` (`+586L`) | `10`/`8` | No |
| 27 | `solar-supplemental-review` | Elec | `rubric` | `W1B-46diff` | NEC 690 double `1.25x` (`1.56x`) ampacity, `Voc` cold temp coeff; `_zip_text_members` & non-finite JSON (`+372L`) | `6`/`9` | No |
| 28 | `solar-witness-test-package` | Elec | `rubric` | `W1B-46diff` | NEC 690.7 cold-temp `Voc` correction, IEEE 1547 witness scope; `_check_extended_register` & non-finite JSON (`+456L`) | `6`/`10` | No |
| 29 | `wind-diaphragm-shear` | Struct | `checks` | `W1B-bcb4a30` | Shear = wind / depth (`plf`), `1/2` per wall, `W02..W06`, DXF/PDF/XLSX parity; negative-control hardening (`+79L`) | `5`/`10` | Yes |

---

## 5. Immediate Next Hillclimb Roadmap (`v2.9` -> Gate 3)

1. **Fix `data-hall-mep-routing` Turn-100 `ERR_EXEC` (`0.0 -> G=1`):**
   - Add `ifcopenshell.api.run("system.assign_system", model, products=[elem], system=sys_obj)` (explicitly noting `system=`, not `relating_system=`) to the Turn-0 `[API-QUICKREF]` in `harness/exec_recovery.py` / `serve.py`.
   - Enforce a final-turn `_smoke_check_dirty_py(rollback_on_fail=True)` flush in `serve.py` whenever the final turn (`turn == MAX_TURNS`) issues `write_file`/`edit_file` on a deliverable `.py` generator, and add an early-synthesis budget nudge (e.g., force first runnable `solution.py` draft by turn 75).
2. **Close `roof-deck-design` Remaining `9/28` Families (`0.271429 -> G=1 + O'`):**
   - Add targeted self-check diagnostics in `verifier_roof_deck_design.py` / `serve.py` for wind-uplift zone pressure derivation (`H19`), governing scenario selection per zone (`S07`), and required narrative/register metadata (`S06`: `SCR-N` grid position, ground snow load, risk category), plus `H01,H08,H11,H12,H15,H21` coverage so `feasible_all_scenarios=True` unlocks $0.6\,G\,O'$ (currently `objective_raw=0.766` gated to `0.0` by `G=0`).
3. **Gate 3 Full-Dev-Set Staging (`29` Tasks, `google-cloud/gemini-4-hydrogen`):**
   - Re-verify `roof-deck-design` + `data-hall-mep-routing` + `wind-diaphragm-shear` after the two `v2.9` fixes above, then scale via `eval/run.py` across `dev_set.yaml` (`29` tasks) and `kit check --cancel-test` prior to Stage 1 writeup lock (`docs/KAGGLE_STAGE1_WRITEUP.md`).
