# PLE #080 Wave 4.2 Local Baseline & Medal-Tier Iteration Roadmap

**Date:** 2026-12-08 (UTC `2026-12-09T04:05Z`)  
**Repository:** `whitemagic-ple-harness` (`feat/ple-v28-g1-hillclimb` @ `7f469f5`)  
**Submission Target:** `google-cloud/gemini-4-hydrogen` (Jan 5 deadline)  
**Local Smoke Budget:** `$0.00 CU` (rootless Podman 4.9.3 + Harbor 0.20.0 + `grok-4.7-low` via `/tmp/grok_openai_shim.py`)

---

## 1. Infrastructure Verification (`kit check` & Podman/Harbor Compatibility)

### 1.1 Podman Rootless Compatibility Findings & Zero-Patch Shim
Running `google-research-ple` (`kit` + `eval/run.py` + `harbor 0.20.0`) against rootless `podman.socket` (`/run/user/1000/podman/podman.sock`, `docker.service` inactive) surfaced four concrete infra blockers, all resolved cleanly without modifying `google-research-ple`:
1. **`docker-container` Buildx driver:** `~/.docker/buildx/current` defaulted to a `docker-container` builder (`buildx_buildkit_default`) holding a stale proxy (`127.0.0.1:34391`) and refusing to load images into Podman's local store. Setting `DOCKER_BUILDKIT=0` restores classic Podman builds (`builder_image` + `bundle 122 MiB` built in `47s`).
2. **Podman `--tmpfs` `uid=1000,gid=1000` rejection:** `kit/stack.py:950` passes `--tmpfs /home/harness:rw,exec,nosuid,size=1g,uid=1000,gid=1000`, which Podman 4.9.3 rejects (`unknown mount option "uid=1000"`). Rewriting `uid=/gid=` to `mode=1777` in a PATH-prepended wrapper (`/tmp/podman-docker-shim/docker`) allows `serve` to start cleanly.
3. **Harbor separate-verifier image resolution:** `eval/run.py:1235` forces `DOCKER_BUILDKIT=1` when building `plebench-task-*`, and Docker Compose v5.8.1 defaults to `COMPOSE_BAKE=true`, preventing Harbor's verifier `docker compose build` from resolving `FROM plebench-task-data-hall-mep-routing:c80baa65a00c2877afdc` locally. Forcing `DOCKER_BUILDKIT=0` + `COMPOSE_BAKE=false` inside `/tmp/podman-docker-shim/docker` resolved local `FROM` builds in `0.4s` and cleared the `RuntimeError` in Harbor's verifier.
4. **Host proxy isolation:** Unsetting `http_proxy`/`https_proxy`/`HTTP_PROXY`/`HTTPS_PROXY` for Podman/Kit invocations avoids stale `127.0.0.1` proxy refusals during image pulls and local `host.docker.internal:4010` egress routing.

### 1.2 `kit check --cancel-test` Results (Staged `/tmp/ple-local-entry`)
Executed against `openai-compatible/grok-4.7-low` (`http://localhost:4010/v1`, `MAX_TURNS=6`):
- `[PASS] submission.yaml`: `whitemagic-ple-harness: openai-compatible/grok-4.7-low, egress llm.example.org:443`
- `[PASS] build`: `bundle 122 MiB, built in 47 s; image plebench-serve:29bcc9291defcd64`
- `[PASS] model`: `grok-4.7-low (openai-compatible) answered in 9.0 s through the egress proxy`
- `[PASS] listen`: `websocket accepted 4 s after start`
- `[PASS] smoke`: `hello.txt written, done in 32 s with 4 request(s), 19351 in / 550 out tokens; final message 'done'`
- `[PASS] mcp`: `mcp.txt written, done in 33 s with 8 request(s), 18580 in / 315 out tokens; final message 'done'`
- `[PASS] cancel`: `done within 10 s of the cancel`

---

## 2. Live Harbor/Podman Smoke Benchmark (`wave4-ple-v28-smoke-01`)

- **Command:** `eval/run.py /tmp/ple-local-entry --tasks data-hall-mep-routing --tasks-dir ~/.cache/plebench/tasks/9ca4de831267dd81750f958c6c6c58df6407104b/tasks --model-base-url http://localhost:4010/v1 --env-file /tmp/ple-local.env --trials 1 --attempts 1 --no-export --out runs/wave4-ple-v28-smoke-01`
- **Cached Tasks Verified Locally:** `data-hall-mep-routing`, `wind-diaphragm-shear`, `roof-deck-design` (from `9ca4de831267dd81750f958c6c6c58df6407104b`).

| Metric | Observed Value | Notes |
| :--- | :--- | :--- |
| `status` / `measured` | `ok` / `true` | Full Harbor trial + deterministic verifier completed |
| `score` / `reward` | `0.000` / `0.0` | `valid=0.0`, `exec_status="ERR_NO_SUBMISSION"` |
| Wall Time (`seconds`) | `234 s` | `23` serve requests (`170 s` model loop across `6/6` turns) |
| Tokens (`in` / `cache` / `out`) | `75,358` / `129,920` (`63.3%` read) / `7,417` | `$0.00 CU` via `grok-4.7-low` |
| Turn-0 Manifest Probe | `ifcopenshell==0.8.4.post1, numpy==1.26.4, shapely==2.2.0` | `PIL` absent in container; `receipt_sha256=7f17c351...` |

### Failure & Latency Diagnostics
1. **Vision-Stripping in Ephemeral Shim:** `data-hall-mep-routing` inputs are 7 PNG sheets (`A-101.png`..`F-101.png`), and `/tmp/grok_openai_shim.py` drops `image_url` parts when forwarding prompts to text-only `cursor-agent`. Consequently `grok-4.7-low` spent turns 2–6 repeatedly calling `view_image` without inspecting drawings or replacing `output/solution.py`.
2. **Turn Budget (`MAX_TURNS=6`):** Six turns is sufficient for `kit check` (`smoke`/`mcp`) but insufficient for full IFC routing synthesis when visual inspection is involved.
3. **Anti-Hallucination & Guardrail Fidelity:** `whitemagic-ple-harness` accurately reported in `final_message.md` that `output/solution.py` remained unmodified and no `G=1` checkpoint passed—zero fabricated deliverables or metrics.

---

## 3. Historical Reference Baseline (`gemma4:26b`, `v2.1`–`v2.5`)

From `docs/PLE_V28_HILLCLIMB_PLAN.md` (`google-research-ple/runs/colab-gemma4-*`, 3-check subset):
- `v2.1`: `0.000000` (`ERR_NO_SUBMISSION` on Wind/Roof; `ERR_CONNECTIVITY` on MEP; `76.62%` cache)
- `v2.2`: `0.000000` (`ERR_EXEC` `IfcFace` on MEP; stub Roof; `77.98%` cache)
- `v2.3`: `0.009524` (`roof-deck-design=0.028571`, `mean_p=0.0714`, 9 register rows; `78.64%` cache)
- `v2.5`: `0.014286` (`0 ERR_EXEC`, `0 ERR_NO_SUBMISSION`; `roof-deck-design=0.042857`; `wind-diaphragm-shear=0.0`; `data-hall-mep-routing=0.0` `valid=1.0`, `routed_mm=0.0`)

---

## 4. Gate 1 Verification (`MAX_TURNS=16`, `grok-4.7-low`, `scripts/grok_openai_shim.py`)

**Date:** 2026-12-09 (UTC `2026-12-09T19:05Z` – `19:10Z`)  
**Staged Entry:** `/tmp/ple-local-entry` (`scripts/prep_local_entry.py --model grok-4.7-low --max-turns 16`)  
**Shim Fix:** Versioned [`scripts/grok_openai_shim.py`](../scripts/grok_openai_shim.py) + [`tests/test_grok_openai_shim.py`](../tests/test_grok_openai_shim.py): preserves `image_url` / `input_image` multimodal content parts by decoding base64 attachments into `<workspace>/_shim_images/` and emitting explicit `[image_url path=...]` inspection markers, retains `system` + initial `user` task prompt across `>14`-message turns, clarifies remote container tool-bridge semantics (`--mode ask` never blocks JSON `tool_calls`), and retries transient `cursor-agent` disconnects.

### 4.1 Harbor Gate 1 Runs (`$0.00 CU`, Rootless Podman Shim)

| Run / Task | `score` | `status` | Wall Time | Turns | Tokens (`in` / `cache` / `out`) | Submission & Verifier Diagnostics |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `wave4-ple-v28-g1-wind-roof` / `wind-diaphragm-shear` | `0.000` | `ok` | `1347 s` | `16/16` | `321,391` / `368,256` / `60,686` | `parse_ok=True`, `parse_errors=[]`; full `submission.zip` (`33,488 B`) with `lateral_schedule.xlsx` + `constraint_register.xlsx` (`rows_filed=14`, `matched=['R014','R015','R016','R050']`, `recall_hard=0.0909`, `precision=0.2857` vs `v2.5` `rows_filed=0`); `mean_p=0.0`, `feasible_all_scenarios=False`. |
| `wave4-ple-v28-g1-wind-roof` / `roof-deck-design` | **`0.057143`** | `ok` | `596 s` | `16/16` | `277,268` / `413,568` / `27,771` | **`+33%` vs `v2.5` (`0.042857`, 100 turns):** `parse_ok=True`, `parse_errors=[]`, `mean_p=0.142857`, `combined_score=0.008163`, `register_filed=7`, `register_wrong=0`, `register_precision=1.0` (`cost=inf`, `feasible_all_scenarios=False`); `submission.zip` (`~19 KB`, XLSX + DXF + register). |
| `wave4-ple-v28-g1-mep` / `data-hall-mep-routing` | `0.000` | `ok` | `214 s` | `2/16` | `24,640` / `29,312` / `1,568` | Pre-prompt-hardening run: `tools=[]` on turns 1–2 (`cursor-agent --mode ask` refused container writes), then transient `cursor-agent rc=1` (`Connection lost` to `agentn.global.api5.cursor.sh`); `ERR_NO_SUBMISSION`. Hardened prompt + 2x retry landed in `scripts/grok_openai_shim.py`. |

**2-Task Gate 1 Mean (`wind-diaphragm-shear` + `roof-deck-design`):** **`0.028571`** (`0.029`), `100%` `parse_ok=True` with zero `ERR_NO_SUBMISSION` on both structural tasks at `MAX_TURNS=16`.

---

## 5. Medal-Tier Iteration Roadmap (Toward Jan 5 Submission)

1. **Gate 1 — Text-First & Vision-Capable Local 3-Check Gate (`$0.00 CU`):**
   - Run `wind-diaphragm-shear` and `roof-deck-design` (PDF/CSV/XLSX-heavy tasks) at `MAX_TURNS=16` via `grok-4.7-low` + `/tmp/podman-docker-shim` to measure `v2.8` (`7f469f5`) `G=0 -> G=1` lift on `DesignBasis` pinning, finite-cost validation, and register completeness.
   - For PNG-heavy tasks (`data-hall-mep-routing*`), test with a vision-capable local endpoint (`gemma4:26b` / `E4B`) or `google-cloud/gemini-4-hydrogen` via `MODEL_PROXY_URL` (`eval/run.py` native multimodal path) rather than a text-only CLI shim.
2. **Gate 2 — P0/P1 `G=0 -> G=1` Sweep (`v2.8` Targets):**
   - Enforce `routed_length.total_mm > 0` + 22 CRAH consumer reachability before locking `_last_runnable_py` (`data-hall-mep-routing*`).
   - Enforce finite scalar bounds (`installed_cost < inf`), scenario matrix completeness (`W02..W06`, `S02..S10`), DXF/PDF/XLSX cross-agreement, and `rows_filed >= min_rows` in `verify_and_checkpoint()`.
3. **Gate 3 — Full 29-Task Hydrogen Staging & Safe-Rollback $O'$ Hillclimb (RED_LANE Gate before paid/sponsored runs):**
   - Run `scripts/run_v27_benchmark.py` / `eval/run.py` on `google-cloud/gemini-4-hydrogen` (`MODEL_PROXY_URL`) across all 29 tasks (`dev_set.yaml`), verifying `EarlyWriteCheckpoint` + `ObjectiveOptimizer` rollback preserves `G=1` while lifting $O'$.
   - Lock `artifacts/` (`kit artifacts` + `eval/run.py --artifacts`) and `kit check --cancel-test` on the official `submission.yaml` commit before finalizing Stage 1 submission (`<=2,000` words).
