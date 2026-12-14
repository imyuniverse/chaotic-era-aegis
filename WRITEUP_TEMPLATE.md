# AEGIS: Transactional Gate-Locked, Vision-Enabled Synthesis for Physical-Engineering's Last Exam

**Team:** Chaotic Era  
**Repository:** `https://github.com/<YOUR_ORG>/chaotic-era-aegis`  
**Commit SHA:** `<FILL_40_CHAR_GIT_REV_PARSE_HEAD>`  
**Submitted Model (`submission.yaml`):** `google-cloud/gemini-4-neon`  
**Cross-Model Paired Dev Runs:** `[FILL AFTER DEV RUNS: e.g., google-cloud/claude-opus-5-5, google-cloud/gemini-3.8-flash]`  
**License:** Apache-2.0 (Code) / CC BY 4.0 (Writeup)

> **Pre-Submission Checklist for Team Chaotic Era (keep final Kaggle Writeup outside the frozen git tree so `artifacts/manifest.json` provenance digest stays 100% unchanged!):**  
> 1. Freeze code in `chaotic-era-aegis`, then run `eval/run.py` on the 29 public dev tasks to export `artifacts/`.  
> 2. Run paired cross-model and ablation experiments with `--no-export` (fixed dataset revision & judge).  
> 3. Run `tools/analyze_runs.py` and `tools/generate_figures.py` into an external report folder (e.g. `../writeup_assets/`) and replace every `[FILL: ...]` below with exact measured numbers, remove this block, and verify `wc -w < 2000`.

---

## 1. Motivation & Transactional Architecture

Physical-Engineering's Last Exam (PLE) evaluates multi-hour deliverables across ~60-file project workspaces containing drawing revisions, IFC/DXF models, spreadsheets, specifications, and local MCP applications. On programmatic constraint-plus-objective tasks (`docs/rules.md`), each item obeys:

$$s = 0.4\,p + 0.6\,G\,O'$$

Breaking even one hard safety or feasibility constraint ($G = 0$) caps that item at `0.40`, whereas satisfying constraints conservatively without optimizing the objective ($O' \approx 0$) forfeits up to `0.60`. Meanwhile, `rubric` and `checks-judge` tasks require governing-revision fidelity, complete calculations, valid Office/PDF/IFC deliverables, and verified MCP application updates.

We built **AEGIS v3.0 (Autonomous Engineering Gate-Enforced Synthesis)**—an Apache-2.0 Python harness (`serve.py` + `aegis/`) where document authority, hard gates, out-of-place candidate isolation, deliverable integrity, and phase budgets are enforced **at runtime**, not merely requested in prompts (**Figure 1**):

1. **Bounded Container Reconnaissance & Digest-Bound Engineering Ledger (`recon.py`, `ledger.py`):** A `<55 KB` read-only probe maps files, flags revision/addendum/RFI candidates, and detects installed engineering packages. Probe truncation or declared MCP servers fail-safe into the full pipeline rather than trivial fast-track mode. The Engineering Ledger persists in `/tmp/.aegis_state/ledger.json` (zero deliverable pollution) and cryptographically binds `PASS` gate statuses to deliverable SHA-256 digests—any subsequent file edit automatically demotes stale `PASS -> STALE`.
2. **Budgeted Drawing & Deliverable Vision (`vision.py`):** `inspect_visual(path, page, dpi, crop)` enforces a 16-megapixel rasterization ceiling before rendering oversized sheets, supports normalized `[x0,y0,x1,y1]` crops, detects encrypted PDFs and magic-byte MIMEs, caps active history to `<= 4` image blocks, and falls back to layout text extraction when renderers are absent.
3. **Transactional Four-Phase State Machine (`orchestrator.py`, `staging.py`, `verifier_checks.py`):**
   - **Phase 1 — Read-Only Recon & Contract:** Strictly read-only tools (`read_file` with line windows, `list_dir`, `search_files`, pure AST `calc_expression`, `inspect_visual`, default-deny read-only MCP) populate `authority_docs`, `hard_gates`, `objectives`, `deliverables`, and `mcp_actions`.
   - **Phase 2 — Baseline Synthesis (`BASELINE_VERIFIED`):** Atomic file replacement prevents partial writes; idempotent MCP receipts prevent duplicate side-effects. Runtime runs a fail-closed 4-state verifier (`PASS / FAIL / UNKNOWN / NOT_APPLICABLE`) inspecting nested ZIP members, XLSX `#REF!`/uncached formulas, DOCX tables/headers, PDF structure, IFC entities, Python AST, and `verify_gates.py`, snapshotting `BASELINE_VERIFIED` (with automatic remediation if incomplete).
   - **Phase 3 — Out-of-Place Gate-Locked Optimization (`CANDIDATE_STAGED -> PUBLISHED`):** Unlocks *only* in Python runtime when `has_verified_baseline`, `all_hard_gates_pass()`, and verified quantitative objectives ($O'$) all hold. Candidate edits occur inside an isolated staging overlay so mid-phase `cancel` or terminal `HTTP 400` leaves live deliverables untouched; publishes atomically iff `verify_gates.py` confirms `G == PASS` and strict directional objective improvement.
   - **Phase 4 — Fail-Closed Pre-Flight & Fresh-Context QA Review (`PUBLISHED`):** Deterministic `FAIL`/`UNKNOWN` vetoes `PASS`, and empty reviewer replies never count as `PASS`. A fresh-context read-only QA Reviewer uses `calc_expression` for zero-side-effect numerical checks, driving up to 2 isolated candidate-overlay fix rounds verified before atomic publication.
4. **Monotonic Deadlines, Atomic Turn Compaction & Fair-Play Privacy (`llm_client.py`, `privacy.py`):** Monotonic per-phase deadlines cap every RPC and limit phase wrap-ups to `<= 45s`. Tier-3 compaction cuts strictly on indivisible `[assistant, tool_results, visual_frame]` logical turns, normalizes adjacent `user` turns, and pins the Ledger verbatim. Logs emit structured metadata only—zero task prompts, file prose, or raw arguments.

*(Insert Figure 1: `fig1_aegis_architecture.png`)*

---

## 2. Insight, Failure Analysis & Controlled Ablations

### Paired Dev-Set Failure Taxonomy

Across paired runs on `[FILL: N=29]` public dev tasks (dataset revision `[FILL: sha]`, judge `[FILL: claude-opus-5-5-judge]`), we traced four primary failure mechanisms (**Figure 3**):

1. **Superseded-Revision Capture:** `[FILL: Task ID, governing vs superseded file names, exact numeric parameter discrepancy, and paired score delta.]`
2. **Drawing Layout Blindness:** `[FILL: Task ID, specific schedule/callout missed by text extraction vs recovered via inspect_visual crop, and score delta.]`
3. **Hard-Gate / Deliverable Integrity Regressions:** `[FILL: Task ID where uncached XLSX formulas, nested ZIP path errors, or aggressive optimization triggered G=0 or deterministic FAIL, and how transactional rollback / 4-state veto preserved the verified score.]`
4. **MCP Side-Effect Omission or Duplication:** `[FILL: Task ID, MCP receipt + read-back confirmation behavior, and rubric impact.]`

### Controlled Ablation Study

*(Note: Document whether each row ran on the diagnostic subset `N_diag` or full `N=29`, and note that disabling Phase 3 or Phase 4 reallocates remaining phase time within the fixed 360-minute task cap.)*

| Policy Variant | Tasks (`Meas/Tot`) | Overall | Structural | Civil | Electrical | Mechanical | Mean Est. Cost | Mean Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Single-Loop Baseline | `[FILL]` | `[FILL]%` | `[FILL]%` | `[FILL]%` | `[FILL]%` | `[FILL]%` | `$[FILL]` | `[FILL]m` |
| AEGIS w/o QA Audit (`AEGIS_ENABLE_PE_AUDIT=false`) | `[FILL]` | `[FILL]%` | `[FILL]%` | `[FILL]%` | `[FILL]%` | `[FILL]%` | `$[FILL]` | `[FILL]m` |
| AEGIS w/o Vision (`AEGIS_ENABLE_VISION=false`) | `[FILL]` | `[FILL]%` | `[FILL]%` | `[FILL]%` | `[FILL]%` | `[FILL]%` | `$[FILL]` | `[FILL]m` |
| AEGIS w/o Optimizer (`AEGIS_ENABLE_OPTIMIZER=false`) | `[FILL]` | `[FILL]%` | `[FILL]%` | `[FILL]%` | `[FILL]%` | `[FILL]%` | `$[FILL]` | `[FILL]m` |
| **AEGIS v2.0 Full** | **`[FILL]`** | **`[FILL]%`** | **`[FILL]%`** | **`[FILL]%`** | **`[FILL]%`** | **`[FILL]%`** | **`$[FILL]`** | **`[FILL]m`** |

### Documented Dead-Ends & Red-Team Catches

- **Prompt-Only Rollback & False-Pass Verifiers:** In v1, asking the LLM to back up deliverables and treating empty reviewer outputs or `all([])` pre-flights as `PASS` allowed broken candidates to overwrite good baselines. Moving checkpointing, 4-state vetoes, and rollback into Python runtime (`staging.py`) closed this failure path.
- **Turn-Splitting Compaction:** Cutting message history at raw indices severed `inspect_visual` `user` frames from their tool calls and created adjacent `user, user` messages. Grouping indivisible logical turns (`group_logical_turns`) and normalizing outbound roles eliminated mid-run 400s.
- **Unbounded Phase Wrap-Ups:** Misusing `time_share(left, 30)` initially allowed a phase wrap-up call to consume downstream phase time; monotonic per-phase deadlines (`<= 45s` wrap-up cap) fixed phase starvation.

*(Insert Figure 3: `fig3_dev_breakdown.png`)*

---

## 3. Engineering Trajectory Walkthrough vs. Professional Workflow

We compare AEGIS v2.0's logged trajectory on **`[FILL: task_id]`** (score: **`[FILL]`**, runtime: **`[FILL]m`**) against an engineering design-and-check workflow:

| Engineering Stage | Standard Engineering Practice | AEGIS v2.0 Logged Trajectory | Verification & Remaining Gap |
|---|---|---|---|
| **1. Authority & Scope** | Establishes governing code, latest drawing rev, and addenda. | Recon flagged `[FILL]` rev-hinted files; Phase 1 read-only triage marked `[FILL]` governing over `[FILL]`. | `[FILL: Verified clause & unit basis]` |
| **2. Baseline Synthesis** | Produces unit-consistent calculations and code-compliant baseline. | Phase 2 ran unit-checked scripts, passed `verify_gates.py` + 4-state OOXML/ZIP check, locked `BASELINE_VERIFIED` (`sha=[FILL]`). | `[FILL: Key baseline metrics & gate margins]` |
| **3. Constrained Opt** | Iterates sizing/routing to reduce cost while holding safety factors. | Phase 3 staged candidate improving `[FILL]` from `[FILL]` to `[FILL]`; runtime re-verified `G=PASS` and promoted `CANDIDATE_VERIFIED`. | `[FILL: Objective improvement or auto-rollback event]` |
| **4. Independent QA/QC** | Blind checker recomputes governing loads and audits deliverables. | Fresh-context read-only QA Reviewer used `calc_expression` & RO-MCP, caught `[FILL]` in Round 1 -> fixed in isolated overlay & published `PUBLISHED`. | `[FILL: Honest note on any remaining approximation]` |

---

## 4. Cross-Model Generalizability

AEGIS switches across all 11 `google-cloud/<id>` models solely via `model_api` in `submission.yaml`. `ModelProfile` (`config.py`) configures per-family context windows, preferred token-limit fields (`max_tokens` on Claude vs `max_completion_tokens`), valid reasoning efforts (`high` on Gemini 4 vs `max` on Claude/GLM), thought-signature / signed `thinking_blocks` preservation, and dynamic `inspect_visual` schema removal if an endpoint rejects images.

| Model (`model_api`) | Paired Tasks (`Meas/Tot`) | Overall | Structural | Civil | Electrical | Mechanical | Mean Est. Cost | Cache Hit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `google-cloud/gemini-4-neon` | `[FILL]` | `[FILL]%` | `[FILL]%` | `[FILL]%` | `[FILL]%` | `[FILL]%` | `$[FILL]` | `[FILL]%` |
| `google-cloud/claude-opus-5-5` | `[FILL]` | `[FILL]%` | `[FILL]%` | `[FILL]%` | `[FILL]%` | `[FILL]%` | `$[FILL]` | `[FILL]%` |
| `google-cloud/gemini-3.8-flash` | `[FILL]` | `[FILL]%` | `[FILL]%` | `[FILL]%` | `[FILL]%` | `[FILL]%` | `$[FILL]` | `[FILL]%` |

`[FILL: 2–3 sentences discussing paired score correlation and model-family trade-offs.]`

---

## 5. Efficiency, Cost Accounting & Reproducibility

*(Costs are estimated in USD from reported `usage` tokens using versioned profile unit rates in `aegis/config.py`; metering coverage `cost_metered_tasks / n_tasks` and retries are reported explicitly by `tools/analyze_runs.py`.)*

AEGIS optimizes the score-cost-time frontier (**Figure 2**) via: (1) line-windowed `read_file` and `>16 KB` disk spillover, (2) 16 MP pixel clamping and `<= 4`-image active history, (3) 6-way concurrent read batches under the Session's global 8-slot gate, and (4) skipping Phase 3 when no quantitative objective $O'$ applies.

*(Insert Figure 2: `fig2_score_vs_cost.png`)*

**Reproducibility:** Released under **Apache-2.0** with pinned dependencies, full P0/P1 protocol & container regression suite (`pytest tests/test_aegis_suite.py`), unmodified `eval/run.py` exported `artifacts/manifest.json` matching the frozen git tree digest, and passing `uv run python -m kit check` (`ready to submit`).
