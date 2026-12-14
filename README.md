# AEGIS v3.0 — Out-of-Place Transactional Engineering Agent Harness

**Team Chaotic Era** | Kaggle Competition: *Google — Agent Harness on Physical-Engineering's Last Exam (PLE)*  
**License:** Apache-2.0

![AEGIS Cover](figures/cover_chaotic_era_aegis.png)

**Development status** · The Stage 2 target is Gemini 4 Argon. Our local evaluation profile uses Qwen3 8B through Ollama. The public Dev measurements and official export are pending. The synthetic capture tests exercise publication integrity and do not measure engineering accuracy.

## Overview

**AEGIS v3.0 (Autonomous Engineering Gate-Enforced Synthesis)** is an open-source, model-agnostic autonomous agent harness engineered for long-horizon physical engineering projects across **Structural, Civil, Electrical, and Mechanical Engineering** on [Physical-Engineering's Last Exam (PLE)](https://arxiv.org/abs/2610.30537).

On programmatic constraint-plus-objective tasks (`docs/rules.md`), PLE scores each deliverable item under a discontinuous hard-gate law:

$$s = 0.4\,p + 0.6\,G\,O'$$

where breaking any hard safety or feasibility constraint ($G = 0$) caps the item at `0.40`, while unoptimized compliant baselines ($O' \approx 0$) leave up to `0.60` unrealized.

## Architecture & Runtime Guarantees

![AEGIS Architecture](figures/fig1_aegis_architecture.png)

1. **Bounded Container Recon & Digest-Bound Engineering Ledger (`aegis/recon.py`, `aegis/ledger.py`)**
   - A `<55 KB` read-only container probe inventories project files, flags revision/addendum/RFI candidates, detects installed engineering libraries, and fails safe into full engineering verification whenever output truncates or MCP servers are declared.
   - Persistent ledger in `/tmp/.aegis_state/ledger.json` (zero deliverable pollution) binds `PASS` hard-gate statuses to deliverable SHA-256 digests—any subsequent file edit automatically invalidates stale `PASS -> STALE`.

2. **Transactional Four-Phase State Machine & Out-of-Place Candidate Staging (`aegis/orchestrator.py`, `aegis/staging.py`, `aegis/verifier_checks.py`)**
   - **Phase 1 (Read-Only Recon & Contract):** Enforces read-only isolation (`read_file` with line ranges, `list_dir`, `search_files`, pure AST `calc_expression`, `inspect_visual`, default-deny read-only MCP) to extract governing revisions, hard gates ($G$), objectives ($O'$), deliverable contracts, and MCP actions.
   - **Phase 2 (Baseline Synthesis -> `BASELINE_VERIFIED`):** Atomic file replacement prevents half-written deliverables; idempotent MCP receipts prevent duplicate emails/tickets. A fail-closed 4-state verifier (`PASS / FAIL / UNKNOWN / NOT_APPLICABLE`) inspects nested ZIP members, XLSX `#REF!`/uncached formulas, DOCX tables/headers, PDF structure, IFC entities, Python AST, and `verify_gates.py`, snapshotting `BASELINE_VERIFIED`.
   - **Phase 3 (Out-of-Place Gate-Locked Optimization -> `PUBLISHED`):** Unlocks *only* in Python runtime when `BASELINE_VERIFIED`, `all_hard_gates_pass()`, and verified quantitative objectives ($O'$) all hold. Edits occur strictly inside an isolated candidate overlay (`/tmp/.aegis_state/candidates/...`) so a cancellation before publication preserves the verified baseline. A single verified replacement can be published after strict directional improvement. If the acknowledgement is lost, the summary covers either verified version and further writes stop.
   - **Phase 4 (Fail-Closed Pre-Flight & Read-Only QA Audit -> `PUBLISHED`):** Deterministic `FAIL`/`UNKNOWN` vetoes `PASS`; empty reviewer replies never count as `PASS`. A fresh-context read-only QA Reviewer uses `calc_expression` for zero-side-effect numerical recomputations, driving up to 2 isolated candidate-overlay fix rounds verified before atomic publication.

3. **Pixel-Budgeted Drawing Vision (`aegis/vision.py`)**
   - `inspect_visual(path, page, dpi, crop)` clamps rasterization to `<= 16 MP` before rendering oversized sheets, supports normalized crops, detects encrypted PDFs and magic-byte MIMEs, caps active history to `<= 4` images, cleans up scratch files immediately, and falls back to layout text extraction when renderers are absent.

4. **Monotonic Deadlines, Atomic Turn Compaction, 11-Model Adapter & Fair-Play Privacy (`aegis/llm_client.py`, `aegis/config.py`, `aegis/privacy.py`)**
   - Monotonic per-phase deadlines cap every RPC and bound wrap-ups to `<= 45s`; `cancel` freezes the last verified summary and attempts to send `done` with a three-second deadline.
   - Tier-3 compaction cuts strictly on indivisible `[assistant, tool_results, visual_frame]` logical turns, merges adjacent `user` turns, caps summary calls (`tools=[]`), and pins the Engineering Ledger verbatim.
   - Includes request profiles for all 11 `google-cloud/<id>` models with finite 400-remedy fingerprint diffing and dynamic vision tool removal.
   - Fair-Play metadata-only logging emits zero raw task prompts, file contents, or tool arguments.

## Quick Verification

```bash
# 1. Run full unit, P0/P1 regression & WebSocket v1 protocol test suite
uv run --python 3.12 --with openai==2.15.0 --with websockets==15.0.1 \
  --with pytest --with pytest-asyncio --with pyyaml --with matplotlib --with numpy \
  pytest -v tests/test_aegis_suite.py

# 2. Validate submission.yaml against official google-research/ple kit
cd ../chaotic-era-ple/ple
uv run python -m kit validate ../../chaotic-era-aegis
```

See [`SUBMISSION_GUIDE.md`](SUBMISSION_GUIDE.md) for running `kit check`, diagnostic & full 29-task dev evaluation, provenance-safe figure generation, and Kaggle submission.
