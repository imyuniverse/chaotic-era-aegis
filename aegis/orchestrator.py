# Copyright 2026 Team Chaotic Era
# Licensed under the Apache License, Version 2.0.

"""AEGIS engineering pipeline with verified checkpoints and isolated edits."""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
import time
from typing import Any

import openai
import taskbridge

from .config import HarnessConfig
from .ledger import EngineeringLedger
from .llm_client import (
    CutOff,
    LLMClient,
    OutOfTime,
    StreamCut,
    TelemetryStats,
    parse_arguments,
    visible,
)
from .privacy import safe_event
from .prompts import (
    COMPACT_SUMMARY_PROMPT,
    DIRECT_SYSTEM,
    OPTIMIZER_SYSTEM,
    QA_REVIEWER_SYSTEM,
    RECON_SYSTEM,
    WORKER_SYSTEM,
)
from .recon import ReconReport, run_recon
from .staging import DeliverableTransactionManager, canonical_manifest_digest
from .tools import ToolExecutor, clip
from .verifier_checks import (
    format_verification_report,
    run_deterministic_verification,
)
from .vision import (
    evict_old_images,
    is_visual_attachment_message,
    make_visual_user_message,
)

UNREAD_KEEP = 600
MAX_EMPTY_NUDGES = 2
PASS_RE = re.compile(r"^\s*[\*_`\-\s]*PASS[\*_`\.\!\s]*$", re.I)


def group_logical_turns(messages: list[dict[str, Any]]) -> list[tuple[int, int]]:
  """Partitions `messages[2:]` into indivisible `[start, end)` logical turns.

  An `assistant` message with `tool_calls` is grouped together with ALL
  immediately following `role == "tool"` messages AND any immediately following
  synthetic visual-attachment `user` message (`is_visual_attachment_message`).
  Cutting on group boundaries guarantees 1-to-1 tool IDs and keeps visual
  renders bound to their `inspect_visual` call.
  """
  groups: list[tuple[int, int]] = []
  n = len(messages)
  i = 2
  while i < n:
    m = messages[i]
    if m.get("role") == "assistant" and m.get("tool_calls"):
      end = i + 1
      while end < n and messages[end].get("role") == "tool":
        end += 1
      if end < n and is_visual_attachment_message(messages[end]):
        end += 1
      groups.append((i, end))
      i = end
    else:
      groups.append((i, i + 1))
      i += 1
  return groups


class AEGISOrchestrator:
  """Drives one PLE task session end-to-end with runtime gate & rollback safety."""

  def __init__(
      self,
      session: taskbridge.Session,
      cfg: HarnessConfig,
      openai_client: openai.AsyncOpenAI | None = None,
  ) -> None:
    self.session = session
    self.cfg = cfg
    self.telemetry = TelemetryStats()
    self.ledger = EngineeringLedger(workdir=session.workdir)
    self.tx = DeliverableTransactionManager(session, cfg.state_dir)
    self.llm = LLMClient(session, cfg, self.telemetry, openai_client)
    self.tools = ToolExecutor(
        session, cfg, self.ledger, self.telemetry, self.tx
    )

    self._t_start = time.monotonic()
    self.total_budget: float | None = session.time_left()
    self.finish_margin: float = (
        float(cfg.finish_margin_sec)
        if self.total_budget is None
        else min(float(cfg.finish_margin_sec), max(self.total_budget, 0.0) / 5.0)
    )
    self.task_deadline_mono: float | None = (
        None
        if self.total_budget is None
        else self._t_start + max(1.0, self.total_budget)
    )
    self.work_ceiling_mono: float | None = (
        None
        if self.task_deadline_mono is None
        else max(self._t_start + 1.0, self.task_deadline_mono - self.finish_margin)
    )

  def _phase_deadline_at_remaining_share(self, remaining_share: float) -> float | None:
    """Absolute monotonic timestamp when `remaining_share` of total budget is left."""
    if self.task_deadline_mono is None or self.total_budget is None:
      return None
    target = self.task_deadline_mono - max(
        self.finish_margin, self.total_budget * remaining_share
    )
    return min(target, self.work_ceiling_mono or target)

  def _time_until(self, deadline_mono: float | None) -> float | None:
    if deadline_mono is None:
      return None
    return deadline_mono - time.monotonic()

  def _has_budget_until(
      self, deadline_mono: float | None, min_sec: float | None = None
  ) -> bool:
    if deadline_mono is None:
      return True
    need = float(self.cfg.min_phase_sec if min_sec is None else min_sec)
    return (deadline_mono - time.monotonic()) >= need

  def _agent_cutoff(self, checkpoint_deadline: float | None) -> float | None:
    if checkpoint_deadline is None:
      return None
    remaining = max(0.0, checkpoint_deadline - time.monotonic())
    return checkpoint_deadline - min(90.0, remaining * 0.20)

  def _deterministic_summary_fallback(self, candidate_text: str = "") -> str:
    """Produces a clean, grader-ready summary when wrap-up is cut short."""
    if self.tx.last_verified and self.tx.last_verified.summary:
      return self.tx.last_verified.summary
    if candidate_text.strip():
      return candidate_text.strip()
    if self.session.best_summary():
      return self.session.best_summary()
    paths = self.ledger.deliverable_paths()
    lines = ["### Engineering Deliverables Summary"]
    if paths:
      lines.append("Declared deliverable paths: " + ", ".join(f"`{p}`" for p in paths))
    if self.ledger.key_decisions:
      lines.append(
          "Reported engineering results: " + "; ".join(self.ledger.key_decisions[-10:])
      )
    return "\n".join(lines)

  async def _cleanup_container_scratch_procs(self) -> None:
    """Stops any lingering background scripts started from `/tmp/.aegis_state`."""
    if self.session.cancelled.is_set():
      return
    left = self.session.time_left()
    if left is not None and left < 6.0:
      return
    with contextlib.suppress(Exception):
      await self.session.exec(
          f"pkill -f {self.cfg.state_dir} 2>/dev/null || true",
          timeout_sec=5,
      )

  async def run(self) -> str:
    """Executes the adaptive AEGIS v2.0 pipeline and returns the final message."""
    try:
      return await self._run_task()
    finally:
      await self.llm.close()

  async def _run_task(self) -> str:
    await self.tools.connect_mcp(deadline_mono=self.work_ceiling_mono)

    recon: ReconReport | None = None
    if self.cfg.enable_recon:
      recon_timeout = 45
      if self.work_ceiling_mono is not None:
        recon_timeout = max(1, min(45, int(self.work_ceiling_mono - time.monotonic())))
      recon = await run_recon(
          self.session,
          timeout_sec=recon_timeout,
          deadline_mono=self.work_ceiling_mono,
      )
      recon.mcp_summary = list(self.tools.mcp_summary)
      await self.session.log(
          safe_event(
              "recon_complete",
              probe_ok=recon.probe_ok,
              scan_complete=recon.scan_complete,
              total_files=recon.total_files,
              rev_flagged=len(recon.rev_flagged),
              pkgs=len(recon.installed_pkgs),
              declared_mcp=recon.declared_mcp_count,
              connected_mcp=len(self.tools.mcp_summary),
          )
      )

    fast_track = (
        recon.is_fast_track(
            self.session.instruction,
            self.session.time_left(),
            self.cfg.fast_track_timeout_sec,
        )
        if recon is not None
        else (
            self.total_budget is not None
            and self.total_budget <= self.cfg.fast_track_timeout_sec
            and not self.session.mcp_servers
        )
    )

    answer = ""
    try:
      if fast_track:
        await self.session.log(safe_event("mode_selected", mode="fast_track"))
        answer = await self._run_direct(recon)
      else:
        await self.session.log(
            safe_event("mode_selected", mode="full_4phase_transactional")
        )
        answer = await self._run_full_pipeline(recon)
    finally:
      await self._cleanup_container_scratch_procs()
      if self.cfg.log_telemetry and not self.session.cancelled.is_set():
        elapsed = round(time.monotonic() - self._t_start, 1)
        payload = {
            **self.telemetry.summary_dict(self.cfg),
            "wall_clock_sec": elapsed,
            "fast_track": fast_track,
            "tx_state": self.tx.state,
            "hard_gates_total": len(self.ledger.hard_gates),
            "hard_gates_pass": sum(
                1
                for g in self.ledger.hard_gates
                if str(g.get("status", "")).upper() == "PASS"
            ),
            "objectives_total": len(self.ledger.objectives),
        }
        await self.session.log(f"AEGIS_TELEMETRY: {json.dumps(payload)}")

    return self._deterministic_summary_fallback(answer)

  async def _run_direct(self, recon: ReconReport | None) -> str:
    """Fast-track verified path for short/simple tasks (e.g. smoke & MCP checks)."""
    left = self.session.time_left()
    mcp_section = self.tools.mcp_prompt_section(allow_write=True)
    system = DIRECT_SYSTEM.format(
        workdir=self.session.workdir,
        mcp=mcp_section,
        minutes=int(left // 60) if left is not None else "unlimited",
    )
    user_prompt = self.session.instruction
    if recon and recon.probe_ok and recon.total_files > 0:
      user_prompt += "\n\n" + recon.format_for_prompt(max_files_shown=40)
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_prompt},
    ]

    def build_tools() -> list[dict[str, Any]]:
      return self.tools.toolset(
          allow_write=True,
          include_ledger=False,
          include_verify=False,
          include_vision=self.llm.vision_supported,
      )

    ans = await self._run_agent_loop(
        phase="direct",
        messages=messages,
        tool_builder=build_tools,
        allow_write=True,
        phase_deadline_mono=self.work_ceiling_mono,
        commit_unverified_summary=True,
        allow_spill=False,
    )
    return ans

  async def _verify_and_sync_state(
      self,
      *,
      run_gates: bool,
      expect_files: bool,
      deadline_mono: float | None,
  ) -> dict[str, Any]:
    """Runs fail-closed 4-state verification and syncs digest invalidation."""
    candidate = self.tx.active_candidate
    checkpoint = candidate.base_checkpoint if candidate else self.tx.last_verified
    paths = list(checkpoint.tracked_roots) if checkpoint else self.ledger.deliverable_paths()
    evidence = checkpoint.ledger_snapshot if checkpoint else {}
    gates = evidence.get("hard_gates", self.ledger.hard_gates)
    objectives = evidence.get("objectives", self.ledger.objectives)
    overlay_root = self.tx.candidate_overlay_dir()
    return await run_deterministic_verification(
        self.session,
        self.cfg.state_dir,
        self.tx.map_candidate_verify_paths(paths),
        run_gates=run_gates,
        expect_files=expect_files,
        deadline_mono=deadline_mono,
        roots=(overlay_root,) if overlay_root else self.tx.allowed_roots,
        logical_prefix=overlay_root,
        required_gates=tuple(g["id"] for g in gates),
        required_objectives=tuple(o["id"] for o in objectives),
        gate_script_sha=evidence.get("gate_script_sha"),
    )

  def _checkpoint_ledger(self, report: dict[str, Any], digest: str) -> dict[str, Any]:
    gate = report.get("gate_script") or {}
    verified_objectives = gate.get("objectives", {})
    ledger = EngineeringLedger.from_dict(self.ledger.to_dict())
    ledger.bind_verified_digest(digest)
    for objective in ledger.objectives:
      if objective["id"] in verified_objectives:
        objective["current_value"] = verified_objectives[objective["id"]]
    snapshot = ledger.to_dict()
    snapshot["gate_script_sha"] = gate.get("script_sha256")
    snapshot["verified_objectives"] = verified_objectives
    return snapshot

  def _set_ledger(self, ledger: EngineeringLedger) -> None:
    self.ledger = ledger
    self.tools.ledger = ledger

  def _objective_ok(self, report: dict[str, Any], optimizing: bool) -> bool:
    checkpoint = self.tx.active_candidate.base_checkpoint
    snapshot = checkpoint.ledger_snapshot
    old = snapshot.get("verified_objectives", {})
    new = (report.get("gate_script") or {}).get("objectives", {})
    improved = False
    for objective in snapshot.get("objectives", []):
      key = objective["id"]
      if key not in old or key not in new:
        return False
      direction = str(objective.get("direction", "")).lower()
      if direction not in ("min", "max"):
        return False
      before, after = old[key], new[key]
      if (direction == "min" and after > before) or (direction == "max" and after < before):
        return False
      improved |= before != after
    return improved if optimizing else True

  async def _candidate_phase(
      self,
      *,
      phase: str,
      tag: str,
      messages: list[dict[str, Any]],
      tool_builder: Any,
      deadline: float | None,
      optimizing: bool,
  ) -> bool:
    live_ledger = self.ledger
    published = False
    try:
      if not await self.tx.start_candidate(tag, deadline_mono=deadline):
        return False
      self._set_ledger(EngineeringLedger.from_dict(live_ledger.to_dict()))
      await self.session.log(safe_event("phase_start", phase=phase))
      summary = await self._run_agent_loop(
          phase=phase, messages=messages, tool_builder=tool_builder,
          allow_write=True, phase_deadline_mono=self._agent_cutoff(deadline),
          commit_unverified_summary=False,
      )
      report = await self._verify_and_sync_state(
          run_gates=True, expect_files=True, deadline_mono=deadline,
      )
      if (
          not summary or report.get("status") != "PASS"
          or self.ledger.has_any_failed_gate()
          or not self._objective_ok(report, optimizing)
      ):
        return False
      overlay = self.tx.active_candidate.overlay_dir
      files = report.get("digests", {})
      live_files = {p[len(overlay):]: info for p, info in files.items()
                    if p.startswith(overlay + "/")}
      digest = canonical_manifest_digest(live_files)
      snapshot = self._checkpoint_ledger(report, digest)
      invalidated = EngineeringLedger.from_dict(live_ledger.to_dict())
      invalidated.invalidate_if_digest_changed("")
      published, _ = await self.tx.publish_candidate(
          verified_overlay_files=files, summary=summary, ledger_snapshot=snapshot,
          invalidated_ledger=invalidated.to_dict(), deadline_mono=deadline,
      )
      if published:
        self._set_ledger(EngineeringLedger.from_dict(snapshot))
      return published
    except (taskbridge.TaskError, asyncio.TimeoutError, openai.OpenAIError):
      return False
    finally:
      if not published:
        if self.tx.state in {"PUBLICATION_UNKNOWN", "PUBLICATION_DRIFTED"}:
          live_ledger.invalidate_if_digest_changed("")
        self._set_ledger(live_ledger)
      await self.tx.discard_candidate(deadline)

  async def _run_full_pipeline(self, recon: ReconReport | None) -> str:
    """Executes transactional Phases 1 -> 2 -> (3) -> 4."""
    task = self.session.instruction
    recon_brief = recon.format_for_prompt() if recon is not None else ""

    # ── PHASE 1: Read-Only Reconnaissance & Contract Extraction ──────────
    plan = ""
    p1_deadline = self._phase_deadline_at_remaining_share(
        1.0 - self.cfg.recon_share
    )
    if self.cfg.enable_recon and self._has_budget_until(p1_deadline, 60.0):
      rem = self._time_until(p1_deadline)
      p1_min = max(1, int(rem // 60)) if rem is not None else "unlimited"
      p1_messages = [
          {
              "role": "system",
              "content": RECON_SYSTEM.format(
                  workdir=self.session.workdir,
                  state_dir=self.cfg.state_dir,
                  mcp=self.tools.mcp_prompt_section(allow_write=False),
                  phase_minutes=p1_min,
              ),
          },
          {
              "role": "user",
              "content": (
                  f"## Task Instruction\n{task}"
                  + (f"\n\n{recon_brief}" if recon_brief else "")
              ),
          },
      ]

      def p1_tools() -> list[dict[str, Any]]:
        return self.tools.toolset(
            allow_write=False,
            include_ledger=True,
            include_verify=False,
            include_vision=self.llm.vision_supported,
        )

      await self.session.log(safe_event("phase_start", phase="phase1_recon"))
      plan = await self._run_agent_loop(
          phase="phase1_recon",
          messages=p1_messages,
          tool_builder=p1_tools,
          allow_write=False,
          phase_deadline_mono=p1_deadline,
          commit_unverified_summary=False,
      )
      await self.session.log(
          safe_event(
              "phase_end",
              phase="phase1_recon",
              plan_chars=len(plan),
              gates=len(self.ledger.hard_gates),
              objectives=len(self.ledger.objectives),
              deliverables=len(self.ledger.deliverables),
          )
      )

    # Determine whether file deliverables are expected (true unless explicit MCP-only contract).
    expect_files = bool(self.ledger.deliverables) or not bool(
        self.ledger.mcp_actions
    )

    # ── PHASE 2: Gate-Locked Engineering Execution & Baseline Checkpoint ─
    reserve_after_p2 = (
        self.cfg.worker_reserve_share
        if (self.cfg.enable_pe_audit or self.cfg.enable_optimizer)
        else 0.0
    )
    p2_deadline = (
        self._phase_deadline_at_remaining_share(reserve_after_p2)
        if reserve_after_p2 > 0
        else self.work_ceiling_mono
    )
    rem = self._time_until(p2_deadline)
    p2_min = max(1, int(rem // 60)) if rem is not None else "unlimited"
    p2_parts = [f"## Task Instruction\n{task}"]
    if recon_brief:
      p2_parts.append(recon_brief)
    if plan:
      p2_parts.append(f"## Phase 1 Engineering Execution Plan\n{plan}")
    if (
        self.ledger.authority_docs
        or self.ledger.hard_gates
        or self.ledger.deliverables
        or self.ledger.mcp_actions
    ):
      p2_parts.append(self.ledger.render_snapshot())

    worker_messages = [
        {
            "role": "system",
            "content": WORKER_SYSTEM.format(
                workdir=self.session.workdir,
                state_dir=self.cfg.state_dir,
                mcp=self.tools.mcp_prompt_section(allow_write=True),
                phase_minutes=p2_min,
            ),
        },
        {"role": "user", "content": "\n\n".join(p2_parts)},
    ]

    def worker_tools() -> list[dict[str, Any]]:
      return self.tools.toolset(
          allow_write=True,
          include_ledger=True,
          include_verify=True,
          include_vision=self.llm.vision_supported,
      )

    await self.session.log(safe_event("phase_start", phase="phase2_worker"))
    summary = await self._run_agent_loop(
        phase="phase2_worker",
        messages=worker_messages,
        tool_builder=worker_tools,
        allow_write=True,
        phase_deadline_mono=self._agent_cutoff(p2_deadline),
        commit_unverified_summary=True,
    )

    expect_files = bool(self.ledger.deliverables) or not bool(
        self.ledger.mcp_actions
    )
    p2_det = await self._verify_and_sync_state(
        run_gates=True,
        expect_files=expect_files,
        deadline_mono=p2_deadline,
    )
    checkpoint_deadline = p2_deadline

    # State-driven remediation: if Phase 2 exited without a verified baseline,
    # allocate from optimization buffer to finish baseline BEFORE Phase 3/4!
    remediation_deadline = (
        self._phase_deadline_at_remaining_share(self.cfg.optimizer_reserve_share)
        if self.cfg.enable_pe_audit
        else self.work_ceiling_mono
    )
    if (
        (p2_det.get("status") not in ("PASS", "NOT_APPLICABLE") or (bool(self.ledger.hard_gates) and not self.ledger.all_hard_gates_pass()))
        and self._has_budget_until(remediation_deadline, 90.0)
    ):
      await self.session.log(
          safe_event(
              "phase2_baseline_remediation",
              det_status=p2_det.get("status"),
          )
      )
      worker_messages.append({
          "role": "user",
          "content": (
              "Baseline verification is NOT yet passing. Before optimization or"
              " final review can proceed, resolve every issue below, register"
              " all deliverable paths and passing gates in `update_ledger`, and"
              " re-run `verify_deliverables`:\n\n"
              + format_verification_report(p2_det)
          ),
      })
      rem_summary = await self._run_agent_loop(
          phase="phase2_remediation",
          messages=worker_messages,
          tool_builder=worker_tools,
          allow_write=True,
          phase_deadline_mono=self._agent_cutoff(remediation_deadline),
          commit_unverified_summary=True,
      )
      if rem_summary:
        summary = rem_summary
      expect_files = bool(self.ledger.deliverables) or not bool(
          self.ledger.mcp_actions
      )
      p2_det = await self._verify_and_sync_state(
          run_gates=True,
          expect_files=expect_files,
          deadline_mono=remediation_deadline,
      )
      checkpoint_deadline = remediation_deadline

    if (
        p2_det.get("status") == "PASS" and self.ledger.deliverable_paths()
        and (not self.ledger.hard_gates or self.ledger.all_hard_gates_pass())
    ):
      digest = p2_det["aggregate_digest"]
      snapshot = self._checkpoint_ledger(p2_det, digest)
      saved, _ = await self.tx.commit_checkpoint(
          tag="baseline",
          state="BASELINE_VERIFIED",
          paths=self.ledger.deliverable_paths(),
          expected_digest=digest,
          summary=summary or self.session.best_summary(),
          ledger_snapshot=snapshot,
          deadline_mono=checkpoint_deadline,
      )
      if saved:
        self._set_ledger(EngineeringLedger.from_dict(snapshot))
    await self.session.log(
        safe_event(
            "phase_end",
            phase="phase2_worker",
            det_status=p2_det.get("status"),
            tx_state=self.tx.state,
            all_gates_pass=self.ledger.all_hard_gates_pass(),
        )
    )

    # ── PHASE 3: Runtime Gate-Locked Constrained Optimization ────────────
    p3_deadline = (
        self._phase_deadline_at_remaining_share(self.cfg.optimizer_reserve_share)
        if self.cfg.enable_pe_audit
        else self.work_ceiling_mono
    )
    can_optimize = (
        self.cfg.enable_optimizer
        and self.ledger.has_optimization_objectives()
        and self.tx.has_verified_baseline
        and self.ledger.all_hard_gates_pass()
        and all(
            str(o.get("direction", "")).lower() in ("min", "max")
            and o["id"] in self.tx.last_verified.ledger_snapshot.get("verified_objectives", {})
            for o in self.ledger.objectives
        )
        and self._has_budget_until(p3_deadline, 150.0)
    )
    if can_optimize:
      rem = self._time_until(p3_deadline)
      p3_min = max(1, int(rem // 60)) if rem is not None else "unlimited"
      opt_messages = [
          {
              "role": "system",
              "content": OPTIMIZER_SYSTEM.format(
                  workdir=self.session.workdir,
                  state_dir=self.cfg.state_dir,
                  mcp="",
                  phase_minutes=p3_min,
              ),
          },
          {
              "role": "user",
              "content": (
                  f"## Task Instruction\n{task}\n\n"
                  f"{self.ledger.render_snapshot()}\n\n"
                  f"## Verified Baseline Summary\n{summary}"
              ),
          },
      ]
      published = await self._candidate_phase(
          phase="phase3_optimize", tag="opt", messages=opt_messages,
          tool_builder=worker_tools, deadline=p3_deadline, optimizing=True,
      )
      if published:
        summary = self.tx.last_verified.summary
      else:
        self.telemetry.rollbacks += 1
      await self.session.log(safe_event("phase3_promoted" if published else "phase3_rolled_back"))
      if self.tx.state in {"PUBLICATION_UNKNOWN", "PUBLICATION_DRIFTED"}:
        return self.session.best_summary()

    # ── PHASE 4: Fail-Closed Pre-Flight + Independent QA Audit & Fix ─────
    if self.cfg.enable_pe_audit and self.cfg.max_fix_rounds > 0:
      for rnd in range(1, self.cfg.max_fix_rounds + 1):
        rem_work = self._time_until(self.work_ceiling_mono)
        if rem_work is not None and rem_work < 110.0:
          break

        # Split remaining work budget so Audit gets ~35%, Fix gets ~45%, and
        # post-fix verification / next audit retains ~20% (>= 30s)!
        now = time.monotonic()
        if self.work_ceiling_mono is not None and rem_work is not None:
          post_verify_reserve = max(35.0, rem_work * 0.20)
          audit_deadline = now + max(35.0, (rem_work - post_verify_reserve) * 0.45)
          fix_deadline = self.work_ceiling_mono - post_verify_reserve
        else:
          audit_deadline = None
          fix_deadline = None

        expect_files = bool(self.ledger.deliverables) or not bool(
            self.ledger.mcp_actions
        )
        det_report = await self._verify_and_sync_state(
            run_gates=not self.tx.has_verified_baseline,
            expect_files=expect_files,
            deadline_mono=audit_deadline,
        )
        if (
            self.tx.has_verified_baseline
            and self.tx.last_verified is not None
            and det_report.get("status") == "PASS"
            and det_report.get("aggregate_digest") != self.tx.last_verified.aggregate_digest
        ):
          det_report["status"] = "UNKNOWN"
          det_report["overall_ok"] = False
          det_report["error"] = "live deliverable digest drifted from verified checkpoint"
        det_report_md = format_verification_report(det_report)
        det_ok = det_report.get("status") in ("PASS", "NOT_APPLICABLE")

        rem_a = self._time_until(audit_deadline)
        audit_min = max(1, int(rem_a // 60)) if rem_a is not None else "unlimited"
        audit_messages = [
            {
                "role": "system",
                "content": QA_REVIEWER_SYSTEM.format(
                    workdir=self.session.workdir,
                    state_dir=self.cfg.state_dir,
                    mcp=self.tools.mcp_prompt_section(allow_write=False),
                    phase_minutes=audit_min,
                ),
            },
            {
                "role": "user",
                "content": (
                    f"## Original Task Instruction\n{task}\n\n"
                    f"{self.ledger.render_snapshot()}\n\n"
                    f"{det_report_md}\n\n"
                    f"## Engineer's Deliverable Summary\n{summary}"
                ),
            },
        ]

        def audit_tools() -> list[dict[str, Any]]:
          return self.tools.toolset(
              allow_write=False,
              include_ledger=False,
              include_verify=True,
              include_vision=self.llm.vision_supported,
            )

        await self.session.log(
            safe_event(
                "phase4_audit_start",
                round=rnd,
                det_status=det_report.get("status"),
            )
        )
        verdict = await self._run_agent_loop(
            phase=f"phase4_audit_r{rnd}",
            messages=audit_messages,
            tool_builder=audit_tools,
            allow_write=False,
            phase_deadline_mono=audit_deadline,
            commit_unverified_summary=False,
        )
        verdict_clean = verdict.strip()
        # FAIL-CLOSED: empty reply is UNKNOWN (never PASS), and deterministic
        # FAIL/UNKNOWN exercises an absolute veto over PASS!
        reviewer_passed = bool(verdict_clean) and bool(PASS_RE.match(verdict_clean))
        all_passed = (
            det_ok
            and reviewer_passed
            and not self.ledger.has_any_failed_gate()
        )
        await self.session.log(
            safe_event(
                "phase4_audit_verdict",
                round=rnd,
                det_status=det_report.get("status"),
                reviewer_passed=reviewer_passed,
                verdict_empty=(not verdict_clean),
                all_passed=all_passed,
            )
        )

        if all_passed or not self.tx.has_verified_baseline:
          break

        if not self._has_budget_until(fix_deadline, 45.0):
          await self.session.log(
              safe_event("phase4_no_time_for_fix", round=rnd)
          )
          break

        # Build surgical fix brief combining deterministic veto errors + reviewer findings.
        issues_parts = []
        if not det_ok:
          issues_parts.append(
              "### Deterministic Verification Failures (MUST FIX — VETOED PASS)\n"
              + det_report_md
          )
        if verdict_clean and not reviewer_passed:
          issues_parts.append(
              f"### Independent QA Reviewer Findings (Round {rnd})\n{verdict_clean}"
          )
        elif not verdict_clean:
          issues_parts.append(
              "### QA Reviewer Status: `UNKNOWN` (reviewer timed out/returned empty);"
              " ensure all deterministic checks and hard gates pass with clear evidence."
          )

        fix_messages = [
            {"role": "system", "content": (
                "Fix the verified baseline in an isolated candidate. Use only the available"
                " read and file editing tools. Edits target staged versions of the same"
                " logical filenames. Do not change the deliverable contract."
            )},
            {"role": "user", "content": "\n\n".join([task, self.ledger.render_snapshot(), *issues_parts])},
        ]
        published = await self._candidate_phase(
            phase=f"phase4_fix_r{rnd}", tag=f"fix-{rnd}", messages=fix_messages,
            tool_builder=worker_tools, deadline=fix_deadline, optimizing=False,
        )
        if published:
          summary = self.tx.last_verified.summary
        else:
          self.telemetry.rollbacks += 1
        await self.session.log(safe_event("phase4_fix_verified" if published else "phase4_fix_rolled_back"))
        if self.tx.state in {"PUBLICATION_UNKNOWN", "PUBLICATION_DRIFTED"}:
          break

    if not self.tx.has_verified_baseline and self.session.best_summary():
      return self.session.best_summary()
    return self._deterministic_summary_fallback(summary)

  async def _run_agent_loop(
      self,
      *,
      phase: str,
      messages: list[dict[str, Any]],
      tool_builder: Any,
      allow_write: bool,
      phase_deadline_mono: float | None,
      commit_unverified_summary: bool,
      allow_spill: bool = True,
  ) -> str:
    """Core tool-calling loop with strict phase deadline & turn-group compaction."""
    nudges = 0
    head = ""
    local_best_text = ""

    async def compact_cb(force: bool) -> bool:
      return await self._compact(
          messages, phase, phase_deadline_mono, force=force
      )

    def cut_unread_cb() -> bool:
      return self._cut_unread(messages)

    while True:
      if self.session.cancelled.is_set():
        return local_best_text

      if phase_deadline_mono is not None and time.monotonic() >= phase_deadline_mono:
        return await self._wrap_up(
            messages=messages,
            phase=phase,
            why=f"Phase deadline reached for {phase}.",
            local_best=local_best_text,
            commit_unverified=commit_unverified_summary,
            deadline_mono=phase_deadline_mono,
        )

      active_tools = tool_builder()
      try:
        reply = await self.llm.complete(
            messages=messages,
            tools=active_tools,
            phase=phase,
            tool_choice="auto",
            deadline_mono=phase_deadline_mono,
            on_context_full=compact_cb,
            on_cut_unread=cut_unread_cb,
            on_vision_disabled=tool_builder,
        )
      except CutOff as cut_exc:
        if cut_exc.partial_text:
          local_best_text = visible(head + cut_exc.partial_text) or local_best_text
        return await self._wrap_up(
            messages=messages,
            phase=phase,
            why=f"Time limit reached during {phase}.",
            local_best=local_best_text,
            commit_unverified=commit_unverified_summary,
            deadline_mono=phase_deadline_mono,
        )
      except OutOfTime:
        return await self._wrap_up(
            messages=messages,
            phase=phase,
            why=f"Retry budget exhausted during {phase}.",
            local_best=local_best_text,
            commit_unverified=commit_unverified_summary,
            deadline_mono=phase_deadline_mono,
        )

      parsed_args = [parse_arguments(c) for c in reply.calls.values()]
      asst_msg = reply.message()
      if asst_msg.get("content") or asst_msg.get("tool_calls"):
        messages.append(asst_msg)

      text = visible(head + reply.text)
      if text:
        local_best_text = text
        if commit_unverified_summary and not self.tx.has_verified_baseline:
          self.session.set_draft_summary(text)

      if not reply.calls:
        if visible(reply.text) and reply.finish == "length":
          nudges = 0
          head = head + reply.text
          messages.append({
              "role": "user",
              "content": (
                  f"Your reply hit the {self.llm.max_output}-token output"
                  " limit. Continue right where it stopped."
              ),
          })
          continue
        if visible(reply.text) or nudges >= MAX_EMPTY_NUDGES:
          return local_best_text
        nudges += 1
        messages.append({
            "role": "user",
            "content": (
                "Continue working on the task; when finished, reply with your"
                " complete summary."
            ),
        })
        continue

      nudges = 0
      head = ""
      tool_msgs, pending_images = await self.tools.execute_batch(
          list(reply.calls.values()),
          parsed_args,
          allow_write=allow_write,
          deadline_mono=phase_deadline_mono,
          length_cut=(reply.finish == "length"),
          max_output=self.llm.max_output,
          allow_spill=allow_spill,
      )
      messages.extend(tool_msgs)

      if pending_images and self.llm.vision_supported:
        messages.append(make_visual_user_message(pending_images))
        evicted = evict_old_images(messages, self.cfg.max_active_images)
        if evicted:
          await self.session.log(
              safe_event("vision_evicted", phase=phase, evicted_images=evicted)
          )

      if tool_msgs and phase_deadline_mono is not None:
        phase_rem = max(0, int((phase_deadline_mono - time.monotonic()) // 60))
        total_left = self.session.time_left()
        total_rem = max(0, int((total_left or 0) // 60))
        tool_msgs[-1]["content"] += (
            f"\n[{phase_rem} min left in {phase}; {total_rem} min left total]"
        )

  async def _wrap_up(
      self,
      *,
      messages: list[dict[str, Any]],
      phase: str,
      why: str,
      local_best: str,
      commit_unverified: bool,
      deadline_mono: float | None = None,
  ) -> str:
    """Strictly bounded (`<= wrap_up_max_sec`, e.g. 45s) phase wrap-up call."""
    if self.session.cancelled.is_set():
      return local_best

    now = time.monotonic()
    hard_cap = now + float(self.cfg.wrap_up_max_sec)
    if deadline_mono is not None:
      hard_cap = min(hard_cap, deadline_mono)
    if self.task_deadline_mono is not None:
      hard_cap = min(hard_cap, self.task_deadline_mono - 5.0)
    if hard_cap - now < 4.0:
      return local_best

    messages.append({
        "role": "user",
        "content": (
            f"{why} Stop tool calls immediately and output a concise summary of"
            " current results, exact deliverable paths, and verified numbers."
        ),
    })
    try:
      reply = await self.llm.complete(
          messages=messages,
          tools=[],
          phase=f"{phase}_wrapup",
          tool_choice="none",
          deadline_mono=hard_cap,
      )
      text = visible(reply.text)
    except (CutOff, OutOfTime, openai.OpenAIError, StreamCut) as exc:
      text = exc.partial_text if isinstance(exc, CutOff) else ""

    best = text or local_best
    if commit_unverified and best and not self.tx.has_verified_baseline:
      self.session.set_draft_summary(best)
    return best

  def _unread_tool_msgs(
      self, messages: list[dict[str, Any]]
  ) -> list[dict[str, Any]]:
    last_asst = max(
        (i for i, m in enumerate(messages) if m["role"] == "assistant"),
        default=0,
    )
    return [m for m in messages[last_asst:] if m["role"] == "tool"]

  async def _compact(
      self,
      messages: list[dict[str, Any]],
      phase: str,
      phase_deadline_mono: float | None,
      *,
      force: bool,
  ) -> bool:
    """Atomic logical-turn compaction with bounded summary & deterministic fallback."""
    evicted = evict_old_images(messages, max_active_images=1 if force else 2)
    unread_ids = {id(m) for m in self._unread_tool_msgs(messages)}
    tool_entries = [
        (i, m) for i, m in enumerate(messages) if m["role"] == "tool"
    ]
    cuts = 0
    est = max(
        self.llm.estimate_tokens(messages),
        self.llm.prompt_tokens if force else 0,
    )
    candidates = (
        tool_entries
        if force
        else tool_entries[: -self.cfg.keep_recent_results]
    )
    for _, m in candidates:
      if force and est <= self.llm.compact_threshold():
        break
      if len(m["content"]) > 600 and id(m) not in unread_ids:
        est -= (len(m["content"]) - 400) // 4
        m["content"] = (
            m["content"][:400]
            + "\n[... truncated to save context; re-read specific lines or"
            " spillover file if needed ...]"
        )
        cuts += 1

    if cuts or evicted:
      self.llm.prompt_tokens = self.llm.estimate_tokens(messages)
      await self.session.log(
          safe_event(
              "context_tier1_2",
              phase=phase,
              cut_tools=cuts,
              evicted_images=evicted,
          )
      )
      if not force or self.llm.prompt_tokens <= self.llm.compact_threshold():
        return True

    # Tier 3: Cut ONLY on atomic logical-turn group boundaries!
    groups = group_logical_turns(messages)
    if len(groups) < 4:
      return bool(cuts or evicted)

    # Keep the last 2 complete logical turn groups intact.
    keep_groups = 2
    cut_msg_idx = groups[-keep_groups][0]
    if cut_msg_idx <= 2:
      return bool(cuts or evicted)

    # Build a bounded prefix for the summary LLM call (strip images & cap size)
    # and pass `tools=[]` so the summary call NEVER hits the same context 400!
    prefix_groups = groups[:-keep_groups]
    max_summary_budget = max(1, min(self.llm.compact_threshold(), self.llm.context_window // 2))
    summary_prompt = {"role": "user", "content": COMPACT_SUMMARY_PROMPT.format(state_dir=self.cfg.state_dir)}
    while True:
      prefix_copy = [dict(m) for m in messages[:2]]
      for begin, end in prefix_groups:
        prefix_copy.extend(dict(m) for m in messages[begin:end])
      evict_old_images(prefix_copy, max_active_images=0)
      if self.llm.estimate_tokens([*prefix_copy, summary_prompt]) <= max_summary_budget or not prefix_groups:
        break
      prefix_groups = prefix_groups[1:]

    sum_deadline = time.monotonic() + 60.0
    if phase_deadline_mono is not None:
      sum_deadline = min(sum_deadline, phase_deadline_mono)

    notes_text = ""
    if (sum_deadline - time.monotonic() >= 8.0
        and self.llm.estimate_tokens([*prefix_copy, summary_prompt]) <= max_summary_budget):
      try:
        notes_reply = await self.llm.complete(
            messages=[*prefix_copy, summary_prompt],
            tools=[],
            phase=f"{phase}_compact",
            tool_choice="none",
            deadline_mono=sum_deadline,
        )
        notes_text = visible(notes_reply.text)
        if notes_text and notes_reply.finish == "length":
          notes_text += "\n[notes truncated at output limit]"
      except (openai.APIError, StreamCut, CutOff, OutOfTime):
        notes_text = ""

    if not notes_text:
      # Guaranteed deterministic compaction fallback when LLM summary is unavailable!
      notes_text = (
          f"Compacted {cut_msg_idx - 2} earlier messages deterministically. "
          f"Refer to the pinned Engineering Ledger above and `{self.cfg.state_dir}/` "
          "for scripts, outputs, and verified checkpoints."
      )

    anchor = self.ledger.render_snapshot()
    compacted = (
        messages[:2]
        + [{
            "role": "user",
            "content": (
                "Earlier turns were compacted to preserve context budget.\n\n"
                f"{anchor}\n\n"
                "### Compacted Handoff Notes\n"
                f"{notes_text}"
            ),
        }]
        + messages[cut_msg_idx:]
    )
    if self.llm.estimate_tokens(compacted) >= self.llm.estimate_tokens(messages):
      return bool(cuts or evicted)
    messages[:] = compacted
    self.telemetry.compactions += 1
    self.llm.prompt_tokens = self.llm.estimate_tokens(messages)
    await self.session.log(
        safe_event(
            "context_tier3_compacted",
            phase=phase,
            removed_msgs=cut_msg_idx - 2,
            kept_tail_msgs=len(messages) - 3,
        )
    )
    return True

  def _cut_unread(self, messages: list[dict[str, Any]]) -> bool:
    unread = [
        m
        for m in self._unread_tool_msgs(messages)
        if len(m["content"]) > 2 * UNREAD_KEEP
    ]
    if not unread:
      return False
    rest = (
        self.llm.estimate_tokens(messages)
        - sum(len(m["content"]) for m in unread) // 4
    )
    share = max(
        UNREAD_KEEP,
        (self.llm.compact_threshold() - rest) * 4 // max(1, len(unread)),
    )
    for m in unread:
      sz = len(m["content"])
      keep = sz // 2 if share >= sz - 100 else share
      m["content"] = clip(m["content"], max(UNREAD_KEEP, keep))
    self.llm.prompt_tokens = self.llm.estimate_tokens(messages)
    return True
