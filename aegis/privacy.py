# Copyright 2026 Team Chaotic Era
# Licensed under the Apache License, Version 2.0.

"""Strict closed-allowlist Fair-Play logger & exception redactor (`aegis/privacy.py`).

Fixes P0-D completely:
- Closed event-name allowlist (`ALLOWED_EVENTS`).
- Closed string-enum allowlist (`ALLOWED_STRINGS`): unknown tool names (such as
  task-specific MCP tools), file paths, raw frames, and upstream server error
  codes are NEVER passed through; non-allowlisted strings are mapped to
  `"mcp_tool"` or `"redacted"`.
- Numeric-only nested mappings (`dict[str, int | float]`) so arbitrary nested
  objects can never smuggle task prose into logs.
- `redact_exception` emits ONLY standard Python exception class names (mapped to
  `"APIError"` if non-standard) and integer HTTP status codes — never `exc.code`
  or `str(exc)`.
"""

from __future__ import annotations

import json
from typing import Any

ALLOWED_EVENTS = frozenset({
    "mcp_discovery_budget_exhausted",
    "mcp_server_unavailable",
    "mcp_server_connected",
    "recon_complete",
    "mode_selected",
    "phase_start",
    "phase_end",
    "phase2_baseline_remediation",
    "phase3_promoted",
    "phase3_rejected",
    "phase3_rolled_back",
    "phase4_audit_start",
    "phase4_audit_verdict",
    "phase4_no_time_for_fix",
    "phase4_fix_start",
    "phase4_fix_verified",
    "phase4_fix_discarded",
    "phase4_fix_rolled_back",
    "tool_exec",
    "vision_evicted",
    "vision_disabled_fallback",
    "context_tier1_2",
    "context_tier3_compacted",
    "llm_retry",
    "llm_no_time_for_retry",
    "candidate_publish_failed",
    "harness_error_after_summary",
})

ALLOWED_TOOLS = frozenset({
    "bash",
    "read_file",
    "write_file",
    "edit_file",
    "list_dir",
    "search_files",
    "calc_expression",
    "run_candidate_python",
    "inspect_visual",
    "update_ledger",
    "verify_deliverables",
    "mcp_find",
    "mcp_call",
})

ALLOWED_STRINGS = (
    ALLOWED_TOOLS
    | frozenset({
        "mcp_tool",
        "redacted",
        "ok",
        "PASS",
        "FAIL",
        "UNKNOWN",
        "NOT_APPLICABLE",
        "UNVERIFIED",
        "BASELINE_VERIFIED",
        "CANDIDATE_STAGED",
        "CANDIDATE_VERIFIED",
        "PUBLICATION_UNKNOWN",
        "PUBLICATION_DRIFTED",
        "PUBLISHED",
        "fast_track",
        "full_4phase_transactional",
        "direct",
        "phase1_recon",
        "phase2_worker",
        "phase2_remediation",
        "phase3_optimize",
        "phase4_audit_r1",
        "phase4_audit_r2",
        "phase4_audit_r3",
        "phase4_fix_r1",
        "phase4_fix_r2",
        "phase4_fix_r3",
        "err_unknown_mcp",
        "err_readonly_blocked",
        "err_candidate_blocked",
        "err_visual_budget",
        "err_unknown_tool",
        "err_task",
        "err_timeout",
        "err_exception",
        "objective_regressed",
        "gate_evidence_missing",
        "verifier_not_pass",
        "publish_error",
        "llm_error",
        "APIError",
        "APIStatusError",
        "APITimeoutError",
        "APIConnectionError",
        "RateLimitError",
        "BadRequestError",
        "InternalServerError",
        "StreamCut",
        "StreamBadRequest",
        "CutOff",
        "OutOfTime",
        "TimeoutError",
        "TaskError",
        "MCPError",
        "RuntimeError",
        "ValueError",
        "KeyError",
        "TypeError",
    })
)


ALLOWED_FIELDS = frozenset({
    "all_gates_pass", "all_passed", "connected_mcp", "cut_tools", "declared_mcp",
    "deliverables", "det_status", "evicted_images", "exc_type", "gates",
    "has_image", "kept_tail_msgs", "mode", "ms", "objectives", "out_chars",
    "phase", "pkgs", "plan_chars", "probe_ok", "removed_msgs", "reviewer_passed",
    "rev_flagged", "round", "scan_complete", "status", "status_code", "tool",
    "tool_count", "total_files", "tx_state", "verdict_empty", "wait_sec",
})


def _sanitize_value(key: str, val: Any) -> Any:
  if isinstance(val, bool) or val is None:
    return val
  if isinstance(val, int):
    return val
  if isinstance(val, float):
    return round(val, 4)
  if isinstance(val, str):
    if key == "tool" and val not in ALLOWED_TOOLS:
      return "mcp_tool"
    if val.endswith("_wrapup") or val.endswith("_compact"):
      base = val.rsplit("_", 1)[0]
      if base in ALLOWED_STRINGS:
        return val
    return val if val in ALLOWED_STRINGS else "redacted"
  return "redacted"


def safe_event(event: str, **fields: Any) -> str:
  """Formats an allowlist-verified metadata log line with zero task content."""
  ev = event if event in ALLOWED_EVENTS else "redacted"
  clean: dict[str, Any] = {"event": ev}
  for k, v in fields.items():
    if k in ALLOWED_FIELDS:
      clean[k] = _sanitize_value(k, v)
  return f"AEGIS_EVENT: {json.dumps(clean, ensure_ascii=True, sort_keys=True)}"


def redact_exception(exc: BaseException) -> dict[str, Any]:
  """Returns only standard exception class name and numeric HTTP status code."""
  cls_name = type(exc).__name__
  safe_cls = cls_name if cls_name in ALLOWED_STRINGS else "APIError"
  status = getattr(exc, "status_code", None)
  return {
      "exc_type": safe_cls,
      "status_code": status if isinstance(status, int) and not isinstance(status, bool) else None,
  }
