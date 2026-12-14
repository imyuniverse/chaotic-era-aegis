# Copyright 2026 Team Chaotic Era
# Licensed under the Apache License, Version 2.0.

"""Persistent Engineering Ledger, Digest-Bound Contracts & MCP Receipts.

Hardened in AEGIS v2.0:
- Preserves numeric `0` / `0.0` limits and values (never swallowed by truthiness!).
- Unclassified authority docs default to `"UNCLASSIFIED"` (never `"GOVERNING"`).
- Normalizes deliverable paths relative to `workdir` and auto-assigns stable IDs
  when omitted so items never silently duplicate without keys.
- Binds `PASS` gate statuses to `verified_digest`: `invalidate_stale_gates()`
  demotes stale `PASS -> STALE` whenever deliverable file hashes change.
- Tracks `mcp_receipts` (`{receipt_id, server, tool, args_digest, status}`) so
  mutating MCP actions have idempotent receipts and read-back tracking.
- Atomic persistence via `staging.atomic_write_file`.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import posixpath
from typing import Any

import taskbridge

from .staging import (
    atomic_write_file,
    compute_allowed_roots,
    is_within_allowed_roots,
)


def _present(val: Any) -> bool:
  """Returns True when `val` is non-None and not an empty string (`0` is True!)."""
  return val is not None and val != ""


def _stable_id(prefix: str, item: dict[str, Any], fallback_fields: tuple[str, ...]) -> str:
  basis = "|".join(str(item.get(f) or "").strip() for f in fallback_fields)
  digest = hashlib.sha256(basis.encode("utf-8", "replace")).hexdigest()[:8]
  return f"{prefix}_{digest}"


@dataclasses.dataclass
class EngineeringLedger:
  """Structured, digest-bound engineering state across all AEGIS phases."""

  unit_system: str = "TBD"
  discipline: str = "TBD"
  workdir: str = "/app"
  verified_digest: str = ""
  authority_docs: list[dict[str, Any]] = dataclasses.field(default_factory=list)
  hard_gates: list[dict[str, Any]] = dataclasses.field(default_factory=list)
  objectives: list[dict[str, Any]] = dataclasses.field(default_factory=list)
  deliverables: list[dict[str, Any]] = dataclasses.field(default_factory=list)
  mcp_actions: list[dict[str, Any]] = dataclasses.field(default_factory=list)
  mcp_receipts: list[dict[str, Any]] = dataclasses.field(default_factory=list)
  key_decisions: list[str] = dataclasses.field(default_factory=list)

  def normalize_path(self, raw_path: str) -> str:
    p = raw_path.strip()
    if not p or any(ord(char) < 32 or ord(char) == 127 for char in p):
      return ""
    full = p if p.startswith("/") else posixpath.join(self.workdir, p)
    norm = posixpath.normpath(full)
    if p.endswith("/") and not norm.endswith("/"):
      norm += "/"
    return norm

  def apply_patch(self, patch: dict[str, Any]) -> str:
    """Applies a structured partial update from the `update_ledger` tool."""
    updated_sections: list[str] = []

    if isinstance(patch.get("unit_system"), str) and patch["unit_system"].strip():
      self.unit_system = patch["unit_system"].strip()
      updated_sections.append("unit_system")

    if isinstance(patch.get("discipline"), str) and patch["discipline"].strip():
      self.discipline = patch["discipline"].strip()
      updated_sections.append("discipline")

    if isinstance(patch.get("authority_docs"), list):
      cleaned_docs = []
      for item in patch["authority_docs"]:
        if not isinstance(item, dict):
          continue
        d = dict(item)
        if not str(d.get("doc") or "").strip():
          d["doc"] = _stable_id("doc", d, ("notes", "revision"))
        if not str(d.get("status") or "").strip():
          d["status"] = "UNCLASSIFIED"
        cleaned_docs.append(d)
      self._upsert_list(self.authority_docs, cleaned_docs, "doc")
      updated_sections.append(f"authority_docs({len(self.authority_docs)})")

    if isinstance(patch.get("hard_gates"), list):
      cleaned_gates = []
      for item in patch["hard_gates"]:
        if not isinstance(item, dict):
          continue
        g = dict(item)
        if not str(g.get("id") or "").strip():
          g["id"] = _stable_id("G", g, ("description", "limit"))
        if "status" in g:
          g["status"] = str(g["status"]).strip().upper() or "UNVERIFIED"
          if g["status"] == "PASS" and self.verified_digest:
            g["bound_digest"] = self.verified_digest
        cleaned_gates.append(g)
      self._upsert_list(self.hard_gates, cleaned_gates, "id")
      updated_sections.append(f"hard_gates({len(self.hard_gates)})")

    if isinstance(patch.get("objectives"), list):
      cleaned_obj = []
      for item in patch["objectives"]:
        if not isinstance(item, dict):
          continue
        o = dict(item)
        if not str(o.get("id") or "").strip():
          o["id"] = _stable_id("O", o, ("description", "direction"))
        cleaned_obj.append(o)
      self._upsert_list(self.objectives, cleaned_obj, "id")
      updated_sections.append(f"objectives({len(self.objectives)})")

    if isinstance(patch.get("deliverables"), list):
      allowed = compute_allowed_roots(self.workdir)
      cleaned_deliv = []
      for item in patch["deliverables"]:
        if not isinstance(item, dict):
          continue
        dl = dict(item)
        norm_p = self.normalize_path(str(dl.get("path") or ""))
        if not norm_p or not is_within_allowed_roots(norm_p.rstrip("/") or "/", allowed):
          continue
        dl["path"] = norm_p
        cleaned_deliv.append(dl)
      self._upsert_list(self.deliverables, cleaned_deliv, "path")
      updated_sections.append(f"deliverables({len(self.deliverables)})")

    if isinstance(patch.get("mcp_actions"), list):
      cleaned_mcp = []
      for item in patch["mcp_actions"]:
        if not isinstance(item, dict):
          continue
        a = dict(item)
        if not str(a.get("id") or "").strip():
          a["id"] = _stable_id("MCP", a, ("server", "description"))
        cleaned_mcp.append(a)
      self._upsert_list(self.mcp_actions, cleaned_mcp, "id")
      updated_sections.append(f"mcp_actions({len(self.mcp_actions)})")

    if isinstance(patch.get("key_decisions"), list):
      for d in patch["key_decisions"]:
        s = str(d).strip()
        if s and s not in self.key_decisions:
          self.key_decisions.append(s)
      updated_sections.append(f"key_decisions({len(self.key_decisions)})")

    if not updated_sections:
      return "ledger unchanged (provide at least one valid field)"
    return "ledger updated: " + ", ".join(updated_sections)

  @staticmethod
  def _upsert_list(
      target: list[dict[str, Any]], incoming: list[dict[str, Any]], key: str
  ) -> None:
    index = {
        str(item.get(key)): idx
        for idx, item in enumerate(target)
        if isinstance(item, dict) and _present(item.get(key))
    }
    for item in incoming:
      k = str(item.get(key) or "").strip()
      if k in index:
        target[index[k]] = {**target[index[k]], **item}
      else:
        index[k] = len(target)
        target.append(dict(item))

  def restore_verified_gates_and_deliverables(
      self, snap: dict[str, Any]
  ) -> None:
    """Restores verified hard_gates, deliverables, and digest on rollback."""
    if not snap:
      return
    self.verified_digest = str(snap.get("verified_digest") or "")
    if isinstance(snap.get("hard_gates"), list):
      self.hard_gates = json.loads(json.dumps(snap["hard_gates"]))
    if isinstance(snap.get("deliverables"), list):
      self.deliverables = json.loads(json.dumps(snap["deliverables"]))

  def bind_verified_digest(self, aggregate_digest: str) -> None:
    """Binds current PASS gates & deliverables to a verified file digest."""
    if not aggregate_digest:
      return
    self.verified_digest = aggregate_digest
    for g in self.hard_gates:
      if str(g.get("status", "")).upper() == "PASS":
        g["bound_digest"] = aggregate_digest
    for d in self.deliverables:
      d["status"] = "VERIFIED"
      d["bound_digest"] = aggregate_digest

  def invalidate_if_digest_changed(self, current_digest: str) -> bool:
    """Demotes previously bound `PASS -> STALE` when deliverable bytes change."""
    if not self.verified_digest or current_digest == self.verified_digest:
      return False
    changed = False
    for g in self.hard_gates:
      if (
          str(g.get("status", "")).upper() == "PASS"
          and g.get("bound_digest")
          and g.get("bound_digest") != current_digest
      ):
        g["status"] = "STALE"
        changed = True
    for d in self.deliverables:
      if str(d.get("status", "")).upper() == "VERIFIED":
        d["status"] = "DRAFT"
        changed = True
    self.verified_digest = ""
    return changed

  def record_mcp_receipt(
      self, server: str, tool_name: str, args: dict[str, Any], status: str
  ) -> dict[str, Any]:
    """Records a mutating MCP invocation receipt for idempotency & audit."""
    canonical = json.dumps(args, sort_keys=True, ensure_ascii=True)
    args_digest = hashlib.sha256(canonical.encode()).hexdigest()[:12]
    receipt_id = f"{server}__{tool_name}__{args_digest}"
    rec = {
        "receipt_id": receipt_id,
        "server": server,
        "tool": tool_name,
        "args_digest": args_digest,
        "status": status,
    }
    self._upsert_list(self.mcp_receipts, [rec], "receipt_id")
    return rec

  def find_mcp_receipt(
      self, server: str, tool_name: str, args: dict[str, Any]
  ) -> dict[str, Any] | None:
    canonical = json.dumps(args, sort_keys=True, ensure_ascii=True)
    args_digest = hashlib.sha256(canonical.encode()).hexdigest()[:12]
    rid = f"{server}__{tool_name}__{args_digest}"
    for r in self.mcp_receipts:
      if r.get("receipt_id") == rid:
        return r
    return None

  def has_optimization_objectives(self) -> bool:
    return len(self.objectives) > 0

  def all_hard_gates_pass(self) -> bool:
    """Returns True iff hard gates exist and EVERY hard gate is `PASS`."""
    if not self.hard_gates:
      return False
    return all(
        str(g.get("status", "")).upper() == "PASS" for g in self.hard_gates
    )

  def has_any_failed_gate(self) -> bool:
    return any(
        str(g.get("status", "")).upper() in ("FAIL", "STALE")
        for g in self.hard_gates
    )

  def deliverable_paths(self) -> list[str]:
    allowed = compute_allowed_roots(self.workdir)
    out = []
    for d in self.deliverables:
      if isinstance(d, dict) and str(d.get("path") or "").strip():
        norm_p = self.normalize_path(str(d["path"]))
        if norm_p and is_within_allowed_roots(norm_p.rstrip("/") or "/", allowed):
          out.append(norm_p)
    return out

  def to_dict(self) -> dict[str, Any]:
    return dataclasses.asdict(self)

  @classmethod
  def from_dict(cls, data: dict[str, Any]) -> EngineeringLedger:
    return cls(
        unit_system=str(data.get("unit_system") or "TBD"),
        discipline=str(data.get("discipline") or "TBD"),
        workdir=str(data.get("workdir") or "/app"),
        verified_digest=str(data.get("verified_digest") or ""),
        authority_docs=list(data.get("authority_docs") or []),
        hard_gates=list(data.get("hard_gates") or []),
        objectives=list(data.get("objectives") or []),
        deliverables=list(data.get("deliverables") or []),
        mcp_actions=list(data.get("mcp_actions") or []),
        mcp_receipts=list(data.get("mcp_receipts") or []),
        key_decisions=list(data.get("key_decisions") or []),
    )

  async def save(self, session: taskbridge.Session, state_dir: str, *, deadline_mono: float | None = None) -> None:
    """Atomically persists ledger JSON to `/tmp/.aegis_state/ledger.json`."""
    payload = json.dumps(self.to_dict(), indent=2, ensure_ascii=False)
    await atomic_write_file(
        session, state_dir, f"{state_dir}/ledger.json", payload,
        allowed_roots=(), deadline_mono=deadline_mono
    )

  def render_snapshot(self) -> str:
    """Renders a compact markdown state anchor preserving numeric `0` values."""
    digest_note = (
        f" | **Verified Digest:** `{self.verified_digest[:12]}`"
        if self.verified_digest
        else ""
    )
    lines = [
        "### AEGIS Engineering Ledger (Authoritative State Anchor)",
        f"- **Discipline:** {self.discipline} | **Unit System:** {self.unit_system}{digest_note}",
    ]
    if self.authority_docs:
      lines.append("\n#### Document Authority & Revision Hierarchy")
      for doc in self.authority_docs:
        st = str(doc.get("status") or "UNCLASSIFIED").upper()
        rev = doc.get("revision") if _present(doc.get("revision")) else ""
        ov = (
            f" (overrides: {doc['overrides']})"
            if _present(doc.get("overrides"))
            else ""
        )
        note = f" — {doc['notes']}" if _present(doc.get("notes")) else ""
        lines.append(f"- [{st}] `{doc.get('doc', '?')}` {rev}{ov}{note}")

    if self.hard_gates:
      passed = sum(
          1 for g in self.hard_gates if str(g.get("status", "")).upper() == "PASS"
      )
      lines.append(
          f"\n#### Hard Safety & Feasibility Gates G ({passed}/{len(self.hard_gates)} PASS)"
      )
      for g in self.hard_gates:
        st = str(g.get("status") or "UNVERIFIED").upper()
        lim = (
            f" | limit: {g['limit']}" if _present(g.get("limit")) else ""
        )
        val = (
            f" | val: {g['current_value']}"
            if _present(g.get("current_value"))
            else ""
        )
        ev = (
            f" | evidence: {g['evidence']}"
            if _present(g.get("evidence"))
            else ""
        )
        lines.append(
            f"- [{st}] **{g.get('id', '?')}**: {g.get('description', '')}{lim}{val}{ev}"
        )

    if self.objectives:
      lines.append("\n#### Design Optimization Objectives (O')")
      for o in self.objectives:
        bval = (
            o["baseline_value"] if _present(o.get("baseline_value")) else "?"
        )
        cval = o["current_value"] if _present(o.get("current_value")) else "?"
        lines.append(
            f"- **{o.get('id', '?')}** ({o.get('direction', 'opt')}): "
            f"{o.get('description', '')} | baseline={bval} -> current={cval} {o.get('unit', '')}"
        )

    if self.deliverables:
      lines.append("\n#### Deliverable Contract")
      for d in self.deliverables:
        st = str(d.get("status") or "PENDING").upper()
        fmt = d.get("format", "")
        req = (
            f" — {d['required_contents']}"
            if _present(d.get("required_contents"))
            else ""
        )
        lines.append(f"- [{st}] `{d.get('path', '?')}` ({fmt}){req}")

    if self.mcp_actions or self.mcp_receipts:
      lines.append("\n#### Required MCP Actions & Executed Receipts")
      for a in self.mcp_actions:
        st = str(a.get("status") or "PENDING").upper()
        ev = f" | evidence: {a['evidence']}" if _present(a.get("evidence")) else ""
        lines.append(
            f"- [{st}] **{a.get('id', '?')}** ({a.get('server', 'mcp')}): {a.get('description', '')}{ev}"
        )
      for r in self.mcp_receipts[-15:]:
        lines.append(
            f"- [RECEIPT:{r.get('status')}] `{r.get('server')}.{r.get('tool')}` (args_sha={r.get('args_digest')})"
        )

    if self.key_decisions:
      lines.append("\n#### Key Engineering Decisions & Verified Numbers")
      for d in self.key_decisions[-25:]:
        lines.append(f"- {d}")
    return "\n".join(lines)
