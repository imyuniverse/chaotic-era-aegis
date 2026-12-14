# Copyright 2026 Team Chaotic Era
# Licensed under the Apache License, Version 2.0.

"""Zero-LLM deterministic container reconnaissance & fail-safe complexity router.

Hardened in AEGIS v2.0:
- Strictly bounds directory depth (<= 12), total scanned entries (<= 5,000),
  path string length (<= 240 chars), listed sample (<= 180 files), and output
  JSON payload (< 55 KB) so `exec`'s 100 KB limit can NEVER truncate output.
- Exposes `probe_ok` and `scan_complete` flags explicitly.
- Fail-safe routing: if the probe fails/truncates, if `scan_complete` is False,
  or if `session.mcp_servers` was declared (even if MCP handshake failed),
  `is_fast_track()` returns `False` so real 6-hour tasks never bypass the
  engineering ledger and verification pipeline.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import shlex
import time
from typing import Any

import taskbridge

RECON_PY = r"""
import importlib.util, json, os, re, shutil, sys

workdir = sys.argv[1]
roots = [workdir]
for extra in ("/filesystem", "/app"):
    try:
        if os.path.isdir(extra) and os.path.realpath(extra) not in {os.path.realpath(r) for r in roots}:
            if any(True for _ in os.scandir(extra)):
                roots.append(extra)
    except OSError:
        pass

REV_RE = re.compile(
    r"(?:rev[\s._-]?\d+|r\d{1,2}\b|addend|rfi|supersed|revis|final|issued|comment|markup|bulletin|amend|errata|redline)",
    re.I,
)
SKIP_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv", ".aegis_state"}

MAX_DEPTH = 12
MAX_SCAN_ENTRIES = 5000
MAX_LISTED_FILES = 180
MAX_REV_LISTED = 50
MAX_PATH_CHARS = 240

def short_path(p):
    if len(p) <= MAX_PATH_CHARS:
        return p
    return p[:110] + "/.../" + p[-120:]

files = []
ext_counts = {}
rev_flagged = []
seen_real = set()
scanned = 0
scan_complete = True

for root in roots:
    if not os.path.isdir(root):
        continue
    root_depth = root.rstrip("/").count("/")
    for cur, dirs, names in os.walk(root):
        depth = cur.rstrip("/").count("/") - root_depth
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and not d.startswith(".apps_data"))
        if depth >= MAX_DEPTH:
            if dirs:
                scan_complete = False
            dirs[:] = []
        for name in sorted(names):
            if name.startswith("._") or name == ".DS_Store":
                continue
            scanned += 1
            if scanned > MAX_SCAN_ENTRIES:
                scan_complete = False
                break
            full = os.path.join(cur, name)
            try:
                real = os.path.realpath(full)
                if real in seen_real:
                    continue
                seen_real.add(real)
                st = os.stat(full)
            except OSError:
                continue
            ext = os.path.splitext(name)[1].lower()[:24] or "(noext)"
            ext_counts[ext] = ext_counts.get(ext, 0) + 1
            is_rev = bool(REV_RE.search(full))
            sp = short_path(full)
            if is_rev and len(rev_flagged) < MAX_REV_LISTED:
                rev_flagged.append(sp)
            if len(files) < MAX_LISTED_FILES:
                files.append({
                    "path": sp,
                    "size": st.st_size,
                    "ext": ext,
                    "rev_hint": is_rev,
                })
        if not scan_complete and scanned > MAX_SCAN_ENTRIES:
            break

pkgs = [
    "numpy", "scipy", "pandas", "openpyxl", "docx", "fitz", "pdfplumber",
    "pypdf", "PIL", "ifcopenshell", "ezdxf", "pulp", "cvxpy", "ortools",
    "matplotlib", "pint", "shapely", "trimesh", "sympy", "yaml", "pptx",
]
installed_pkgs = [p for p in pkgs if importlib.util.find_spec(p) is not None]

cli_tools = [
    "pdftoppm", "pdftotext", "pdfinfo", "libreoffice", "soffice",
    "tesseract", "zip", "unzip", "jq", "rg", "python3",
]
installed_cli = [c for c in cli_tools if shutil.which(c) is not None]

payload = {
    "probe_ok": True,
    "scan_complete": scan_complete,
    "workdir": workdir,
    "roots_scanned": roots,
    "total_files": sum(ext_counts.values()),
    "ext_counts": dict(sorted(ext_counts.items(), key=lambda kv: -kv[1])[:40]),
    "rev_flagged": rev_flagged,
    "files": files,
    "installed_pkgs": installed_pkgs,
    "installed_cli": installed_cli,
}
raw = json.dumps(payload, ensure_ascii=True)
if len(raw) > 55000:
    payload["files"] = payload["files"][:60]
    payload["scan_complete"] = False
    raw = json.dumps(payload, ensure_ascii=True)
print("AEGIS_RECON_JSON:" + raw)
"""


@dataclasses.dataclass
class ReconReport:
  """Structured summary of the task container before LLM execution."""

  workdir: str
  roots_scanned: list[str]
  total_files: int
  ext_counts: dict[str, int]
  rev_flagged: list[str]
  files: list[dict[str, Any]]
  installed_pkgs: list[str]
  installed_cli: list[str]
  probe_ok: bool = True
  scan_complete: bool = True
  declared_mcp_count: int = 0
  mcp_summary: list[dict[str, Any]] = dataclasses.field(default_factory=list)
  raw_error: str = ""

  def is_fast_track(
      self, instruction: str, time_left_sec: float | None, timeout_threshold: int
  ) -> bool:
    """Fail-safe complexity classifier.

    - Short explicit time limit (<= `timeout_threshold`, e.g. 900s smoke/MCP) ->
      Fast-Track Direct Mode.
    - If recon failed (`not probe_ok`) or overflowed (`not scan_complete`) or
      any MCP server was declared (`declared_mcp_count > 0`) -> NEVER fast-track
      a long-budget task!
    - Otherwise fast-track only when workspace has <= 1 non-engineering file and
      a brief instruction (< 700 chars).
    """
    if time_left_sec is not None and time_left_sec <= timeout_threshold:
      return True
    if not self.probe_ok or not self.scan_complete:
      return False
    if self.declared_mcp_count > 0 or self.mcp_summary:
      return False
    eng_exts = {
        ".pdf",
        ".ifc",
        ".dxf",
        ".dwg",
        ".xlsx",
        ".xls",
        ".docx",
        ".csv",
        ".zip",
    }
    has_eng_files = any(ext in eng_exts for ext in self.ext_counts)
    if self.total_files <= 1 and not has_eng_files and len(instruction) < 700:
      return True
    return False

  def format_for_prompt(self, max_files_shown: int = 100) -> str:
    """Renders a dense, high-signal markdown brief for the LLM."""
    if not self.probe_ok:
      return (
          "### Automated Workspace Reconnaissance\n"
          f"- Probe status: `INCOMPLETE` ({self.raw_error[:200]}). Inspect"
          f" `{self.workdir}` and `/filesystem` carefully before planning."
      )
    completeness = (
        "complete"
        if self.scan_complete
        else "partial (large directory tree capped; inspect subdirectories as needed)"
    )
    lines = [
        f"### Automated Workspace Reconnaissance ({completeness})",
        f"- **Workdir:** `{self.workdir}` | **Roots scanned:** {', '.join(f'`{r}`' for r in self.roots_scanned)}",
        f"- **Total project files counted:** {self.total_files}",
        "- **File types:** "
        + (
            ", ".join(
                f"`{k}` ({v})"
                for k, v in sorted(
                    self.ext_counts.items(), key=lambda kv: (-kv[1], kv[0])
                )
            )
            if self.ext_counts
            else "(empty workspace)"
        ),
        "- **Installed Python packages:** "
        + (", ".join(f"`{p}`" for p in self.installed_pkgs) or "(stdlib only)"),
        "- **Installed CLI tools:** "
        + (", ".join(f"`{c}`" for c in self.installed_cli) or "(minimal)"),
    ]
    if self.declared_mcp_count > 0:
      if self.mcp_summary:
        lines.append(
            "- **MCP Servers:** "
            + ", ".join(
                f"`{m['name']}` ({m['tool_count']} tools)"
                for m in self.mcp_summary
            )
        )
      else:
        lines.append(
            f"- **MCP Servers:** {self.declared_mcp_count} declared (check connectivity)"
        )
    if self.rev_flagged:
      lines.append(
          f"- **Revision/Addendum/Comment-hinted files ({len(self.rev_flagged)} — VERIFY AUTHORITY FIRST):**"
      )
      for p in self.rev_flagged[:25]:
        lines.append(f"  - `{p}`")
      if len(self.rev_flagged) > 25:
        lines.append(f"  - ... ({len(self.rev_flagged) - 25} more)")
    if self.files:
      shown = min(len(self.files), max_files_shown)
      lines.append(
          f"\n#### File Tree Sample (showing {shown} of {self.total_files}):"
      )
      for f in self.files[:shown]:
        sz = f["size"]
        sz_str = (
            f"{sz / 1_048_576:.1f} MB"
            if sz >= 1_048_576
            else (f"{sz / 1024:.1f} KB" if sz >= 1024 else f"{sz} B")
        )
        flag = " [REV-HINT]" if f.get("rev_hint") else ""
        lines.append(f"- `{f['path']}` ({sz_str}){flag}")
    return "\n".join(lines)


async def run_recon(
    session: taskbridge.Session,
    timeout_sec: int = 45,
    *,
    deadline_mono: float | None = None,
) -> ReconReport:
  """Executes the bounded read-only container recon probe."""
  declared_mcp = len(session.mcp_servers)
  eff_timeout = min(max(1, int(timeout_sec)), 90)
  if deadline_mono is not None:
    rem = deadline_mono - time.monotonic()
    if rem <= 0:
      return ReconReport(
          workdir=session.workdir,
          roots_scanned=[session.workdir],
          total_files=0,
          ext_counts={},
          rev_flagged=[],
          files=[],
          installed_pkgs=[],
          installed_cli=[],
          probe_ok=False,
          scan_complete=False,
          declared_mcp_count=declared_mcp,
          raw_error="recon deadline expired",
      )
    eff_timeout = max(1, min(eff_timeout, int(rem)))
  cmd = f"python3 -c {shlex.quote(RECON_PY)} {shlex.quote(session.workdir)}"
  try:
    res = await session.exec(cmd, timeout_sec=eff_timeout, deadline_mono=deadline_mono)
  except (taskbridge.TaskError, asyncio.TimeoutError) as exc:
    return ReconReport(
        workdir=session.workdir,
        roots_scanned=[session.workdir],
        total_files=0,
        ext_counts={},
        rev_flagged=[],
        files=[],
        installed_pkgs=[],
        installed_cli=[],
        probe_ok=False,
        scan_complete=False,
        declared_mcp_count=declared_mcp,
        raw_error=str(exc),
    )

  if res.get("truncated") or res.get("timed_out"):
    return ReconReport(
        workdir=session.workdir,
        roots_scanned=[session.workdir],
        total_files=0,
        ext_counts={},
        rev_flagged=[],
        files=[],
        installed_pkgs=[],
        installed_cli=[],
        probe_ok=False,
        scan_complete=False,
        declared_mcp_count=declared_mcp,
        raw_error="recon output truncated or timed out",
    )

  marker = "AEGIS_RECON_JSON:"
  output = res.get("output") or ""
  json_line = ""
  for ln in reversed(output.splitlines()):
    if marker in ln:
      json_line = ln.split(marker, 1)[1].strip()
      break
  if not json_line:
    return ReconReport(
        workdir=session.workdir,
        roots_scanned=[session.workdir],
        total_files=0,
        ext_counts={},
        rev_flagged=[],
        files=[],
        installed_pkgs=[],
        installed_cli=[],
        probe_ok=False,
        scan_complete=False,
        declared_mcp_count=declared_mcp,
        raw_error=f"missing recon JSON marker (exit={res.get('exit_code')})",
    )
  try:
    data = json.loads(json_line)
  except ValueError:
    return ReconReport(
        workdir=session.workdir,
        roots_scanned=[session.workdir],
        total_files=0,
        ext_counts={},
        rev_flagged=[],
        files=[],
        installed_pkgs=[],
        installed_cli=[],
        probe_ok=False,
        scan_complete=False,
        declared_mcp_count=declared_mcp,
        raw_error="corrupt recon JSON",
    )
  return ReconReport(
      workdir=data.get("workdir", session.workdir),
      roots_scanned=data.get("roots_scanned") or [session.workdir],
      total_files=int(data.get("total_files", 0)),
      ext_counts=data.get("ext_counts") or {},
      rev_flagged=data.get("rev_flagged") or [],
      files=data.get("files") or [],
      installed_pkgs=data.get("installed_pkgs") or [],
      installed_cli=data.get("installed_cli") or [],
      probe_ok=bool(data.get("probe_ok", True)),
      scan_complete=bool(data.get("scan_complete", True)),
      declared_mcp_count=declared_mcp,
  )
