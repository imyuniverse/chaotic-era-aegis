# Copyright 2026 Team Chaotic Era
# Licensed under the Apache License, Version 2.0.

"""Task tools, isolated candidate edits, and MCP action receipts."""

from __future__ import annotations

import ast
import asyncio
import json
import math
import operator
import posixpath
import re
import shlex
import time
from typing import Any

import taskbridge

from .config import HarnessConfig
from .ledger import EngineeringLedger
from .llm_client import TelemetryStats
from .privacy import ALLOWED_TOOLS, safe_event
from .staging import DeliverableTransactionManager, atomic_write_file
from .verifier_checks import (
    format_verification_report,
    run_deterministic_verification,
)
from .vision import MAX_IMAGE_BYTES, render_and_encode

MCP_DISCOVERY_TOTAL_BUDGET_SEC = 45.0
MCP_DISCOVERY_PER_SERVER_SEC = 20.0
MCP_MAX_PAGES = 12

MUTATING_MCP_RE = re.compile(
    r"(?:^|[_\-])(?:send|reply|create|update|delete|remove|close|open|submit|"
    r"post|put|patch|write|edit|modify|set|add|append|insert|assign|approve|"
    r"reject|cancel|archive|move|rename|upload|save|trigger|execute|run|sync)(?:$|[_\-]|[A-Z])",
    re.I,
)
READONLY_MCP_RE = re.compile(
    r"^(?:get|list|read|search|find|query|fetch|inspect|view|show|describe|count)(?:$|[_\-]|[A-Z])",
    re.I,
)


def is_mutating_mcp_tool(tool_name: str, annotations: dict[str, Any] | None) -> bool:
  """Default-deny MCP classifier: unknown tools require write permissions."""
  raw = tool_name.split("__")[-1]
  if MUTATING_MCP_RE.search(raw):
    return True
  if isinstance(annotations, dict):
    if annotations.get("destructiveHint") is True or annotations.get("readOnlyHint") is False:
      return True
    if annotations.get("readOnlyHint") is True:
      return False
  if READONLY_MCP_RE.search(raw):
    return False
  return True


_SAFE_MATH_FUNCS: dict[str, Any] = {
    "abs": abs,
    "min": min,
    "max": max,
    "round": round,
    "sum": sum,
    "sqrt": math.sqrt,
    "exp": math.exp,
    "log": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "atan2": math.atan2,
    "sinh": math.sinh,
    "cosh": math.cosh,
    "tanh": math.tanh,
    "hypot": math.hypot,
    "radians": math.radians,
    "degrees": math.degrees,
    "ceil": math.ceil,
    "floor": math.floor,
    "fabs": math.fabs,
}
_SAFE_MATH_CONSTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
}
_SAFE_BINOPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}
_SAFE_UNARYOPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def eval_safe_math_expression(expression: str) -> str:
  """Evaluates a pure mathematical expression on Serve with zero container I/O."""
  src = expression.strip()
  if not src or len(src) > 1000:
    raise ValueError("expression must be 1..1000 characters")
  try:
    tree = ast.parse(src, mode="eval")
  except SyntaxError as exc:
    raise ValueError("invalid arithmetic expression") from exc
  nodes = list(ast.walk(tree))
  if len(nodes) > 200:
    raise ValueError("expression exceeds 200 AST nodes")

  def scalar(value: Any) -> int | float:
    if type(value) is int and value.bit_length() <= 4096:
      return value
    if type(value) is float and math.isfinite(value):
      return value
    raise ValueError("expected a finite scalar within the numeric size limit")

  def evaluate(node: ast.AST, depth: int = 0) -> Any:
    if depth > 32:
      raise ValueError("expression nesting exceeds 32 levels")

    def child(part: ast.AST) -> Any:
      return evaluate(part, depth + 1)

    if isinstance(node, ast.Expression):
      return child(node.body)
    if isinstance(node, ast.Constant):
      return scalar(node.value)
    if isinstance(node, ast.Name) and node.id in _SAFE_MATH_CONSTS:
      return _SAFE_MATH_CONSTS[node.id]
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "math":
      if node.attr in _SAFE_MATH_CONSTS:
        return _SAFE_MATH_CONSTS[node.attr]
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARYOPS:
      return scalar(_SAFE_UNARYOPS[type(node.op)](scalar(child(node.operand))))
    if isinstance(node, ast.BinOp):
      left, right = scalar(child(node.left)), scalar(child(node.right))
      if isinstance(node.op, ast.Pow):
        if abs(right) > 1000:
          raise ValueError("exponent magnitude exceeds 1000")
        if type(left) is int and type(right) is int and right >= 0:
          if abs(left) > 1 and left.bit_length() * right > 4096:
            raise ValueError("integer power exceeds the numeric size limit")
        return scalar(left ** right)
      if type(node.op) in _SAFE_BINOPS:
        return scalar(_SAFE_BINOPS[type(node.op)](left, right))
    if isinstance(node, (ast.Tuple, ast.List)):
      if len(node.elts) > 64:
        raise ValueError("sequence too long")
      return [scalar(child(element)) for element in node.elts]
    if isinstance(node, ast.Call):
      if node.keywords:
        raise ValueError("keyword arguments not supported")
      fn_name = ""
      if isinstance(node.func, ast.Name):
        fn_name = node.func.id
      elif isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and node.func.value.id == "math":
        fn_name = node.func.attr
      if fn_name not in _SAFE_MATH_FUNCS:
        raise ValueError("unsupported function")
      values = [child(arg) for arg in node.args]
      if fn_name in {"sum", "min", "max"} and len(values) == 1 and isinstance(values[0], list):
        return scalar(_SAFE_MATH_FUNCS[fn_name](values[0]))
      return scalar(_SAFE_MATH_FUNCS[fn_name](*(scalar(value) for value in values)))
    raise ValueError(f"unsupported syntax {type(node).__name__}")

  return repr(scalar(evaluate(tree)))


def make_tool(
    name: str, description: str, required: list[str], **properties: Any
) -> dict[str, Any]:
  return {
      "type": "function",
      "function": {
          "name": name,
          "description": description,
          "parameters": {
              "type": "object",
              "properties": properties,
              "required": required,
          },
      },
  }


def clip(text: str, limit: int = 18_000) -> str:
  if len(text) <= limit:
    return text
  head = limit * 2 // 3
  return (
      f"{text[:head]}\n[... {len(text) - limit} characters cut"
      f" ...]\n{text[-(limit - head):]}"
  )


def unique_name(name: str, taken: Any) -> str:
  candidate, n = name[:64], 1
  while candidate in taken:
    n += 1
    candidate = f"{name[:63 - len(str(n))]}_{n}"
  return candidate


READ_FILE_TOOL = make_tool(
    "read_file",
    "Read a UTF-8 text file from the task container. Pass optional `start_line`"
    " and `end_line` (1-based, inclusive) to inspect specific sections with"
    " line numbers without loading an entire huge file.",
    ["path"],
    path={"type": "string"},
    start_line={"type": "integer", "description": "Optional 1-based start line."},
    end_line={"type": "integer", "description": "Optional 1-based end line."},
)

LIST_DIR_TOOL = make_tool(
    "list_dir",
    "List files and subdirectories under `path` (read-only, with byte sizes).",
    ["path"],
    path={"type": "string"},
    max_entries={"type": "integer", "description": "Max items (default 150)."},
)

SEARCH_FILES_TOOL = make_tool(
    "search_files",
    "Search text files under `path` for a regex `pattern` (read-only).",
    ["pattern"],
    pattern={"type": "string"},
    path={"type": "string", "description": "Directory or file (default workdir)."},
)

CALC_TOOL = make_tool(
    "calc_expression",
    "Evaluate a pure 64-bit mathematical expression safely with zero container"
    " side effects (supports arithmetic, `sqrt`, `sin`, `cos`, `tan`, `atan2`,"
    " `log`, `log10`, `exp`, `pi`, `hypot`, `radians`, `degrees`, `min`, `max`,"
    " `round`, `sum`).",
    ["expression"],
    expression={"type": "string"},
)

BASH_TOOL = make_tool(
    "bash",
    "Run a bash command in the task container and return exit code and output."
    " Each call starts in workdir; only files persist.",
    ["command"],
    command={"type": "string"},
    timeout_sec={
        "type": "integer",
        "description": "Timeout in seconds (default 120, clamped to phase deadline).",
    },
)

WRITE_TOOLS = [
    make_tool(
        "write_file",
        "Atomically create or overwrite a file in the task container; parent"
        " directories are created automatically.",
        ["path", "content"],
        path={"type": "string"},
        content={"type": "string"},
        append={"type": "boolean"},
    ),
    make_tool(
        "edit_file",
        "Atomically replace exact text in a file. `old_text` must occur once"
        " unless `replace_all` is true.",
        ["path", "old_text", "new_text"],
        path={"type": "string"},
        old_text={"type": "string"},
        new_text={"type": "string"},
        replace_all={"type": "boolean"},
    ),
]

VISUAL_TOOL = make_tool(
    "inspect_visual",
    "Render a PDF page or load a PNG/JPG/WebP engineering drawing or deliverable"
    " plot for visual inspection. Use `crop` ([x0,y0,x1,y1] in 0..1) and"
    " `dpi=250` to inspect fine callouts, title blocks, or schedules.",
    ["path"],
    path={"type": "string"},
    page={"type": "integer"},
    dpi={"type": "integer"},
    crop={"type": "array", "items": {"type": "number"}},
)

LEDGER_TOOL = make_tool(
    "update_ledger",
    "Update the persistent AEGIS Engineering Ledger (authority docs, Hard Gates"
    " G, optimization objectives O', deliverable paths, MCP actions, and"
    " verified numerical decisions).",
    [],
    discipline={"type": "string"},
    unit_system={"type": "string"},
    authority_docs={"type": "array", "items": {"type": "object"}},
    hard_gates={"type": "array", "items": {"type": "object"}},
    objectives={"type": "array", "items": {"type": "object"}},
    deliverables={"type": "array", "items": {"type": "object"}},
    mcp_actions={"type": "array", "items": {"type": "object"}},
    key_decisions={"type": "array", "items": {"type": "string"}},
)

VERIFY_TOOL = make_tool(
    "verify_deliverables",
    "Run fail-closed 4-state deterministic verification on deliverable paths"
    " (ZIP CRC & nested OOXML, XLSX formula/NaN/uncached scan, DOCX tables &"
    " headers, PDF structure, IFC entities, Python AST, and `verify_gates.py`).",
    [],
    paths={"type": "array", "items": {"type": "string"}},
)

MCP_CATALOG_TOOLS = [
    make_tool(
        "mcp_find",
        "Search the task's MCP tools and display parameter schemas.",
        ["query"],
        query={"type": "string"},
    ),
    make_tool(
        "mcp_call",
        "Invoke one of the task's MCP tools by catalog name.",
        ["tool", "arguments"],
        tool={"type": "string"},
        arguments={"type": "object"},
    ),
]

CONCURRENT_SAFE_TOOLS = frozenset({
    "read_file",
    "list_dir",
    "search_files",
    "calc_expression",
    "inspect_visual",
    "mcp_find",
})


class MCPServer(taskbridge.MCPClient):
  """Deadline-aware MCP client with automatic session re-handshake."""

  def __init__(self, session: taskbridge.Session, spec: dict[str, Any]):
    super().__init__(
        session, spec["url"], client="chaotic-era-aegis", timeout_sec=60
    )
    self.name = spec["name"]
    self.tools: list[dict[str, Any]] = []

  async def start(self, timeout_sec: int = 20, *, deadline_mono: float | None = None) -> None:
    prev = self.timeout_sec
    self.timeout_sec = max(1, min(timeout_sec, 60))
    try:
      await self.initialize(deadline_mono=deadline_mono)
      self.tools = await self.list_tools(max_pages=MCP_MAX_PAGES, deadline_mono=deadline_mono)
    finally:
      self.timeout_sec = prev

  async def call(
      self,
      name: str,
      arguments: dict[str, Any],
      *,
      timeout_sec: int = 90,
      max_chars: int = 18_000,
      mutating: bool = True,
      deadline_mono: float | None = None,
  ) -> str:
    prev = self.timeout_sec
    self.timeout_sec = max(2, min(timeout_sec, 300))
    try:
      try:
        result = await self.call_tool(name, arguments, deadline_mono=deadline_mono)
      except taskbridge.MCPError as exc:
        # Re-initialize once if MCP session expired (HTTP 404 / session invalid).
        if not mutating and "HTTP 404" in str(exc):
          self.headers.pop("Mcp-Session-Id", None)
          await self.initialize(deadline_mono=deadline_mono)
          result = await self.call_tool(name, arguments, deadline_mono=deadline_mono)
        else:
          raise
    finally:
      self.timeout_sec = prev

    parts = []
    content = (
        result.get("content") if isinstance(result.get("content"), list) else []
    )
    for item in content:
      kind = item.get("type") if isinstance(item, dict) else None
      if kind == "text":
        parts.append(str(item.get("text", "")))
      elif kind in ("resource", "resource_link"):
        parts.append(json.dumps(item)[:max_chars])
      elif kind == "image":
        mime = item.get("mimeType", "image/*")
        b64_len = len(str(item.get("data") or ""))
        parts.append(f"[MCP image content ({mime}, base64_len={b64_len})]")
      else:
        parts.append(json.dumps(item)[:max_chars])
    if not parts and result.get("structuredContent") is not None:
      parts.append(json.dumps(result["structuredContent"])[:max_chars])
    text = "\n".join(parts) or "(no content)"
    return f"error: {text}" if result.get("isError") else text


class ToolExecutor:
  """Manages container, visual, ledger, verification, and MCP tools."""

  def __init__(
      self,
      session: taskbridge.Session,
      cfg: HarnessConfig,
      ledger: EngineeringLedger,
      telemetry: TelemetryStats,
      tx: DeliverableTransactionManager,
  ) -> None:
    self.session = session
    self.cfg = cfg
    self.ledger = ledger
    self.telemetry = telemetry
    self.tx = tx
    self.mcp: dict[str, tuple[MCPServer, dict[str, Any], bool]] = {}
    self.mcp_use_catalog = False
    self.mcp_summary: list[dict[str, Any]] = []
    self._spill_counter = 0
    self._visual_counter = 0
    self._task_visual_bytes = 0
    self._sem = asyncio.Semaphore(cfg.max_parallel_tool_calls)

  async def connect_mcp(self, deadline_mono: float | None = None) -> str:
    """Connects to declared MCP servers under a strict discovery time budget."""
    if not self.session.mcp_servers:
      return ""
    disc_deadline = time.monotonic() + MCP_DISCOVERY_TOTAL_BUDGET_SEC
    if deadline_mono is not None:
      disc_deadline = min(disc_deadline, deadline_mono)

    for spec in self.session.mcp_servers:
      rem = disc_deadline - time.monotonic()
      if rem < 3.0:
        await self.session.log(safe_event("mcp_discovery_budget_exhausted"))
        break
      server = MCPServer(self.session, spec)
      per_srv = max(3, int(min(MCP_DISCOVERY_PER_SERVER_SEC, rem)))
      try:
        await server.start(timeout_sec=per_srv, deadline_mono=min(disc_deadline, time.monotonic() + per_srv))
      except (taskbridge.TaskError, RuntimeError, ValueError, asyncio.TimeoutError) as exc:
        await self.session.log(
            safe_event(
                "mcp_server_unavailable",
                server=server.name,
                exc_type=type(exc).__name__,
            )
        )
        continue
      for t in server.tools:
        raw_name = re.sub(r"[^A-Za-z0-9_-]", "_", f"{server.name}__{t['name']}")
        mutating = is_mutating_mcp_tool(t["name"], t.get("annotations"))
        self.mcp[unique_name(raw_name, self.mcp)] = (server, t, mutating)
      self.mcp_summary.append({
          "name": server.name,
          "tool_count": len(server.tools),
      })
      await self.session.log(
          safe_event(
              "mcp_server_connected",
              tool_count=len(server.tools),
          )
      )

    if not self.mcp:
      return ""

    all_fns = self._build_mcp_functions(allow_write=True)
    if (
        len(json.dumps(all_fns)) <= self.cfg.direct_mcp_chars
        and 10 + len(all_fns) <= self.cfg.max_tools
    ):
      self.mcp_use_catalog = False
    else:
      self.mcp_use_catalog = True
    return self.mcp_prompt_section(allow_write=True)

  def _build_mcp_functions(self, *, allow_write: bool) -> list[dict[str, Any]]:
    fns = []
    for name, (_, t, mutating) in self.mcp.items():
      if not allow_write and mutating:
        continue
      fns.append({
          "type": "function",
          "function": {
              "name": name,
              "description": (t.get("description") or t["name"])[:1024],
              "parameters": (
                  {
                      k: v
                      for k, v in (t.get("inputSchema") or {}).items()
                      if k != "$schema"
                  }
                  or {"type": "object", "properties": {}}
              ),
          },
      })
    return fns

  def mcp_prompt_section(self, *, allow_write: bool) -> str:
    if not self.mcp:
      return ""
    if not self.mcp_use_catalog:
      note = " (read-only MCP tools only in this phase)" if not allow_write else ""
      return f"\n\nThe task exposes application MCP tools named `<server>__<tool>`{note}."
    by_server: dict[str, list[str]] = {}
    for name, (server, _, mutating) in self.mcp.items():
      if not allow_write and mutating:
        continue
      by_server.setdefault(server.name, []).append(name)
    # Compact summary capped to <= 120 names per server so huge catalogs don't bloat prefix!
    lines = []
    for s, names in by_server.items():
      sample = ", ".join(names[:120])
      more = f" (+{len(names) - 120} more via mcp_find)" if len(names) > 120 else ""
      lines.append(f"- `{s}` ({len(names)} tools): {sample}{more}")
    return (
        "\n\nThe task exposes application MCP tools. Call `mcp_find` to inspect"
        " parameter schemas, then `mcp_call` to execute:\n" + "\n".join(lines)
    )

  def toolset(
      self,
      *,
      allow_write: bool,
      include_ledger: bool,
      include_verify: bool,
      include_vision: bool,
      include_mcp: bool = True,
  ) -> list[dict[str, Any]]:
    """Constructs the phase-appropriate tool schema list."""
    tools = [READ_FILE_TOOL, LIST_DIR_TOOL, SEARCH_FILES_TOOL, CALC_TOOL]
    staging = self.tx.active_candidate is not None
    if allow_write:
      tools.extend(WRITE_TOOLS)
      if not staging:
        tools.insert(0, BASH_TOOL)
    if include_vision:
      tools.append(VISUAL_TOOL)
    if include_ledger and not staging:
      tools.append(LEDGER_TOOL)
    if include_verify:
      tools.append(VERIFY_TOOL)
    if include_mcp and self.mcp:
      if self.mcp_use_catalog:
        tools += MCP_CATALOG_TOOLS
      else:
        tools += self._build_mcp_functions(allow_write=allow_write and not staging)
    return tools

  def resolve_path(self, path: str) -> str:
    return (
        path
        if path.startswith("/")
        else posixpath.join(self.session.workdir, path)
    )

  @staticmethod
  def _remaining_sec(deadline_mono: float | None, default_cap: int = 120) -> int:
    if deadline_mono is None:
      return default_cap
    rem = int(deadline_mono - time.monotonic())
    return max(1, min(default_cap, rem))

  async def execute_batch(
      self,
      calls: list[dict[str, Any]],
      parsed_args: list[dict[str, Any] | str],
      *,
      allow_write: bool,
      deadline_mono: float | None,
      length_cut: bool,
      max_output: int,
      allow_spill: bool = True,
  ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Executes tool calls respecting strict phase `deadline_mono` & per-turn visual caps."""
    can_parallel = (
        self.cfg.enable_parallel_tools
        and len(calls) > 1
        and all(c["name"] in CONCURRENT_SAFE_TOOLS for c in calls)
    )

    async def run_one(
        call: dict[str, Any], args: dict[str, Any] | str
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
      if isinstance(args, str):
        err = args
        if length_cut:
          err += (
              f" Your reply hit the {max_output}-token output limit; write"
              " large files in smaller chunks."
          )
        return (
            {"role": "tool", "tool_call_id": call["id"], "content": err},
            None,
        )
      if deadline_mono is not None and time.monotonic() >= deadline_mono:
        return (
            {
                "role": "tool",
                "tool_call_id": call["id"],
                "content": "error: phase time budget expired before this tool call could run",
            },
            None,
        )
      async with self._sem:
        if deadline_mono is not None and time.monotonic() >= deadline_mono:
          return (
              {
                  "role": "tool",
                  "tool_call_id": call["id"],
                  "content": "error: phase time budget expired before this tool call could run",
              },
              None,
          )
        text, img = await self._dispatch(
            call["name"],
            args,
            allow_write=allow_write,
            deadline_mono=deadline_mono,
            allow_spill=allow_spill,
        )
      return (
          {"role": "tool", "tool_call_id": call["id"], "content": text},
          img,
      )

    if can_parallel:
      pairs = await asyncio.gather(
          *(run_one(c, a) for c, a in zip(calls, parsed_args))
      )
    else:
      pairs = []
      for c, a in zip(calls, parsed_args):
        pairs.append(await run_one(c, a))

    tool_msgs = [p[0] for p in pairs]
    images = [p[1] for p in pairs if p[1] is not None]
    if len(images) > self.cfg.max_images_per_turn:
      images = images[-self.cfg.max_images_per_turn :]
    return tool_msgs, images

  async def _dispatch(
      self,
      name: str,
      args: dict[str, Any],
      *,
      allow_write: bool,
      deadline_mono: float | None,
      allow_spill: bool,
  ) -> tuple[str, dict[str, Any] | None]:
    t0 = time.monotonic()
    tool_category = name if name in ALLOWED_TOOLS else "mcp_tool" if name in self.mcp else "unknown"
    self.telemetry.tool_counts[tool_category] = self.telemetry.tool_counts.get(tool_category, 0) + 1
    staging = self.tx.active_candidate is not None
    status = "ok"
    out_text = ""
    img_payload: dict[str, Any] | None = None

    try:
      if name == "mcp_find":
        out_text = self._find_mcp(str(args.get("query", "")), allow_write=allow_write and not staging)

      elif name == "mcp_call" or name in self.mcp:
        if name == "mcp_call":
          target = str(args.get("tool", ""))
          mcp_args = args.get("arguments") or {}
          if isinstance(mcp_args, str):
            mcp_args = json.loads(mcp_args)
        else:
          target = name
          mcp_args = args
        if target not in self.mcp:
          status = "err_unknown_mcp"
          out_text = f"error: no MCP tool named {target!r}; call mcp_find"
        else:
          server, tool_def, mutating = self.mcp[target]
          if (not allow_write or staging) and mutating:
            status = "err_readonly_blocked"
            out_text = (
                f"error: MCP tool {target!r} mutates state and is blocked in"
                " this read-only phase"
            )
          else:
            out_text = await self._invoke_mcp(
                server,
                tool_def,
                mcp_args,
                mutating=mutating,
                deadline_mono=deadline_mono,
                allow_spill=allow_spill,
            )

      elif name == "bash":
        if not allow_write or staging:
          status = "err_readonly_blocked"
          out_text = "error: unrestricted shell is unavailable in this phase"
        else:
          out_text = await self._bash(
              str(args["command"]),
              int(args.get("timeout_sec") or 120),
              deadline_mono,
          )
          out_text = await self._maybe_spill(out_text, allow_spill, deadline_mono)

      elif name == "read_file":
        out_text = await self._read_file(
            str(args["path"]),
            args.get("start_line"),
            args.get("end_line"),
            deadline_mono,
        )
        out_text = await self._maybe_spill(out_text, allow_spill, deadline_mono)

      elif name == "list_dir":
        out_text = await self._list_dir(
            str(args.get("path") or self.session.workdir),
            int(args.get("max_entries") or 150),
            deadline_mono,
        )

      elif name == "search_files":
        out_text = await self._search_files(
            str(args["pattern"]),
            str(args.get("path") or self.session.workdir),
            deadline_mono,
        )

      elif name == "calc_expression":
        out_text = eval_safe_math_expression(str(args["expression"]))

      elif name == "write_file":
        if not allow_write:
          status = "err_readonly_blocked"
          out_text = "error: write_file is disabled in this read-only phase"
        else:
          out_text = await self._write_file(
              str(args["path"]),
              str(args["content"]),
              bool(args.get("append")),
              deadline_mono,
          )

      elif name == "edit_file":
        if not allow_write:
          status = "err_readonly_blocked"
          out_text = "error: edit_file is disabled in this read-only phase"
        else:
          out_text = await self._edit_file(
              str(args["path"]),
              str(args["old_text"]),
              str(args["new_text"]),
              bool(args.get("replace_all")),
              deadline_mono,
          )

      elif name == "inspect_visual":
        rem_visual_budget = self.cfg.max_task_visual_bytes - self._task_visual_bytes
        if rem_visual_budget <= 0:
          status = "err_visual_budget"
          out_text = (
              "error: task visual byte budget reached; inspect remaining files"
              " using Python/text tools"
          )
        else:
          reserved = min(MAX_IMAGE_BYTES, rem_visual_budget)
          self._task_visual_bytes += reserved
          try:
            self._visual_counter += 1
            self.telemetry.vision_inspections += 1
            t_rem = self._remaining_sec(deadline_mono, 75)
            out_text, img_payload = await render_and_encode(
                session=self.session,
                state_dir=self.cfg.state_dir,
                path=self.tx.map_read_path(self.resolve_path(str(args["path"]))),
                page=int(args.get("page") or 1),
                dpi=int(args.get("dpi") or 150),
                crop=args.get("crop"),
                call_idx=self._visual_counter,
                timeout_sec=t_rem,
                deadline_mono=deadline_mono,
            )
            if img_payload:
              actual_b = int(img_payload.get("bytes") or 0)
              if (self._task_visual_bytes - reserved + actual_b) > self.cfg.max_task_visual_bytes:
                img_payload = None
                status = "err_visual_budget"
                out_text = (
                    "error: rendered image exceeds remaining task visual byte"
                    " budget; inspect remaining files using text tools"
                )
              else:
                self._task_visual_bytes += actual_b
          finally:
            self._task_visual_bytes -= reserved

      elif name == "update_ledger":
        if staging:
          out_text = "error: the candidate cannot change the verified contract"
        elif not allow_write and not args.keys() <= {
            "authority_docs", "discipline", "unit_system", "hard_gates",
            "objectives", "deliverables", "mcp_actions", "key_decisions",
        }:
          out_text = "error: unsupported ledger fields"
        else:
          out_text = self.ledger.apply_patch(args)
          await self.ledger.save(self.session, self.cfg.state_dir, deadline_mono=deadline_mono)

      elif name == "verify_deliverables":
        raw_paths = args.get("paths") or self.ledger.deliverable_paths()
        overlay = self.tx.candidate_overlay_dir()
        paths = [self.resolve_path(str(p)) for p in raw_paths]
        if staging:
          paths = list(self.tx.active_candidate.base_checkpoint.tracked_roots)
        report = await run_deterministic_verification(
            self.session, self.cfg.state_dir, self.tx.map_candidate_verify_paths(paths),
            run_gates=allow_write and not staging,
            expect_files=True, deadline_mono=deadline_mono,
            roots=(overlay,) if overlay else self.tx.allowed_roots,
            required_gates=tuple(g["id"] for g in self.ledger.hard_gates),
            required_objectives=tuple(o["id"] for o in self.ledger.objectives),
        )
        out_text = clip(format_verification_report(report), self.cfg.tool_result_chars)

      else:
        status = "err_unknown_tool"
        out_text = f"error: unknown tool {name!r}"

    except asyncio.TimeoutError as exc:
      status = "err_timeout"
      out_text = f"error: {exc}"
    except taskbridge.TaskError as exc:
      status = "err_task"
      out_text = f"error: {exc}"
    except (
        AttributeError,
        KeyError,
        TypeError,
        ValueError,
        RuntimeError,
        ZeroDivisionError,
        OverflowError,
    ) as exc:
      status = "err_exception"
      out_text = f"error: {type(exc).__name__}: {exc}"

    elapsed_ms = int((time.monotonic() - t0) * 1000)
    await self.session.log(
        safe_event(
            "tool_exec",
            tool=name,
            status=status,
            out_chars=len(out_text),
            has_image=bool(img_payload),
            ms=elapsed_ms,
        )
    )
    return out_text, img_payload

  async def _invoke_mcp(
      self,
      server: MCPServer,
      tool_def: dict[str, Any],
      mcp_args: dict[str, Any],
      *,
      mutating: bool,
      deadline_mono: float | None,
      allow_spill: bool,
  ) -> str:
    t_name = tool_def["name"]
    prior = self.ledger.find_mcp_receipt(server.name, t_name, mcp_args) if mutating else None
    if prior and prior.get("status") == "UNKNOWN_TIMEOUT":
      return "error: prior action outcome is unknown; confirm application state before proceeding"
    if prior and prior.get("status") == "OK":
      return f"notice: identical action already confirmed ({prior['receipt_id']})"

    t_rem = self._remaining_sec(deadline_mono, 120)
    try:
      out = await server.call(
          t_name,
          mcp_args,
          timeout_sec=t_rem,
          max_chars=self.cfg.tool_result_chars,
          mutating=mutating,
          deadline_mono=deadline_mono,
      )
    except (taskbridge.TaskError, taskbridge.MCPError, asyncio.TimeoutError):
      if mutating:
        self.ledger.record_mcp_receipt(
            server.name, t_name, mcp_args, "UNKNOWN_TIMEOUT"
        )
        await self.ledger.save(self.session, self.cfg.state_dir, deadline_mono=deadline_mono)
      raise

    if mutating:
      st = "ERROR" if out.startswith("error:") else "OK"
      self.ledger.record_mcp_receipt(server.name, t_name, mcp_args, st)
      await self.ledger.save(self.session, self.cfg.state_dir, deadline_mono=deadline_mono)
    return await self._maybe_spill(out, allow_spill, deadline_mono)

  async def _maybe_spill(
      self, text: str, allow_spill: bool, deadline_mono: float | None
  ) -> str:
    if len(text) <= self.cfg.spill_threshold_chars:
      return text
    if not allow_spill or (
        deadline_mono is not None and deadline_mono - time.monotonic() < 5.0
    ):
      return clip(text, self.cfg.tool_result_chars)
    self._spill_counter += 1
    spill_path = f"{self.cfg.state_dir}/outputs/out_{self._spill_counter}.txt"
    try:
      await self.session.write_file(spill_path, text, deadline_mono=deadline_mono)
      line_count = text.count("\n") + 1
      preview = clip(text, self.cfg.tool_result_chars - 300)
      return (
          f"{preview}\n\n[Full output ({len(text)} chars, {line_count} lines)"
          f" saved to `{spill_path}` — inspect specific ranges with `read_file`"
          " (`start_line`/`end_line`) or `search_files`.]"
      )
    except taskbridge.TaskError:
      return clip(text, self.cfg.tool_result_chars)

  async def _bash(
      self, command: str, timeout_sec: int, deadline_mono: float | None
  ) -> str:
    exec_cap = int(self.session.limits.get("exec_timeout_sec") or 600)
    phase_cap = self._remaining_sec(deadline_mono, exec_cap)
    cap = min(exec_cap, phase_cap)
    res = await self.session.exec(
        command, taskbridge.positive_int(timeout_sec, min(120, cap), cap), deadline_mono=deadline_mono
    )
    # Check whether bash modified any previously verified deliverables so stale
    # gate PASS markers are invalidated immediately!
    if self.ledger.verified_digest and self.ledger.deliverable_paths():
      rem = self._remaining_sec(deadline_mono, 30)
      if rem >= 8:
        h = await self.tx.hash_deliverables(
            self.ledger.deliverable_paths(), timeout_sec=min(20, rem), deadline_mono=deadline_mono
        )
        if h.get("ok"):
          self.ledger.invalidate_if_digest_changed(
              str(h.get("aggregate_digest") or "")
          )
    note = " (timed out)" if res.get("timed_out") else ""
    return (
        f"exit code {res['exit_code']}{note}\n"
        f"{res['output'] or '(no output)'}"
    )

  async def _read_file(
      self,
      path: str,
      start_line: int | None = None,
      end_line: int | None = None,
      deadline_mono: float | None = None,
  ) -> str:
    resolved = self.tx.map_read_path(self.resolve_path(path))
    data = await self.session.read_file(resolved, deadline_mono=deadline_mono)
    if b"\0" in data[:8192]:
      return (
          f"{path} is a binary file ({len(data)} bytes). Use `inspect_visual`"
          " for PDF/images, or Python libraries (`openpyxl`, `docx`,"
          " `ifcopenshell`, `ezdxf`, `fitz`, `zipfile`) to inspect it."
      )
    text = data.decode("utf-8", "replace")
    if not text:
      return "(empty file)"
    if start_line is None and end_line is None:
      return text
    lines = text.splitlines()
    total = len(lines)
    s = max(1, int(start_line or 1))
    e = min(total, int(end_line or min(total, s + 299)))
    if s > total:
      return f"(file {path} has {total} lines; start_line {s} > {total})"
    numbered = "\n".join(f"{ln_no}: {lines[ln_no - 1]}" for ln_no in range(s, e + 1))
    return f"[{path} lines {s}..{e} of {total}]\n{numbered}"

  async def _list_dir(
      self, path: str, max_entries: int, deadline_mono: float | None
  ) -> str:
    resolved = self.tx.map_read_path(self.resolve_path(path))
    max_entries = max(10, min(500, max_entries))
    py = (
        "import os, sys; p, lim = sys.argv[1], int(sys.argv[2]); "
        "items = sorted(os.listdir(p)) if os.path.isdir(p) else None; "
        "print('NOT_DIR' if items is None else '\\n'.join("
        "f'{n}/' if os.path.isdir(os.path.join(p, n)) else f'{n} ({os.path.getsize(os.path.join(p, n))} B)' "
        "for n in items[:lim]))"
    )
    cmd = f"python3 -c {shlex.quote(py)} {shlex.quote(resolved)} {max_entries}"
    res = await self.session.exec(cmd, timeout_sec=self._remaining_sec(deadline_mono, 30), deadline_mono=deadline_mono)
    return clip(res.get("output") or "(empty)", self.cfg.tool_result_chars)

  async def _search_files(
      self, pattern: str, path: str, deadline_mono: float | None
  ) -> str:
    resolved = self.tx.map_read_path(self.resolve_path(path))
    py = r"""
import os, re, sys
pat, root = re.compile(sys.argv[1], re.I), sys.argv[2]
hits = []
targets = [root] if os.path.isfile(root) else [
    os.path.join(c, n)
    for c, dirs, names in os.walk(root)
    if not dirs.__setitem__(slice(None), [d for d in dirs if d not in {'.git', '__pycache__', '.aegis_state'}])
    for n in sorted(names)
]
for fp in targets[:600]:
    try:
        if os.path.getsize(fp) > 8_000_000:
            continue
        raw = open(fp, 'rb').read(4096)
        if b'\0' in raw:
            continue
        for idx, line in enumerate(open(fp, 'r', encoding='utf-8', errors='replace'), 1):
            if pat.search(line):
                hits.append(f"{fp}:{idx}: {line.strip()[:220]}")
                if len(hits) >= 120:
                    break
    except OSError:
        pass
    if len(hits) >= 120:
        break
print("\n".join(hits) if hits else "(no matches)")
"""
    cmd = (
        f"python3 -c {shlex.quote(py)} {shlex.quote(pattern)} {shlex.quote(resolved)}"
    )
    res = await self.session.exec(cmd, timeout_sec=self._remaining_sec(deadline_mono, 45), deadline_mono=deadline_mono)
    return clip(res.get("output") or "(no matches)", self.cfg.tool_result_chars)

  async def _write_file(
      self,
      path: str,
      content: str,
      append: bool,
      deadline_mono: float | None,
  ) -> str:
    resolved = self.tx.map_write_path(self.resolve_path(path))
    t_rem = self._remaining_sec(deadline_mono, 90)
    size = await atomic_write_file(
        self.session,
        self.cfg.state_dir,
        resolved,
        content,
        allowed_roots=self.tx.allowed_roots,
        append=append,
        timeout_sec=t_rem, deadline_mono=deadline_mono,
    )
    if self.tx.active_candidate is None and any(
        resolved == p or resolved.startswith(p.rstrip("/") + "/")
        for p in self.ledger.deliverable_paths()
    ):
      self.ledger.invalidate_if_digest_changed("dirty")
    return f"{path} now holds {size} bytes"

  async def _edit_file(
      self,
      path: str,
      old_text: str,
      new_text: str,
      replace_all: bool,
      deadline_mono: float | None,
  ) -> str:
    resolved = self.tx.map_write_path(self.resolve_path(path))
    text = (await self.session.read_file(resolved, deadline_mono=deadline_mono)).decode("utf-8")
    if not old_text:
      return "error: old_text must not be empty"
    count = text.count(old_text)
    if count == 0:
      # Safe fallback: try matching with trailing spaces normalized per line.
      norm_lines = [ln.rstrip() for ln in text.splitlines()]
      old_lines = [ln.rstrip() for ln in old_text.splitlines()]
      matches = [
          idx
          for idx in range(len(norm_lines) - len(old_lines) + 1)
          if norm_lines[idx : idx + len(old_lines)] == old_lines
      ]
      if len(matches) == 1:
        orig_lines = text.splitlines(keepends=True)
        m_start = matches[0]
        m_end = m_start + len(old_lines)
        ending = "\n" if not orig_lines or orig_lines[0].endswith("\n") else ""
        rep = new_text + (ending if not new_text.endswith("\n") and orig_lines[m_end - 1].endswith("\n") else "")
        updated = "".join(orig_lines[:m_start]) + rep + "".join(orig_lines[m_end:])
        result = f"replaced 1 whitespace-normalized block at line {m_start + 1} in {path}"
      else:
        return (
            f"error: old_text was not found in {path}; read the target lines with"
            " `read_file(path, start_line, end_line)` first"
        )
    elif count > 1 and not replace_all:
      return (
          f"error: old_text occurs {count} times in {path}; add surrounding"
          " lines to make it unique or set replace_all=true"
      )
    else:
      updated = text.replace(old_text, new_text, -1 if replace_all else 1)
      result = f"replaced {count if replace_all else 1} occurrence(s) in {path}"
    await atomic_write_file(
        self.session,
        self.cfg.state_dir,
        resolved,
        updated,
        allowed_roots=self.tx.allowed_roots,
        append=False,
        timeout_sec=self._remaining_sec(deadline_mono, 90), deadline_mono=deadline_mono,
    )
    if self.tx.active_candidate is None and any(
        resolved == p or resolved.startswith(p.rstrip("/") + "/")
        for p in self.ledger.deliverable_paths()
    ):
      self.ledger.invalidate_if_digest_changed("dirty")
    return result

  def _find_mcp(self, query: str, *, allow_write: bool) -> str:
    words = [w for w in re.split(r"[^a-z0-9]+", query.lower()) if w]
    candidates = [
        (name, pair)
        for name, pair in self.mcp.items()
        if allow_write or not pair[2]
    ]

    def score(item: tuple[str, tuple[MCPServer, dict[str, Any], bool]]) -> int:
      name, (_, t, _) = item
      text = f"{name} {t.get('description') or ''}".lower()
      return (
          (query == name) * 100
          + sum(w in name.lower() for w in words) * 3
          + sum(w in text for w in words)
      )

    best = [
        item
        for item in sorted(candidates, key=score, reverse=True)[:8]
        if score(item) > 0
    ]
    if not best:
      return f"no permitted MCP tool matches {query!r}"
    found = []
    for name, (_, t, mutating) in best:
      schema_str = json.dumps(t.get("inputSchema") or {})
      # Strictly cap individual schema so even the first item never overflows!
      max_schema = max(2000, self.cfg.tool_result_chars - 600)
      if len(schema_str) > max_schema:
        schema_str = schema_str[:max_schema] + "...[schema truncated]"
      tag = " [mutating]" if mutating else " [read-only]"
      found.append(
          f"{name}{tag}: {(t.get('description') or '')[:400]}\nparameters:"
          f" {schema_str}"
      )
    while len(found) > 1 and len("\n\n".join(found)) > self.cfg.tool_result_chars:
      found.pop()
    return "\n\n".join(found)
