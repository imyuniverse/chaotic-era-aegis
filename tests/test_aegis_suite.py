# Copyright 2026 Team Chaotic Era
# Licensed under the Apache License, Version 2.0.

"""AEGIS v2.0 Full Unit, Red-Team Regression & E2E Protocol Conformance Suite.

Covers all 9 mandatory audit regression categories:
1. Monotonic phase deadlines & bounded wrap-up (no budget starvation)
2. Transactional baseline/candidate staging, runtime gate-lock & auto-rollback
3. Fail-closed 4-state deterministic verifier (OOXML/PDF/ZIP/IFC/gate veto)
4. Atomic logical-turn compaction & adjacent-user role normalization
5. Multi-model streaming edge cases, finite 400-remedy diffing & dynamic vision drop
6. Cancel race priority, frozen verified summary, 8-slot gate & 2^53-1 usage bounds
7. Read-only phase isolation, MCP 4xx notification errors & idempotent MCP receipts
8. Vision pixel/image budgets, magic-byte MIME, encrypted PDF & recon fail-safe
9. Fair-Play zero-leakage redacted logging & official `results.json` trial analytics
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest
import websockets

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

import taskbridge  # noqa: E402
from aegis.config import HarnessConfig, resolve_model_profile  # noqa: E402
from aegis.ledger import EngineeringLedger  # noqa: E402
from aegis.llm_client import (  # noqa: E402
    Reply,
    mark_cache_breakpoints,
    normalize_messages_for_send,
    strip_all_images,
    thinking_blocks,
)
from aegis.orchestrator import (  # noqa: E402
    AEGISOrchestrator,
    group_logical_turns,
)
from aegis.recon import RECON_PY, ReconReport  # noqa: E402
from aegis.verifier_checks import VERIFY_PY  # noqa: E402
from aegis.vision import (  # noqa: E402
    RENDER_SCRIPT,
    evict_old_images,
    is_visual_attachment_message,
    make_visual_user_message,
)
from tools.analyze_runs import parse_run  # noqa: E402
from tools.generate_figures import compute_pareto_frontier  # noqa: E402


def _make_minimal_docx(body_text: str, table_text: str = "", header_text: str = "") -> bytes:
  buf = io.BytesIO()
  with zipfile.ZipFile(buf, "w") as zf:
    zf.writestr(
        "[Content_Types].xml",
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"></Types>',
    )
    tbl_xml = (
        f"<w:tbl><w:tr><w:tc><w:p><w:r><w:t>{table_text}</w:t></w:r></w:p></w:tc></w:tr></w:tbl>"
        if table_text
        else ""
    )
    zf.writestr(
        "word/document.xml",
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body><w:p><w:r><w:t>{body_text}</w:t></w:r></w:p>{tbl_xml}</w:body></w:document>",
    )
    if header_text:
      zf.writestr(
          "word/header1.xml",
          '<?xml version="1.0" encoding="UTF-8"?>'
          '<w:hdr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
          f"<w:p><w:r><w:t>{header_text}</w:t></w:r></w:p></w:hdr>",
      )
  return buf.getvalue()


def _make_minimal_xlsx(*, error_cell: str | None = None, uncached_formula: bool = False) -> bytes:
  buf = io.BytesIO()
  with zipfile.ZipFile(buf, "w") as zf:
    zf.writestr("[Content_Types].xml", "<Types></Types>")
    zf.writestr("xl/workbook.xml", "<workbook></workbook>")
    if error_cell:
      cell_xml = f'<c r="B2" t="e"><f>1/0</f><v>{error_cell}</v></c>'
    elif uncached_formula:
      cell_xml = '<c r="B2"><f>SUM(A1:A5)</f></c>'
    else:
      cell_xml = '<c r="B2"><f>SUM(A1:A5)</f><v>42.5</v></c>'
    zf.writestr(
        "xl/worksheets/sheet1.xml",
        f'<worksheet><sheetData><row r="1"><c r="A1"><v>10</v></c>{cell_xml}</row></sheetData></worksheet>',
    )
  return buf.getvalue()


def _make_valid_pdf(text: str = "Engineering Calc") -> bytes:
  return (
      b"%PDF-1.4\n"
      b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"
      b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n"
      b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >> endobj\n"
      + f"% {text}\n".encode()
      + b"trailer << /Root 1 0 R >>\n%%EOF\n"
  )


# ── 1. Cross-Model Capability Matrix & Profile Clamping ─────────────────────


@pytest.mark.parametrize(
    "model_id,expected_effort,expected_vision,expected_cache,expected_tok_field",
    [
        ("gemini-4-neon", "high", True, False, "max_completion_tokens"),
        ("gemini-4-argon", "high", True, False, "max_completion_tokens"),
        ("gemini-4-carbon", "high", True, False, "max_completion_tokens"),
        ("gemini-4-hydrogen", "high", True, False, "max_completion_tokens"),
        ("gemini-3.8-flash", "high", True, False, "max_completion_tokens"),
        ("gemini-3.1-pro-preview", "high", True, False, "max_completion_tokens"),
        ("claude-opus-5-5", "max", True, True, "max_tokens"),
        ("gpt-oss-120b", "high", False, False, "max_completion_tokens"),
        ("glm-5.2", "max", False, False, "max_completion_tokens"),
        ("gemma-4-26b", None, True, False, "max_completion_tokens"),
        ("llama-4-maverick", None, True, False, "max_completion_tokens"),
    ],
)
def test_all_11_google_cloud_models(
    model_id: str,
    expected_effort: str | None,
    expected_vision: bool,
    expected_cache: bool,
    expected_tok_field: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
  profile = resolve_model_profile(model_id)
  assert profile.default_effort == expected_effort
  assert profile.supports_vision == expected_vision
  assert profile.explicit_cache_control == expected_cache
  assert profile.preferred_token_field == expected_tok_field
  assert profile.default_compact_at < profile.default_context_window

  # Invalid effort override (e.g. "max" on Gemini 4) must clamp safely to "high"!
  monkeypatch.setenv("MODEL_NAME", model_id)
  monkeypatch.setenv("MODEL_BASE_URL", "http://127.0.0.1:4000/v1")
  monkeypatch.setenv("AEGIS_REASONING_EFFORT", "max")
  cfg = HarnessConfig.from_env(require_endpoint=True)
  if model_id.startswith("gemini"):
    assert cfg.reasoning_effort == "high"
  assert cfg.compact_at_tokens < profile.default_context_window


@pytest.mark.parametrize("name", ["qwen3:8b", "openai-compatible/qwen3:8b"])
def test_local_ollama_context_budget(name, monkeypatch):
  from aegis.llm_client import LLMClient, CONTEXT_MARGIN
  monkeypatch.setenv("MODEL_NAME", name)
  for var in ("AEGIS_COMPACT_AT_TOKENS", "COMPACT_AT_TOKENS", "AEGIS_MAX_OUTPUT_TOKENS",
              "MAX_OUTPUT_TOKENS", "AEGIS_REASONING_EFFORT", "REASONING_EFFORT"):
    monkeypatch.delenv(var, raising=False)
  cfg = HarnessConfig.from_env()
  client = LLMClient(None, cfg, None, openai_client=object())
  assert not cfg.enable_vision and cfg.reasoning_effort is None
  assert client.compact_threshold() == 24_000
  assert client.output_ceiling == 8_192
  assert client.compact_threshold() + client.output_ceiling + CONTEXT_MARGIN < client.context_window == 40_960


def test_missing_endpoint_fails_fast(monkeypatch: pytest.MonkeyPatch) -> None:
  monkeypatch.delenv("MODEL_NAME", raising=False)
  monkeypatch.delenv("MODEL_BASE_URL", raising=False)
  monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
  with pytest.raises(RuntimeError):
    HarnessConfig.from_env(require_endpoint=True)


# ── 2. Streaming Edge Cases, Claude Thinking, Gemini Signatures & Normalizer ─


def test_gemini_duplicate_call_names_and_delayed_signatures() -> None:
  class FakeFn:
    def __init__(self, name: str, arguments: str, extra: dict[str, Any] | None = None):
      self.name = name
      self.arguments = arguments
      self.model_extra = extra or {}

  class FakeCall:
    def __init__(self, idx: int | None, cid: str, fn: FakeFn, extra: dict[str, Any] | None = None):
      self.index = idx
      self.id = cid
      self.function = fn
      self.model_extra = extra or {}

  r = Reply()
  # Two same-named `read_file` calls reusing dummy id "dup" and delayed signature!
  r.add_call(FakeCall(0, "dup", FakeFn("read_file", '{"path": "a.txt"}')))
  r.add_call(
      FakeCall(
          0,
          "",
          FakeFn("", ""),
          {"extra_content": {"google": {"thought_signature": "SIG_1"}}},
      )
  )
  r.add_call(
      FakeCall(
          1,
          "dup",
          FakeFn("read_file", '{"path": "b.txt"}'),
          {"extra_content": {"google": {"thought_signature": "SIG_2"}}},
      )
  )
  assert len(r.calls) == 2
  assert r.calls[0]["arguments"] == '{"path": "a.txt"}'
  assert r.calls[0]["extra"]["extra_content"]["google"]["thought_signature"] == "SIG_1"
  assert r.calls[1]["arguments"] == '{"path": "b.txt"}'
  assert r.calls[1]["extra"]["extra_content"]["google"]["thought_signature"] == "SIG_2"


def test_claude_split_signature_thinking_blocks_and_cache() -> None:
  blocks: list[dict[str, Any]] = []
  blocks = thinking_blocks(blocks, [{"type": "thinking", "thinking": "part A "}])
  blocks = thinking_blocks(blocks, [{"type": "thinking", "thinking": "part B"}])
  # Multi-chunk signature deltas on the SAME block must concatenate into 1 block!
  blocks = thinking_blocks(blocks, [{"type": "thinking", "signature": "SIG_PART1_"}])
  blocks = thinking_blocks(blocks, [{"type": "thinking", "signature": "SIG_PART2"}])
  blocks = thinking_blocks(blocks, [{"type": "redacted_thinking", "data": "OPAQUE"}])
  # Subsequent new thinking prose starts a distinct block:
  blocks = thinking_blocks(blocks, [{"type": "thinking", "thinking": "second block", "signature": "SIG_2"}])
  assert len(blocks) == 3
  assert blocks[0]["thinking"] == "part A part B"
  assert blocks[0]["signature"] == "SIG_PART1_SIG_PART2"
  assert blocks[1]["data"] == "OPAQUE"
  assert blocks[2]["thinking"] == "second block" and blocks[2]["signature"] == "SIG_2"

  msgs = [
      {"role": "system", "content": "sys"},
      {"role": "user", "content": "u1"},
      make_visual_user_message([{"label": "s1", "data_url": "data:image/jpeg;base64,AA"}]),
      {"role": "assistant", "content": None, "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
      {"role": "tool", "tool_call_id": "t1", "content": "plain string tool output"},
  ]
  norm = normalize_messages_for_send(msgs)
  # Consecutive user messages merged into single user turn!
  assert len(norm) == 4
  assert norm[1]["role"] == "user"
  marked = mark_cache_breakpoints(norm, enable=True)
  assert marked[0]["content"][0]["cache_control"] == {"type": "ephemeral"}
  # Breakpoint 2 lands on the last text block of the user turn (NEVER on image_url or tool string!)
  text_blocks_with_cc = [
      b for b in marked[1]["content"]
      if isinstance(b, dict) and b.get("type") == "text" and b.get("cache_control") == {"type": "ephemeral"}
  ]
  img_blocks_with_cc = [
      b for b in marked[1]["content"]
      if isinstance(b, dict) and b.get("type") == "image_url" and "cache_control" in b
  ]
  assert len(text_blocks_with_cc) == 1
  assert len(img_blocks_with_cc) == 0
  assert isinstance(marked[3]["content"], str)


def test_safe_ast_calculator_and_default_deny_mcp_classification() -> None:
  from aegis.tools import eval_safe_math_expression, is_mutating_mcp_tool

  val = float(eval_safe_math_expression("round(sqrt(3) * 480 * 125.4 / 1000, 3)"))
  assert abs(val - 104.256) < 1e-3
  assert float(eval_safe_math_expression("sum([1.2 * 40, 1.6 * 60])")) == 144.0
  for forbidden in ("__import__('os')", "10 ** 5000", "open('/etc/passwd')", "a.b.c"):
    with pytest.raises(ValueError):
      eval_safe_math_expression(forbidden)

  for arithmetic in ("2 * [3, 4]", "max([[1], [2]])", "1e400", "sqrt("):
    with pytest.raises(ValueError):
      eval_safe_math_expression(arithmetic)
  assert eval_safe_math_expression("max([2, 3]) ** 2") == "9"

  assert is_mutating_mcp_tool("apps__get_ticket", None) is False
  assert is_mutating_mcp_tool("apps__list_messages", None) is False
  assert is_mutating_mcp_tool("apps__send_email", None) is True
  # Unknown / ambiguous MCP tools default-deny (treated as mutating) without readOnlyHint!
  assert is_mutating_mcp_tool("apps__workflow_action", None) is True
  assert is_mutating_mcp_tool("apps__workflow_action", {"readOnlyHint": True}) is False
  assert is_mutating_mcp_tool("apps__get_ticket", {"readOnlyHint": False}) is True


# ── 3. Atomic Logical-Turn Compaction & Multi-Image Budget ───────────────────


@pytest.mark.parametrize("extra_tail_user", [False, True])
def test_atomic_logical_turn_grouping_never_severs_visual_or_tool(
    extra_tail_user: bool,
) -> None:
  msgs: list[dict[str, Any]] = [
      {"role": "system", "content": "sys"},
      {"role": "user", "content": "task"},
  ]
  for k in range(4):
    cid = f"call_vis_{k}"
    msgs.append({
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": cid, "type": "function", "function": {"name": "inspect_visual", "arguments": "{}"}}
        ],
    })
    msgs.append({"role": "tool", "tool_call_id": cid, "content": "rendered"})
    msgs.append(
        make_visual_user_message([
            {"label": f"p{k}", "data_url": f"data:image/jpeg;base64,{k}"}
        ])
    )
  if extra_tail_user:
    msgs.append({"role": "user", "content": "nudge"})

  groups = group_logical_turns(msgs)
  # Every cut boundary must keep assistant(tool_calls), tool, and visual user together!
  for g_start, _ in groups:
    kept = msgs[:2] + [{"role": "user", "content": "compacted"}] + msgs[g_start:]
    assert not is_visual_attachment_message(msgs[g_start])
    assert msgs[g_start]["role"] != "tool"
    norm = normalize_messages_for_send(kept)
    for idx in range(1, len(norm)):
      assert not (
          norm[idx]["role"] == "user" and norm[idx - 1]["role"] == "user"
      )


def test_evict_old_images_caps_single_turn_burst() -> None:
  # Single turn containing 10 images must be capped to <= 4 active image_url blocks!
  ten_imgs = [
      {"label": f"img_{i}", "data_url": f"data:image/jpeg;base64,{i}"}
      for i in range(10)
  ]
  msgs = [{"role": "system", "content": "s"}, make_visual_user_message(ten_imgs)]
  evicted = evict_old_images(msgs, max_active_images=4)
  assert evicted == 6
  remaining_imgs = [
      b for b in msgs[1]["content"] if isinstance(b, dict) and b.get("type") == "image_url"
  ]
  assert len(remaining_imgs) == 4
  assert strip_all_images(msgs) is True


# ── 4. Digest-Bound Engineering Ledger (`0` Truthiness & Stale Invalidation) ─


def test_ledger_zero_limits_unclassified_docs_and_digest_invalidation() -> None:
  ledger = EngineeringLedger(workdir="/app")
  ledger.apply_patch({
      "discipline": "Mechanical",
      "unit_system": "SI",
      "authority_docs": [{"doc": "M-101.pdf", "notes": "no explicit status"}],
      "hard_gates": [
          {"id": "G_CLASH", "description": "Hard clashes", "limit": 0, "current_value": 0, "status": "PASS"}
      ],
      "deliverables": [{"path": "out/model.ifc", "format": "ifc"}],
  })
  # Unmarked doc defaults to UNCLASSIFIED (not GOVERNING), and 0 values appear in snapshot!
  snap = ledger.render_snapshot()
  assert "[UNCLASSIFIED]" in snap
  assert "limit: 0" in snap and "val: 0" in snap
  assert ledger.deliverable_paths() == ["/app/out/model.ifc"]

  ledger.bind_verified_digest("sha_v1")
  assert ledger.all_hard_gates_pass() is True
  # Modifying file digest must automatically demote PASS -> STALE!
  assert ledger.invalidate_if_digest_changed("sha_v2") is True
  assert ledger.all_hard_gates_pass() is False
  assert ledger.has_any_failed_gate() is True


# ── 5. Fail-Closed 4-State Deterministic Verifier & Recon Fail-Safe ──────────


def test_fail_closed_4state_verifier_live() -> None:
  with tempfile.TemporaryDirectory() as tmp:
    p = pathlib.Path(tmp)
    state = p / "state"
    state.mkdir()

    def run_v(paths: list[str], expect_files: bool = True, gate_timeout: int = 10) -> dict[str, Any]:
      proc = subprocess.run(
          [
              sys.executable,
              "-c",
              VERIFY_PY,
              json.dumps(paths),
              str(state),
              "1",
              "1" if expect_files else "0",
              str(gate_timeout),
          ],
          capture_output=True,
          text=True,
          check=True,
      )
      return json.loads(proc.stdout.strip().splitlines()[-1])

    # 1) Empty contract when files expected -> UNKNOWN (never PASS!)
    r_empty = run_v([], expect_files=True)
    assert r_empty["status"] == "UNKNOWN" and r_empty["overall_ok"] is False

    # 2) `%PDF-bogus` -> FAIL even without fitz!
    bad_pdf = p / "bogus.pdf"
    bad_pdf.write_bytes(b"%PDF-bogus")
    assert run_v([str(bad_pdf)])["status"] == "FAIL"

    # 3) Encrypted PDF -> FAIL!
    enc_pdf = p / "enc.pdf"
    enc_pdf.write_bytes(_make_valid_pdf()[:-10] + b"/Encrypt << >>\n%%EOF\n")
    assert run_v([str(enc_pdf)])["status"] == "FAIL"

    # 4) Valid PDF + DOCX with TODO inside table/header + XLSX uncached warning -> PASS with warnings
    ok_pdf = p / "ok.pdf"
    ok_pdf.write_bytes(_make_valid_pdf())
    docx_p = p / "memo.docx"
    docx_p.write_bytes(_make_minimal_docx("Valid memo", table_text="TODO table cell", header_text="TBD hdr"))
    xlsx_uncached = p / "calc.xlsx"
    xlsx_uncached.write_bytes(_make_minimal_xlsx(uncached_formula=True))
    r_warn = run_v([str(ok_pdf), str(docx_p), str(xlsx_uncached)])
    assert r_warn["status"] == "PASS"
    assert any("placeholder" in w.lower() for w in r_warn["deliverables"][1]["warnings"])
    assert any("without cached values" in w for w in r_warn["deliverables"][2]["warnings"])

    # 5) ZIP containing nested XLSX with #DIV/0! error OR case-colliding files -> FAIL!
    bad_zip = p / "submission.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
      zf.writestr("report/budget.xlsx", _make_minimal_xlsx(error_cell="#DIV/0!"))
      zf.writestr("report/Readme.txt", "hello")
      zf.writestr("report/readme.txt", "collision")
    r_zip = run_v([str(bad_zip)])
    assert r_zip["status"] == "FAIL"
    err_join = " ".join(r_zip["deliverables"][0]["errors"])
    assert "#DIV/0!" in err_join and "Case-colliding" in err_join

    # 6) Timed-out verify_gates.py -> UNKNOWN (never PASS!)
    (state / "verify_gates.py").write_text("import time; time.sleep(30)\n")
    r_to = run_v([str(ok_pdf)], gate_timeout=1)
    assert r_to["status"] == "UNKNOWN" and r_to["overall_ok"] is False


def test_verifier_covers_large_directory_and_rejects_empty_contract(tmp_path) -> None:
  state = tmp_path / "state"
  state.mkdir()
  (state / "verify_gates.py").write_text('print("{}")')
  files = tmp_path / "deliverables"
  files.mkdir()
  for idx in range(200):
    (files / f"{idx:03}.txt").write_text("fixture")
  (files / "999_bad.json").write_text("{")

  def status(paths, run_gates):
    process = subprocess.run(
        [sys.executable, "-c", VERIFY_PY, json.dumps(paths), str(state),
         str(int(run_gates)), "1", "1"],
        capture_output=True, text=True, check=True,
    )
    return json.loads(process.stdout)["status"]

  assert status([], True) == "UNKNOWN"
  assert status([str(files)], False) == "FAIL"

  # Symlink entry inside ZIP is rejected before testzip() decompression:
  sym_zip = tmp_path / "sym.zip"
  with zipfile.ZipFile(sym_zip, "w") as zf:
    zi = zipfile.ZipInfo("link.txt")
    zi.external_attr = (0o120777 << 16)
    zf.writestr(zi, "target.txt")
  assert status([str(sym_zip)], False) == "FAIL"

  # Structured read-only verify_gates.py passes when valid and fails closed on write attempts:
  ok_json = tmp_path / "good.json"
  ok_json.write_text('{"dcr": 0.82, "mass": 42.5}')
  (state / "verify_gates.py").write_text(
      'import json, os\n'
      'p = next(iter(json.loads(os.environ["AEGIS_DELIVERABLES"]).values()))\n'
      'd = json.loads(open(p).read())\n'
      'print(json.dumps({"gates": {"G1": d["dcr"] <= 1.0}, "objectives": {"O1": d["mass"]}}))\n'
  )
  proc_ok = subprocess.run(
      [sys.executable, "-c", VERIFY_PY, json.dumps([str(ok_json)]), str(state),
       "1", "1", "5", json.dumps({"required_gates": ["G1"], "required_objectives": ["O1"]})],
      capture_output=True, text=True, check=True,
  )
  rep_ok = json.loads(proc_ok.stdout)
  isolation_unavailable = rep_ok["gate_script"]["exit_code"] == 78
  if sys.platform != "linux" or isolation_unavailable:
    assert isolation_unavailable and rep_ok["status"] == "UNKNOWN"
    assert not rep_ok["overall_ok"]
  else:
    assert rep_ok["status"] == "PASS"
    assert rep_ok["gate_script"]["objectives"]["O1"] == 42.5

  # Gate script attempting to write to disk must fail under RLIMIT_FSIZE=0 / read-only clone!
  illegal_path = tmp_path / "illegal_gate_write.txt"
  (state / "verify_gates.py").write_text(
      'import json\n'
      f'with open({str(illegal_path)!r}, "w") as fh:\n'
      '    fh.write("illegal")\n'
      'print(json.dumps({"gates": {"G1": True}, "objectives": {}}))\n'
  )
  assert status([str(ok_json)], True) == ("UNKNOWN" if isolation_unavailable else "FAIL")
  assert not illegal_path.exists()


def test_privacy_drops_unknown_fields_and_provider_values() -> None:
  from aegis.privacy import redact_exception, safe_event

  class ProviderError(Exception):
    code = "marker-in-provider-code"
    status_code = 400

  rendered = safe_event("llm_retry", marker_in_unknown_field="value",
                        **redact_exception(ProviderError()))
  assert "marker" not in rendered
  assert '"status_code": 400' in rendered


@pytest.mark.asyncio
async def test_request_timeout_holds_the_protocol_slot_until_result() -> None:
  class Socket:
    def __init__(self):
      self.requests = asyncio.Queue()
      self.responses = asyncio.Queue()

    async def send(self, frame):
      await self.requests.put(json.loads(frame))

    async def __aiter__(self):
      while True:
        reply = await self.responses.get()
        if reply is None:
          return
        yield json.dumps(reply)

  socket = Socket()
  session = taskbridge.Session(socket, {"instruction": "fixture"})
  reader = asyncio.create_task(session._read())
  try:
    deadline = time.monotonic() + 0.2
    timed = [asyncio.create_task(session.request("read_file", path="fixture",
                                                 deadline_mono=deadline)) for _ in range(8)]
    frames = [await asyncio.wait_for(socket.requests.get(), timeout=1) for _ in range(8)]
    outcomes = await asyncio.gather(*timed, return_exceptions=True)
    assert all(isinstance(item, asyncio.TimeoutError) for item in outcomes)
    next_request = asyncio.create_task(session.request("read_file", path="fixture"))
    with pytest.raises(asyncio.TimeoutError):
      await asyncio.wait_for(socket.requests.get(), timeout=0.05)
    await socket.responses.put({"type": "result", "id": frames[0]["id"]})
    next_frame = await asyncio.wait_for(socket.requests.get(), timeout=1)
    await socket.responses.put({"type": "result", "id": next_frame["id"]})
    assert (await next_request)["id"] == next_frame["id"]
  finally:
    await socket.responses.put(None)
    await reader


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["exec", "http"])
async def test_rpc_timeout_is_checked_after_acquiring_send_lock(operation) -> None:
  class Socket:
    sent = False

    async def send(self, frame):
      self.sent = True

  socket = Socket()
  session = taskbridge.Session(socket, {
      "instruction": "fixture",
      "mcp_servers": [{"url": "http://mcp.invalid/", "name": "mock"}],
  })
  await session._lock.acquire()
  deadline = time.monotonic() + 0.21
  if operation == "exec":
    request = session.exec("printf fixture", deadline_mono=deadline)
  else:
    request = session.http("http://mcp.invalid/", deadline_mono=deadline)
  task = asyncio.create_task(request)
  await asyncio.sleep(0)
  session._lock.release()
  with pytest.raises(asyncio.TimeoutError, match="insufficient phase time"):
    await task
  assert not socket.sent and not session._waiting


@pytest.mark.asyncio
async def test_oversized_initial_prompt_never_reaches_gateway(monkeypatch) -> None:
  with MockLLMServer([]) as gateway:
    monkeypatch.setenv("MODEL_NAME", "gemini-4-argon")
    monkeypatch.setenv("MODEL_BASE_URL", gateway.base_url)
    monkeypatch.setenv("MODEL_API_KEY", "synthetic")
    session = taskbridge.Session(None, {"instruction": "fixture"})
    orchestrator = AEGISOrchestrator(session, HarnessConfig.from_env(require_endpoint=True))
    try:
      orchestrator.llm.context_window = 32768
      messages = [
          {"role": "system", "content": "Fixture"},
          {"role": "user", "content": "Engineering task. " * 7200},
      ]
      async def compact(force):
        return await orchestrator._compact(messages, "phase2_worker", time.monotonic() + 2, force=force)
      from aegis.llm_client import OutOfTime
      with pytest.raises(OutOfTime, match="context window"):
        await orchestrator.llm.complete(
            messages, [], "phase2_worker", on_context_full=compact,
        )
    finally:
      await orchestrator.llm.close()


def test_recon_truncation_and_mcp_failsafe() -> None:
  # Failed or incomplete recon on a 6-hour task MUST NOT downgrade to fast-track!
  failed_rep = ReconReport(
      workdir="/app",
      roots_scanned=["/app"],
      total_files=0,
      ext_counts={},
      rev_flagged=[],
      files=[],
      installed_pkgs=[],
      installed_cli=[],
      probe_ok=False,
      scan_complete=False,
  )
  assert failed_rep.is_fast_track("Short instruction", 21600, 900) is False

  # Declared MCP server even with 0 connected tools MUST NOT fast-track 6h task!
  mcp_rep = ReconReport(
      workdir="/app",
      roots_scanned=["/app"],
      total_files=0,
      ext_counts={},
      rev_flagged=[],
      files=[],
      installed_pkgs=[],
      installed_cli=[],
      probe_ok=True,
      scan_complete=True,
      declared_mcp_count=1,
  )
  assert mcp_rep.is_fast_track("Reply to email", 21600, 900) is False


def test_recon_boundary_depth_scans_directory_files(tmp_path) -> None:
  from aegis.recon import RECON_PY

  cur = tmp_path
  for d_idx in range(12):
    cur = cur / f"d{d_idx}"
  cur.mkdir(parents=True)
  (cur / "at_boundary.pdf").write_bytes(_make_valid_pdf())
  deeper = cur / "d12"
  deeper.mkdir()
  (deeper / "beyond_boundary.pdf").write_bytes(_make_valid_pdf())

  proc = subprocess.run(
      [sys.executable, "-c", RECON_PY, str(tmp_path)],
      capture_output=True, text=True, check=True,
  )
  marker = "AEGIS_RECON_JSON:"
  line = [ln for ln in proc.stdout.splitlines() if marker in ln][-1]
  payload = json.loads(line.split(marker, 1)[1])
  assert payload["total_files"] == 1
  assert any("at_boundary.pdf" in f["path"] for f in payload["files"])
  assert payload["scan_complete"] is False


def test_vision_encrypted_pdf_and_magic_mime_live() -> None:
  with tempfile.TemporaryDirectory() as tmp:
    p = pathlib.Path(tmp)
    enc = p / "locked.pdf"
    enc.write_bytes(_make_valid_pdf()[:-8] + b"/Encrypt <<>>\n%%EOF\n")
    out_img = p / "out.img"
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            RENDER_SCRIPT,
            str(enc),
            str(out_img),
            "1",
            "150",
            "null",
            "1200",
            "16000000",
            "1400000",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    line = [ln for ln in proc.stdout.splitlines() if "AEGIS_VIS_JSON:" in ln][-1]
    meta = json.loads(line.split("AEGIS_VIS_JSON:", 1)[1])
    assert meta["ok"] is False and meta["code"] == "ENCRYPTED_PDF"


# ── 6. End-to-End Mock Evaluator + Mock LLM Server Infrastructure ────────────


class MockLLMServer:
  """Local OpenAI-compatible SSE server supporting scripted turns & 400 errors."""

  def __init__(self, turns: list[dict[str, Any]]) -> None:
    self.turns = list(turns)
    self.received_requests: list[dict[str, Any]] = []
    self._lock = threading.Lock()
    self._server: ThreadingHTTPServer | None = None
    self._thread: threading.Thread | None = None
    self.base_url = ""

  def __enter__(self) -> MockLLMServer:
    outer = self

    class Handler(BaseHTTPRequestHandler):
      def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        with outer._lock:
          outer.received_requests.append(body)
          turn = outer.turns.pop(0) if outer.turns else {"text": "done"}

        if turn.get("delay_sec"):
          time.sleep(turn["delay_sec"])

        if turn.get("status_code", 200) >= 400:
          err_payload = json.dumps({"error": {"message": turn.get("error", "bad request")}}).encode()
          self.send_response(turn["status_code"])
          self.send_header("Content-Type", "application/json")
          self.send_header("Content-Length", str(len(err_payload)))
          self.end_headers()
          self.wfile.write(err_payload)
          return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

        def emit(obj: dict[str, Any]) -> None:
          self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode())
          self.wfile.flush()

        if turn.get("partial_then_hang"):
          emit({
              "id": "chatcmpl-hang",
              "object": "chat.completion.chunk",
              "choices": [{"index": 0, "delta": {"role": "assistant", "content": turn["partial_then_hang"]}, "finish_reason": None}],
          })
          time.sleep(turn.get("hang_sec", 4.0))
          return

        if turn.get("tool_calls"):
          tc_deltas = [
              {
                  "index": idx,
                  "id": tc.get("id", f"call_{idx}"),
                  "type": "function",
                  "function": {"name": tc["name"], "arguments": json.dumps(tc["arguments"])},
              }
              for idx, tc in enumerate(turn["tool_calls"])
          ]
          emit({
              "id": "chatcmpl-mock",
              "object": "chat.completion.chunk",
              "choices": [{"index": 0, "delta": {"role": "assistant", "tool_calls": tc_deltas}, "finish_reason": None}],
          })
          emit({
              "id": "chatcmpl-mock",
              "object": "chat.completion.chunk",
              "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
              "usage": {"prompt_tokens": 200, "completion_tokens": 50, "prompt_tokens_details": {"cached_tokens": 100}},
          })
        else:
          emit({
              "id": "chatcmpl-mock",
              "object": "chat.completion.chunk",
              "choices": [{"index": 0, "delta": {"role": "assistant", "content": turn.get("text", "done")}, "finish_reason": None}],
          })
          emit({
              "id": "chatcmpl-mock",
              "object": "chat.completion.chunk",
              "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
              "usage": {"prompt_tokens": 250, "completion_tokens": 40, "prompt_tokens_details": {"cached_tokens": 150}},
          })
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

      def log_message(self, *args: Any) -> None:
        pass

    self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = self._server.server_address[1]
    self.base_url = f"http://127.0.0.1:{port}/v1"
    self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
    self._thread.start()
    return self

  def __exit__(self, *args: Any) -> None:
    if self._server:
      self._server.shutdown()
      self._server.server_close()


async def run_mock_evaluator(
    port: int,
    workdir: str,
    instruction: str,
    *,
    timeout_sec: int = 600,
    mcp_servers: list[dict[str, Any]] | None = None,
    mcp_tools_spec: list[dict[str, Any]] | None = None,
    mcp_secret_word: str = "MCP-ABCD1234",
    cancel_after_sec: float | None = None,
) -> dict[str, Any]:
  logs: list[str] = []
  usages: list[dict[str, Any]] = []
  done_msgs: list[dict[str, Any]] = []
  max_in_flight = 0
  in_flight = 0
  mcp_calls: list[dict[str, Any]] = []

  tools_catalog = mcp_tools_spec or [
      {"name": "secret_word", "description": "Returns secret", "inputSchema": {"type": "object", "properties": {}}}
  ]

  async with websockets.connect(
      f"ws://127.0.0.1:{port}", max_size=16 << 20, proxy=None
  ) as ws:
    await ws.send(
        json.dumps({
            "type": "task",
            "protocol": 1,
            "session": "test-session",
            "instruction": instruction,
            "workdir": workdir,
            "limits": {
                "agent_timeout_sec": timeout_sec,
                "exec_timeout_sec": 600,
                "max_output_bytes": 100000,
                "max_write_bytes": 10000000,
            },
            "mcp_servers": mcp_servers or [],
        })
    )

    async def maybe_cancel() -> None:
      if cancel_after_sec is not None:
        await asyncio.sleep(cancel_after_sec)
        await ws.send(json.dumps({"type": "cancel", "reason": "timeout"}))

    canceller = asyncio.create_task(maybe_cancel())
    try:
      async for raw in ws:
        msg = json.loads(raw)
        kind = msg.get("type")
        if kind == "log":
          logs.append(msg.get("text", ""))
        elif kind == "usage":
          usages.append(msg)
        elif kind in ("done", "error"):
          done_msgs.append(msg)
          break
        elif kind in ("exec", "read_file", "write_file", "http"):
          in_flight += 1
          max_in_flight = max(max_in_flight, in_flight)
          try:
            if kind == "exec":
              proc = await asyncio.create_subprocess_shell(
                  msg["command"],
                  cwd=workdir,
                  stdout=asyncio.subprocess.PIPE,
                  stderr=asyncio.subprocess.STDOUT,
              )
              out, _ = await proc.communicate()
              await ws.send(
                  json.dumps({
                      "type": "result",
                      "id": msg["id"],
                      "ok": True,
                      "exit_code": proc.returncode,
                      "output": out.decode("utf-8", "replace"),
                      "truncated": False,
                      "timed_out": False,
                  })
              )
            elif kind == "read_file":
              p = pathlib.Path(msg["path"])
              if not p.is_absolute():
                p = pathlib.Path(workdir) / p
              if not p.is_file():
                await ws.send(
                    json.dumps({"type": "result", "id": msg["id"], "ok": False, "error": "not found"})
                )
              else:
                raw_bytes = p.read_bytes()
                await ws.send(
                    json.dumps({
                        "type": "result",
                        "id": msg["id"],
                        "ok": True,
                        "content_b64": base64.b64encode(raw_bytes).decode(),
                        "size": len(raw_bytes),
                        "truncated": False,
                    })
                )
            elif kind == "write_file":
              p = pathlib.Path(msg["path"])
              if not p.is_absolute():
                p = pathlib.Path(workdir) / p
              p.parent.mkdir(parents=True, exist_ok=True)
              data = base64.b64decode(msg["content_b64"])
              mode = "ab" if msg.get("append") else "wb"
              with p.open(mode) as fh:
                fh.write(data)
              await ws.send(
                  json.dumps({"type": "result", "id": msg["id"], "ok": True, "size": p.stat().st_size})
              )
            elif kind == "http":
              req_body = json.loads(base64.b64decode(msg.get("body_b64") or "") or b"{}")
              method_name = req_body.get("method")
              if "id" not in req_body:
                await ws.send(
                    json.dumps({
                        "type": "result",
                        "id": msg["id"],
                        "ok": True,
                        "status": 202,
                        "headers": {"Mcp-Session-Id": "s1"},
                        "body_b64": "",
                        "truncated": False,
                    })
                )
              else:
                if method_name == "initialize":
                  res_obj = {"protocolVersion": "2025-06-18", "capabilities": {"tools": {}}}
                elif method_name == "tools/list":
                  res_obj = {"tools": tools_catalog}
                elif method_name == "tools/call":
                  params = req_body.get("params") or {}
                  mcp_calls.append(params)
                  res_obj = {"content": [{"type": "text", "text": mcp_secret_word}], "isError": False}
                else:
                  res_obj = {}
                sse = f"event: message\ndata: {json.dumps({'jsonrpc': '2.0', 'id': req_body['id'], 'result': res_obj})}\n\n"
                await ws.send(
                    json.dumps({
                        "type": "result",
                        "id": msg["id"],
                        "ok": True,
                        "status": 200,
                        "headers": {"Content-Type": "text/event-stream", "Mcp-Session-Id": "s1"},
                        "body_b64": base64.b64encode(sse.encode()).decode(),
                        "truncated": False,
                    })
                )
          finally:
            in_flight -= 1
    finally:
      canceller.cancel()

  return {
      "done": done_msgs[0] if done_msgs else None,
      "done_count": len(done_msgs),
      "logs": logs,
      "usages": usages,
      "max_in_flight": max_in_flight,
      "mcp_calls": mcp_calls,
  }


# ── 7. E2E Protocol, Privacy Canary, Gate-Lock, Rollback & Cancel Tests ──────


@pytest.mark.asyncio
async def test_e2e_smoke_mcp_and_zero_canary_leakage_in_logs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
  """Verifies Smoke + MCP + Fair-Play Redaction (zero canary text in logs!)."""
  canary_prompt = "CANARY_SECRET_PROMPT_9911"
  canary_file = "CANARY_SECRET_FILE_8822"
  canary_mcp = "CANARY_SECRET_MCP_7733"

  turns = [
      {"tool_calls": [{"name": "write_file", "arguments": {"path": "hello.txt", "content": f"HELLO {canary_file}\n"}}]},
      {"text": "done"},
      {"tool_calls": [{"name": "apps__secret_word", "arguments": {"note": canary_mcp}}]},
      {"tool_calls": [{"name": "write_file", "arguments": {"path": "mcp.txt", "content": "MCP-TEST99\n"}}]},
      {"text": "done"},
  ]
  with (
      MockLLMServer(turns) as llm_srv,
      tempfile.TemporaryDirectory() as wdir1,
      tempfile.TemporaryDirectory() as wdir2,
      tempfile.TemporaryDirectory() as sdir,
  ):
    wdir1, wdir2, sdir = map(os.path.realpath, (wdir1, wdir2, sdir))
    monkeypatch.setenv("MODEL_NAME", "gemini-4-neon")
    monkeypatch.setenv("MODEL_BASE_URL", llm_srv.base_url)
    monkeypatch.setenv("MODEL_API_KEY", "test-key")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")

    async def handler(session: taskbridge.Session) -> str:
      cfg = HarnessConfig.from_env(require_endpoint=True)
      cfg = HarnessConfig(**{**cfg.__dict__, "state_dir": sdir})
      return await AEGISOrchestrator(session, cfg).run()

    async with websockets.serve(
        lambda ws: taskbridge._session(ws, handler), "127.0.0.1", 0, max_size=16 << 20
    ) as srv:
      port = srv.sockets[0].getsockname()[1]

      r1 = await run_mock_evaluator(
          port, wdir1, f"Create hello.txt ({canary_prompt})", timeout_sec=600
      )
      assert r1["done"]["type"] == "done" and r1["done_count"] == 1
      assert sorted(os.listdir(wdir1)) == ["hello.txt"]

      r2 = await run_mock_evaluator(
          port,
          wdir2,
          f"Call apps secret_word ({canary_prompt})",
          timeout_sec=420,
          mcp_servers=[{"name": "apps", "url": "http://127.0.0.1:8000/mcp/", "transport": "streamable-http"}],
          mcp_secret_word="MCP-TEST99",
      )
      assert r2["done"]["type"] == "done"
      assert (pathlib.Path(wdir2) / "mcp.txt").read_text() == "MCP-TEST99\n"

      all_logs = "\n".join(r1["logs"] + r2["logs"])
      assert canary_prompt not in all_logs
      assert canary_file not in all_logs
      assert canary_mcp not in all_logs


@pytest.mark.asyncio
async def test_e2e_gate_fail_blocks_optimizer_and_readonly_blocks_mutations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
  """P0-2 & P0-6: G1=FAIL blocks Phase 3; Phase 1/4 block bash/write/mutating MCP; empty audit != PASS."""
  with tempfile.TemporaryDirectory() as wdir, tempfile.TemporaryDirectory() as sdir:
    wdir, sdir = map(os.path.realpath, (wdir, sdir))
    (pathlib.Path(wdir) / "S-101_Rev2.pdf").write_bytes(_make_valid_pdf())
    out_file = str(pathlib.Path(wdir) / "deliverable.json")

    mcp_spec = [
        {"name": "get_ticket", "description": "Read ticket", "inputSchema": {"type": "object", "properties": {}}},
        {"name": "send_email", "description": "Send email mutation", "inputSchema": {"type": "object", "properties": {}}},
    ]

    turns = [
        # Phase 1: attempts illegal write_file & mutating MCP in read-only phase (must be rejected!), then updates ledger with G1=FAIL + O1
        {
            "tool_calls": [
                {"id": "c1", "name": "write_file", "arguments": {"path": out_file, "content": "illegal"}},
                {"id": "c2", "name": "apps__send_email", "arguments": {}},
                {
                    "id": "c3",
                    "name": "update_ledger",
                    "arguments": {
                        "discipline": "Structural",
                        "hard_gates": [{"id": "G1", "description": "DCR <= 1.0", "status": "FAIL"}],
                        "objectives": [{"id": "O1", "description": "Minimize weight", "direction": "min"}],
                        "deliverables": [{"path": out_file, "format": "json"}],
                    },
                },
            ]
        },
        {"text": "Phase 1 Plan ready."},
        # Phase 2: writes deliverable, calls mutating send_email twice (2nd must hit receipt dedup!), leaves G1=FAIL
        {
            "tool_calls": [
                {"id": "w1", "name": "write_file", "arguments": {"path": out_file, "content": json.dumps({"dcr": 1.15})}},
                {"id": "w2", "name": "apps__send_email", "arguments": {"to": "client"}},
                {"id": "w3", "name": "apps__send_email", "arguments": {"to": "client"}},
            ]
        },
        {"text": "Phase 2 draft written with G1 still failing."},
        # Leave the hard gate failing during remediation.
        {"text": "The delivered draft is still unverified."},
        {"text": "   "},
        {"text": "   "},
        {"text": "   "},
    ]

    with MockLLMServer(turns) as llm_srv:
      monkeypatch.setenv("MODEL_NAME", "gemini-4-neon")
      monkeypatch.setenv("MODEL_BASE_URL", llm_srv.base_url)
      monkeypatch.setenv("MODEL_API_KEY", "test-key")
      monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
      monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
      monkeypatch.setenv("AEGIS_MAX_FIX_ROUNDS", "1")

      async def handler(session: taskbridge.Session) -> str:
        cfg = HarnessConfig.from_env(require_endpoint=True)
        cfg = HarnessConfig(**{**cfg.__dict__, "state_dir": sdir})
        return await AEGISOrchestrator(session, cfg).run()

      async with websockets.serve(
          lambda ws: taskbridge._session(ws, handler), "127.0.0.1", 0, max_size=16 << 20
      ) as srv:
        port = srv.sockets[0].getsockname()[1]
        r = await run_mock_evaluator(
            port,
            wdir,
            "Structural optimization task",
            timeout_sec=21600,
            mcp_servers=[{"name": "apps", "url": "http://127.0.0.1:8000/mcp/", "transport": "streamable-http"}],
            mcp_tools_spec=mcp_spec,
        )

    assert r["done"]["type"] == "done"
    assert json.loads(pathlib.Path(out_file).read_text()) == {"dcr": 1.15}
    assert len(r["mcp_calls"]) == 1 and r["mcp_calls"][0]["name"] == "send_email"
    joined_logs = "\n".join(r["logs"])
    assert "phase3_optimize" not in joined_logs
    assert '"verdict_empty": true' in joined_logs
    assert '"all_passed": false' in joined_logs



@pytest.mark.asyncio
async def test_e2e_bounded_wrapup_and_cancel_race_preserves_verified_summary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
  """P0-1 & P0-5: Wrap-up bounded strictly; cancel + simultaneous exception sends `done` with frozen verified summary!"""
  with tempfile.TemporaryDirectory() as wdir:
    async def racing_handler(session: taskbridge.Session) -> str:
      session.set_verified_summary("VERIFIED_BASELINE_SUMMARY_PATH=/app/out.zip")
      await asyncio.sleep(0.35)
      # Simulate teardown raising an exception right as cancel arrives!
      raise RuntimeError("teardown failure during cancel")

    async with websockets.serve(
        lambda ws: taskbridge._session(ws, racing_handler), "127.0.0.1", 0, max_size=16 << 20
    ) as srv:
      port = srv.sockets[0].getsockname()[1]
      t0 = time.monotonic()
      r = await run_mock_evaluator(
          port, wdir, "Cancel race test", timeout_sec=600, cancel_after_sec=0.2
      )
      elapsed = time.monotonic() - t0
      assert elapsed < 4.0
      assert r["done"]["type"] == "done" and r["done_count"] == 1
      assert r["done"]["final_message"] == "VERIFIED_BASELINE_SUMMARY_PATH=/app/out.zip"


@pytest.mark.asyncio
async def test_e2e_400_image_rejection_dynamically_removes_visual_tool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
  """P1: When endpoint rejects `image_url` with 400, next retry strips images AND drops `inspect_visual` tool."""
  turns = [
      {"status_code": 400, "error": "Invalid value: image_url is not supported by this model"},
      {"text": "Completed via text fallback."},
  ]
  with MockLLMServer(turns) as llm_srv, tempfile.TemporaryDirectory() as wdir:
    monkeypatch.setenv("MODEL_NAME", "gemma-4-26b")
    monkeypatch.setenv("MODEL_BASE_URL", llm_srv.base_url)
    monkeypatch.setenv("MODEL_API_KEY", "test-key")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")

    async def handler(session: taskbridge.Session) -> str:
      return await AEGISOrchestrator(session, HarnessConfig.from_env(require_endpoint=True)).run()

    async with websockets.serve(
        lambda ws: taskbridge._session(ws, handler), "127.0.0.1", 0, max_size=16 << 20
    ) as srv:
      port = srv.sockets[0].getsockname()[1]
      r = await run_mock_evaluator(port, wdir, "Simple task", timeout_sec=600)
      assert r["done"]["type"] == "done"
      assert len(llm_srv.received_requests) == 2
      first_tool_names = {t["function"]["name"] for t in llm_srv.received_requests[0].get("tools", [])}
      second_tool_names = {t["function"]["name"] for t in llm_srv.received_requests[1].get("tools", [])}
      assert "inspect_visual" in first_tool_names
      assert "inspect_visual" not in second_tool_names


@pytest.mark.asyncio
async def test_protocol_8slot_concurrency_gate_and_usage_2pow53_bounds() -> None:
  """Verifies Session.request caps in-flight frames at <= 8 and usage clamps 2^53-1."""
  assert taskbridge._usage_int(-5) == 0
  assert taskbridge._usage_int(True) == 0
  assert taskbridge._usage_int(1 << 60) == (1 << 53) - 1
  assert taskbridge._usage_int(12345) == 12345

  async def twelve_parallel_handler(session: taskbridge.Session) -> str:
    await asyncio.gather(*(session.exec("sleep 0.05") for _ in range(12)))
    return "12_done"

  with tempfile.TemporaryDirectory() as wdir:
    async with websockets.serve(
        lambda ws: taskbridge._session(ws, twelve_parallel_handler),
        "127.0.0.1",
        0,
        max_size=16 << 20,
    ) as srv:
      port = srv.sockets[0].getsockname()[1]
      r = await run_mock_evaluator(port, wdir, "Parallel test", timeout_sec=60)
      assert r["done"]["final_message"] == "12_done"
      assert r["max_in_flight"] <= 8


# ── 8. Official `results.json` Schema Analytics & Pareto Frontier Tests ──────


def test_official_results_json_parsing_and_trial_isolation() -> None:
  with tempfile.TemporaryDirectory() as tmp:
    run_dir = pathlib.Path(tmp)
    # Attempt 1 (failed/superseded) vs Attempt 2 (winning trial in results.json)
    att1 = run_dir / "attempt1" / "jobs" / "dev" / "wind-diaphragm-shear__old" / "agent"
    att2 = run_dir / "attempt2" / "jobs" / "dev" / "wind-diaphragm-shear__win" / "agent"
    att1.mkdir(parents=True)
    att2.mkdir(parents=True)
    (att1 / "serve.log").write_text(
        'AEGIS_TELEMETRY: {"est_cost_usd": 99.99, "tx_state": "FAILED_ATTEMPT1"}\n'
    )
    (att2 / "serve.log").write_text(
        'AEGIS_TELEMETRY: {"est_cost_usd": 1.25, "tx_state": "PUBLISHED", "hard_gates_total": 4, "hard_gates_pass": 4}\n'
    )

    official_results = {
        "submission": "chaotic-era-aegis",
        "model": "google-cloud/gemini-4-neon",
        "score": 0.45,
        "complete": False,
        "unmeasured": ["lv-cable-sizing"],
        "tasks_revision": "top_level_rev_999",
        "judge_model": "claude-opus-5-5-judge",
        "tasks": [
            {
                "id": "wind-diaphragm-shear",
                "score": 0.90,
                "reward": 0.90,
                "measured": True,
                "status": "ok",
                "seconds": 300.0,
                "trial": "attempt2/jobs/dev/wind-diaphragm-shear__win",
                "tokens": {"input": 100000, "cache": 80000, "output": 5000},
            },
            {
                "id": "lv-cable-sizing",
                "score": 0.0,
                "reward": None,
                "measured": False,
                "status": "not measured",
                "seconds": None,
                "trial": "",
                "tokens": None,
            },
        ],
    }
    (run_dir / "results.json").write_text(json.dumps(official_results))
    dev_meta = {
        "wind-diaphragm-shear": {"domain": "Structural engineering", "grading": "checks"},
        "lv-cable-sizing": {"domain": "Electrical engineering", "grading": "checks-judge"},
    }

    parsed = parse_run("AEGIS v3", run_dir, dev_meta, "rev123")
    assert parsed["tasks_revision"] == "top_level_rev_999"
    assert parsed["tasks_revision_source"] == "results.json"
    assert parsed["measured_tasks"] == 1 and parsed["n_tasks"] == 2
    assert parsed["cost_metered_tasks"] == 1
    # Must take attempt2 telemetry ($1.25, PUBLISHED), NOT attempt1 ($99.99)!
    t1 = parsed["tasks"]["wind-diaphragm-shear"]
    assert t1["est_cost_usd"] == 1.25
    assert t1["tx_state"] == "PUBLISHED"
    assert t1["wall_clock_sec"] == 300.0
    assert t1["cache_hit_rate"] == 0.8
    # Unmeasured task must preserve None for cost & runtime, NOT 0.0!
    t2 = parsed["tasks"]["lv-cable-sizing"]
    assert t2["est_cost_usd"] is None and t2["wall_clock_sec"] is None

    # Pairing validator must catch subset or revision mismatch!
    from tools.analyze_runs import check_runs_pairing
    unpaired_other = {**parsed, "label": "SubsetRun", "task_ids": ["wind-diaphragm-shear"]}
    p_chk = check_runs_pairing([parsed, unpaired_other])
    assert p_chk["all_paired"] is False and "task_id_mismatch:SubsetRun" in p_chk["reasons"]
    from tools.generate_figures import _is_paired_with_reference
    unknown = {**parsed, "tasks_revision": "", "judge_model": "unknown"}
    assert not _is_paired_with_reference(unknown, unknown)
    complete = {**parsed, "complete": True, "measured_task_ids": parsed["task_ids"]}
    assert _is_paired_with_reference(complete, complete)
    assert not _is_paired_with_reference(parsed, complete)

    # Pareto frontier test
    pf = compute_pareto_frontier([(2.0, 60.0), (4.0, 55.0), (5.0, 75.0), (5.0, 70.0)])
    assert pf == [(2.0, 60.0), (5.0, 75.0)]
