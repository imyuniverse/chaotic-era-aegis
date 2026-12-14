# Copyright 2026 Team Chaotic Era
# Licensed under the Apache License, Version 2.0.

"""Resilient streaming LLM client for all 11 Google-sponsored PLE models (v2.0).

Hardened in AEGIS v2.0:
- Uses `cfg.profile.default_context_window` and `preferred_token_field` up front.
- Pre-estimates full request tokens (messages + tool schemas + safety margin).
- Finite 400-remedy guard (`MAX_REMEDIES_PER_CALL = 5`) with strict request
  fingerprint diff check so unchanged requests never loop.
- Handles `stream_options` / `include_usage` 400 rejection gracefully.
- Preserves Gemini `extra_content` thought signatures across multi-call streams
  (fixing duplicate-ID / delayed-signature / nameless-delta edge cases) and
  merges split Claude `thinking_blocks` signature chunks cleanly.
- Normalizes outbound messages (`normalize_messages_for_send`): guarantees 1-to-1
  tool-call/tool-result pairing and merges adjacent `user` turns so Claude and
  Gemini never receive consecutive `user` messages.
- Never overwrites `session.final_message` from partial streams (`CutOff` carries
  `partial_text` locally for the caller).
- Explicit `aclosing` on SSE streams, 1800s read timeout matching egress proxy,
  `close()` lifecycle cleanup, and Fair-Play redacted error logging.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import hashlib
import json
import re
import time
import types
from typing import Any, Callable, Coroutine

import openai
import taskbridge

from .config import HarnessConfig
from .privacy import redact_exception, safe_event

RETRY_WAITS = (5, 15, 30, 60, 120)
MIN_OUTPUT = 1024
CONTEXT_MARGIN = 2048
MAX_REMEDIES_PER_CALL = 5

RESPONSES_ONLY = re.compile(
    r"/v1/responses|not supported.{0,80} in /v1/chat/completions"
)
CONTEXT_FULL = re.compile(
    r"context.?(length|window|size|limit)|maximum context|too many"
    r" tokens|prompt is too long|maximum prompt length"
    r"|(input|prompt|request|messages?)\b[^.]{0,40}(too long|exceed)"
    r"|exceed[^.]{0,40}(token|context)",
    re.I,
)
WINDOW_RE = re.compile(
    r"maximum context length (?:is |of )?(\d+)"
    r"|context (?:window|length|size)(?: limit)?(?: is| of)? (\d+)"
    r"|tokens? > (\d+) maximum|maximum number of tokens allowed \((\d+)\)"
    r"|maximum prompt length is (\d+)",
    re.I,
)
PROMPT_RE = re.compile(
    r"(\d+) input tokens|(\d+) in the messages|prompt is too long: (\d+)"
    r"|input token count \((\d+)\)|request contains (\d+) tokens",
    re.I,
)
UNSUPPORTED = re.compile(
    r"unsupported|unrecogni[sz]ed|unknown|not supported|does not support|not"
    r" (allowed|permitted)|extra (inputs|fields)|unexpected",
    re.I,
)
IMAGE_UNSUPPORTED = re.compile(
    r"image_url|multimodal|vision|images? (?:are |is )?not supported"
    r"|does not support image",
    re.I,
)
EFFORT_REJECTED = re.compile(
    r"reasoning[._]effort|thinking[._]?(?:level|config|budget)?|invalid.{0,30}effort",
    re.I,
)
STREAM_OPTIONS_REJECTED = re.compile(
    r"stream_options|include_usage",
    re.I,
)

CALL_FIELDS = {"index", "id", "type", "function"}
FUNCTION_FIELDS = {"name", "arguments"}
DELTA_FIELDS = {
    "role",
    "content",
    "tool_calls",
    "function_call",
    "refusal",
    "audio",
    "annotations",
    "reasoning_content",
    "reasoning",
}

BAD_REQUEST = frozenset({
    "invalid_request_error",
    "context_length_exceeded",
    "invalid_value",
    "invalid_prompt",
})


class OutOfTime(Exception):
  """Raised when retrying a failed call would exceed the phase/task deadline."""


class CutOff(asyncio.TimeoutError):
  """Raised when a streamed reply hits its deadline; holds `partial_text`."""

  def __init__(self, partial_text: str = "") -> None:
    super().__init__("stream cut off at deadline")
    self.partial_text = partial_text


class StreamBadRequest(openai.OpenAIError):
  """Non-retryable 400-equivalent error reported inside an SSE stream."""


class StreamCut(openai.OpenAIError):
  """Stream ended without finish_reason or hit a transient stream error."""


def visible(text: str) -> str:
  """Strips inline `<think>...</think>` blocks from assistant text."""
  return re.sub(r"<think>.*?(</think>|$)", "", text or "", flags=re.S).strip()


def extra_fields(part: Any, known: set[str]) -> dict[str, Any]:
  fields = getattr(part, "model_extra", None) or {}
  return {k: v for k, v in fields.items() if k not in known and v is not None}


def thinking_blocks(
    blocks: list[dict[str, Any]], new: list[Any]
) -> list[dict[str, Any]]:
  """Accumulates streamed Claude `thinking_blocks` without splitting signatures."""
  out = [dict(b) for b in blocks]
  for b in new:
    if not isinstance(b, dict):
      continue
    b_type = b.get("type") or "thinking"
    last = out[-1] if out else None
    same_idx = (
        b.get("index") is None
        or last is None
        or last.get("index") is None
        or b.get("index") == last.get("index")
    )
    # Continuation signature delta on the current thinking block (no new thinking prose):
    if (
        last is not None
        and same_idx
        and not last.get("data")
        and not b.get("data")
        and (last.get("type") or "thinking") == b_type
        and b.get("signature")
        and not b.get("thinking")
    ):
      last["signature"] = (last.get("signature") or "") + str(b["signature"])
      continue
    if (
        last is None
        or not same_idx
        or last.get("signature")
        or last.get("data")
        or b.get("data")
        or (last.get("type") or "thinking") != b_type
    ):
      out.append({**b, "type": b_type})
      continue
    if b.get("thinking"):
      last["thinking"] = (last.get("thinking") or "") + str(b["thinking"])
    if b.get("signature"):
      last["signature"] = (last.get("signature") or "") + str(b["signature"])
  return out


def merged(old: Any, new: Any, key: str = "") -> Any:
  if key == "thinking_blocks" and isinstance(new, list):
    return thinking_blocks(old if isinstance(old, list) else [], new)
  if isinstance(old, dict) and isinstance(new, dict):
    return {**old, **{k: merged(old.get(k), v, k) for k, v in new.items()}}
  if isinstance(old, list) and isinstance(new, list):
    return old + new
  return new


def signed(block: Any) -> bool:
  if not isinstance(block, dict):
    return False
  if block.get("data"):
    return True
  sig = block.get("signature")
  return isinstance(sig, str) and len(sig) > 0


def drop_thinking(
    message: dict[str, Any], unless: Any = lambda _block: False
) -> dict[str, Any]:
  if isinstance(message.get("thinking_blocks"), list):
    kept = [b for b in message["thinking_blocks"] if unless(b)]
    if kept:
      message["thinking_blocks"] = kept
    else:
      message.pop("thinking_blocks", None)
  fields = message.get("provider_specific_fields")
  if isinstance(fields, dict) and isinstance(
      fields.get("thinking_blocks"), list
  ):
    kept_f = [b for b in fields["thinking_blocks"] if unless(b)]
    new_fields = dict(fields)
    if kept_f:
      new_fields["thinking_blocks"] = kept_f
    else:
      new_fields.pop("thinking_blocks", None)
    message["provider_specific_fields"] = new_fields
  return message


def _to_content_blocks(content: Any) -> list[dict[str, Any]]:
  if isinstance(content, list):
    return [dict(b) if isinstance(b, dict) else {"type": "text", "text": str(b)} for b in content]
  if isinstance(content, str) and content:
    return [{"type": "text", "text": content}]
  return []


def normalize_messages_for_send(
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
  """Validates tool-call pairing and merges adjacent `user` turns safely.

  Guarantees:
  1. Every `assistant` turn with `tool_calls` has unique call IDs and matching
     `role: "tool"` responses immediately after it (synthesizing a placeholder
     error result if one was missing, and dropping orphan `tool` messages).
  2. Consecutive `role: "user"` messages are merged into a single `user` turn
     (preserving multimodal `image_url` blocks!) so strict Claude/Gemini routes
     never reject adjacent `user` roles.
  """
  paired: list[dict[str, Any]] = []
  i = 0
  n = len(messages)
  while i < n:
    m = messages[i]
    role = m.get("role")
    if role == "assistant" and m.get("tool_calls"):
      calls = list(m["tool_calls"])
      seen_ids: set[str] = set()
      fixed_calls = []
      for idx, c in enumerate(calls):
        cid = str(c.get("id") or f"call_{i}_{idx}")
        while cid in seen_ids:
          cid = f"{cid}_{idx}"
        seen_ids.add(cid)
        fixed_calls.append({**c, "id": cid})
      paired.append({**m, "tool_calls": fixed_calls})
      i += 1
      tool_by_id: dict[str, dict[str, Any]] = {}
      while i < n and messages[i].get("role") == "tool":
        tm = messages[i]
        tcid = str(tm.get("tool_call_id") or "")
        if tcid in seen_ids and tcid not in tool_by_id:
          tool_by_id[tcid] = tm
        i += 1
      for fc in fixed_calls:
        cid = fc["id"]
        if cid in tool_by_id:
          paired.append(tool_by_id[cid])
        else:
          paired.append({
              "role": "tool",
              "tool_call_id": cid,
              "content": "error: tool execution did not return a result",
          })
      continue
    if role == "tool":
      # Orphan tool message with no preceding assistant tool_calls -> drop.
      i += 1
      continue
    paired.append(m)
    i += 1

  # Merge consecutive `user` messages cleanly.
  merged_msgs: list[dict[str, Any]] = []
  for m in paired:
    if (
        merged_msgs
        and m.get("role") == "user"
        and merged_msgs[-1].get("role") == "user"
    ):
      prev = merged_msgs[-1]
      c1, c2 = prev.get("content"), m.get("content")
      if isinstance(c1, str) and isinstance(c2, str):
        merged_msgs[-1] = {**prev, "content": f"{c1}\n\n{c2}" if c1 and c2 else (c1 or c2)}
      else:
        b1 = _to_content_blocks(c1)
        b2 = _to_content_blocks(c2)
        merged_msgs[-1] = {**prev, "content": b1 + b2}
    else:
      merged_msgs.append(m)
  return merged_msgs


def mark_cache_breakpoints(
    messages: list[dict[str, Any]], enable: bool
) -> list[dict[str, Any]]:
  """Adds at most 2 Claude ephemeral cache breakpoints on a copy of `messages`.

  Breakpoint 1: System prompt (index 0).
  Breakpoint 2: Newest `user` message text block (leaves `role: "tool"` strings
  and `image_url` blocks untouched for maximum gateway compatibility).
  """
  if not enable or not messages:
    return messages
  out = list(messages)
  targets: list[int] = [0]
  for idx in range(len(out) - 1, 0, -1):
    if out[idx].get("role") == "user":
      targets.append(idx)
      break
  for idx in dict.fromkeys(targets):
    m = out[idx]
    content = m.get("content")
    if isinstance(content, str) and content:
      out[idx] = {
          **m,
          "content": [{
              "type": "text",
              "text": content,
              "cache_control": {"type": "ephemeral"},
          }],
      }
    elif isinstance(content, list) and content:
      blocks = [dict(b) if isinstance(b, dict) else b for b in content]
      # Put cache_control on the last non-empty text dict block (never image_url).
      for b_idx in range(len(blocks) - 1, -1, -1):
        blk = blocks[b_idx]
        if isinstance(blk, dict) and blk.get("type") == "text" and blk.get("text"):
          blocks[b_idx] = {
              **blk,
              "cache_control": {"type": "ephemeral"},
          }
          out[idx] = {**m, "content": blocks}
          break
  return out


def strip_all_images(messages: list[dict[str, Any]]) -> bool:
  """Replaces any `image_url` blocks with text placeholders in place."""
  changed = False
  for m in messages:
    content = m.get("content")
    if not isinstance(content, list):
      continue
    msg_changed = False
    new_blocks = []
    for block in content:
      if isinstance(block, dict) and block.get("type") == "image_url":
        new_blocks.append({
            "type": "text",
            "text": "[image omitted: model endpoint does not accept images]",
        })
        msg_changed = True
        changed = True
      else:
        new_blocks.append(block)
    if msg_changed:
      m["content"] = new_blocks
  return changed


def parse_arguments(call: dict[str, Any]) -> dict[str, Any] | str:
  """Parses tool call JSON arguments cleanly, rewriting canonical JSON."""

  def reject(constant: str) -> None:
    raise ValueError(f"{constant} is not valid JSON")

  try:
    args = json.loads(call["arguments"] or "{}", parse_constant=reject)
    if not isinstance(args, dict):
      raise ValueError("the arguments must be a JSON object")
    call["arguments"] = (
        json.dumps(args, ensure_ascii=False)
        .encode("utf-8", "replace")
        .decode("utf-8")
    )
    return args
  except ValueError as exc:
    call["arguments"] = "{}"
    return (
        f"error: the arguments are not a valid JSON object ({exc}); send the"
        " call again"
    )


def response_input(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
  """Converts normalized Chat Completions messages into Responses API input."""
  items: list[dict[str, Any]] = []
  for m in normalize_messages_for_send(messages):
    if m["role"] == "tool":
      items.append({
          "type": "function_call_output",
          "call_id": m["tool_call_id"],
          "output": m["content"],
      })
    elif m["role"] != "assistant":
      content = m["content"]
      if isinstance(content, list):
        converted = []
        for b in content:
          if isinstance(b, dict) and b.get("type") == "image_url":
            url = (b.get("image_url") or {}).get("url", "")
            converted.append({"type": "input_image", "image_url": url})
          elif isinstance(b, dict) and b.get("type") == "text":
            converted.append({"type": "input_text", "text": b.get("text", "")})
        items.append({"role": m["role"], "content": converted})
      else:
        items.append({"role": m["role"], "content": content})
    elif "output_items" in m:
      calls = iter(m.get("tool_calls") or [])
      for item in m["output_items"]:
        call = None
        if item.get("type") == "function_call":
          call = next(calls, None)
        if call:
          item = {
              **item,
              "call_id": call["id"],
              "name": call["function"]["name"],
              "arguments": call["function"]["arguments"],
          }
        items.append(item)
    else:
      if m.get("content"):
        items.append({"role": "assistant", "content": m["content"]})
      for c in m.get("tool_calls") or []:
        items.append({
            "type": "function_call",
            "call_id": c["id"],
            "name": c["function"]["name"],
            "arguments": c["function"]["arguments"],
        })
  return items


def chat_usage(usage: Any) -> Any:
  if usage is None:
    return None
  details = getattr(usage, "input_tokens_details", None)
  return types.SimpleNamespace(
      prompt_tokens=usage.input_tokens or 0,
      completion_tokens=usage.output_tokens or 0,
      prompt_tokens_details=types.SimpleNamespace(
          cached_tokens=getattr(details, "cached_tokens", 0) or 0
      ),
  )


def stream_error(error: Any) -> openai.OpenAIError:
  def field(name: str) -> Any:
    if isinstance(error, dict):
      return error.get(name)
    return getattr(error, name, None)

  message = str(field("message") or "")
  named = {field("type"), field("code")} & BAD_REQUEST
  if named or CONTEXT_FULL.search(message):
    return StreamBadRequest(message)
  return StreamCut(f"stream reported transient error ({field('code') or 'unknown'})")


class Reply:
  """Accumulates a streamed completion and its tool calls safely."""

  def __init__(self) -> None:
    self.text = ""
    self.reasoning = ""
    self.calls: dict[int, dict[str, Any]] = {}
    self.usage: Any = None
    self.finish: str | None = None
    self.extra: dict[str, Any] = {}
    self._by_index: dict[Any, int] = {}
    self._by_id: dict[str, int] = {}
    self._last: int | None = None

  def add_call(self, part: Any) -> None:
    index = getattr(part, "index", None)
    call_id = getattr(part, "id", None) or ""
    function = getattr(part, "function", None)
    name = (getattr(function, "name", None) or "") if function else ""

    key = self._by_index.get(index) if index is not None else None
    if key is not None:
      existing = self.calls[key]
      # New distinct call reusing or omitting index:
      if call_id and existing["id"] not in ("", call_id):
        key = None
      elif name and self._starts_new_call(existing, name):
        key = None

    if key is None and call_id and call_id in self._by_id:
      cand = self._by_id[call_id]
      # Guard against endpoints emitting identical dummy IDs for two calls!
      if not (name and self._starts_new_call(self.calls[cand], name)):
        key = cand
      else:
        call_id = ""  # Force fresh unique ID synthesis at end of stream.

    if (
        key is None
        and index is None
        and not call_id
        and self._last is not None
        and not (name and self._starts_new_call(self.calls[self._last], name))
    ):
      key = self._last

    if key is None:
      key = len(self.calls)
      self.calls[key] = {
          "id": "",
          "name": "",
          "arguments": "",
          "extra": {},
          "function_extra": {},
      }
    if index is not None:
      self._by_index[index] = key
    if call_id:
      self._by_id[call_id] = key
    call = self.calls[key]
    call["id"] = call["id"] or call_id
    call["name"] = call["name"] or name
    call["arguments"] += (
        (getattr(function, "arguments", None) or "") if function else ""
    )
    call["extra"] = merged(call["extra"], extra_fields(part, CALL_FIELDS))
    if function:
      call["function_extra"] = merged(
          call["function_extra"], extra_fields(function, FUNCTION_FIELDS)
      )
    self._last = key

  @staticmethod
  def _starts_new_call(call: dict[str, Any], incoming_name: str) -> bool:
    if not call["name"]:
      return False
    if incoming_name != call["name"]:
      return True
    if not call["arguments"].strip():
      return False
    try:
      return isinstance(json.loads(call["arguments"]), dict)
    except ValueError:
      return False

  def message(self) -> dict[str, Any]:
    cleaned_text = self.text or None
    if cleaned_text and not visible(cleaned_text) and not self.calls:
      # Assistant emitted only `<think>...</think>` with zero visible answer and
      # zero tool calls: keep visible placeholder so history never holds pure
      # hidden tags that confuse subsequent nudges.
      cleaned_text = None
    msg: dict[str, Any] = {
        **self.extra,
        "role": "assistant",
        "content": cleaned_text,
    }
    if self.calls:
      msg["tool_calls"] = [
          {
              **c["extra"],
              "id": c["id"],
              "type": "function",
              "function": {
                  **c["function_extra"],
                  "name": c["name"],
                  "arguments": c["arguments"],
              },
          }
          for c in self.calls.values()
      ]
    if self.reasoning:
      msg["reasoning_content"] = self.reasoning
    return drop_thinking(msg, unless=signed)


@dataclasses.dataclass
class TelemetryStats:
  """Tracks token usage, cache hit rate, calls, missing usage, and est cost."""

  total_calls: int = 0
  unmetered_calls: int = 0
  total_input_tokens: int = 0
  total_cached_tokens: int = 0
  total_output_tokens: int = 0
  phase_calls: dict[str, int] = dataclasses.field(default_factory=dict)
  phase_input_tokens: dict[str, int] = dataclasses.field(default_factory=dict)
  phase_cached_tokens: dict[str, int] = dataclasses.field(default_factory=dict)
  phase_output_tokens: dict[str, int] = dataclasses.field(default_factory=dict)
  phase_wall_sec: dict[str, float] = dataclasses.field(default_factory=dict)
  tool_counts: dict[str, int] = dataclasses.field(default_factory=dict)
  compactions: int = 0
  vision_inspections: int = 0
  retries: int = 0
  rollbacks: int = 0

  def record_call(
      self,
      phase: str,
      input_tokens: int,
      output_tokens: int,
      cached_tokens: int,
      elapsed_sec: float,
      *,
      metered: bool = True,
  ) -> None:
    self.total_calls += 1
    if not metered:
      self.unmetered_calls += 1
    self.total_input_tokens += input_tokens
    self.total_cached_tokens += cached_tokens
    self.total_output_tokens += output_tokens
    self.phase_calls[phase] = self.phase_calls.get(phase, 0) + 1
    self.phase_input_tokens[phase] = (
        self.phase_input_tokens.get(phase, 0) + input_tokens
    )
    self.phase_cached_tokens[phase] = (
        self.phase_cached_tokens.get(phase, 0) + cached_tokens
    )
    self.phase_output_tokens[phase] = (
        self.phase_output_tokens.get(phase, 0) + output_tokens
    )
    self.phase_wall_sec[phase] = (
        self.phase_wall_sec.get(phase, 0.0) + elapsed_sec
    )

  def est_cost_usd(self, cfg: HarnessConfig) -> float:
    uncached = max(0, self.total_input_tokens - self.total_cached_tokens)
    p = cfg.profile
    return (
        uncached * p.est_input_usd_per_m
        + self.total_cached_tokens * p.est_cached_usd_per_m
        + self.total_output_tokens * p.est_output_usd_per_m
    ) / 1_000_000.0

  def summary_dict(self, cfg: HarnessConfig) -> dict[str, Any]:
    cache_rate = (
        round(self.total_cached_tokens / self.total_input_tokens, 4)
        if self.total_input_tokens > 0
        else 0.0
    )
    return {
        "model": cfg.model_name,
        "calls": self.total_calls,
        "unmetered_calls": self.unmetered_calls,
        "input_tokens": self.total_input_tokens,
        "cached_tokens": self.total_cached_tokens,
        "cache_hit_rate": cache_rate,
        "output_tokens": self.total_output_tokens,
        "est_cost_usd": round(self.est_cost_usd(cfg), 4),
        "compactions": self.compactions,
        "vision_inspections": self.vision_inspections,
        "retries": self.retries,
        "rollbacks": self.rollbacks,
        "phase_calls": self.phase_calls,
        "phase_input_tokens": self.phase_input_tokens,
        "phase_cached_tokens": self.phase_cached_tokens,
        "phase_output_tokens": self.phase_output_tokens,
        "phase_wall_sec": {
            k: round(v, 1) for k, v in self.phase_wall_sec.items()
        },
        "tool_counts": self.tool_counts,
    }


CompactFn = Callable[[bool], Coroutine[Any, Any, bool]]


class LLMClient:
  """Model-agnostic streaming client with deadline & 400-remedy guarantees."""

  def __init__(
      self,
      session: taskbridge.Session,
      cfg: HarnessConfig,
      telemetry: TelemetryStats,
      openai_client: openai.AsyncOpenAI | None = None,
  ) -> None:
    self.session = session
    self.cfg = cfg
    self.telemetry = telemetry
    self._owns_client = openai_client is None
    self.client = openai_client or openai.AsyncOpenAI(
        base_url=cfg.model_base_url or None,
        api_key=cfg.model_api_key or "none",
        max_retries=0,
        timeout=1800,  # Matches egress proxy 30-min idle ceiling!
    )
    self.output_ceiling = cfg.max_output_tokens
    self.context_window: int = cfg.profile.default_context_window
    self.max_output = self.output_ceiling
    self.prompt_tokens = 0
    self.token_limit = cfg.profile.preferred_token_field
    self.include_stream_usage = True
    self.effort: dict[str, Any] = (
        {"reasoning_effort": cfg.reasoning_effort}
        if cfg.reasoning_effort
        else {}
    )
    self.responses = cfg.profile.use_responses_api
    self.vision_supported = cfg.enable_vision

  async def close(self) -> None:
    if self._owns_client:
      with contextlib.suppress(Exception):
        await self.client.close()

  def room(self, est_prompt: int | None = None) -> int:
    used = max(self.prompt_tokens, est_prompt or 0)
    return self.context_window - used - CONTEXT_MARGIN

  def output_limit(self, est_prompt: int | None = None) -> int:
    rm = self.room(est_prompt)
    return max(MIN_OUTPUT, min(self.output_ceiling, rm))

  def compact_threshold(self) -> int:
    rm = min(self.output_ceiling, self.context_window // 3)
    return max(
        self.context_window // 4,
        min(
            self.cfg.compact_at_tokens,
            self.context_window - rm - CONTEXT_MARGIN,
        ),
    )

  @staticmethod
  def estimate_tokens(
      messages: list[dict[str, Any]],
      tools: list[dict[str, Any]] | None = None,
  ) -> int:
    total_chars = len(json.dumps(tools)) if tools else 0
    for m in messages:
      clean = {k: v for k, v in m.items() if k != "output_items"}
      content = clean.get("content")
      if isinstance(content, list):
        parts = []
        for b in content:
          if isinstance(b, dict) and b.get("type") == "image_url":
            total_chars += 6400  # ~1,600 tokens per high-res image tile set
          else:
            parts.append(b)
        total_chars += len(json.dumps({**clean, "content": parts}))
      else:
        total_chars += len(json.dumps(clean))
    return total_chars // 4

  def _request_fingerprint(
      self,
      messages: list[dict[str, Any]],
      tools: list[dict[str, Any]],
      tool_choice: str = "auto",
  ) -> str:
    """Computes exact SHA-256 over the normalized outbound wire payload."""
    est = self.estimate_tokens(messages, tools)
    max_out = self.output_limit(est)
    outbound = normalize_messages_for_send(messages)
    if self.responses:
      wire: dict[str, Any] = {
          "api": "responses",
          "model": self.cfg.model_name,
          "input": response_input(outbound),
          "max_output_tokens": max_out,
          "effort": self.effort,
          "tools": tools if (tools and tool_choice != "none") else [],
          "tool_choice": tool_choice if (tools and tool_choice != "none") else "none",
      }
    else:
      wire = {
          "api": "chat",
          "model": self.cfg.model_name,
          "messages": mark_cache_breakpoints(
              outbound, self.cfg.profile.explicit_cache_control
          ),
          "token_field": self.token_limit,
          "max_output": max_out,
          "effort": self.effort,
          "stream_usage": self.include_stream_usage,
          "tools": tools if (tools and tool_choice != "none") else [],
          "tool_choice": tool_choice if (tools and tool_choice != "none") else "none",
      }
    return hashlib.sha256(
        json.dumps(wire, sort_keys=True, ensure_ascii=True, default=str).encode("utf-8")
    ).hexdigest()

  def learn_context(self, error: str) -> bool:
    win = WINDOW_RE.search(error)
    prm = PROMPT_RE.search(error)
    if win:
      self.context_window = int(next(g for g in win.groups() if g))
    if prm:
      self.prompt_tokens = int(next(g for g in prm.groups() if g))
    return bool(prm and win)

  def _use_responses(self, error: str) -> bool:
    if self.responses or not RESPONSES_ONLY.search(error):
      return False
    self.responses = True
    return True

  def _toggle_token_field(self, error: str) -> bool:
    if not UNSUPPORTED.search(error):
      return False
    if (
        self.token_limit == "max_completion_tokens"
        and "max_completion_tokens" in error
    ):
      self.token_limit = "max_tokens"
      return True
    if self.token_limit == "max_tokens" and re.search(r"\bmax_tokens\b", error):
      self.token_limit = "max_completion_tokens"
      return True
    return False

  def _drop_stream_options(self, error: str) -> bool:
    if not self.include_stream_usage or not STREAM_OPTIONS_REJECTED.search(error):
      return False
    self.include_stream_usage = False
    return True

  def _drop_effort(self, error: str) -> bool:
    if not self.effort or not EFFORT_REJECTED.search(error):
      return False
    self.effort = {}
    return True

  def _shrink_output(self, error: str) -> bool:
    if UNSUPPORTED.search(error):
      return False
    limit = re.search(r"(\d+)\s*\(exclusive\)", error)
    stated = re.search(
        r"at most (\d+)|(\d+), which is the maximum|maximum (?:allowed"
        r" )?(?:number of )?(?:output|completion) tokens (?:is |of )?(\d+)",
        error,
        re.I,
    )
    if limit:
      new = int(limit.group(1)) - 1
    elif stated:
      new = int(next(g for g in stated.groups() if g))
    elif re.search(
        r"max_?(completion_)?tokens|maxOutputTokens|output tokens", error, re.I
    ):
      new = self.max_output // 2
    else:
      return False
    if new >= self.max_output or new < MIN_OUTPUT:
      return False
    self.output_ceiling = new
    return True

  async def complete(
      self,
      messages: list[dict[str, Any]],
      tools: list[dict[str, Any]],
      phase: str,
      tool_choice: str = "auto",
      deadline_mono: float | None = None,
      on_context_full: CompactFn | None = None,
      on_cut_unread: Callable[[], bool] | None = None,
      on_vision_disabled: Callable[[], list[dict[str, Any]]] | None = None,
  ) -> Reply:
    """Streams one completion bounded strictly by `deadline_mono`."""
    waits = iter(RETRY_WAITS)
    remedies = 0
    active_tools = tools

    while True:
      if deadline_mono is not None and time.monotonic() >= deadline_mono:
        raise CutOff("")

      # Proactive pre-send compaction check incorporating new messages & tools!
      est_prompt = self.estimate_tokens(messages, active_tools)
      if est_prompt > self.compact_threshold() and on_context_full is not None:
        await on_context_full(False)
        est_prompt = self.estimate_tokens(messages, active_tools)

      if est_prompt + CONTEXT_MARGIN + MIN_OUTPUT > self.context_window:
        if on_context_full is not None:
          await on_context_full(True)
          est_prompt = self.estimate_tokens(messages, active_tools)
        if est_prompt + CONTEXT_MARGIN + MIN_OUTPUT > self.context_window:
          raise OutOfTime("The request does not fit the current model context window")

      t0 = time.monotonic()
      before_fp = self._request_fingerprint(messages, active_tools, tool_choice)
      try:
        reply = await self._stream(
            messages=messages,
            tools=active_tools,
            tool_choice=tool_choice,
            deadline_mono=deadline_mono,
            est_prompt=est_prompt,
        )
        if reply.finish is None:
          raise StreamCut("stream ended without finish_reason")
        elapsed = time.monotonic() - t0
        await self._record(reply, phase, est_prompt, elapsed)
        return reply
      except openai.APIStatusError as exc:
        if exc.status_code == 400 and remedies < MAX_REMEDIES_PER_CALL:
          remedies += 1
          changed, active_tools = await self._remedy(
              str(exc),
              messages,
              active_tools,
              on_context_full,
              on_cut_unread,
              on_vision_disabled,
          )
          after_fp = self._request_fingerprint(messages, active_tools, tool_choice)
          if changed and after_fp != before_fp:
            continue
        if not (exc.status_code in (408, 409, 429) or exc.status_code >= 500):
          raise
        failure: Exception = exc
      except StreamBadRequest as exc:
        if remedies < MAX_REMEDIES_PER_CALL:
          remedies += 1
          changed, active_tools = await self._remedy(
              str(exc),
              messages,
              active_tools,
              on_context_full,
              on_cut_unread,
              on_vision_disabled,
          )
          after_fp = self._request_fingerprint(messages, active_tools, tool_choice)
          if changed and after_fp != before_fp:
            continue
        raise
      except (openai.APIError, StreamCut) as exc:
        failure = exc

      self.telemetry.retries += 1
      wait = next(waits, None)
      if wait is None:
        raise failure
      if deadline_mono is not None and (time.monotonic() + wait + 2.0) >= deadline_mono:
        await self.session.log(
            safe_event(
                "llm_no_time_for_retry",
                phase=phase,
                wait_sec=wait,
                **redact_exception(failure),
            )
        )
        raise OutOfTime("deadline exceeded before retry") from failure
      await self.session.log(
          safe_event(
              "llm_retry",
              phase=phase,
              wait_sec=wait,
              **redact_exception(failure),
          )
      )
      await asyncio.sleep(wait)

  async def _remedy(
      self,
      error: str,
      messages: list[dict[str, Any]],
      active_tools: list[dict[str, Any]],
      on_context_full: CompactFn | None,
      on_cut_unread: Callable[[], bool] | None,
      on_vision_disabled: Callable[[], list[dict[str, Any]]] | None,
  ) -> tuple[bool, list[dict[str, Any]]]:
    if IMAGE_UNSUPPORTED.search(error) and self.vision_supported:
      self.vision_supported = False
      stripped = strip_all_images(messages)
      new_tools = (
          on_vision_disabled()
          if on_vision_disabled is not None
          else [
              t
              for t in active_tools
              if (t.get("function") or {}).get("name") != "inspect_visual"
          ]
      )
      await self.session.log(safe_event("vision_disabled_fallback"))
      return (stripped or len(new_tools) != len(active_tools)), new_tools

    if CONTEXT_FULL.search(error):
      sent = self.max_output
      measured = self.learn_context(error)
      est = self.estimate_tokens(messages, active_tools)
      if (
          measured
          and self.room(est) >= MIN_OUTPUT
          and self.output_limit(est) < sent
      ):
        return True, active_tools
      if on_context_full and await on_context_full(True):
        return True, active_tools
      if on_cut_unread and on_cut_unread():
        return True, active_tools
      if self.output_ceiling > MIN_OUTPUT * 2:
        self.output_ceiling = max(MIN_OUTPUT, self.output_ceiling // 2)
        return True, active_tools
      return False, active_tools

    changed = (
        self._use_responses(error)
        or self._toggle_token_field(error)
        or self._drop_stream_options(error)
        or self._drop_effort(error)
        or self._shrink_output(error)
    )
    return changed, active_tools

  async def _stream(
      self,
      messages: list[dict[str, Any]],
      tools: list[dict[str, Any]],
      tool_choice: str,
      deadline_mono: float | None,
      est_prompt: int,
  ) -> Reply:
    self.max_output = self.output_limit(est_prompt)
    reply = Reply()
    outbound = normalize_messages_for_send(messages)

    async def read() -> None:
      if self.responses:
        await self._respond(reply, outbound, tools, tool_choice)
        return
      kwargs: dict[str, Any] = {
          "model": self.cfg.model_name,
          "messages": mark_cache_breakpoints(
              outbound, self.cfg.profile.explicit_cache_control
          ),
          "stream": True,
          **self.effort,
          self.token_limit: self.max_output,
      }
      if self.include_stream_usage:
        kwargs["stream_options"] = {"include_usage": True}
      if tools and tool_choice != "none":
        kwargs["tools"] = tools
        kwargs["tool_choice"] = tool_choice
      elif tools and tool_choice == "none":
        # Omit tools or pass tool_choice="none" cleanly; omitting tools when
        # none are allowed avoids Gemini/OpenAI tool_choice="none" schema quirks
        # AND saves tool-schema tokens on wrap-up/summary calls!
        pass

      stream = await self.client.chat.completions.create(**kwargs)
      async with stream:
        async for chunk in stream:
          reply.usage = chunk.usage or reply.usage
          if not chunk.choices:
            continue
          delta = chunk.choices[0].delta
          reply.finish = chunk.choices[0].finish_reason or reply.finish
          reply.text += delta.content or ""
          reply.reasoning += (
              getattr(delta, "reasoning_content", None)
              or getattr(delta, "reasoning", None)
              or ""
          )
          reply.extra = merged(reply.extra, extra_fields(delta, DELTA_FIELDS))
          for part in delta.tool_calls or []:
            reply.add_call(part)

    timeout = (
        None
        if deadline_mono is None
        else max(0.0, deadline_mono - time.monotonic())
    )
    try:
      await asyncio.wait_for(read(), timeout)
    except asyncio.TimeoutError:
      raise CutOff(visible(reply.text)) from None
    except openai.APIError as exc:
      said = {
          "message": getattr(exc, "message", None) or str(exc),
          "type": getattr(exc, "type", None),
          "code": getattr(exc, "code", None),
      }
      if isinstance(exc, openai.APIStatusError) or isinstance(
          stream_error(said), StreamCut
      ):
        raise
      raise StreamBadRequest(said["message"]) from exc

    used_ids: set[str] = set()
    for idx, call in reply.calls.items():
      cid = call["id"] or f"call_{idx}_{len(messages)}"
      while cid in used_ids:
        cid = f"{cid}_{idx}"
      used_ids.add(cid)
      call["id"] = cid
      call["name"] = call["name"].split("<|")[0].strip()
    return reply

  async def _respond(
      self,
      reply: Reply,
      outbound: list[dict[str, Any]],
      tools: list[dict[str, Any]],
      tool_choice: str,
  ) -> None:
    effort = self.effort.get("reasoning_effort")
    kwargs: dict[str, Any] = {
        "model": self.cfg.model_name,
        "input": response_input(outbound),
        "stream": True,
        "store": False,
        "include": ["reasoning.encrypted_content"],
        "max_output_tokens": self.max_output,
        **({"reasoning": {"effort": effort}} if effort else {}),
    }
    if tools and tool_choice != "none":
      kwargs["tools"] = [
          {"type": "function", **t["function"], "strict": False} for t in tools
      ]
      kwargs["tool_choice"] = tool_choice

    stream = await self.client.responses.create(**kwargs)
    async with stream:
      async for event in stream:
        kind = getattr(event, "type", "")
        if kind == "response.output_text.delta":
          reply.text += event.delta or ""
        elif kind in ("error", "response.failed"):
          raise stream_error(
              getattr(getattr(event, "response", None), "error", None) or event
          )
        elif kind in ("response.completed", "response.incomplete"):
          done = event.response
          items = [i.model_dump(exclude_none=True) for i in done.output or []]
          reply.extra = {"output_items": items}
          reply.text = "".join(
              part.get("text", "")
              for item in items
              if item.get("type") == "message"
              for part in item.get("content") or []
              if part.get("type") == "output_text"
          )
          for item in items:
            if item.get("type") == "function_call":
              reply.calls[len(reply.calls)] = {
                  "id": item.get("call_id") or "",
                  "name": item.get("name") or "",
                  "arguments": item.get("arguments") or "",
                  "extra": {},
                  "function_extra": {},
              }
          reply.usage = chat_usage(done.usage)
          reason = getattr(done.incomplete_details, "reason", None)
          if kind == "response.completed":
            reply.finish = "tool_calls" if reply.calls else "stop"
          else:
            reply.finish = reason if reason == "content_filter" else "length"

  async def _record(
      self,
      reply: Reply,
      phase: str,
      est_prompt: int,
      elapsed: float,
  ) -> None:
    if reply.usage is None:
      self.prompt_tokens = est_prompt
      self.telemetry.record_call(
          phase, est_prompt, 0, 0, elapsed, metered=False
      )
      return
    in_tok = int(reply.usage.prompt_tokens or 0)
    out_tok = int(reply.usage.completion_tokens or 0)
    cached = int(
        getattr(
            getattr(reply.usage, "prompt_tokens_details", None),
            "cached_tokens",
            0,
        )
        or 0
    )
    self.prompt_tokens = in_tok
    self.telemetry.record_call(
        phase, in_tok, out_tok, cached, elapsed, metered=True
    )
    await self.session.usage(self.cfg.model_name, in_tok, out_tok, cached)
