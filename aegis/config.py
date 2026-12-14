# Copyright 2026 Team Chaotic Era
# Licensed under the Apache License, Version 2.0.

"""Central configuration and cross-model capability matrix for AEGIS v2.0.

Supports all eleven Google-sponsored `google-cloud/<id>` foundation models
without code changes, adapting reasoning effort, token limit field names,
prompt caching breakpoints, multimodal image support, output ceilings, and
compaction thresholds safely per model profile.
"""

from __future__ import annotations

import dataclasses
import os

VALID_EFFORTS = frozenset({"minimal", "low", "medium", "high", "xhigh", "max"})


def _env_bool(name: str, default: bool) -> bool:
  raw = os.environ.get(name)
  if raw is None or raw == "":
    return default
  return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_int(name: str, default: int) -> int:
  raw = os.environ.get(name)
  if raw is None or raw == "":
    return default
  try:
    return int(raw)
  except ValueError:
    return default


@dataclasses.dataclass(frozen=True)
class ModelProfile:
  """Provider- and model-specific capability & compatibility profile."""

  family: str
  default_effort: str | None
  allowed_efforts: tuple[str, ...]
  supports_vision: bool
  explicit_cache_control: bool
  default_context_window: int
  default_compact_at: int
  default_max_output: int
  preferred_token_field: str = "max_completion_tokens"
  use_responses_api: bool = False
  est_input_usd_per_m: float = 3.0
  est_cached_usd_per_m: float = 0.3
  est_output_usd_per_m: float = 15.0


def resolve_model_profile(model_name: str) -> ModelProfile:
  """Infers optimal API capabilities from `MODEL_NAME`."""
  m = (model_name or "").lower()

  if "claude" in m:
    # Per docs/models.md: Claude Opus 5.5 defaults to "max", uses 32000 generous
    # output tokens, requires explicit ephemeral cache breakpoints, and forbids
    # temperature/top_p/top_k/budget_tokens/forced tool_choice.
    return ModelProfile(
        family="claude",
        default_effort="max",
        allowed_efforts=("low", "medium", "high", "max"),
        supports_vision=True,
        explicit_cache_control=True,
        default_context_window=1_000_000,
        default_compact_at=160_000,
        default_max_output=32_000,
        preferred_token_field="max_tokens",
        est_input_usd_per_m=5.0,
        est_cached_usd_per_m=0.5,
        est_output_usd_per_m=25.0,
    )
  if "gemini-4" in m:
    # Gemini 4 (Neon, Argon, Carbon, Hydrogen): 1,048,576 window, up to 65,536
    # output; MUST use "high" (Gemini OpenAI Chat Completions refuses "max" or
    # reasons less on Argon).
    is_flash_tier = "hydrogen" in m or "flash" in m
    return ModelProfile(
        family="gemini",
        default_effort="high",
        allowed_efforts=("low", "medium", "high"),
        supports_vision=True,
        explicit_cache_control=False,
        default_context_window=1_048_576,
        default_compact_at=200_000,
        default_max_output=32_000,
        preferred_token_field="max_completion_tokens",
        est_input_usd_per_m=0.5 if is_flash_tier else 2.0,
        est_cached_usd_per_m=0.05 if is_flash_tier else 0.2,
        est_output_usd_per_m=3.0 if is_flash_tier else 12.0,
    )
  if "gemini-3" in m or "gemini" in m:
    is_flash = "flash" in m
    return ModelProfile(
        family="gemini",
        default_effort="high",
        allowed_efforts=("low", "medium", "high"),
        supports_vision=True,
        explicit_cache_control=False,
        default_context_window=1_048_576,
        default_compact_at=180_000,
        default_max_output=32_000,
        preferred_token_field="max_completion_tokens",
        est_input_usd_per_m=0.3 if is_flash else 2.0,
        est_cached_usd_per_m=0.03 if is_flash else 0.2,
        est_output_usd_per_m=2.5 if is_flash else 12.0,
    )
  if "glm" in m:
    return ModelProfile(
        family="glm",
        default_effort="max",
        allowed_efforts=("low", "medium", "high", "max"),
        supports_vision=False,
        explicit_cache_control=False,
        default_context_window=200_000,
        default_compact_at=110_000,
        default_max_output=24_000,
        est_input_usd_per_m=1.0,
        est_cached_usd_per_m=0.2,
        est_output_usd_per_m=4.0,
    )
  if "gpt-6" in m:
    return ModelProfile(
        family="openai-responses",
        default_effort="max",
        allowed_efforts=("low", "medium", "high", "max"),
        supports_vision=True,
        explicit_cache_control=False,
        default_context_window=400_000,
        default_compact_at=160_000,
        default_max_output=32_000,
        use_responses_api=True,
        est_input_usd_per_m=5.0,
        est_cached_usd_per_m=0.5,
        est_output_usd_per_m=20.0,
    )
  if "gpt-oss" in m:
    return ModelProfile(
        family="gpt-oss",
        default_effort="high",
        allowed_efforts=("low", "medium", "high"),
        supports_vision=False,
        explicit_cache_control=False,
        default_context_window=131_072,
        default_compact_at=85_000,
        default_max_output=24_000,
        est_input_usd_per_m=0.2,
        est_cached_usd_per_m=0.05,
        est_output_usd_per_m=0.8,
    )
  if m.rsplit("/", 1)[-1] == "qwen3:8b":
    # Local Ollama runner reports 40,960 tokens even when a larger
    # OLLAMA_CONTEXT_LENGTH was requested. Leave room for tools and output.
    return ModelProfile(
        family="open-weight",
        default_effort=None,
        allowed_efforts=(),
        supports_vision=False,
        explicit_cache_control=False,
        default_context_window=40_960,
        default_compact_at=24_000,
        default_max_output=8_192,
        est_input_usd_per_m=0.0,
        est_cached_usd_per_m=0.0,
        est_output_usd_per_m=0.0,
    )
  if "gemma" in m or "llama" in m:
    return ModelProfile(
        family="open-weight",
        default_effort=None,
        allowed_efforts=(),
        supports_vision="llama-4" in m or "gemma-4" in m,
        explicit_cache_control=False,
        default_context_window=131_072,
        default_compact_at=80_000,
        default_max_output=16_384,
        est_input_usd_per_m=0.15,
        est_cached_usd_per_m=0.04,
        est_output_usd_per_m=0.6,
    )
  return ModelProfile(
      family="generic",
      default_effort="high",
      allowed_efforts=("low", "medium", "high", "max"),
      supports_vision=False,
      explicit_cache_control=False,
      default_context_window=128_000,
      default_compact_at=85_000,
      default_max_output=16_384,
  )


@dataclasses.dataclass(frozen=True)
class HarnessConfig:
  """Runtime harness configuration loaded & validated from environment variables."""

  model_name: str
  model_base_url: str
  model_api_key: str
  profile: ModelProfile

  reasoning_effort: str | None
  max_output_tokens: int
  compact_at_tokens: int
  max_fix_rounds: int

  enable_recon: bool
  enable_vision: bool
  enable_optimizer: bool
  enable_pe_audit: bool
  enable_parallel_tools: bool
  log_telemetry: bool
  redact_logs: bool

  # Scratch directory inside task container (strictly outside deliverable paths).
  state_dir: str = "/tmp/.aegis_state"

  # Context, visual & disk hygiene limits.
  tool_result_chars: int = 18_000
  spill_threshold_chars: int = 16_000
  direct_mcp_chars: int = 40_000
  max_tools: int = 128
  keep_recent_results: int = 10
  max_active_images: int = 4
  max_images_per_turn: int = 4
  max_task_visual_bytes: int = 32_000_000
  max_parallel_tool_calls: int = 6

  # Phase deadline shares for 6-hour PLE tasks.
  recon_share: float = 0.12
  worker_reserve_share: float = 0.28
  optimizer_reserve_share: float = 0.16
  wrap_up_max_sec: int = 45
  finish_margin_sec: int = 120
  min_phase_sec: int = 150
  fast_track_timeout_sec: int = 900

  @classmethod
  def from_env(cls, *, require_endpoint: bool = False) -> HarnessConfig:
    model_name = (os.environ.get("MODEL_NAME") or "").strip()
    base_url = (
        os.environ.get("MODEL_BASE_URL")
        or os.environ.get("OPENAI_BASE_URL")
        or ""
    ).strip()
    api_key = (
        os.environ.get("MODEL_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or ""
    ).strip()

    if require_endpoint and (not model_name or not base_url):
      raise RuntimeError(
          "Missing required MODEL_NAME or MODEL_BASE_URL environment variable"
      )

    profile = resolve_model_profile(model_name)

    effort_override = os.environ.get("AEGIS_REASONING_EFFORT") or os.environ.get(
        "REASONING_EFFORT"
    )
    if effort_override is not None and effort_override.strip():
      cand = effort_override.strip().lower()
      if cand == "none":
        reasoning_effort = None
      elif profile.allowed_efforts and cand not in profile.allowed_efforts:
        # Clamp invalid override (e.g. "max" on Gemini 4) to profile's valid default.
        reasoning_effort = profile.default_effort
      elif cand in VALID_EFFORTS:
        reasoning_effort = cand
      else:
        reasoning_effort = profile.default_effort
    else:
      reasoning_effort = profile.default_effort

    # Notice submission.yaml no longer hard-codes 32000/180000 globally, so
    # smaller-window models (gpt-oss-120b, glm-5.2, gemma, llama) automatically
    # use their safe profile defaults; explicit overrides are still clamped!
    raw_max_out = _env_int(
        "AEGIS_MAX_OUTPUT_TOKENS",
        _env_int("MAX_OUTPUT_TOKENS", profile.default_max_output),
    )
    max_out = min(
        max(1024, raw_max_out),
        max(4096, profile.default_context_window // 3),
    )

    default_compact = min(
        profile.default_compact_at,
        max(24_000, profile.default_context_window - max_out - 8_192),
    )
    raw_compact = _env_int(
        "AEGIS_COMPACT_AT_TOKENS",
        _env_int("COMPACT_AT_TOKENS", default_compact),
    )
    compact_at = min(
        max(16_000, raw_compact),
        max(24_000, profile.default_context_window - max_out - 8_192),
    )

    return cls(
        model_name=model_name,
        model_base_url=base_url,
        model_api_key=api_key or "none",
        profile=profile,
        reasoning_effort=reasoning_effort,
        max_output_tokens=max_out,
        compact_at_tokens=compact_at,
        max_fix_rounds=max(0, _env_int("AEGIS_MAX_FIX_ROUNDS", 2)),
        enable_recon=_env_bool("AEGIS_ENABLE_RECON", True),
        enable_vision=_env_bool("AEGIS_ENABLE_VISION", True)
        and profile.supports_vision,
        enable_optimizer=_env_bool("AEGIS_ENABLE_OPTIMIZER", True),
        enable_pe_audit=_env_bool("AEGIS_ENABLE_PE_AUDIT", True),
        enable_parallel_tools=_env_bool("AEGIS_ENABLE_PARALLEL_TOOLS", True),
        log_telemetry=_env_bool("AEGIS_LOG_TELEMETRY", True),
        redact_logs=_env_bool("AEGIS_REDACT_LOGS", True),
    )
