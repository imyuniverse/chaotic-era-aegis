# Copyright 2026 Team Chaotic Era
# Licensed under the Apache License, Version 2.0.

"""WebSocket serve entrypoint for AEGIS v3.0 (Team Chaotic Era).

Speaks the PLE serve protocol (v1) via `taskbridge.run(solve)`.
Emits zero task paths or prompt text to stderr (`docs/rules.md` Fair Play).
"""

from __future__ import annotations

import sys

import taskbridge

from aegis.config import HarnessConfig
from aegis.orchestrator import AEGISOrchestrator


async def solve(session: taskbridge.Session) -> str:
  """Handles one PLE task session end-to-end with AEGIS v3.0."""
  cfg = HarnessConfig.from_env(require_endpoint=True)
  print(
      f"aegis_v3: model={cfg.model_name} family={cfg.profile.family}"
      f" effort={cfg.reasoning_effort} vision={cfg.enable_vision}"
      f" mcp_count={len(session.mcp_servers)}",
      file=sys.stderr,
      flush=True,
  )
  orchestrator = AEGISOrchestrator(session, cfg)
  return await orchestrator.run()


if __name__ == "__main__":
  taskbridge.run(solve)
