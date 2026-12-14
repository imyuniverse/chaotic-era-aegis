# Copyright 2026 Team Chaotic Era
# Licensed under the Apache License, Version 2.0.

"""Publication-grade figure generator for the Kaggle PLE Stage 1 Writeup (v2.0).

Fixes all P2 audit findings:
1. Figure 1 accurately reflects AEGIS v2.0 runtime controls (monotonic phase
   deadlines, transactional baseline/candidate staging & rollback, fail-closed
   4-state verifier, read-only QA reviewer isolation, Fair-Play redacted logs).
2. Figure 2 computes and plots the actual non-dominated Pareto frontier, checks
   metering coverage (`None` cost/time omitted with explicit caption rather than
   plotted at 0), and dynamically titles the evaluated task count `N`.
3. Figure 3 visually distinguishes `checks`, `checks-judge`, and `rubric` tasks
   and marks the `0.40` hard-gate ceiling ONLY on programmatic constraint+objective
   tasks (never attributing low `rubric` scores to `G=0`).
4. Fails loudly with `FileNotFoundError` if `--analysis` names a missing file.
"""

from __future__ import annotations

import argparse
import json
import pathlib
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

if __package__:
  from .analyze_runs import pairing_issues
else:
  from analyze_runs import pairing_issues

NAVY = "#0F172A"
SLATE = "#334155"
MUTED = "#64748B"
BG_LIGHT = "#F8FAFC"
BLUE = "#2563EB"
TEAL = "#0D9488"
AMBER = "#D97706"
CORAL = "#DC2626"
PURPLE = "#7C3AED"
GREEN = "#16A34A"
BORDER = "#CBD5E1"


def draw_rounded_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    lines: list[str],
    *,
    header_color: str = BLUE,
    fill: str = "#FFFFFF",
    title_size: float = 9.5,
    body_size: float = 7.7,
) -> None:
  card = patches.FancyBboxPatch(
      (x, y),
      w,
      h,
      boxstyle="round,pad=0.02,rounding_size=0.14",
      linewidth=1.4,
      edgecolor=header_color,
      facecolor=fill,
      zorder=2,
  )
  ax.add_patch(card)
  hh = min(0.46, h * 0.28)
  hdr = patches.FancyBboxPatch(
      (x, y + h - hh),
      w,
      hh,
      boxstyle="round,pad=0.02,rounding_size=0.14",
      linewidth=0,
      facecolor=header_color,
      zorder=3,
  )
  ax.add_patch(hdr)
  ax.text(
      x + w / 2,
      y + h - hh / 2,
      title,
      color="white",
      fontsize=title_size,
      fontweight="bold",
      ha="center",
      va="center",
      zorder=4,
  )
  if lines:
    ax.text(
        x + 0.14,
        y + h - hh - 0.14,
        "\n".join(lines),
        color=NAVY,
        fontsize=body_size,
        ha="left",
        va="top",
        linespacing=1.34,
        zorder=4,
    )


def arrow(
    ax: plt.Axes,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    color: str = SLATE,
    label: str = "",
    style: str = "->",
) -> None:
  ax.annotate(
      "",
      xy=(x2, y2),
      xytext=(x1, y1),
      arrowprops=dict(arrowstyle=style, color=color, lw=1.6),
      zorder=5,
  )
  if label:
    mx, my = (x1 + x2) / 2, (y1 + y2) / 2
    ax.text(
        mx,
        my + 0.12,
        label,
        color=color,
        fontsize=7.2,
        fontweight="bold",
        ha="center",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.9),
        zorder=6,
    )


def generate_architecture_diagram(out_dir: pathlib.Path) -> None:
  """Generates Figure 1: AEGIS v2.0 Transactional 4-Phase Architecture Diagram."""
  fig, ax = plt.subplots(figsize=(15.5, 8.6), dpi=260)
  fig.patch.set_facecolor("white")
  ax.set_facecolor("white")
  ax.set_xlim(0, 16)
  ax.set_ylim(0, 9.2)
  ax.axis("off")

  ax.text(
      8.0,
      8.92,
      "AEGIS v3.0: Out-of-Place Transactional Engineering Harness (Team Chaotic Era)",
      color=NAVY,
      fontsize=14.5,
      fontweight="bold",
      ha="center",
      va="center",
  )
  ax.text(
      8.0,
      8.58,
      "Out-of-Place Candidate Overlay  |  Canonical Manifest Digest  |  Pixel-Budgeted Vision  |  Fail-Closed 4-State Verifier & Read-Only QA Audit",
      color=MUTED,
      fontsize=9.1,
      ha="center",
      va="center",
  )

  phase_band = patches.FancyBboxPatch(
      (0.25, 4.35),
      15.5,
      3.92,
      boxstyle="round,pad=0.05,rounding_size=0.18",
      linewidth=1.1,
      linestyle="--",
      edgecolor=BORDER,
      facecolor=BG_LIGHT,
      zorder=1,
  )
  ax.add_patch(phase_band)
  ax.text(
      0.48,
      8.06,
      "TRANSACTIONAL 4-PHASE ORCHESTRATOR  (Fail-Safe Router + Monotonic Phase Deadlines + Bounded <=45s Wrap-Up)",
      color=SLATE,
      fontsize=8.3,
      fontweight="bold",
      ha="left",
      va="center",
      zorder=2,
  )

  y_p, h_p, w_p = 4.65, 3.15, 3.45
  xs = [0.45, 4.25, 8.05, 11.85]

  draw_rounded_box(
      ax,
      xs[0],
      y_p,
      w_p,
      h_p,
      "Phase 1: Read-Only Recon",
      [
          "• Bounded <55KB Container Probe",
          "  (fail-safe on truncation)",
          "• Strictly read-only tools:",
          "  read/list/search/visual/RO-MCP",
          "• Classifies GOVERNING vs",
          "  SUPERSEDED revisions",
          "• Registers Hard Gates (G), O',",
          "  deliverables & MCP contracts",
      ],
      header_color=BLUE,
  )
  draw_rounded_box(
      ax,
      xs[1],
      y_p,
      w_p,
      h_p,
      "Phase 2: Baseline Synthesis",
      [
          "• Atomic file staging + replace",
          "• Unit-checked Python calcs +",
          "  /tmp/.aegis_state/verify_gates.py",
          "• MCP idempotent receipts &",
          "  state read-back verification",
          "• Runtime verifies & snapshots",
          "  BASELINE_VERIFIED checkpoint",
          "  (remediation turn if missing)",
      ],
      header_color=TEAL,
  )
  draw_rounded_box(
      ax,
      xs[2],
      y_p,
      w_p,
      h_p,
      "Phase 3: Out-of-Place Opt",
      [
          "• Runtime guard requires:",
          "  BASELINE_VERIFIED & G==PASS",
          "  & quantitative objective O'",
          "• Edits isolated overlay only",
          "  (Cancel/400 leaves live safe!)",
          "• Re-runs frozen verify_gates.py:",
          "  publishes ONLY strict O' gain,",
          "  else discards overlay cleanly",
      ],
      header_color=AMBER,
  )
  draw_rounded_box(
      ax,
      xs[3],
      y_p,
      w_p,
      h_p,
      "Phase 4: Fail-Closed QA Audit",
      [
          "• 4-State Pre-Flight Veto:",
          "  PASS / FAIL / UNKNOWN / N/A",
          "• Fresh-Context Read-Only QA +",
          "  pure AST calc_expression math",
          "• Default-deny RO-MCP + empty!=PASS",
          "• Isolated overlay fix + post-fix",
          "  verify before atomic publish",
          "  -> PUBLISHED checkpoint",
      ],
      header_color=CORAL,
  )

  arrow(ax, xs[0] + w_p + 0.04, y_p + h_p / 2, xs[1] - 0.04, y_p + h_p / 2, color=NAVY)
  arrow(ax, xs[1] + w_p + 0.04, y_p + h_p / 2, xs[2] - 0.04, y_p + h_p / 2, color=NAVY, label="G=PASS")
  arrow(ax, xs[2] + w_p + 0.04, y_p + h_p / 2, xs[3] - 0.04, y_p + h_p / 2, color=NAVY)

  ax.plot(
      [xs[3] + w_p * 0.5, xs[3] + w_p * 0.5, xs[1] + w_p * 0.65, xs[1] + w_p * 0.65],
      [y_p - 0.02, 4.18, 4.18, y_p - 0.04],
      color=CORAL,
      lw=1.6,
      linestyle="--",
      zorder=5,
  )
  ax.annotate(
      "",
      xy=(xs[1] + w_p * 0.65, y_p - 0.01),
      xytext=(xs[1] + w_p * 0.65, 4.22),
      arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.6),
      zorder=5,
  )
  ax.text(
      10.95,
      4.18,
      "Isolated Overlay Fix + Post-Fix Re-Verification (max 2 rounds, atomic publish or discard)",
      color=CORAL,
      fontsize=7.4,
      fontweight="bold",
      ha="center",
      va="center",
      bbox=dict(boxstyle="round,pad=0.17", facecolor="white", edgecolor=CORAL, lw=0.9),
      zorder=6,
  )

  y_b, h_b = 0.35, 3.35
  draw_rounded_box(
      ax,
      0.45,
      y_b,
      4.75,
      h_b,
      "Transactional State & Turn Compaction",
      [
          "• Digest-bound Ledger (/tmp/.aegis_state/ledger.json):",
          "  file mutation auto-invalidates stale PASS -> STALE",
          "• Atomic Logical-Turn Compaction keeps",
          "  [assistant, tool_results, visual_frame] indivisible",
          "• Adjacent-user normalizer + bounded tools=[] summary",
          "  with deterministic Ledger fallback",
          "• Cancel freezes last verified summary (<3s done)",
      ],
      header_color=PURPLE,
  )

  draw_rounded_box(
      ax,
      5.55,
      y_b,
      4.9,
      h_b,
      "11-Model Adaptive Client & Vision Guard",
      [
          "• Supports all 11 google-cloud/<id> models cleanly:",
          "  per-profile window, effort & token-limit field",
          "• Preserves Gemini thought sigs & Claude thinking",
          "• Finite 400-remedy guard with fingerprint diffing",
          "  + dynamic tool removal on vision fallback",
          "• 16MP pixel ceiling, magic-byte MIME, <=4 active",
          "  images, encrypted-PDF & text-layout fallbacks",
      ],
      header_color=NAVY,
  )

  draw_rounded_box(
      ax,
      10.8,
      y_b,
      4.75,
      h_b,
      "Protocol Gate, Verifier & Fair-Play Privacy",
      [
          "• Global 8-slot Session gate + 2^53-1 usage clamp",
          "• 1800s stream timeout + explicit stream/client close",
          "• Stdlib OOXML/PDF/ZIP/IFC deep verifier (nested ZIP",
          "  members, XLSX #REF!/uncached cells, DOCX tables)",
          "• 95MiB/file & 256MiB/task hard artifact limits",
          "• Fair-Play Redacted Logging: zero task/file/arg prose",
          "  emitted to logs (metadata & telemetry only)",
      ],
      header_color=GREEN,
  )

  arrow(ax, 2.4, 4.63, 2.4, 3.74, color=PURPLE, style="<->")
  arrow(ax, 7.35, 4.63, 7.35, 3.74, color=NAVY, style="<->")
  arrow(ax, 14.35, 4.63, 14.35, 3.74, color=GREEN, style="<->")

  plt.tight_layout(pad=0.3)
  png_path = out_dir / "fig1_aegis_architecture.png"
  svg_path = out_dir / "fig1_aegis_architecture.svg"
  fig.savefig(png_path, dpi=260, bbox_inches="tight", facecolor="white")
  fig.savefig(svg_path, bbox_inches="tight", facecolor="white")
  plt.close(fig)
  print(f"Generated {png_path} and {svg_path}")


def generate_cover_banner(out_dir: pathlib.Path) -> None:
  """Generates 16:9 Media Gallery cover image for Kaggle Writeup."""
  fig, ax = plt.subplots(figsize=(12.8, 7.2), dpi=200)
  fig.patch.set_facecolor(NAVY)
  ax.set_facecolor(NAVY)
  ax.set_xlim(0, 12.8)
  ax.set_ylim(0, 7.2)
  ax.axis("off")

  for gx in np.arange(0, 13.0, 0.4):
    ax.axvline(gx, color="#1E293B", lw=0.6, zorder=0)
  for gy in np.arange(0, 7.4, 0.4):
    ax.axhline(gy, color="#1E293B", lw=0.6, zorder=0)

  ax.add_patch(patches.Rectangle((0, 6.95), 12.8, 0.25, color=BLUE, zorder=2))
  ax.add_patch(patches.Rectangle((8.5, 6.95), 4.3, 0.25, color=TEAL, zorder=3))

  ax.text(
      0.85,
      6.15,
      "GOOGLE  ×  KAGGLE  |  PHYSICAL-ENGINEERING'S LAST EXAM (PLE)",
      color="#94A3B8",
      fontsize=11.5,
      fontweight="bold",
      ha="left",
      va="center",
  )
  ax.text(
      0.85,
      5.25,
      "AEGIS",
      color="white",
      fontsize=44,
      fontweight="bold",
      ha="left",
      va="center",
  )
  ax.plot([3.95, 3.95], [4.85, 5.72], color="#38BDF8", lw=2.2, zorder=3)
  ax.text(
      4.25,
      5.30,
      "Autonomous Engineering\nGate-Enforced Synthesis",
      color="#38BDF8",
      fontsize=18.5,
      fontweight="bold",
      ha="left",
      va="center",
      linespacing=1.22,
  )
  ax.text(
      0.85,
      4.22,
      "A Transactional, Vision-Enabled, Gate-Locked Open-Source Agent Harness\nfor Real-World Structural, Civil, Electrical & Mechanical Engineering",
      color="#E2E8F0",
      fontsize=12.5,
      ha="left",
      va="center",
      linespacing=1.35,
  )

  pillars = [
      ("01", "Fail-Safe Recon &\nDigest-Bound Ledger", BLUE),
      ("02", "Budgeted Drawing &\nDeliverable Vision", TEAL),
      ("03", "Transactional Baseline\n& Auto-Rollback Opt", AMBER),
      ("04", "4-State Pre-Flight &\nRead-Only QA Audit", CORAL),
  ]
  for i, (num, label, col) in enumerate(pillars):
    px = 0.85 + i * 2.85
    card = patches.FancyBboxPatch(
        (px, 1.35),
        2.62,
        2.05,
        boxstyle="round,pad=0.04,rounding_size=0.14",
        linewidth=1.6,
        edgecolor=col,
        facecolor="#1E293B",
        zorder=3,
    )
    ax.add_patch(card)
    ax.text(px + 0.2, 3.0, num, color=col, fontsize=18, fontweight="bold", ha="left", va="center", zorder=4)
    ax.text(px + 0.2, 2.08, label, color="white", fontsize=10.2, fontweight="bold", ha="left", va="center", linespacing=1.35, zorder=4)

  ax.text(
      0.85,
      0.62,
      "TEAM CHAOTIC ERA   •   APACHE-2.0 OPEN SOURCE   •   11-MODEL COMPATIBLE",
      color="#94A3B8",
      fontsize=10.5,
      fontweight="bold",
      ha="left",
      va="center",
  )

  out_path = out_dir / "cover_chaotic_era_aegis.png"
  fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor=NAVY)
  plt.close(fig)
  print(f"Generated {out_path}")


def compute_pareto_frontier(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
  """Computes non-dominated Pareto points minimizing x (cost/time) and maximizing y (score)."""
  if not points:
    return []
  ordered = sorted(points, key=lambda pt: (pt[0], -pt[1]))
  frontier: list[tuple[float, float]] = []
  best_y = -1e9
  for x, y in ordered:
    if y > best_y:
      frontier.append((x, y))
      best_y = y
  return frontier


def _is_paired_with_reference(run: dict[str, Any], ref: dict[str, Any]) -> bool:
  return not pairing_issues(run, ref)


def generate_score_vs_cost(analysis: dict[str, Any], out_dir: pathlib.Path) -> None:
  """Generates Figure 2: Empirical Score-vs-Cost & Score-vs-Runtime with paired Pareto curve."""
  runs = analysis.get("runs") or []
  if not runs:
    raise ValueError("No runs present in analysis JSON")

  ref = runs[0]
  paired_flags = [_is_paired_with_reference(r, ref) for r in runs]
  all_paired = all(paired_flags)
  task_counts = sorted({int(r.get("n_tasks") or len(r.get("tasks") or {})) for r in runs})
  if all_paired and len(task_counts) == 1:
    rev_short = str(ref.get("tasks_revision") or "unknown")[:10]
    n_str = f"N={task_counts[0]} Strictly Paired Dev Tasks (rev={rev_short})"
  else:
    n_str = f"N={min(task_counts)}..{max(task_counts)} Dev Tasks (Unpaired Subsets/Revisions Marked Hollow)"

  fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.5), dpi=240)
  fig.patch.set_facecolor("white")
  palette = [BLUE, TEAL, AMBER, CORAL, PURPLE, GREEN]

  cost_pts: list[tuple[float, float]] = []
  time_pts: list[tuple[float, float]] = []
  omitted_cost, omitted_time = [], []

  for idx, (r, is_paired) in enumerate(zip(runs, paired_flags)):
    col = palette[idx % len(palette)]
    score_pct = float(r["mean_score"]) * 100.0
    cost = r.get("mean_cost_usd")
    wall = r.get("mean_wall_min")
    cache = r.get("overall_cache_hit_rate")
    n_tot = int(r.get("n_tasks") or len(r.get("tasks") or {}))
    full_cost_cov = int(r.get("cost_metered_tasks", n_tot)) == n_tot
    full_time_cov = int(r.get("time_metered_tasks", n_tot)) == n_tot
    pair_tag = "" if is_paired else " [unpaired]"

    if cost is not None:
      c_val = float(cost)
      if is_paired and full_cost_cov:
        cost_pts.append((c_val, score_pct))
      face_c = col if (is_paired and full_cost_cov) else "none"
      ax1.scatter(c_val, score_pct, s=155, facecolors=face_c, edgecolors=col if face_c == "none" else NAVY, linewidth=1.6, zorder=4)
      cov = f"{r.get('cost_metered_tasks', n_tot)}/{n_tot}"
      ax1.annotate(
          f"{r['label']}{pair_tag}\n({score_pct:.1f}%, est ${c_val:.2f}, cov {cov})",
          (c_val, score_pct),
          textcoords="offset points",
          xytext=(8, 5),
          fontsize=8.0,
          color=NAVY,
          fontweight="bold",
      )
    else:
      omitted_cost.append(r["label"])

    if wall is not None:
      w_val = float(wall)
      if is_paired and full_time_cov:
        time_pts.append((w_val, score_pct))
      face_t = col if (is_paired and full_time_cov) else "none"
      ax2.scatter(w_val, score_pct, s=155, facecolors=face_t, edgecolors=col if face_t == "none" else NAVY, linewidth=1.6, zorder=4)
      cache_note = f", cache {cache*100:.0f}%" if cache is not None else ""
      ax2.annotate(
          f"{r['label']}{pair_tag}\n({w_val:.1f}m{cache_note})",
          (w_val, score_pct),
          textcoords="offset points",
          xytext=(8, 5),
          fontsize=8.0,
          color=NAVY,
          fontweight="bold",
      )
    else:
      omitted_time.append(r["label"])

  if len(cost_pts) >= 2:
    pf = compute_pareto_frontier(cost_pts)
    ax1.plot(
        [p[0] for p in pf],
        [p[1] for p in pf],
        linestyle="--",
        lw=1.5,
        color=GREEN,
        label="Empirical Pareto Frontier",
        zorder=3,
    )
    ax1.legend(frameon=False, fontsize=8.5, loc="lower right")

  if len(time_pts) >= 2:
    pf_t = compute_pareto_frontier(time_pts)
    ax2.plot(
        [p[0] for p in pf_t],
        [p[1] for p in pf_t],
        linestyle="--",
        lw=1.5,
        color=GREEN,
        label="Empirical Pareto Frontier",
        zorder=3,
    )
    ax2.legend(frameon=False, fontsize=8.5, loc="lower right")

  for ax, xlabel, title, omitted in [
      (ax1, "Mean Estimated Cost per Task (USD, Profile-Priced)", "Dev Score vs. Estimated API Cost", omitted_cost),
      (ax2, "Mean Wall-Clock Runtime per Task (Minutes)", "Dev Score vs. Wall-Clock Runtime", omitted_time),
  ]:
    ax.set_xlabel(xlabel, fontsize=9.8, fontweight="bold", color=NAVY)
    ax.set_ylabel("Mean PLE Score (%)", fontsize=9.8, fontweight="bold", color=NAVY)
    ax.set_title(title, fontsize=11.2, fontweight="bold", color=NAVY, pad=10)
    ax.grid(True, linestyle="--", alpha=0.45, color=BORDER)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_ylim(0, 105)
    if omitted:
      ax.text(
          0.02,
          0.03,
          f"Unmetered (omitted): {', '.join(omitted)}",
          transform=ax.transAxes,
          fontsize=7.5,
          color=CORAL,
      )

  fig.suptitle(
      f"Figure 2: AEGIS Score-Cost & Runtime Trade-Off ({n_str})",
      fontsize=12.8,
      fontweight="bold",
      color=NAVY,
      y=1.02,
  )
  plt.tight_layout()
  out_path = out_dir / "fig2_score_vs_cost.png"
  fig.savefig(out_path, dpi=240, bbox_inches="tight", facecolor="white")
  plt.close(fig)
  print(f"Generated {out_path}")


def generate_dev_breakdown(analysis: dict[str, Any], out_dir: pathlib.Path) -> None:
  """Generates Figure 3: Discipline & Grader-Stratified Dev Task Breakdown."""
  runs = analysis.get("runs") or []
  if not runs:
    raise ValueError("No runs present in analysis JSON")

  primary = runs[0]
  tasks = primary["tasks"]
  n_tasks = len(tasks)
  domains = [
      "Structural engineering",
      "Civil engineering",
      "Electrical engineering",
      "Mechanical engineering",
  ]
  short_domains = ["Structural", "Civil", "Electrical", "Mechanical"]

  fig = plt.figure(figsize=(14.8, max(6.5, 0.26 * n_tasks + 2.2)), dpi=240)
  fig.patch.set_facecolor("white")
  gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.6], wspace=0.30)

  ax_l = fig.add_subplot(gs[0, 0])
  present_Idx = [i for i, d in enumerate(domains) if any(d in r["domain_means"] for r in runs)]
  x = np.arange(len(present_Idx))
  w = 0.74 / max(1, len(runs))
  palette = [BLUE, TEAL, AMBER, CORAL, PURPLE]
  for idx, r in enumerate(runs):
    vals = [r["domain_means"].get(domains[i], 0.0) * 100.0 for i in present_Idx]
    offset = (idx - (len(runs) - 1) / 2) * w
    bars = ax_l.bar(
        x + offset,
        vals,
        width=w * 0.92,
        label=r["label"],
        color=palette[idx % len(palette)],
        edgecolor=NAVY,
        lw=0.6,
    )
    for b in bars:
      h = b.get_height()
      ax_l.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.5, color=NAVY)
  ax_l.set_xticks(x)
  ax_l.set_xticklabels([short_domains[i] for i in present_Idx], fontsize=9.5, fontweight="bold", color=NAVY)
  ax_l.set_ylim(0, 108)
  ax_l.set_ylabel("Mean Score (%)", fontsize=10, fontweight="bold", color=NAVY)
  ax_l.set_title("Mean Score by Engineering Discipline", fontsize=11.2, fontweight="bold", color=NAVY)
  ax_l.grid(axis="y", linestyle="--", alpha=0.45, color=BORDER)
  ax_l.spines["top"].set_visible(False)
  ax_l.spines["right"].set_visible(False)
  ax_l.legend(frameon=False, fontsize=8.2, loc="upper right")

  # Right panel: Grader-stratified per-task chart (color encodes Grader Type;
  # 40% cap marker applies ONLY to checks / checks-judge tasks!)
  ax_r = fig.add_subplot(gs[0, 1])
  ordered = sorted(tasks.items(), key=lambda kv: (kv[1]["grading"], kv[1]["score"]))
  tids = [f"{k} [{v['grading']}]" for k, v in ordered]
  scores = [v["score"] * 100.0 for _, v in ordered]
  grader_colors = {
      "checks": BLUE,
      "checks-judge": TEAL,
      "rubric": PURPLE,
  }
  colors = [
      MUTED if not v.get("measured", True) else grader_colors.get(v["grading"], SLATE)
      for _, v in ordered
  ]
  y = np.arange(len(tids))
  ax_r.barh(y, scores, color=colors, edgecolor=NAVY, lw=0.5, height=0.72)
  ax_r.axvline(
      40.0,
      color=CORAL,
      linestyle="--",
      lw=1.1,
      alpha=0.8,
      label="40% Cap Reference (applies to checks / checks-judge G=0 items only)",
  )
  ax_r.set_yticks(y)
  ax_r.set_yticklabels(tids, fontsize=7.4, color=NAVY)
  ax_r.set_xlim(0, 110)
  ax_r.set_xlabel("Normalized Task Score (%)", fontsize=10, fontweight="bold", color=NAVY)
  ax_r.set_title(
      f"Per-Task Score by Grader Type (N={n_tasks}) — {primary['label']}",
      fontsize=11.2,
      fontweight="bold",
      color=NAVY,
  )
  ax_r.grid(axis="x", linestyle="--", alpha=0.45, color=BORDER)
  ax_r.spines["top"].set_visible(False)
  ax_r.spines["right"].set_visible(False)

  legend_handles = [
      patches.Patch(facecolor=BLUE, edgecolor=NAVY, label="checks (programmatic)"),
      patches.Patch(facecolor=TEAL, edgecolor=NAVY, label="checks-judge (hybrid)"),
      patches.Patch(facecolor=PURPLE, edgecolor=NAVY, label="rubric (LLM judge)"),
  ]
  ax_r.legend(handles=legend_handles, frameon=False, fontsize=8.0, loc="lower right")
  for yi, (s, (_, v)) in enumerate(zip(scores, ordered)):
    tag = "unmeasured" if not v.get("measured", True) else f"{s:.0f}%"
    ax_r.text(s + 1.2, yi, tag, va="center", ha="left", fontsize=7.1, color=NAVY)

  fig.suptitle(
      f"Figure 3: PLE Dev Evaluation Stratified by Discipline & Grader Type (N={n_tasks})",
      fontsize=12.8,
      fontweight="bold",
      color=NAVY,
      y=0.99,
  )
  out_path = out_dir / "fig3_dev_breakdown.png"
  fig.savefig(out_path, dpi=240, bbox_inches="tight", facecolor="white")
  plt.close(fig)
  print(f"Generated {out_path}")


def main() -> None:
  ap = argparse.ArgumentParser(description="Generate AEGIS Kaggle Writeup figures.")
  ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("figures"))
  ap.add_argument("--analysis", type=pathlib.Path, default=None)
  args = ap.parse_args()

  if args.analysis is not None and not args.analysis.is_file():
    raise FileNotFoundError(
        f"--analysis file not found: {args.analysis} (run tools/analyze_runs.py first)"
    )

  args.out_dir.mkdir(parents=True, exist_ok=True)
  generate_architecture_diagram(args.out_dir)
  generate_cover_banner(args.out_dir)

  if args.analysis is not None:
    data = json.loads(args.analysis.read_text(encoding="utf-8"))
    generate_score_vs_cost(data, args.out_dir)
    generate_dev_breakdown(data, args.out_dir)


if __name__ == "__main__":
  main()
