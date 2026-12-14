# Copyright 2026 Team Chaotic Era
# Licensed under the Apache License, Version 2.0.

"""PLE Dev-Set Telemetry & Error Analysis Tool (`tools/analyze_runs.py` v2.0).

Aligned byte-for-byte with official `ple/eval/run.py` (`write_results`):
- Reads `seconds` and `tokens.{input,cache,output}` from `results.json`.
- Associates `AEGIS_TELEMETRY:` logs strictly via each row's winning `trial`
  relative path (`run_dir / row["trial"] / "agent"`), never mixing retries.
- Preserves `None` for missing usage/cost/runtime rather than fabricating `0`,
  and reports `complete`, `unmeasured`, `metered_count`, `judge_model`, and
  dataset revision provenance explicitly.
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import re
import statistics
from typing import Any

import yaml

import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

from aegis.config import resolve_model_profile  # noqa: E402

TELEMETRY_RE = re.compile(r"AEGIS_TELEMETRY:\s*(\{.*\})")


def load_dev_meta(dev_set_yaml: pathlib.Path) -> tuple[str, dict[str, dict[str, Any]]]:
  data = yaml.safe_load(dev_set_yaml.read_text(encoding="utf-8"))
  rev = str(data.get("tasks_revision") or "")
  meta = {t["id"]: t for t in data.get("tasks", [])}
  return rev, meta


def read_trial_telemetry(run_dir: pathlib.Path, trial_rel: str) -> dict[str, Any]:
  """Reads `AEGIS_TELEMETRY:` strictly from the selected `trial` folder."""
  if not trial_rel:
    return {}
  agent_dir = (run_dir / trial_rel) / "agent"
  if not agent_dir.is_dir():
    return {}
  for log_file in sorted(agent_dir.glob("*.txt")) + sorted(
      agent_dir.glob("serve.log")
  ):
    try:
      text = log_file.read_text(encoding="utf-8", errors="replace")
    except OSError:
      continue
    matches = TELEMETRY_RE.findall(text)
    if matches:
      try:
        return json.loads(matches[-1])
      except ValueError:
        pass
  return {}


def estimate_cost_from_tokens(
    model_name: str,
    input_tok: int | None,
    cached_tok: int | None,
    output_tok: int | None,
) -> float | None:
  if input_tok is None and output_tok is None:
    return None
  inp = int(input_tok or 0)
  cac = int(cached_tok or 0)
  out = int(output_tok or 0)
  if inp == 0 and out == 0:
    return None
  prof = resolve_model_profile(model_name)
  uncached = max(0, inp - cac)
  return (
      uncached * prof.est_input_usd_per_m
      + cac * prof.est_cached_usd_per_m
      + out * prof.est_output_usd_per_m
  ) / 1_000_000.0


def parse_run(
    label: str,
    run_dir: pathlib.Path,
    dev_meta: dict[str, dict[str, Any]],
    dev_rev: str,
) -> dict[str, Any]:
  results_path = run_dir / "results.json"
  if not results_path.is_file():
    raise FileNotFoundError(f"Missing results.json in {run_dir}")
  raw = json.loads(results_path.read_text(encoding="utf-8"))
  model_name = str(raw.get("model") or "")

  tasks_out: dict[str, dict[str, Any]] = {}
  by_domain: dict[str, list[float]] = collections.defaultdict(list)
  by_grading: dict[str, list[float]] = collections.defaultdict(list)

  raw_tasks = raw.get("tasks") or []
  if isinstance(raw_tasks, dict):
    items = list(raw_tasks.items())
  else:
    items = [(t.get("id") or t.get("task"), t) for t in raw_tasks if isinstance(t, dict)]

  for tid, rec in items:
    if not tid:
      continue
    meta = dev_meta.get(tid, {})
    measured = bool(rec.get("measured", True))
    score = float(rec.get("score") or 0.0) if measured else 0.0
    domain = meta.get("domain", "Unknown")
    grading = meta.get("grading", "unknown")
    trial_rel = str(rec.get("trial") or "")
    tlm = read_trial_telemetry(run_dir, trial_rel)

    # Official eval/run.py schema: `seconds` and `tokens: {input, cache, output}`
    tok = rec.get("tokens") if isinstance(rec.get("tokens"), dict) else {}
    legacy_usage = rec.get("usage") if isinstance(rec.get("usage"), dict) else {}

    in_tok = (
        tok.get("input")
        if tok.get("input") is not None
        else (
            tlm.get("input_tokens")
            if tlm.get("input_tokens") is not None
            else legacy_usage.get("input_tokens")
        )
    )
    cache_tok = (
        tok.get("cache")
        if tok.get("cache") is not None
        else (
            tlm.get("cached_tokens")
            if tlm.get("cached_tokens") is not None
            else legacy_usage.get("cache_read_tokens")
        )
    )
    out_tok = (
        tok.get("output")
        if tok.get("output") is not None
        else (
            tlm.get("output_tokens")
            if tlm.get("output_tokens") is not None
            else legacy_usage.get("output_tokens")
        )
    )
    wall_sec = (
        rec.get("seconds")
        if rec.get("seconds") is not None
        else (
            tlm.get("wall_clock_sec")
            if tlm.get("wall_clock_sec") is not None
            else rec.get("elapsed_sec")
        )
    )

    est_cost = (
        float(tlm["est_cost_usd"])
        if tlm.get("est_cost_usd") is not None
        else estimate_cost_from_tokens(model_name, in_tok, cache_tok, out_tok)
    )
    cache_rate = (
        round(int(cache_tok or 0) / int(in_tok), 4)
        if in_tok and int(in_tok) > 0
        else None
    )

    by_domain[domain].append(score)
    by_grading[grading].append(score)
    tasks_out[tid] = {
        "score": round(score, 4),
        "measured": measured,
        "domain": domain,
        "grading": grading,
        "status": rec.get("status", "unknown"),
        "trial": trial_rel,
        "wall_clock_sec": round(float(wall_sec), 1) if wall_sec is not None else None,
        "input_tokens": int(in_tok) if in_tok is not None else None,
        "cached_tokens": int(cache_tok) if cache_tok is not None else None,
        "output_tokens": int(out_tok) if out_tok is not None else None,
        "est_cost_usd": round(est_cost, 4) if est_cost is not None else None,
        "cache_hit_rate": cache_rate,
        "has_telemetry": bool(tlm),
        "tx_state": tlm.get("tx_state"),
        "rollbacks": tlm.get("rollbacks"),
        "vision_inspections": tlm.get("vision_inspections"),
        "compactions": tlm.get("compactions"),
        "hard_gates_total": tlm.get("hard_gates_total"),
        "hard_gates_pass": tlm.get("hard_gates_pass"),
    }

  all_scores = [v["score"] for v in tasks_out.values()]
  mean_score = statistics.mean(all_scores) if all_scores else 0.0
  measured_count = sum(1 for v in tasks_out.values() if v["measured"])
  costs = [v["est_cost_usd"] for v in tasks_out.values() if v["est_cost_usd"] is not None]
  walls = [v["wall_clock_sec"] for v in tasks_out.values() if v["wall_clock_sec"] is not None]
  metered_in = [v["input_tokens"] for v in tasks_out.values() if v["input_tokens"] is not None]
  metered_cache = [v["cached_tokens"] or 0 for v in tasks_out.values() if v["input_tokens"] is not None]
  total_in = sum(metered_in)
  total_cached = sum(metered_cache)

  tasks_record = raw.get("tasks_record") if isinstance(raw.get("tasks_record"), dict) else {}
  explicit_rev = (
      raw.get("tasks_revision")
      or tasks_record.get("tasks_revision")
      or tasks_record.get("revision")
  )
  run_rev = str(explicit_rev) if explicit_rev else dev_rev
  rev_source = "results.json" if explicit_rev else "dev_set.yaml"
  task_ids = sorted(tasks_out.keys())
  measured_ids = sorted(k for k, v in tasks_out.items() if v["measured"])

  return {
      "label": label,
      "run_dir": str(run_dir),
      "submission": raw.get("submission"),
      "model": model_name,
      "judge_model": raw.get("judge_model", "unknown"),
      "tasks_revision": run_rev,
      "tasks_revision_source": rev_source,
      "task_ids": task_ids,
      "measured_task_ids": measured_ids,
      "date": raw.get("date"),
      "n_tasks": len(tasks_out),
      "measured_tasks": measured_count,
      "unmeasured": raw.get("unmeasured") or [
          k for k, v in tasks_out.items() if not v["measured"]
      ],
      "complete": bool(raw.get("complete", measured_count == len(tasks_out))),
      "cost_metered_tasks": len(costs),
      "time_metered_tasks": len(walls),
      "telemetry_tasks": sum(1 for v in tasks_out.values() if v["has_telemetry"]),
      "mean_score": round(mean_score, 4),
      "domain_means": {
          d: round(statistics.mean(vals), 4) for d, vals in sorted(by_domain.items())
      },
      "grading_means": {
          g: round(statistics.mean(vals), 4)
          for g, vals in sorted(by_grading.items())
      },
      "mean_cost_usd": round(statistics.mean(costs), 3) if costs else None,
      "total_cost_usd": round(sum(costs), 2) if costs else None,
      "mean_wall_min": round(statistics.mean(walls) / 60.0, 1) if walls else None,
      "overall_cache_hit_rate": (
          round(total_cached / total_in, 4) if total_in > 0 else None
      ),
      "tasks": tasks_out,
  }


def _fmt_opt(val: float | None, prefix: str = "", suffix: str = "", mult: float = 1.0, dec: int = 1) -> str:
  if val is None:
    return "N/A"
  return f"{prefix}{val * mult:.{dec}f}{suffix}"


def pairing_issues(run: dict[str, Any], ref: dict[str, Any]) -> list[str]:
  """Requires recorded provenance and matching complete measurement coverage."""
  def ids(row: dict[str, Any]) -> set[str]:
    return set(row.get("task_ids") or (row.get("tasks") or {}).keys())

  def revision_recorded(row: dict[str, Any]) -> bool:
    return bool(row.get("tasks_revision")) and row.get("tasks_revision_source") == "results.json"

  def judge_recorded(row: dict[str, Any]) -> bool:
    return str(row.get("judge_model") or "").strip().lower() not in {"", "unknown", "none"}

  reasons = []
  if not ids(ref) or ids(run) != ids(ref):
    reasons.append("task_id_mismatch")
  if not revision_recorded(ref) or not revision_recorded(run):
    reasons.append("tasks_revision_unconfirmed")
  elif run.get("tasks_revision") != ref.get("tasks_revision"):
    reasons.append("tasks_revision_mismatch")
  if not judge_recorded(ref) or not judge_recorded(run):
    reasons.append("judge_model_unconfirmed")
  elif run.get("judge_model") != ref.get("judge_model"):
    reasons.append("judge_model_mismatch")
  if (any(set(row.get("measured_task_ids") or ()) != ids(row) for row in (run, ref))
      or not (run.get("complete") and ref.get("complete"))):
    reasons.append("measurement_coverage_incomplete")
  return reasons


def check_runs_pairing(runs: list[dict[str, Any]]) -> dict[str, Any]:
  """Validates paired analysis provenance against the first run."""
  reasons = [
      f"{reason}:{run['label']}"
      for run in runs
      for reason in pairing_issues(run, runs[0])
  ]
  return {"all_paired": not reasons, "reasons": reasons}


def print_markdown_report(runs: list[dict[str, Any]]) -> None:
  pairing = check_runs_pairing(runs)
  if not pairing["all_paired"]:
    print(
        "\n> **WARNING:** Runs are NOT strictly paired ("
        + ", ".join(pairing["reasons"])
        + ")! Compare identical task IDs, dataset revisions, and judge models before drawing causal conclusions.\n"
    )

  print("\n## AEGIS Dev-Set Comparative Evaluation Summary\n")
  print(
      "| Run | Model | Judge | Tasks (Meas/Tot) | Overall | Structural | Civil |"
      " Electrical | Mechanical | Mean Est Cost (cov) | Mean Time | Cache Hit |"
  )
  print("|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
  for r in runs:
    dm = r["domain_means"]
    cost_str = (
        f"${r['mean_cost_usd']:.2f} ({r['cost_metered_tasks']}/{r['n_tasks']})"
        if r["mean_cost_usd"] is not None
        else "N/A"
    )
    print(
        f"| {r['label']} | `{r['model']}` | `{r['judge_model']}` | "
        f"{r['measured_tasks']}/{r['n_tasks']} | {r['mean_score']*100:.1f}% | "
        f"{_fmt_opt(dm.get('Structural engineering'), suffix='%', mult=100)} | "
        f"{_fmt_opt(dm.get('Civil engineering'), suffix='%', mult=100)} | "
        f"{_fmt_opt(dm.get('Electrical engineering'), suffix='%', mult=100)} | "
        f"{_fmt_opt(dm.get('Mechanical engineering'), suffix='%', mult=100)} | "
        f"{cost_str} | "
        f"{_fmt_opt(r['mean_wall_min'], suffix='m')} | "
        f"{_fmt_opt(r['overall_cache_hit_rate'], suffix='%', mult=100)} |"
    )

  if runs:
    primary = runs[0]
    print(f"\n### Lowest-Scoring Tasks in `{primary['label']}` (Error Analysis)\n")
    print("| Task ID | Discipline | Grader | Score | Measured | Est Cost | Time (m) | Tx State | Gates |")
    print("|---|---|---|---:|:---:|---:|---:|---|---:|")
    ranked = sorted(primary["tasks"].items(), key=lambda kv: kv[1]["score"])
    for tid, t in ranked[:12]:
      gates_str = (
          f"{t['hard_gates_pass']}/{t['hard_gates_total']}"
          if t["hard_gates_total"] is not None
          else "N/A"
      )
      t_min = t["wall_clock_sec"] / 60.0 if t["wall_clock_sec"] is not None else None
      print(
          f"| `{tid}` | {t['domain'].replace(' engineering', '')} | {t['grading']} | "
          f"{t['score']*100:.1f}% | {'Y' if t['measured'] else 'N'} | "
          f"{_fmt_opt(t['est_cost_usd'], prefix='$', dec=2)} | "
          f"{_fmt_opt(t_min, dec=1)} | {t['tx_state'] or 'N/A'} | {gates_str} |"
      )


def main() -> None:
  ap = argparse.ArgumentParser(description="Analyze PLE eval/run.py results.")
  ap.add_argument("--dev-set", required=True, type=pathlib.Path)
  ap.add_argument(
      "--run",
      action="append",
      required=True,
      help="Format: 'Label=/path/to/runs/<run>'",
  )
  ap.add_argument("--out", type=pathlib.Path, default=None)
  args = ap.parse_args()

  dev_rev, dev_meta = load_dev_meta(args.dev_set)
  parsed = []
  for spec in args.run:
    if "=" in spec:
      label, path_str = spec.split("=", 1)
    else:
      path_str = spec
      label = pathlib.Path(spec).name
    parsed.append(
        parse_run(label.strip(), pathlib.Path(path_str.strip()), dev_meta, dev_rev)
    )

  print_markdown_report(parsed)
  if args.out:
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps({"pairing": check_runs_pairing(parsed), "runs": parsed}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved structured summary to {args.out}")


if __name__ == "__main__":
  main()
