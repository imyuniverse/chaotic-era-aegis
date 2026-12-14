# Copyright 2026 Team Chaotic Era
# Licensed under the Apache License, Version 2.0.

"""Verified checkpoints and out-of-place publication of candidate deliverables."""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import posixpath
import secrets
import shlex
import time
from typing import Any

import taskbridge

MAX_SNAPSHOT_BYTES = 240 * 1024 * 1024  # Safely under 256 MiB per-task limit
MAX_TRACKED_FILES = 2000


def canonical_manifest_digest(files: dict[str, dict[str, Any]]) -> str:
  """Computes the single canonical SHA-256 digest over `{path: {size, sha256}}`."""
  if not files:
    return ""
  h = hashlib.sha256()
  for path in sorted(files):
    info = files[path]
    sz = int(info.get("size", 0))
    sha = str(info.get("sha256") or "")
    h.update(f"{path}\t{sz}\t{sha}\n".encode("utf-8"))
  return h.hexdigest()


def compute_allowed_roots(workdir: str) -> tuple[str, ...]:
  roots = []
  for r in (workdir, "/app", "/filesystem"):
    norm = posixpath.normpath(r or "/")
    if norm != "/" and norm not in roots:
      roots.append(norm)
  return tuple(roots) or ("/app",)


def is_within_allowed_roots(path: str, allowed_roots: tuple[str, ...]) -> bool:
  norm = posixpath.normpath(path)
  if not norm.startswith("/"):
    return False
  for root in allowed_roots:
    r = posixpath.normpath(root)
    if norm == r or norm.startswith(r + "/"):
      return True
  return False


def _rem_timeout(deadline_mono: float | None, cap: int) -> int:
  if deadline_mono is None:
    return cap
  rem = deadline_mono - time.monotonic()
  if rem <= 0:
    raise asyncio.TimeoutError("phase deadline expired before staging op")
  return max(1, min(cap, int(rem)))


STAGING_PY = r"""
import hashlib, json, os, shutil, stat, sys, tempfile

action = sys.argv[1]
arg_json = json.loads(sys.argv[2])

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()

def canonical_digest(files_map):
    if not files_map:
        return ""
    h = hashlib.sha256()
    for k in sorted(files_map):
        info = files_map[k]
        h.update(f"{k}\t{int(info['size'])}\t{info['sha256']}\n".encode("utf-8"))
    return h.hexdigest()

def within_roots(p, roots):
    np = os.path.normpath(p)
    if not np.startswith("/"):
        return False
    return any(np == r or np.startswith(r + "/") for r in roots)

def has_symlink_under_root(path, roots):
    np = os.path.normpath(path)
    return not within_roots(np, roots) or os.path.realpath(np) != np

def collect_files(target_paths, roots, max_files):
    found = []
    seen = set()
    symlink_errors = []
    missing = []
    overflow = False
    for raw_p in target_paths:
        p = os.path.normpath(raw_p)
        if not within_roots(p, roots):
            symlink_errors.append(f"outside_allowed_roots:{p}")
            continue
        if has_symlink_under_root(p, roots):
            symlink_errors.append(f"symlink_rejected:{p}")
            continue
        if not os.path.exists(p):
            missing.append(p)
            continue
        st = os.lstat(p)
        if stat.S_ISREG(st.st_mode):
            if len(found) >= max_files and p not in seen:
                overflow = True
                break
            if p not in seen:
                seen.add(p)
                found.append(p)
        elif stat.S_ISDIR(st.st_mode):
            dir_files = 0
            for cur, dirs, names in os.walk(p, followlinks=False):
                dirs[:] = sorted(
                    d for d in dirs
                    if d not in {".git", "__pycache__", ".aegis_state"}
                    and not d.startswith(".aegis_tmp_")
                )
                for d in list(dirs):
                    dp = os.path.join(cur, d)
                    if os.path.islink(dp):
                        symlink_errors.append(f"symlink_dir:{dp}")
                        dirs.remove(d)
                for n in sorted(names):
                    if n.startswith(".aegis_tmp_"):
                        continue
                    fp = os.path.normpath(os.path.join(cur, n))
                    if os.path.islink(fp):
                        symlink_errors.append(f"symlink_file:{fp}")
                        continue
                    try:
                        fst = os.lstat(fp)
                    except OSError:
                        continue
                    if not stat.S_ISREG(fst.st_mode):
                        symlink_errors.append(f"non_regular_file:{fp}")
                        continue
                    if fp not in seen:
                        if len(found) >= max_files:
                            overflow = True
                            break
                        seen.add(fp)
                        found.append(fp)
                    dir_files += 1
                if overflow:
                    break
            if dir_files == 0:
                missing.append(p)
        else:
            symlink_errors.append(f"non_regular_target:{p}")
    return found, missing, symlink_errors, overflow

def safe_scratch(path):
    return os.path.isabs(path) and os.path.realpath(path) == path

def write_json_atomic(path, value):
    fd, tmp = tempfile.mkstemp(prefix=".aegis_ledger_", dir=os.path.dirname(path))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(value, fh, ensure_ascii=False)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)

if action == "prepare_write":
    stage_src = arg_json["stage_src"]
    if not safe_scratch(stage_src) or os.path.lexists(stage_src):
        sys.exit(2)
    os.makedirs(os.path.dirname(stage_src), exist_ok=True)
    print('AEGIS_STAGE_JSON:{"ok":true}')

elif action == "atomic_write":
    stage_src = arg_json["stage_src"]
    dst = os.path.normpath(arg_json["dst"])
    if not safe_scratch(stage_src) or not os.path.isfile(stage_src):
        sys.exit(2)
    append_mode = bool(arg_json.get("append", False))
    roots = arg_json["roots"]
    allow_scratch = arg_json.get("allow_scratch_prefix", "")
    if not (within_roots(dst, roots) or (allow_scratch and dst.startswith(allow_scratch + "/"))):
        try:
            os.remove(stage_src)
        except OSError:
            pass
        print("AEGIS_STAGE_JSON:" + json.dumps({"ok": False, "error": f"path_outside_allowed_roots:{dst}"}))
        sys.exit(0)
    if os.path.realpath(dst) != dst:
        try:
            os.remove(stage_src)
        except OSError:
            pass
        print("AEGIS_STAGE_JSON:" + json.dumps({"ok": False, "error": f"symlink_rejected:{dst}"}))
        sys.exit(0)
    parent = os.path.dirname(dst)
    os.makedirs(parent, exist_ok=True)
    near = os.path.join(parent, ".aegis_tmp_w_" + os.path.basename(stage_src))
    try:
        if append_mode and os.path.isfile(dst):
            shutil.copy2(dst, near)
            with open(near, "ab") as out_fh, open(stage_src, "rb") as in_fh:
                shutil.copyfileobj(in_fh, out_fh)
        else:
            shutil.copyfile(stage_src, near)
        os.replace(near, dst)
        sz = os.path.getsize(dst)
        print("AEGIS_STAGE_JSON:" + json.dumps({"ok": True, "size": sz}))
    finally:
        for tmp_p in (stage_src, near):
            if os.path.exists(tmp_p):
                try:
                    os.remove(tmp_p)
                except OSError:
                    pass

elif action == "hash":
    paths = arg_json["paths"]
    roots = arg_json["roots"]
    max_files = int(arg_json["max_files"])
    files, missing, sym_errs, overflow = collect_files(paths, roots, max_files)
    if sym_errs or overflow:
        print("AEGIS_STAGE_JSON:" + json.dumps({
            "ok": False, "error": "boundary_or_overflow", "symlink_errors": sym_errs, "overflow": overflow
        }))
        sys.exit(0)
    digests = {f: {"sha256": sha256_file(f), "size": os.path.getsize(f)} for f in files}
    print("AEGIS_STAGE_JSON:" + json.dumps({
        "ok": True,
        "files": digests,
        "missing": missing,
        "aggregate_digest": canonical_digest(digests),
    }))

elif action == "save_snapshot":
    paths = arg_json["paths"]
    roots = arg_json["roots"]
    snap_dir = arg_json["snap_dir"]
    if not safe_scratch(snap_dir) or not safe_scratch(snap_dir + ".tmp"):
        sys.exit(2)
    max_bytes = int(arg_json["max_bytes"])
    max_files = int(arg_json["max_files"])
    files, missing, sym_errs, overflow = collect_files(paths, roots, max_files)
    if missing or not files or sym_errs or overflow:
        print("AEGIS_STAGE_JSON:" + json.dumps({
            "ok": False, "error": "invalid_deliverables",
            "missing": missing, "symlink_errors": sym_errs, "overflow": overflow,
        }))
        sys.exit(0)
    total = sum(os.path.getsize(f) for f in files)
    if total > max_bytes:
        print("AEGIS_STAGE_JSON:" + json.dumps({"ok": False, "error": f"snapshot_exceeds_budget:{total}"}))
        sys.exit(0)
    tmp_dir = snap_dir + ".tmp"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    files_root = os.path.join(tmp_dir, "files")
    os.makedirs(files_root, exist_ok=True)
    manifest = {}
    logical_prefix = arg_json.get("logical_prefix")
    try:
        for f in files:
            logical = f
            if logical_prefix:
                if not f.startswith(logical_prefix + "/"):
                    raise ValueError("file outside candidate")
                logical = f[len(logical_prefix):]
            dst = os.path.join(files_root, logical.lstrip("/"))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(f, dst)
            manifest[logical] = {"sha256": sha256_file(dst), "size": os.path.getsize(dst)}
        shutil.rmtree(snap_dir, ignore_errors=True)
        os.makedirs(os.path.dirname(snap_dir), exist_ok=True)
        write_json_atomic(os.path.join(tmp_dir, "manifest.json"), manifest)
        os.replace(tmp_dir, snap_dir)
        print("AEGIS_STAGE_JSON:" + json.dumps({
            "ok": True,
            "total_bytes": total,
            "aggregate_digest": canonical_digest(manifest),
        }))
    finally:
        if os.path.exists(tmp_dir):
            shutil.rmtree(tmp_dir, ignore_errors=True)

elif action == "init_candidate":
    snap_dir = arg_json["snap_dir"]
    overlay_dir = arg_json["overlay_dir"]
    manifest_path = os.path.join(snap_dir, "manifest.json")
    if not safe_scratch(manifest_path) or not safe_scratch(overlay_dir):
        sys.exit(2)
    with open(manifest_path, encoding="utf-8") as fh:
        expected_files = json.load(fh)
    if canonical_digest(expected_files) != arg_json["expected_digest"]:
        sys.exit(2)
    shutil.rmtree(overlay_dir, ignore_errors=True)
    os.makedirs(overlay_dir, exist_ok=True)
    files_root = os.path.join(snap_dir, "files")
    for orig_p, info in expected_files.items():
        src = os.path.join(files_root, orig_p.lstrip("/"))
        if not os.path.isfile(src) or os.path.realpath(src) != src:
            print("AEGIS_STAGE_JSON:" + json.dumps({"ok": False, "error": f"missing_snapshot_blob:{orig_p}"}))
            sys.exit(0)
        if sha256_file(src) != info["sha256"]:
            print("AEGIS_STAGE_JSON:" + json.dumps({"ok": False, "error": f"tampered_snapshot_blob:{orig_p}"}))
            sys.exit(0)
        dst = os.path.join(overlay_dir, orig_p.lstrip("/"))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
    print("AEGIS_STAGE_JSON:" + json.dumps({"ok": True}))

elif action == "publish_one":
    path = arg_json["path"]
    src_root = arg_json["src_root"]
    after = arg_json["after"]
    roots = arg_json["roots"]
    tracked_roots = arg_json["tracked_roots"]
    ledger_path = arg_json["ledger_path"]
    if not safe_scratch(ledger_path):
        sys.exit(2)
    with open(ledger_path, "rb") as fh:
        journal_bytes = fh.read()
    if hashlib.sha256(journal_bytes).hexdigest() != arg_json["journal_sha"]:
        sys.exit(2)
    journal = json.loads(journal_bytes)

    def reject(reason, ledger):
        write_json_atomic(ledger_path, ledger)
        print("AEGIS_STAGE_JSON:" + json.dumps({"ok": False, "error": reason}))
        sys.exit(0)

    def live_matches():
        found, missing, errors, overflow = collect_files(tracked_roots, roots, 2000)
        if missing or errors or overflow:
            return False
        live = {p: {"sha256": sha256_file(p), "size": os.path.getsize(p)} for p in found}
        return canonical_digest(live) == arg_json["before_digest"]

    publication = journal["publication"]
    if not live_matches():
        reject("live_manifest_changed", publication["invalidated_ledger"])
    blob = os.path.join(src_root, path.lstrip("/"))
    if os.path.realpath(blob) != blob or not os.path.isfile(blob):
        reject("publish_precondition_failed", publication["baseline"]["ledger"])
    target_device = os.stat(os.path.dirname(path)).st_dev
    # A killed copy must not leave a temporary file within a captured directory.
    candidates = [src_root]
    parent = os.path.dirname(path)
    while parent != "/":
        if not within_roots(parent, tracked_roots):
            candidates.append(parent)
        parent = os.path.dirname(parent)
    near_dir = next((
        p for p in candidates
        if os.path.realpath(p) == p and os.stat(p).st_dev == target_device
        and os.access(p, os.W_OK)
    ), None)
    if near_dir is None:
        reject("no_safe_atomic_publish_directory", publication["baseline"]["ledger"])
    fd, near = tempfile.mkstemp(prefix=".aegis_tmp_pub_", dir=near_dir)
    os.close(fd)
    try:
        shutil.copy2(blob, near)
        if os.path.getsize(near) != after["size"] or sha256_file(near) != after["sha256"]:
            reject("publish_precondition_failed", publication["baseline"]["ledger"])
        if has_symlink_under_root(path, roots) or not live_matches():
            reject("live_manifest_changed", publication["invalidated_ledger"])
        os.replace(near, path)
        write_json_atomic(ledger_path, publication["candidate"]["ledger"])
        print("AEGIS_STAGE_JSON:" + json.dumps({"ok": True}))
    finally:
        if os.path.exists(near):
            os.remove(near)

"""


@dataclasses.dataclass(frozen=True)
class VerifiedCheckpoint:
  """Immutable Serve-side record of a verified deliverable snapshot."""

  tag: str
  state: str  # BASELINE_VERIFIED | CANDIDATE_VERIFIED | PUBLISHED
  tracked_roots: tuple[str, ...]
  files: dict[str, dict[str, Any]]
  aggregate_digest: str
  summary: str
  total_bytes: int
  ledger_snapshot: dict[str, Any]


@dataclasses.dataclass
class CandidateOverlay:
  """Active out-of-place candidate staging directory in `/tmp/.aegis_state`."""

  tag: str
  overlay_dir: str
  base_checkpoint: VerifiedCheckpoint


async def _run_staging_op(
    session: taskbridge.Session,
    action: str,
    arg_obj: dict[str, Any],
    *,
    timeout_cap: int = 90,
    deadline_mono: float | None = None,
) -> dict[str, Any]:
  eff_timeout = _rem_timeout(deadline_mono, timeout_cap)
  cmd = (
      f"python3 -I -c {shlex.quote(STAGING_PY)} {shlex.quote(action)} "
      f"{shlex.quote(json.dumps(arg_obj))}"
  )
  res = await session.exec(
      cmd, timeout_sec=eff_timeout, deadline_mono=deadline_mono
  )
  marker = "AEGIS_STAGE_JSON:"
  if res.get("exit_code") != 0 or res.get("truncated") or res.get("timed_out"):
    return {"ok": False, "error": "staging_exec_failed"}
  for ln in reversed((res.get("output") or "").splitlines()):
    if marker in ln:
      try:
        return json.loads(ln.split(marker, 1)[1].strip())
      except ValueError:
        return {"ok": False, "error": "corrupt_staging_json"}
  return {
      "ok": False,
      "error": f"staging_op_failed:exit={res.get('exit_code')}",
  }


async def atomic_write_file(
    session: taskbridge.Session,
    state_dir: str,
    target_path: str,
    data: str | bytes,
    *,
    allowed_roots: tuple[str, ...],
    append: bool = False,
    timeout_sec: int = 90,
    deadline_mono: float | None = None,
) -> int:
  """Atomically writes or appends `target_path` with zero half-written state."""
  payload = data.encode("utf-8") if isinstance(data, str) else bytes(data)
  norm_target = posixpath.normpath(target_path)
  if not (
      is_within_allowed_roots(norm_target, allowed_roots)
      or norm_target.startswith(posixpath.normpath(state_dir) + "/")
  ):
    raise taskbridge.TaskError(
        f"write refused: {norm_target} is outside allowed deliverable roots"
    )

  nonce = secrets.token_hex(8)
  base = posixpath.basename(norm_target.rstrip("/")) or "file"
  stage_src = f"{state_dir}/write_stage/.aegis_tmp_{nonce}_{base}"
  prepared = await _run_staging_op(
      session, "prepare_write", {"stage_src": stage_src},
      timeout_cap=10, deadline_mono=deadline_mono,
  )
  if not prepared.get("ok"):
    raise taskbridge.TaskError("temporary write directory is unavailable or unsafe")
  written = await session.write_file(
      stage_src, payload, append=False, deadline_mono=deadline_mono
  )
  if written != len(payload):
    raise taskbridge.TaskError(
        f"staging write size mismatch ({written} != {len(payload)})"
    )

  out = await _run_staging_op(
      session,
      "atomic_write",
      {
          "stage_src": stage_src,
          "dst": norm_target,
          "append": bool(append),
          "roots": list(allowed_roots),
          "allow_scratch_prefix": posixpath.normpath(state_dir),
      },
      timeout_cap=timeout_sec,
      deadline_mono=deadline_mono,
  )
  if not out.get("ok"):
    raise taskbridge.TaskError(
        f"atomic_write failed: {out.get('error', 'unknown')}"
    )
  return int(out.get("size", len(payload)))


class DeliverableTransactionManager:
  """Manages out-of-place candidate overlays, checkpoints, and atomic publish."""

  def __init__(
      self,
      session: taskbridge.Session,
      state_dir: str,
      allowed_roots: tuple[str, ...] | None = None,
  ) -> None:
    self.session = session
    self.state_dir = posixpath.normpath(state_dir)
    self.allowed_roots = allowed_roots or compute_allowed_roots(session.workdir)
    self.state = "UNVERIFIED"
    self.last_verified: VerifiedCheckpoint | None = None
    self.active_candidate: CandidateOverlay | None = None
    self.pending_publication: tuple[VerifiedCheckpoint, VerifiedCheckpoint] | None = None

  async def _write_ledger(self, payload: str, deadline_mono: float | None) -> None:
    await atomic_write_file(
        self.session, self.state_dir, f"{self.state_dir}/ledger.json",
        payload, allowed_roots=(), deadline_mono=deadline_mono,
    )

  def map_write_path(self, resolved_path: str) -> str:
    norm = posixpath.normpath(resolved_path)
    cand = self.active_candidate
    if cand is not None:
      if norm not in cand.base_checkpoint.files:
        raise taskbridge.TaskError("candidate edits must target a frozen deliverable")
      return posixpath.join(cand.overlay_dir, norm.lstrip("/"))
    if is_within_allowed_roots(norm, (*self.allowed_roots, self.state_dir)):
      return norm
    raise taskbridge.TaskError("path is outside the workspace and scratch roots")

  def map_read_path(self, resolved_path: str) -> str:
    norm = posixpath.normpath(resolved_path)
    cand = self.active_candidate
    if cand and (
        norm in cand.base_checkpoint.files or norm in cand.base_checkpoint.tracked_roots
    ):
      return posixpath.join(cand.overlay_dir, norm.lstrip("/"))
    return norm

  def map_candidate_verify_paths(self, live_paths: list[str]) -> list[str]:
    """Maps live deliverable paths to their staged candidate overlay paths."""
    if self.active_candidate is None:
      return [posixpath.normpath(p) for p in live_paths]
    out = []
    for p in live_paths:
      norm = posixpath.normpath(p)
      staged = posixpath.join(
          self.active_candidate.overlay_dir, norm.lstrip("/")
      )
      if p.endswith("/") and not staged.endswith("/"):
        staged += "/"
      out.append(staged)
    return out

  def candidate_overlay_dir(self) -> str | None:
    return (
        self.active_candidate.overlay_dir
        if self.active_candidate is not None
        else None
    )

  async def hash_deliverables(
      self,
      paths: list[str],
      *,
      timeout_sec: int = 60,
      deadline_mono: float | None = None,
  ) -> dict[str, Any]:
    if not paths:
      return {"ok": True, "files": {}, "missing": [], "aggregate_digest": ""}
    norm_paths = [posixpath.normpath(p) for p in paths]
    for p in norm_paths:
      if not is_within_allowed_roots(p, self.allowed_roots):
        return {
            "ok": False,
            "error": f"outside_allowed_roots:{p}",
            "files": {},
            "missing": norm_paths,
            "aggregate_digest": "",
        }
    return await _run_staging_op(
        self.session,
        "hash",
        {
            "paths": norm_paths,
            "roots": list(self.allowed_roots),
            "max_files": MAX_TRACKED_FILES,
        },
        timeout_cap=timeout_sec,
        deadline_mono=deadline_mono,
    )

  async def commit_checkpoint(
      self,
      *,
      tag: str,
      state: str,
      paths: list[str],
      expected_digest: str,
      summary: str,
      ledger_snapshot: dict[str, Any],
      timeout_sec: int = 120,
      deadline_mono: float | None = None,
  ) -> tuple[bool, VerifiedCheckpoint | str]:
    """Snapshots verified live files and verifies exact digest match with pre-flight."""
    if not paths:
      return False, "empty_deliverable_paths"
    norm_paths = [posixpath.normpath(p) for p in paths]
    for p in norm_paths:
      if not is_within_allowed_roots(p, self.allowed_roots):
        return False, f"outside_allowed_roots:{p}"

    snap_dir = f"{self.state_dir}/snapshots/{tag}"
    data = await _run_staging_op(
        self.session,
        "save_snapshot",
        {
            "paths": norm_paths,
            "roots": list(self.allowed_roots),
            "snap_dir": snap_dir,
            "max_bytes": MAX_SNAPSHOT_BYTES,
            "max_files": MAX_TRACKED_FILES,
        },
        timeout_cap=timeout_sec,
        deadline_mono=deadline_mono,
    )
    if not data.get("ok"):
      return False, str(data.get("error") or "snapshot_save_failed")

    try:
      raw_manifest = await self.session.read_file(f"{snap_dir}/manifest.json", deadline_mono=deadline_mono)
      files = json.loads(raw_manifest)
      snap_digest = canonical_manifest_digest(files)
    except (taskbridge.TaskError, asyncio.TimeoutError, ValueError, TypeError, AttributeError):
      return False, "snapshot_manifest_unavailable"
    if not expected_digest or not files or snap_digest != expected_digest:
      return (
          False,
          f"digest_changed_during_snapshot:{snap_digest[:12]}!={expected_digest[:12]}",
      )

    cp = VerifiedCheckpoint(
        tag=tag,
        state=state,
        tracked_roots=tuple(norm_paths),
        files=files,
        aggregate_digest=snap_digest,
        summary=summary,
        total_bytes=int(data.get("total_bytes") or 0),
        ledger_snapshot=json.loads(json.dumps(ledger_snapshot)),
    )
    try:
      await self._write_ledger(json.dumps(cp.ledger_snapshot, ensure_ascii=False), deadline_mono)
    except (taskbridge.TaskError, asyncio.TimeoutError):
      return False, "checkpoint_ledger_unavailable"
    self.state = state
    self.last_verified = cp
    self.session.set_verified_summary(summary)
    return True, cp

  async def start_candidate(
      self, tag: str, *, deadline_mono: float | None = None
  ) -> bool:
    """Initializes an isolated out-of-place candidate overlay from `last_verified`."""
    cp = self.last_verified
    if cp is None:
      return False
    snap_dir = f"{self.state_dir}/snapshots/{cp.tag}"
    cand_base = f"{self.state_dir}/candidates/{tag}"
    overlay_dir = f"{cand_base}/overlay"
    res = await _run_staging_op(
        self.session,
        "init_candidate",
        {
            "snap_dir": snap_dir,
            "overlay_dir": overlay_dir,
            "expected_digest": cp.aggregate_digest,
        },
        timeout_cap=90,
        deadline_mono=deadline_mono,
    )
    if not res.get("ok"):
      return False
    self.active_candidate = CandidateOverlay(
        tag=tag,
        overlay_dir=overlay_dir,
        base_checkpoint=cp,
    )
    self.state = "CANDIDATE_STAGED"
    return True

  async def discard_candidate(self, deadline_mono: float | None) -> None:
    """Discards active candidate overlay without touching live deliverables."""
    cand = self.active_candidate
    self.active_candidate = None
    if self.last_verified is not None:
      self.state = self.last_verified.state
    if cand is not None and not self.session.cancelled.is_set():
      try:
        await self.session.exec(
            f"rm -rf {shlex.quote(self.state_dir + '/candidates/' + cand.tag)}",
            timeout_sec=10, deadline_mono=deadline_mono,
        )
      except (taskbridge.TaskError, taskbridge.Cancelled, asyncio.TimeoutError):
        pass

  async def publish_candidate(
      self,
      *,
      verified_overlay_files: dict[str, dict[str, Any]],
      summary: str,
      ledger_snapshot: dict[str, Any],
      invalidated_ledger: dict[str, Any],
      deadline_mono: float | None,
  ) -> tuple[bool, str]:
    """Snapshots the verified candidate before making one atomic live change."""
    cand = self.active_candidate
    if cand is None:
      return False, "no_active_candidate"
    prefix = cand.overlay_dir + "/"
    live = {}
    for overlay_path, info in verified_overlay_files.items():
      if not overlay_path.startswith(prefix):
        return False, "unexpected_overlay_path"
      path = overlay_path[len(cand.overlay_dir):]
      if posixpath.normpath(path) != path:
        return False, "unsafe_overlay_path"
      live[path] = info
    base = cand.base_checkpoint
    if live.keys() != base.files.keys():
      return False, "candidate_changed_file_set"
    changed = [path for path in live if live[path] != base.files[path]]
    if len(changed) != 1:
      return False, "requires_exactly_one_changed_file"

    # It is too late to save a snapshot after updating the official output.
    tag = "published-" + cand.tag
    snapshot_dir = f"{self.state_dir}/snapshots/{tag}"
    digest = canonical_manifest_digest(live)
    saved = await _run_staging_op(
        self.session,
        "save_snapshot",
        {
            "paths": self.map_candidate_verify_paths(list(base.tracked_roots)),
            "roots": [cand.overlay_dir],
            "logical_prefix": cand.overlay_dir,
            "snap_dir": snapshot_dir,
            "max_bytes": MAX_SNAPSHOT_BYTES,
            "max_files": MAX_TRACKED_FILES,
        },
        timeout_cap=90,
        deadline_mono=deadline_mono,
    )
    if not saved.get("ok") or saved.get("aggregate_digest") != digest:
      return False, "candidate_snapshot_failed"

    candidate = VerifiedCheckpoint(
        tag, "PUBLISHED", base.tracked_roots, live, digest, summary,
        sum(info["size"] for info in live.values()), ledger_snapshot,
    )
    journal = {
        **invalidated_ledger,
        "publication": {
            "state": "PENDING",
            "path": changed[0],
            "invalidated_ledger": invalidated_ledger,
            "baseline": {"tag": base.tag, "summary": base.summary, "ledger": base.ledger_snapshot},
            "candidate": {"tag": candidate.tag, "summary": summary, "ledger": ledger_snapshot},
        },
    }
    payload = json.dumps(journal, ensure_ascii=False)
    try:
      await self._write_ledger(payload, deadline_mono)
    except (taskbridge.TaskError, asyncio.TimeoutError):
      return False, "publication_journal_unavailable"

    path = changed[0]
    neutral = f"Verified deliverable available at {path}."
    self.pending_publication = (base, candidate)
    self.last_verified = None
    self.state = "PUBLICATION_UNKNOWN"
    self.session.begin_publication(neutral)
    try:
      result = await _run_staging_op(
          self.session,
          "publish_one",
          {
              "path": path,
              "src_root": snapshot_dir + "/files",
              "before_digest": base.aggregate_digest,
              "after": live[path],
              "roots": list(self.allowed_roots),
              "tracked_roots": list(base.tracked_roots),
              "ledger_path": f"{self.state_dir}/ledger.json",
              "journal_sha": hashlib.sha256(payload.encode()).hexdigest(),
          },
          timeout_cap=90,
          deadline_mono=deadline_mono,
      )
    except (taskbridge.TaskError, taskbridge.Cancelled, asyncio.TimeoutError, asyncio.CancelledError):
      self.session.set_verified_summary(neutral)
      self.session.end_publication()
      return False, "publication_unknown"
    self.session.end_publication()
    if result.get("error") in {"publish_precondition_failed", "no_safe_atomic_publish_directory"}:
      self.pending_publication = None
      self.last_verified = base
      self.state = base.state
      return False, result["error"]
    if result.get("error") == "live_manifest_changed":
      self.pending_publication = None
      self.state = "PUBLICATION_DRIFTED"
      self.session.invalidate_verified_summary("Deliverables changed after verification.")
      return False, result["error"]
    if not result.get("ok"):
      self.session.set_verified_summary(neutral)
      return False, "publication_unknown"

    self.state = candidate.state
    self.last_verified = candidate
    self.pending_publication = None
    self.session.set_verified_summary(summary)
    return True, digest

  @property
  def has_verified_baseline(self) -> bool:
    return self.last_verified is not None
