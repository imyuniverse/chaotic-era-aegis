# Copyright 2026 Team Chaotic Era
# Licensed under the Apache License, Version 2.0.

"""Multimodal visual inspection bridge hardened with pixel, byte & turn budgets.

Hardened in AEGIS v2.0:
- Pixel budget guard (`MAX_RENDER_PIXELS = 16_000_000`) clamps effective DPI on
  oversized architectural/engineering sheets (e.g. 36"x48" ARCH E) BEFORE
  allocating raster buffers.
- Explicit encrypted-PDF detection (`ENCRYPTED_PDF`).
- Preserves `crop` across `fitz` -> `pdftoppm` fallback; reports explicit warning
  if `crop` was requested without `fitz` or `Pillow`.
- Magic-byte MIME detection (`image/png`, `image/jpeg`, `image/webp`,
  `image/tiff`, `image/bmp`, `image/gif`) so non-PNG images never get mislabeled.
- Structured text/layout fallback (`pdftotext -layout` / pypdf) when neither
  `fitz` nor `pdftoppm` is installed in a container.
- Cleans up temporary render files inside `/tmp/.aegis_state/` after encoding,
  enforces per-task visual byte budget, and caps individual `image_url` count
  across conversation history (`evict_old_images` counts images, not messages).
"""

from __future__ import annotations

import asyncio
import base64
import json
import shlex
import time
from typing import Any

import taskbridge

MAX_IMAGE_BYTES = 1_400_000  # ~1.4 MB raw (~1.87 MB base64)
MAX_RENDER_PIXELS = 16_000_000  # ~16 MP rasterization ceiling

RENDER_SCRIPT = r"""
import json, math, os, re, shutil, subprocess, sys

src_path = sys.argv[1]
out_path = sys.argv[2]
page = int(sys.argv[3])
dpi = int(sys.argv[4])
crop_json = sys.argv[5]
max_dim = int(sys.argv[6])
max_pixels = int(sys.argv[7])
max_bytes = int(sys.argv[8])

orig_crop = json.loads(crop_json) if crop_json and crop_json != "null" else None
os.makedirs(os.path.dirname(out_path), exist_ok=True)

def detect_mime(path):
    with open(path, "rb") as fh:
        head = fh.read(16)
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if head.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if head.startswith(b"RIFF") and head[8:12] == b"WEBP":
        return "image/webp"
    if head.startswith((b"II*\x00", b"MM\x00*")):
        return "image/tiff"
    if head.startswith(b"BM"):
        return "image/bmp"
    if head.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    return "application/octet-stream"

if not os.path.isfile(src_path):
    print("AEGIS_VIS_JSON:" + json.dumps({"ok": False, "code": "NOT_FOUND", "error": f"file not found: {src_path}"}))
    sys.exit(0)

ext = os.path.splitext(src_path)[1].lower()
raw_img = src_path
temp_files = []
pending_crop = list(orig_crop) if orig_crop else None
meta = {"source": src_path, "ext": ext, "warnings": []}

try:
    if ext == ".pdf":
        # Quick encryption check on header/xref if fitz is missing.
        with open(src_path, "rb") as fh:
            sample = fh.read(262144)
        rendered = out_path + ".raw.png"
        temp_files.append(rendered)
        done = False

        try:
            import fitz
            doc = fitz.open(src_path)
            if doc.needs_pass or doc.is_encrypted:
                print("AEGIS_VIS_JSON:" + json.dumps({
                    "ok": False, "code": "ENCRYPTED_PDF", "error": "PDF is password-protected/encrypted"
                }))
                sys.exit(0)
            page_count = len(doc)
            meta["page_count"] = page_count
            if page < 1 or page > page_count:
                print("AEGIS_VIS_JSON:" + json.dumps({
                    "ok": False, "code": "PAGE_RANGE", "error": f"page {page} out of range 1..{page_count}"
                }))
                sys.exit(0)
            p = doc[page - 1]
            r = p.rect
            clip_rect = r
            if pending_crop and len(pending_crop) == 4:
                clip_rect = fitz.Rect(
                    r.x0 + float(pending_crop[0]) * r.width,
                    r.y0 + float(pending_crop[1]) * r.height,
                    r.x0 + float(pending_crop[2]) * r.width,
                    r.y0 + float(pending_crop[3]) * r.height,
                )
            # Clamp DPI before rasterizing huge architectural sheets!
            est_w = max(1.0, clip_rect.width * dpi / 72.0)
            est_h = max(1.0, clip_rect.height * dpi / 72.0)
            eff_dpi = dpi
            if est_w * est_h > max_pixels:
                eff_dpi = max(8, int(dpi * math.sqrt(max_pixels / (est_w * est_h))))
                meta["warnings"].append(f"Clamped DPI {dpi}->{eff_dpi} to stay within {max_pixels}px budget")
            if (clip_rect.width * eff_dpi / 72.0) * (clip_rect.height * eff_dpi / 72.0) > max_pixels * 1.05:
                print("AEGIS_VIS_JSON:" + json.dumps({
                    "ok": False,
                    "code": "PAGE_TOO_LARGE",
                    "error": f"Sheet exceeds {max_pixels}px budget even at minimum DPI; specify a `crop` region",
                }))
                sys.exit(0)
            mat = fitz.Matrix(eff_dpi / 72.0, eff_dpi / 72.0)
            pix = p.get_pixmap(matrix=mat, clip=clip_rect, alpha=False)
            pix.save(rendered)
            pending_crop = None  # Only cleared AFTER fitz succeeds!
            meta["renderer"] = "pymupdf"
            meta["effective_dpi"] = eff_dpi
            done = True
        except ImportError:
            done = False
        except Exception as exc:
            meta["warnings"].append(f"pymupdf error: {str(exc)[:120]}")
            done = False

        if not done:
            if re.search(rb"/Encrypt\b", sample):
                print("AEGIS_VIS_JSON:" + json.dumps({
                    "ok": False, "code": "ENCRYPTED_PDF", "error": "PDF contains /Encrypt dictionary"
                }))
                sys.exit(0)
            eff_dpi = min(dpi, 150)
            page_size_known = False
            if shutil.which("pdfinfo"):
                info = subprocess.run(
                    ["pdfinfo", "-f", str(page), "-l", str(page), src_path],
                    capture_output=True, text=True,
                )
                if info.returncode == 0:
                    m_pg = re.search(r"^Pages:\s*(\d+)", info.stdout, re.M)
                    if m_pg:
                        meta["page_count"] = int(m_pg.group(1))
                        if page < 1 or page > meta["page_count"]:
                            print("AEGIS_VIS_JSON:" + json.dumps({
                                "ok": False, "code": "PAGE_RANGE",
                                "error": f"page {page} out of range 1..{meta['page_count']}"
                            }))
                            sys.exit(0)
                    m_sz = re.search(
                        r"^Page(?:\s+\d+)?\s+size:\s*([\d.]+)\s*x\s*([\d.]+)\s*pts",
                        info.stdout, re.M,
                    )
                    eff_dpi = dpi
                    if m_sz:
                        page_size_known = True
                        pw, ph = float(m_sz.group(1)), float(m_sz.group(2))
                        ew, eh = pw * dpi / 72.0, ph * dpi / 72.0
                        if ew * eh > max_pixels:
                            eff_dpi = max(8, int(dpi * math.sqrt(max_pixels / (ew * eh))))
                        if (pw * eff_dpi / 72.0) * (ph * eff_dpi / 72.0) > max_pixels * 1.05:
                            print("AEGIS_VIS_JSON:" + json.dumps({
                                "ok": False, "code": "PAGE_TOO_LARGE",
                                "error": f"Page {page} exceeds {max_pixels}px budget even at minimum DPI",
                            }))
                            sys.exit(0)

            if shutil.which("pdftoppm"):
                prefix = out_path + ".ppm"
                render = ["pdftoppm", "-png", "-r", str(eff_dpi), "-f", str(page), "-l", str(page)]
                if not page_size_known:
                    render += ["-scale-to", str(min(max_dim, math.isqrt(max_pixels)))]
                res = subprocess.run([*render, src_path, prefix], capture_output=True, text=True)
                parent = os.path.dirname(prefix)
                base_p = os.path.basename(prefix)
                candidates = sorted(
                    os.path.join(parent, f) for f in os.listdir(parent)
                    if f.startswith(base_p) and f.endswith(".png")
                )
                temp_files.extend(candidates)
                if res.returncode == 0 and candidates:
                    rendered = candidates[0]
                    meta["renderer"] = "pdftoppm"
                    meta["effective_dpi"] = eff_dpi
                    done = True

        if not done:
            # Graceful text/layout fallback when NO PDF image renderer is installed!
            fallback_txt = ""
            if shutil.which("pdftotext"):
                pt = subprocess.run(
                    ["pdftotext", "-layout", "-f", str(page), "-l", str(page), src_path, "-"],
                    capture_output=True, text=True
                )
                if pt.returncode == 0:
                    fallback_txt = pt.stdout[:8000]
            if not fallback_txt:
                for mod_name in ("pypdf", "pdfplumber"):
                    try:
                        if mod_name == "pypdf":
                            import pypdf
                            rd = pypdf.PdfReader(src_path)
                            meta["page_count"] = len(rd.pages)
                            if 1 <= page <= len(rd.pages):
                                fallback_txt = (rd.pages[page - 1].extract_text() or "")[:8000]
                                break
                    except Exception:
                        pass
            print("AEGIS_VIS_JSON:" + json.dumps({
                "ok": False,
                "code": "NO_PDF_RENDERER",
                "error": "Neither PyMuPDF (fitz) nor pdftoppm is installed in container",
                "text_fallback": fallback_txt,
                "page_count": meta.get("page_count"),
            }))
            sys.exit(0)
        raw_img = rendered
    elif ext not in (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".gif"):
        print("AEGIS_VIS_JSON:" + json.dumps({
            "ok": False,
            "code": "UNSUPPORTED_EXT",
            "error": f"Extension {ext} cannot be viewed directly; render DXF/IFC/DOCX to PNG/PDF first",
        }))
        sys.exit(0)

    # Post-process with Pillow if available.
    try:
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = max_pixels * 4
        im = Image.open(raw_img)
        w, h = im.size
        meta["orig_size"] = [w, h]
        if pending_crop and len(pending_crop) == 4:
            x0 = max(0, min(w - 1, int(float(pending_crop[0]) * w)))
            y0 = max(0, min(h - 1, int(float(pending_crop[1]) * h)))
            x1 = max(x0 + 1, min(w, int(float(pending_crop[2]) * w)))
            y1 = max(y0 + 1, min(h, int(float(pending_crop[3]) * h)))
            im = im.crop((x0, y0, x1, y1))
            pending_crop = None
            w, h = im.size
        if max(w, h) > max_dim:
            scale = max_dim / float(max(w, h))
            im = im.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)
        if im.mode not in ("RGB", "L"):
            im = im.convert("RGB")
        im.save(out_path, format="JPEG", quality=86, optimize=True)
        for q in (72, 58, 45):
            if os.path.getsize(out_path) <= max_bytes:
                break
            im.save(out_path, format="JPEG", quality=q, optimize=True)
        meta["final_size"] = list(im.size)
        meta["mime"] = "image/jpeg"
        meta["bytes"] = os.path.getsize(out_path)
        meta["ok"] = True
    except ImportError:
        if pending_crop:
            meta["warnings"].append("Pillow not installed; requested crop could not be applied")
        shutil.copyfile(raw_img, out_path)
        real_mime = detect_mime(out_path)
        if real_mime not in ("image/png", "image/jpeg", "image/webp", "image/gif"):
            print("AEGIS_VIS_JSON:" + json.dumps({
                "ok": False,
                "code": "UNSUPPORTED_MIME_WITHOUT_PILLOW",
                "error": f"Image MIME {real_mime} requires Pillow conversion to JPEG/PNG",
            }))
            sys.exit(0)
        meta["mime"] = real_mime
        meta["bytes"] = os.path.getsize(out_path)
        meta["ok"] = True
finally:
    for tf in temp_files:
        if tf != out_path and os.path.exists(tf):
            try:
                os.remove(tf)
            except OSError:
                pass

if meta.get("bytes", 0) > max_bytes:
    try:
        os.remove(out_path)
    except OSError:
        pass
    print("AEGIS_VIS_JSON:" + json.dumps({
        "ok": False,
        "code": "IMAGE_TOO_LARGE",
        "error": f"Rendered image ({meta.get('bytes')} B) exceeds {max_bytes} B; use lower dpi or tighter crop",
    }))
    sys.exit(0)

print("AEGIS_VIS_JSON:" + json.dumps(meta))
"""


async def render_and_encode(
    session: taskbridge.Session,
    state_dir: str,
    path: str,
    page: int = 1,
    dpi: int = 150,
    crop: list[float] | None = None,
    max_dim: int = 1600,
    call_idx: int = 0,
    timeout_sec: int = 75,
    deadline_mono: float | None = None,
) -> tuple[str, dict[str, Any] | None]:
  """Renders an image or PDF page inside the container within strict budgets."""
  dpi = max(50, min(320, int(dpi)))
  page = max(1, int(page))
  max_dim = max(512, min(2200, int(max_dim)))
  if crop is not None:
    if (
        not isinstance(crop, list)
        or len(crop) != 4
        or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in crop)
        or not (0 <= crop[0] < crop[2] <= 1 and 0 <= crop[1] < crop[3] <= 1)
    ):
      return (
          "error: crop must be [x0, y0, x1, y1] with 0 <= x0 < x1 <= 1 and"
          " 0 <= y0 < y1 <= 1",
          None,
      )

  script_path = f"{state_dir}/render_visual.py"
  out_path = f"{state_dir}/visual_{call_idx}.img"
  await session.write_file(script_path, RENDER_SCRIPT, deadline_mono=deadline_mono)

  cmd = (
      f"python3 {shlex.quote(script_path)} "
      f"{shlex.quote(path)} {shlex.quote(out_path)} "
      f"{page} {dpi} {shlex.quote(json.dumps(crop))} "
      f"{max_dim} {MAX_RENDER_PIXELS} {MAX_IMAGE_BYTES}"
  )
  res = await session.exec(cmd, timeout_sec=min(timeout_sec, 120), deadline_mono=deadline_mono)
  marker = "AEGIS_VIS_JSON:"
  json_str = ""
  for ln in reversed((res.get("output") or "").splitlines()):
    if marker in ln:
      json_str = ln.split(marker, 1)[1].strip()
      break
  if not json_str:
    return (
        f"error: visual render failed without metadata (exit {res.get('exit_code')})",
        None,
    )
  try:
    meta = json.loads(json_str)
  except ValueError:
    return "error: corrupt visual render metadata", None

  if not meta.get("ok"):
    fallback = meta.get("text_fallback") or ""
    msg = f"error [{meta.get('code', 'VIS_ERR')}]: {meta.get('error', 'unknown')}"
    if fallback:
      msg += f"\n\n[Extracted layout text fallback for page {page}]:\n{fallback}"
    return msg, None

  try:
    raw = await session.read_file(out_path, deadline_mono=deadline_mono)
  finally:
    # Clean up rendered scratch file immediately so /tmp disk never accumulates!
    if not session.cancelled.is_set():
      rem_clean = 5 if deadline_mono is None else int(deadline_mono - time.monotonic())
      if rem_clean >= 1:
        try:
          await session.exec(
              f"rm -f {shlex.quote(out_path)}",
              timeout_sec=min(5, rem_clean),
              deadline_mono=deadline_mono,
          )
        except (taskbridge.TaskError, asyncio.TimeoutError):
          pass

  if len(raw) > MAX_IMAGE_BYTES:
    return (
        f"error: rendered image is {len(raw)} bytes (over {MAX_IMAGE_BYTES}"
        " limit); retry with tighter crop or lower dpi",
        None,
    )

  mime = meta.get("mime") or "image/jpeg"
  b64 = base64.b64encode(raw).decode("ascii")
  label = f"{path} (page {page}, dpi={meta.get('effective_dpi', dpi)}" + (
      f", crop={crop})" if crop else ")"
  )
  warn_note = (
      f" Warnings: {'; '.join(meta['warnings'])}."
      if meta.get("warnings")
      else ""
  )
  summary = (
      f"Visual rendered: {label}. Size={meta.get('final_size')},"
      f" mime={mime}, bytes={len(raw)}, page_count={meta.get('page_count', 1)}."
      f"{warn_note} Image attached in the following user message."
  )
  return summary, {
      "data_url": f"data:{mime};base64,{b64}",
      "label": label,
      "bytes": len(raw),
      "meta": meta,
  }


VISUAL_MARKER_PREFIX = "[AEGIS_VISUAL_ATTACHMENT]"


def is_visual_attachment_message(msg: dict[str, Any]) -> bool:
  """Identifies a synthetic `user` message carrying rendered tool visuals."""
  if msg.get("role") != "user":
    return False
  content = msg.get("content")
  if not isinstance(content, list) or not content:
    return False
  first = content[0]
  if (
      isinstance(first, dict)
      and first.get("type") == "text"
      and str(first.get("text") or "").startswith(VISUAL_MARKER_PREFIX)
  ):
    return True
  return any(
      isinstance(b, dict) and b.get("type") == "image_url" for b in content
  )


def make_visual_user_message(images: list[dict[str, Any]]) -> dict[str, Any]:
  """Builds a standard OpenAI multimodal user message (no non-standard top keys)."""
  content: list[dict[str, Any]] = [{
      "type": "text",
      "text": (
          f"{VISUAL_MARKER_PREFIX} Rendered visual inspection frame(s) from"
          " your preceding `inspect_visual` call(s). Read callouts, dimensions,"
          " symbols, schedules, and geometry carefully; use a tighter"
          " `crop=[x0,y0,x1,y1]` at `dpi=250` for dense fine print."
      ),
  }]
  for img in images:
    content.append({"type": "text", "text": f"[Image: {img['label']}]"})
    content.append({
        "type": "image_url",
        "image_url": {"url": img["data_url"]},
    })
  return {"role": "user", "content": content}


def evict_old_images(
    messages: list[dict[str, Any]], max_active_images: int = 4
) -> int:
  """Caps total active `image_url` blocks across `messages` to `max_active_images`.

  Counts individual image blocks (so a single turn with 10 images is still
  bounded!), keeping the newest `max_active_images` images intact and replacing
  all older `image_url` blocks with compact text captions.
  """
  max_active_images = max(0, int(max_active_images))
  locations: list[tuple[int, int]] = []
  for m_idx, m in enumerate(messages):
    content = m.get("content")
    if not isinstance(content, list):
      continue
    for b_idx, b in enumerate(content):
      if isinstance(b, dict) and b.get("type") == "image_url":
        locations.append((m_idx, b_idx))

  if len(locations) <= max_active_images:
    return 0

  to_evict = (
      locations
      if max_active_images == 0
      else locations[: len(locations) - max_active_images]
  )
  by_msg: dict[int, set[int]] = {}
  for m_idx, b_idx in to_evict:
    by_msg.setdefault(m_idx, set()).add(b_idx)

  evicted = 0
  for m_idx, b_indices in by_msg.items():
    old_blocks = messages[m_idx]["content"]
    new_blocks = []
    for i, b in enumerate(old_blocks):
      if i in b_indices:
        new_blocks.append({
            "type": "text",
            "text": (
                "[older image frame evicted to save context; call"
                " inspect_visual again if needed]"
            ),
        })
        evicted += 1
      else:
        new_blocks.append(b)
    messages[m_idx]["content"] = new_blocks
  return evicted
