# Copyright 2026 Team Chaotic Era
# Licensed under the Apache License, Version 2.0.

"""Fail-closed 4-state deterministic deliverable & gate verifier (`aegis/verifier_checks.py`).

Uses explicit 4-state statuses:
- `PASS`: All required files exist, pass deep structural/format/limit checks,
  and any gate script exited 0 without mutating deliverables.
- `FAIL`: Missing/empty file, corrupt format, Excel error/uncached critical cell,
  corrupt/encrypted PDF, invalid OOXML/ZIP/IFC/Python, >95 MiB single file or
  >256 MiB total size, case-collision paths, or failing gate script.
- `UNKNOWN`: Empty deliverable contract when file deliverables are expected,
  verifier script timeout/crash, or gate script timeout.
- `NOT_APPLICABLE`: Explicitly confirmed pure-message task with zero file
  deliverables and no gate script.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import secrets
import shlex
import time
from typing import Any

import taskbridge

from .staging import MAX_TRACKED_FILES, canonical_manifest_digest

VERIFY_PY = r"""
import ast, csv, hashlib, io, json, math, os, re, selectors, shutil, stat, subprocess, sys, tempfile, time, xml.etree.ElementTree as ET, zipfile

paths = json.loads(sys.argv[1])
state_dir = sys.argv[2]
run_gates = sys.argv[3] == "1"
expect_files = sys.argv[4] == "1"
gate_timeout = int(sys.argv[5])
options = json.loads(sys.argv[6]) if len(sys.argv) > 6 else {}
required_gates = set(options.get("required_gates", []))
required_objectives = set(options.get("required_objectives", []))
roots = options.get("roots", [])
logical_prefix = options.get("logical_prefix")
MAX_TRACKED_FILES = options.get("max_files", 2000)

MAX_SINGLE_FILE = 95 * 1024 * 1024
MAX_TASK_TOTAL = 256 * 1024 * 1024
EXCEL_ERRORS = {"#REF!", "#DIV/0!", "#VALUE!", "#NAME?", "#N/A", "#NUM!", "#NULL!"}
PLACEHOLDER_RE = re.compile(r"\b(?:TODO|TBD|FIXME|XXX)\b|\[(?:INSERT|FILL|PLACEHOLDER)", re.I)

def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()

def check_pdf_bytes(data, rec):
    if len(data) < 64 or not (data.startswith(b"%PDF-1.") or data.startswith(b"%PDF-2.")):
        rec["status"] = "FAIL"
        rec["errors"].append("Invalid or truncated PDF header")
        return
    tail = data[-4096:]
    if b"%%EOF" not in tail:
        rec["status"] = "FAIL"
        rec["errors"].append("Corrupt PDF: missing %%EOF trailer")
        return
    if re.search(rb"/Encrypt\b", data):
        rec["status"] = "FAIL"
        rec["errors"].append("Encrypted PDF cannot be read by automated graders")
        return
    if not (b"/Pages" in data or b"/Page" in data):
        rec["status"] = "FAIL"
        rec["errors"].append("Corrupt PDF: missing /Pages structure")
        return
    # Estimate page count via stdlib regex if fitz is absent.
    pages_est = len(re.findall(rb"/Type\s*/Page\b(?!s)", data))
    if pages_est > 0:
        rec["meta"]["pages_est"] = pages_est

def check_docx_zip(zf, rec):
    names = set(zf.namelist())
    if "[Content_Types].xml" not in names or "word/document.xml" not in names:
        rec["status"] = "FAIL"
        rec["errors"].append("Invalid DOCX OOXML: missing [Content_Types].xml or word/document.xml")
        return
    xml_targets = [
        n for n in sorted(names)
        if n == "word/document.xml"
        or (n.startswith("word/header") and n.endswith(".xml"))
        or (n.startswith("word/footer") and n.endswith(".xml"))
    ]
    texts = []
    table_count = 0
    for target in xml_targets:
        try:
            root = ET.fromstring(zf.read(target))
        except Exception as exc:
            rec["status"] = "FAIL"
            rec["errors"].append(f"Corrupt DOCX XML in {target}: {exc}")
            return
        for elem in root.iter():
            tag = elem.tag.split("}")[-1]
            if tag == "tbl":
                table_count += 1
            elif tag == "t" and elem.text:
                texts.append(elem.text)
    joined = " ".join(texts).strip()
    rec["meta"]["text_chars"] = len(joined)
    rec["meta"]["tables"] = table_count
    if not joined and table_count == 0:
        rec["status"] = "FAIL"
        rec["errors"].append("DOCX contains no text or tables")
        return
    hits = PLACEHOLDER_RE.findall(joined)
    if hits:
        rec["warnings"].append(f"Unfinished placeholder tokens in DOCX (body/tables/headers): {hits[:8]}")

def check_xlsx_zip(zf, rec):
    names = set(zf.namelist())
    if "[Content_Types].xml" not in names or "xl/workbook.xml" not in names:
        rec["status"] = "FAIL"
        rec["errors"].append("Invalid XLSX OOXML: missing [Content_Types].xml or xl/workbook.xml")
        return
    shared = []
    if "xl/sharedStrings.xml" in names:
        try:
            sroot = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in sroot.iter():
                if si.tag.split("}")[-1] == "si":
                    shared.append("".join(t.text or "" for t in si.iter() if t.tag.split("}")[-1] == "t"))
        except Exception as exc:
            rec["status"] = "FAIL"
            rec["errors"].append(f"Corrupt sharedStrings.xml: {exc}")
            return
    sheets = sorted(n for n in names if n.startswith("xl/worksheets/sheet") and n.endswith(".xml"))
    rec["meta"]["sheet_count"] = len(sheets)
    if not sheets:
        rec["status"] = "FAIL"
        rec["errors"].append("XLSX has 0 worksheet XML entries")
        return
    formula_errors = []
    formula_count = 0
    uncached_formulas = []
    non_empty_cells = 0
    for sname in sheets:
        try:
            wroot = ET.fromstring(zf.read(sname))
        except Exception as exc:
            rec["status"] = "FAIL"
            rec["errors"].append(f"Corrupt worksheet {sname}: {exc}")
            return
        for c in wroot.iter():
            if c.tag.split("}")[-1] != "c":
                continue
            ref = c.attrib.get("r", "?")
            ctype = c.attrib.get("t", "")
            f_text, v_text, inline_t = None, None, []
            for ch in c:
                ctag = ch.tag.split("}")[-1]
                if ctag == "f":
                    f_text = ch.text or ""
                elif ctag == "v":
                    v_text = ch.text
                elif ctag == "is":
                    inline_t.append("".join(t.text or "" for t in ch.iter() if t.tag.split("}")[-1] == "t"))
            if f_text is not None or v_text is not None or inline_t:
                non_empty_cells += 1
            if f_text is not None:
                formula_count += 1
                if v_text is None and not inline_t:
                    uncached_formulas.append(f"{os.path.basename(sname)}!{ref}")
            val_str = ""
            if ctype == "s" and v_text is not None:
                try:
                    idx = int(v_text)
                    val_str = shared[idx] if 0 <= idx < len(shared) else ""
                except ValueError:
                    val_str = ""
            elif inline_t:
                val_str = "".join(inline_t)
            elif v_text is not None:
                val_str = v_text
            if ctype == "e" or val_str.strip() in EXCEL_ERRORS:
                formula_errors.append(f"{os.path.basename(sname)}!{ref}={val_str.strip() or 'ERR'}")
            elif ctype in ("", "n") and v_text is not None:
                try:
                    fv = float(v_text)
                    if math.isnan(fv) or math.isinf(fv):
                        formula_errors.append(f"{os.path.basename(sname)}!{ref}={v_text}")
                except ValueError:
                    pass
    rec["meta"]["formula_count"] = formula_count
    rec["meta"]["non_empty_cells"] = non_empty_cells
    rec["meta"]["uncached_formulas"] = len(uncached_formulas)
    if non_empty_cells == 0:
        rec["status"] = "FAIL"
        rec["errors"].append("XLSX workbook has 0 populated cells")
    if formula_errors:
        rec["status"] = "FAIL"
        rec["errors"].append(f"Excel formula/NaN errors: {formula_errors[:15]}")
    if uncached_formulas:
        rec["warnings"].append(
            f"XLSX has {len(uncached_formulas)} formula cell(s) without cached values "
            f"(e.g. {uncached_formulas[:5]}); data_only=True readers will see None unless recalculated via LibreOffice or written as values"
        )

def check_ifc_bytes(data, path, rec):
    head = data[:2048].decode("utf-8", "replace")
    tail = data[-2048:].decode("utf-8", "replace")
    if "ISO-10303-21;" not in head or "DATA;" not in data[:65536].decode("utf-8", "replace"):
        rec["status"] = "FAIL"
        rec["errors"].append("Invalid IFC: missing ISO-10303-21; or DATA; section")
        return
    if "END-ISO-10303-21;" not in tail:
        rec["status"] = "FAIL"
        rec["errors"].append("Truncated IFC: missing END-ISO-10303-21; trailer")
        return
    if path:
        try:
            import ifcopenshell
            m = ifcopenshell.open(path)
            rec["meta"]["schema"] = m.schema
            projects = m.by_type("IfcProject")
            products = m.by_type("IfcProduct")
            units = m.by_type("IfcUnitAssignment")
            rec["meta"]["projects"] = len(projects)
            rec["meta"]["products"] = len(products)
            rec["meta"]["unit_assignments"] = len(units)
            if not projects:
                rec["status"] = "FAIL"
                rec["errors"].append("IFC missing IfcProject root entity")
            if not units:
                rec["warnings"].append("IFC has no IfcUnitAssignment")
            if len(products) == 0:
                rec["status"] = "FAIL"
                rec["errors"].append("IFC contains 0 IfcProduct entities")
            return
        except ImportError:
            rec["meta"]["ifc_parser"] = "step_lexical_fallback"
        except Exception as exc:
            rec["status"] = "FAIL"
            rec["errors"].append(f"ifcopenshell failed to parse IFC: {exc}")
            return
    text = data.decode("utf-8", "replace")
    entities = re.findall(r"#\d+\s*=\s*IFC([A-Z0-9_]+)\s*\(", text)
    rec["meta"]["step_entities"] = len(entities)
    if not entities or "PROJECT" not in entities:
        rec["status"] = "FAIL"
        rec["errors"].append("IFC missing IFCPROJECT or STEP entity definitions")

def check_zip_bounds(zf, rec, max_members=4000, max_uncompressed=512 * 1024 * 1024):
    infos = zf.infolist()
    if len(infos) > max_members:
        rec["status"] = "FAIL"
        rec["errors"].append(f"Archive contains {len(infos)} entries (> {max_members} limit)")
        return None
    total_uncomp = 0
    for info in infos:
        if info.file_size < 0:
            rec["status"] = "FAIL"
            rec["errors"].append(f"Invalid negative member size in archive: {info.filename}")
            return None
        total_uncomp += info.file_size
        if total_uncomp > max_uncompressed:
            rec["status"] = "FAIL"
            rec["errors"].append(f"Archive uncompressed payload exceeds {max_uncompressed} bytes")
            return None
        mode_type = (info.external_attr >> 16) & 0xF000
        if mode_type not in (0, stat.S_IFREG, stat.S_IFDIR):
            rec["status"] = "FAIL"
            rec["errors"].append(f"Archive contains non-regular/symlink entry: {info.filename}")
            return None
    return infos

def inspect_blob(name, data, file_path, rec, depth=0):
    ext = os.path.splitext(name)[1].lower()
    rec["meta"]["ext"] = ext
    if len(data) == 0:
        rec["status"] = "FAIL"
        rec["errors"].append(f"{name}: 0 bytes (empty)")
        return
    if len(data) > MAX_SINGLE_FILE:
        rec["status"] = "FAIL"
        rec["errors"].append(f"{name}: {len(data)} bytes exceeds 95 MiB artifact limit")
        return

    if ext == ".pdf":
        check_pdf_bytes(data, rec)
        if rec["status"] == "PASS" and file_path:
            try:
                import fitz
                doc = fitz.open(file_path)
                rec["meta"]["pages"] = len(doc)
                if len(doc) == 0:
                    rec["status"] = "FAIL"
                    rec["errors"].append("PDF has 0 pages")
                txt = "".join(p.get_text() for p in doc)
                rec["meta"]["extracted_chars"] = len(txt)
                hits = PLACEHOLDER_RE.findall(txt)
                if hits:
                    rec["warnings"].append(f"Placeholder tokens in PDF: {hits[:8]}")
            except ImportError:
                pass
            except Exception as exc:
                rec["status"] = "FAIL"
                rec["errors"].append(f"PyMuPDF rejected PDF: {exc}")

    elif ext == ".docx":
        try:
            with zipfile.ZipFile(io.BytesIO(data), "r") as zf:
                if check_zip_bounds(zf, rec) is not None:
                    bad = zf.testzip()
                    if bad is not None:
                        rec["status"] = "FAIL"
                        rec["errors"].append(f"Corrupt DOCX ZIP member: {bad}")
                    else:
                        check_docx_zip(zf, rec)
        except Exception as exc:
            rec["status"] = "FAIL"
            rec["errors"].append(f"Invalid DOCX container: {exc}")

    elif ext == ".xlsx":
        try:
            with zipfile.ZipFile(io.BytesIO(data), "r") as zf:
                if check_zip_bounds(zf, rec) is not None:
                    bad = zf.testzip()
                    if bad is not None:
                        rec["status"] = "FAIL"
                        rec["errors"].append(f"Corrupt XLSX ZIP member: {bad}")
                    else:
                        check_xlsx_zip(zf, rec)
        except Exception as exc:
            rec["status"] = "FAIL"
            rec["errors"].append(f"Invalid XLSX container: {exc}")

    elif ext == ".ifc":
        check_ifc_bytes(data, file_path, rec)

    elif ext == ".py":
        try:
            src = data.decode("utf-8")
            tree = ast.parse(src, filename=name)
            compile(tree, filename=name, mode="exec")
            rec["meta"]["lines"] = len(src.splitlines())
            if not tree.body:
                rec["status"] = "FAIL"
                rec["errors"].append(f"{name}: Python deliverable has empty AST body")
        except SyntaxError as exc:
            rec["status"] = "FAIL"
            rec["errors"].append(f"{name}: Python SyntaxError line {exc.lineno}: {exc.msg}")
        except UnicodeDecodeError as exc:
            rec["status"] = "FAIL"
            rec["errors"].append(f"{name}: Invalid UTF-8 in Python file: {exc}")

    elif ext == ".json":
        try:
            obj = json.loads(data.decode("utf-8"))
            rec["meta"]["json_type"] = type(obj).__name__
        except Exception as exc:
            rec["status"] = "FAIL"
            rec["errors"].append(f"{name}: Invalid JSON: {exc}")

    elif ext == ".csv":
        try:
            rows = list(csv.reader(io.StringIO(data.decode("utf-8", "replace"))))
            rec["meta"]["rows"] = len(rows)
            if not rows:
                rec["status"] = "FAIL"
                rec["errors"].append(f"{name}: CSV has 0 rows")
        except Exception as exc:
            rec["status"] = "FAIL"
            rec["errors"].append(f"{name}: CSV parse error: {exc}")

    elif ext in (".md", ".txt", ".yaml", ".yml", ".xml", ".html"):
        txt = data.decode("utf-8", "replace")
        rec["meta"]["chars"] = len(txt)
        if not txt.strip():
            rec["status"] = "FAIL"
            rec["errors"].append(f"{name}: Text deliverable is whitespace-only")
        hits = PLACEHOLDER_RE.findall(txt)
        if hits:
            rec["warnings"].append(f"{name}: Potential placeholders: {hits[:8]}")

    elif ext == ".zip" and depth == 0:
        try:
            with zipfile.ZipFile(io.BytesIO(data), "r") as zf:
                infos = check_zip_bounds(zf, rec)
                if infos is None:
                    return
                bad = zf.testzip()
                if bad is not None:
                    rec["status"] = "FAIL"
                    rec["errors"].append(f"Corrupt ZIP member CRC: {bad}")
                    return
                files_only = [i for i in infos if not i.is_dir()]
                rec["meta"]["member_count"] = len(files_only)
                rec["meta"]["members"] = [
                    {"name": i.filename, "size": i.file_size} for i in files_only[:50]
                ]
                if not files_only:
                    rec["status"] = "FAIL"
                    rec["errors"].append("ZIP archive contains 0 regular files")
                    return
                seen_exact = set()
                seen_lower = {}
                for i in files_only:
                    fn = i.filename
                    norm = os.path.normpath(fn)
                    if fn.startswith("/") or ".." in fn.split("/") or "\\" in fn:
                        rec["status"] = "FAIL"
                        rec["errors"].append(f"Unsafe path in ZIP: {fn}")
                    if fn in seen_exact:
                        rec["status"] = "FAIL"
                        rec["errors"].append(f"Duplicate ZIP member entry: {fn}")
                    seen_exact.add(fn)
                    low = fn.lower()
                    if low in seen_lower and seen_lower[low] != fn:
                        rec["status"] = "FAIL"
                        rec["errors"].append(f"Case-colliding paths in ZIP: {seen_lower[low]} vs {fn}")
                    seen_lower[low] = fn
                    if i.file_size == 0:
                        rec["status"] = "FAIL"
                        rec["errors"].append(f"Zero-byte member inside ZIP: {fn}")
                    elif i.file_size <= 25 * 1024 * 1024:
                        sub_ext = os.path.splitext(fn)[1].lower()
                        if sub_ext in (".xlsx", ".docx", ".pdf", ".py", ".json", ".csv", ".ifc", ".md", ".txt"):
                            sub_rec = {"status": "PASS", "errors": [], "warnings": [], "meta": {}}
                            inspect_blob(fn, zf.read(i), None, sub_rec, depth=1)
                            if sub_rec["status"] == "FAIL":
                                rec["status"] = "FAIL"
                                rec["errors"].extend(f"[in ZIP {fn}] {e}" for e in sub_rec["errors"])
                            rec["warnings"].extend(f"[in ZIP {fn}] {w}" for w in sub_rec["warnings"])
        except Exception as exc:
            rec["status"] = "FAIL"
            rec["errors"].append(f"Invalid ZIP archive: {exc}")

def check_path(path):
    rec = {"path": path, "exists": False, "status": "PASS", "ok": True, "warnings": [], "errors": [], "meta": {}, "digests": {}}
    if not os.path.exists(path):
        rec["status"] = "FAIL"
        rec["ok"] = False
        rec["errors"].append("Deliverable path does not exist")
        return rec, 0
    resolved = os.path.realpath(path)
    if roots and (
        resolved != os.path.normpath(path)
        or not any(resolved == r or resolved.startswith(r + "/") for r in roots)
    ):
        rec["status"] = "FAIL"
        rec["ok"] = False
        rec["errors"].append("Deliverable is outside allowed roots or reached through a symbolic link")
        return rec, 0
    if os.path.islink(path):
        rec["status"] = "FAIL"
        rec["ok"] = False
        rec["errors"].append("Deliverable path is a symlink (refused by PLE artifacts rules)")
        return rec, 0
    rec["exists"] = True

    if os.path.isdir(path):
        entries = []
        seen_lower = {}
        for cur, dirs, names in os.walk(path):
            dirs[:] = sorted(d for d in dirs if d not in {".git", "__pycache__", ".aegis_state"})
            for n in sorted(names):
                if n.startswith(".aegis_tmp_"):
                    continue
                full = os.path.join(cur, n)
                if os.path.islink(full):
                    rec["status"] = "FAIL"
                    rec["errors"].append(f"Symlink inside deliverable dir: {full}")
                    continue
                rel_low = os.path.relpath(full, path).lower()
                if rel_low in seen_lower and seen_lower[rel_low] != full:
                    rec["status"] = "FAIL"
                    rec["errors"].append(f"Case-colliding deliverable files: {seen_lower[rel_low]} vs {full}")
                seen_lower[rel_low] = full
                entries.append(full)
        rec["meta"]["kind"] = "directory"
        rec["meta"]["file_count"] = len(entries)
        if not entries:
            rec["status"] = "FAIL"
            rec["ok"] = False
            rec["errors"].append("Deliverable directory contains 0 files")
            return rec, 0
        if len(entries) > MAX_TRACKED_FILES:
            rec["status"] = "FAIL"
            rec["errors"].append(f"Deliverable directory has {len(entries)} files (> 2,000 limit)")
        if len(entries) > MAX_TRACKED_FILES:
            rec["ok"] = False
            return rec, 0
        total_b = 0
        for fp in entries:
            sub, sz = check_path(fp)
            total_b += sz
            rec["digests"].update(sub["digests"])
            if sub["status"] == "FAIL" or (
                sub["status"] == "UNKNOWN" and rec["status"] != "FAIL"
            ):
                rec["status"] = sub["status"]
            rec["errors"].extend(sub["errors"][:8])
            rec["warnings"].extend(sub["warnings"][:8])
        rec["meta"]["total_bytes"] = total_b
        rec["ok"] = rec["status"] == "PASS"
        return rec, total_b

    if not stat.S_ISREG(os.lstat(path).st_mode):
        rec["status"] = "FAIL"
        rec["ok"] = False
        rec["errors"].append("Deliverable is not a regular file")
        return rec, 0
    size = os.path.getsize(path)
    rec["meta"]["bytes"] = size
    abs_p = os.path.abspath(path)
    if size > MAX_SINGLE_FILE:
        rec["status"] = "FAIL"
        rec["ok"] = False
        rec["errors"].append(f"File size {size} exceeds 95 MiB artifact limit")
        return rec, size
    with open(path, "rb") as fh:
        data = fh.read(MAX_SINGLE_FILE + 1)
    rec["digests"][abs_p] = {"sha256": sha256_bytes(data), "size": len(data)}
    inspect_blob(path, data, path, rec, depth=0)
    rec["ok"] = rec["status"] == "PASS"
    return rec, size

results = []
total_bytes = 0
all_digests = {}
for p in paths:
    r, _ = check_path(p)
    results.append(r)
    all_digests.update(r.get("digests") or {})

total_bytes = sum(info["size"] for info in all_digests.values())
if (total_bytes > MAX_TASK_TOTAL or len(all_digests) > MAX_TRACKED_FILES) and results:
    results[0]["status"] = "FAIL"
    results[0]["ok"] = False
    results[0]["errors"].append(f"Total deliverable size {total_bytes} exceeds 256 MiB task limit")

# The gate reads verified input copies and Python runtime dependencies.
# Both filesystem and syscall isolation must initialize before executing gate code.
GATE_RUNNER = '''
import ctypes, errno, os, resource, runpy, sys

if sys.platform != "linux" or os.uname().machine not in {"aarch64", "x86_64"}:
    sys.exit(78)

class Ruleset(ctypes.Structure):
    _fields_ = [("fs", ctypes.c_uint64)]

class ReadPath(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]

def isolate():
    libc = ctypes.CDLL(None)
    sec = ctypes.CDLL("libseccomp.so.2")
    sec.seccomp_init.argtypes = (ctypes.c_uint32,)
    sec.seccomp_init.restype = ctypes.c_void_p
    sec.seccomp_syscall_resolve_name.argtypes = (ctypes.c_char_p,)
    sec.seccomp_rule_add.argtypes = (ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint)
    sec.seccomp_load.argtypes = (ctypes.c_void_p,)
    sec.seccomp_release.argtypes = (ctypes.c_void_p,)

    abi = libc.syscall(444, ctypes.c_void_p(), ctypes.c_size_t(0), 1)
    if abi < 3 or libc.prctl(38, 1, 0, 0, 0) != 0:
        return False
    fd = libc.syscall(444, ctypes.byref(Ruleset((1 << 15) - 1)), ctypes.c_size_t(8), 0)
    if fd < 0:
        return False
    try:
        inputs = os.path.dirname(sys.argv[1])
        prefixes = ("/usr/", "/lib/", "/lib64/", "/opt/")
        runtime = [path for path in sys.path if path and os.path.isabs(path)]
        runtime += ["/lib", "/lib64", "/usr/lib", "/usr/local/lib", "/etc/ld.so.cache"]
        readable_runtime = set()
        for path in runtime:
            real = os.path.realpath(path)
            if os.path.exists(real) and (
                real == "/etc/ld.so.cache" or (real.rstrip("/") + "/").startswith(prefixes)
            ):
                readable_runtime.add(real)
        for path in {*readable_runtime, inputs}:
            parent = os.open(path, os.O_PATH | os.O_CLOEXEC)
            try:
                access = (1 << 2) | ((1 << 3) if os.path.isdir(path) else 0)
                rule = ReadPath(access, parent)
                if libc.syscall(445, fd, 1, ctypes.byref(rule), 0) != 0:
                    return False
            finally:
                os.close(parent)
        if libc.syscall(446, fd, 0) != 0:
            return False
    finally:
        os.close(fd)

    ctx = sec.seccomp_init(0x7fff0000)
    if not ctx:
        return False
    try:
        denied = (
            "socket socketpair connect bind listen accept accept4 sendto sendmsg sendmmsg "
            "clone clone3 fork vfork execve execveat "
            "kill tkill tgkill pidfd_open pidfd_send_signal pidfd_getfd ptrace "
            "process_vm_readv process_vm_writev bpf io_uring_setup "
            "mount umount2 pivot_root chroot setns unshare "
            "chmod fchmod fchmodat fchmodat2 chown fchown fchownat lchown "
            "utime utimes utimensat futimesat setxattr lsetxattr fsetxattr "
            "removexattr lremovexattr fremovexattr "
            "shmget shmat shmdt shmctl msgget msgsnd msgrcv msgctl "
            "semget semop semtimedop semctl"
        )
        for name in denied.split():
            number = sec.seccomp_syscall_resolve_name(name.encode())
            if number >= 0 and sec.seccomp_rule_add(ctx, 0x00050000 | errno.EPERM, number, 0) != 0:
                return False
        return sec.seccomp_load(ctx) == 0
    finally:
        sec.seccomp_release(ctx)

try:
    ready = isolate()
except OSError:
    ready = False
if not ready:
    sys.exit(78)

resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name='__main__')
'''

def bounded_gate_output(proc, seconds):
    deadline = time.monotonic() + seconds
    data = bytearray()
    with selectors.DefaultSelector() as selector:
        selector.register(proc.stdout, selectors.EVENT_READ)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not selector.select(remaining):
                raise subprocess.TimeoutExpired(proc.args, seconds)
            chunk = os.read(proc.stdout.fileno(), 8192)
            if not chunk:
                break
            if len(data) + len(chunk) > 65536:
                raise ValueError("Gate verifier exceeded its output budget")
            data.extend(chunk)
    proc.wait(timeout=max(0, deadline - time.monotonic()))
    return data.decode("utf-8", "replace")

gate_script = os.path.join(state_dir, "verify_gates.py")
gate_run = None
logical_files = {}
for actual, info in all_digests.items():
    logical = actual[len(logical_prefix):] if logical_prefix else actual
    logical_files[logical] = actual
if run_gates and (required_gates or required_objectives or os.path.isfile(gate_script)):
    gate_run = {"status": "UNKNOWN", "passed": False}
    if expect_files and not paths:
        gate_run["output"] = "Deliverable contract is empty"
    elif not os.path.isfile(gate_script) or os.path.realpath(gate_script) != gate_script:
        gate_run["output"] = "Required verify_gates.py is missing or is a symbolic link"
    else:
        signature = sha256_file(gate_script)
        if options.get("gate_script_sha") and options["gate_script_sha"] != signature:
            gate_run["output"] = "Gate verifier changed after baseline"
        else:
            ro_view = tempfile.mkdtemp(prefix=".aegis_ro_gate_", dir="/tmp")
            try:
                mapped_ro = {}
                for idx_f, (logical, actual) in enumerate(sorted(logical_files.items())):
                    ro_dst = os.path.join(ro_view, str(idx_f), os.path.basename(actual) or "f")
                    os.makedirs(os.path.dirname(ro_dst), exist_ok=True)
                    shutil.copy2(actual, ro_dst)
                    if sha256_file(ro_dst) != all_digests[actual]["sha256"]:
                        raise ValueError("Gate input changed while copying")
                    os.chmod(ro_dst, 0o444)
                    mapped_ro[logical] = ro_dst
                ro_script = os.path.join(ro_view, "verify_gates.py")
                shutil.copy2(gate_script, ro_script)
                if sha256_file(ro_script) != signature:
                    raise ValueError("Gate code changed while copying")
                os.chmod(ro_script, 0o444)
                env = {
                    "PATH": os.defpath, "LANG": "C.UTF-8",
                    "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
                    "PYTHONDONTWRITEBYTECODE": "1",
                    "AEGIS_DELIVERABLES": json.dumps(mapped_ro),
                }
                proc = subprocess.Popen(
                    [sys.executable, "-I", "-B", "-c", GATE_RUNNER, ro_script],
                    stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT, env=env,
                )
                try:
                    output = bounded_gate_output(proc, gate_timeout)
                finally:
                    proc.stdout.close()
                    if proc.poll() is None:
                        proc.kill()
                        proc.wait(timeout=1)
                tampered = any(
                    not os.path.isfile(actual)
                    or os.path.islink(actual)
                    or os.path.getsize(actual) != info["size"]
                    or sha256_file(actual) != info["sha256"]
                    for actual, info in all_digests.items()
                )
                gate_run.update(script_sha256=signature, exit_code=proc.returncode)
                if tampered:
                    gate_run.update(status="FAIL", output="Deliverable bytes mutated during gate check")
                elif proc.returncode == 78:
                    gate_run["output"] = "Read-only gate execution is unavailable"
                elif proc.returncode != 0:
                    gate_run.update(status="FAIL", output=output[-3500:])
                else:
                    try:
                        evidence = json.loads(output.splitlines()[-1])
                        gates = evidence["gates"]
                        objectives = evidence.get("objectives", {})
                        if not isinstance(gates, dict) or not isinstance(objectives, dict):
                            raise ValueError("gate report must contain objects")
                        if not required_gates <= gates.keys():
                            raise ValueError("missing required gate evidence")
                        if not required_objectives <= objectives.keys():
                            raise ValueError("missing required objective evidence")
                        if any(value is not True for value in gates.values()):
                            gate_run.update(status="FAIL", output="One or more gates failed")
                        elif any(
                            isinstance(value, bool) or not isinstance(value, (int, float))
                            or not math.isfinite(value) for value in objectives.values()
                        ):
                            raise ValueError("objective evidence must be numeric")
                        else:
                            gate_run.update(status="PASS", passed=True, gates=gates, objectives=objectives)
                    except (KeyError, ValueError, TypeError, IndexError, OverflowError):
                        gate_run["output"] = "Missing or invalid structured gate evidence"
            except subprocess.TimeoutExpired:
                gate_run["output"] = "Gate verifier exceeded its deadline"
            except (OSError, ValueError) as exc:
                gate_run["output"] = str(exc) if isinstance(exc, ValueError) else "Gate verifier I/O failed"
            finally:
                shutil.rmtree(ro_view, ignore_errors=True)

if not paths and expect_files:
    overall_status = "UNKNOWN"
else:
    statuses = [r["status"] for r in results]
    if gate_run is not None:
        statuses.append(gate_run["status"])
    overall_status = (
        "FAIL" if "FAIL" in statuses else "UNKNOWN" if "UNKNOWN" in statuses
        else "PASS" if paths else "NOT_APPLICABLE"
    )

report = {
    "status": overall_status,
    "overall_ok": overall_status in ("PASS", "NOT_APPLICABLE"),
    "total_bytes": total_bytes,
    "digests": all_digests,
    "deliverables": [
        {k: (v[:25] if k in ("warnings", "errors") else v)
         for k, v in item.items() if k != "digests"}
        for item in results
    ],
    "gate_script": gate_run,
}
if options.get("report_path"):
    if os.path.realpath(options["report_path"]) != options["report_path"]:
        sys.exit(2)
    os.makedirs(state_dir, exist_ok=True)
    with open(options["report_path"], "x", encoding="utf-8") as fh:
        json.dump(report, fh)
else:
    print(json.dumps(report))

"""


async def run_deterministic_verification(
    session: taskbridge.Session,
    state_dir: str,
    deliverable_paths: list[str],
    *,
    run_gates: bool = True,
    expect_files: bool = True,
    timeout_sec: int = 180,
    deadline_mono: float | None = None,
    roots: tuple[str, ...] = (),
    logical_prefix: str | None = None,
    required_gates: tuple[str, ...] = (),
    required_objectives: tuple[str, ...] = (),
    gate_script_sha: str | None = None,
) -> dict[str, Any]:
  """Checks the whole manifest and returns UNKNOWN on incomplete verification."""
  remaining = deadline_mono - time.monotonic() if deadline_mono is not None else timeout_sec
  if remaining < 2:
    return {"status": "UNKNOWN", "overall_ok": False, "error": "verification deadline"}
  timeout_sec = min(int(remaining), timeout_sec, 300)
  gate_timeout = max(1, min(timeout_sec - 1, 150))
  report_path = f"{state_dir}/verifier_{secrets.token_hex(8)}.json"
  opts = {
      "report_path": report_path, "max_files": MAX_TRACKED_FILES,
      "roots": roots, "logical_prefix": logical_prefix, "required_gates": required_gates,
      "required_objectives": required_objectives, "gate_script_sha": gate_script_sha,
  }
  args = [json.dumps(deliverable_paths), state_dir, str(int(run_gates)),
          str(int(expect_files)), str(gate_timeout), json.dumps(opts)]
  try:
    cmd = f"python3 -I -B -c {shlex.quote(VERIFY_PY)} {shlex.join(args)}"
    res = await session.exec(cmd, timeout_sec=timeout_sec, deadline_mono=deadline_mono)
    if res.get("exit_code") != 0 or res.get("timed_out") or res.get("truncated"):
      raise ValueError("incomplete verification")
    report = json.loads(await session.read_file(report_path, deadline_mono=deadline_mono))
    report["aggregate_digest"] = canonical_manifest_digest(report["digests"])
    return report
  except (taskbridge.TaskError, asyncio.TimeoutError, ValueError, KeyError, TypeError):
    return {"status": "UNKNOWN", "overall_ok": False, "error": "verification incomplete"}
  finally:
    if not session.cancelled.is_set():
      with contextlib.suppress(taskbridge.TaskError, asyncio.TimeoutError):
        await session.exec(f"rm -f {shlex.quote(report_path)}", timeout_sec=5, deadline_mono=deadline_mono)


def format_verification_report(report: dict[str, Any]) -> str:
  """Formats the 4-state deterministic report into an actionable markdown brief."""
  status = report.get("status", "UNKNOWN")
  lines = [
      "### Deterministic Pre-Flight Deliverable & Gate Verification",
      f"- **Verdict:** `{status}`"
      + (
          f" | **Digest:** `{str(report.get('aggregate_digest') or '')[:12]}`"
          if report.get("aggregate_digest")
          else ""
      ),
  ]
  if report.get("error"):
    lines.append(f"- **Runner Error:** {report['error']}")
  if status == "UNKNOWN" and not (report.get("deliverables") or []):
    lines.append(
        "- **Action Required:** No deliverable paths are registered in the"
        " Engineering Ledger yet (`update_ledger(deliverables=[...])`)."
        " Register exact deliverable file paths and verify them."
    )
  for item in report.get("deliverables") or []:
    tag = item.get("status", "PASS" if item.get("ok") else "FAIL")
    meta = item.get("meta") or {}
    meta_brief = ", ".join(
        f"{k}={v}" for k, v in meta.items() if k != "members"
    )
    lines.append(f"- [{tag}] `{item.get('path')}` ({meta_brief})")
    for err in item.get("errors") or []:
      lines.append(f"  - **ERROR:** {err}")
    for warn in item.get("warnings") or []:
      lines.append(f"  - *WARN:* {warn}")
    if "members" in meta:
      names = [f"{m['name']} ({m['size']}B)" for m in meta["members"][:15]]
      lines.append(f"  - ZIP members: {', '.join(names)}")
  gate = report.get("gate_script")
  if gate:
    gtag = gate.get("status", "PASS" if gate.get("passed") else "FAIL")
    lines.append(
        f"\n#### Programmatic Hard-Gate Suite (`{gate.get('script')}`): `{gtag}` (exit {gate.get('exit_code')})"
    )
    if gate.get("output"):
      lines.append(f"```\n{gate['output'][-2000:]}\n```")
  else:
    lines.append(
        "\n- *Note:* No `/tmp/.aegis_state/verify_gates.py` gate suite executed."
    )
  return "\n".join(lines)
