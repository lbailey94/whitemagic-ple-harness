# Copyright 2026 WhiteMagic Contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared fair-play-compliant utilities for discipline-general verifiers.

Contains zero task-specific identifiers, paths, sheet names, or answer keys.
"""

from __future__ import annotations

import csv
import io
import json
import math
import re
import subprocess
import zipfile
from pathlib import Path
from typing import Any, Iterable

from harness.xlsx_utils import extract_xlsx_sheets, is_nonfinite_cell

EXCEL_ERROR_TOKENS = ("#REF!", "#DIV/0!", "#VALUE!", "#NAME?", "#N/A", "#NUM!")
PLACEHOLDER_RE = re.compile(r"\b(TODO|TBD|FIXME|XXX)\b|\[INSERT\b|\[PLACEHOLDER\b", re.IGNORECASE)
CODE_CITATION_RE = re.compile(
    r"\b(?:ASCE|AISI|AISC|ACI|IBC|IFC|NFPA|NEC|IEEE|NEMA|UL|ASHRAE|IMC|IPC|IECC|"
    r"ASTM|AASHTO|AWWA|SFPE|SMACNA|TMS|NDS|API|ASME|ANSI|OSHA|FHWA|USACE)\s*[-:]?\s*[A-Z0-9.-]*",
    re.IGNORECASE,
)
UNIT_NUMBER_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:kips?|kip|psf|ksf|psi|ksi|plf|klf|psf|ft-lb|kip-ft|kN|MPa|kPa|Pa|"
    r"ft|in\.?|mm|cm|m|m2|m3|sf|sq\s*ft|cfm|gpm|btu/h|btuh|mbh|tons?|kw|kva|kvar|mw|v|kv|a|amp|amps|"
    r"ohms?|hz|deg\s*[cf]|°[cf]|%|pct|s|sec|min|hr|hrs|days?|pcf|kcf|g/cm3|mm/s|m/s|fps)\b",
    re.IGNORECASE,
)

_SKIP_DIRS = frozenset({".git", "__pycache__", ".pytest_cache", ".venv", "node_modules"})
_INPUT_DIRS = frozenset({
    "input",
    "inputs",
    "project",
    "library",
    "templates",
    "template",
    "reference",
    "canary",
})


def collect_artifacts(root_dir: Path | str, max_zip_members: int = 200) -> dict[str, bytes]:
    """Collect candidate deliverable files from ``root_dir`` and any ``submission.zip``.

    Skips read-only input/template/reference folders so baseline files cannot
    trigger false-positive SSOT, placeholder, or clash errors.
    """
    root = Path(root_dir)
    out: dict[str, bytes] = {}
    if root.is_file():
        if root.suffix.lower() == ".zip" and zipfile.is_zipfile(root):
            _read_zip(root, out, max_zip_members=max_zip_members)
        else:
            out[root.name] = root.read_bytes()
        return out
    if not root.is_dir():
        return out

    output_dir = root / "output"
    has_output_files = output_dir.is_dir() and any(
        p.is_file() and not any(part in _SKIP_DIRS for part in p.parts)
        for p in output_dir.rglob("*")
    )

    zip_paths: list[Path] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(root).parts
        if any(part in _SKIP_DIRS or part.lower() in _INPUT_DIRS for part in rel_parts):
            continue
        if has_output_files and rel_parts[0].lower() != "output" and path.suffix.lower() != ".zip":
            continue
        rel = path.relative_to(root).as_posix()
        if path.suffix.lower() == ".zip" and zipfile.is_zipfile(path):
            zip_paths.append(path)
            continue
        if path.stat().st_size <= 25_000_000:
            try:
                out[rel] = path.read_bytes()
            except OSError:
                continue

    for zp in zip_paths:
        _read_zip(zp, out, prefix=f"{zp.relative_to(root).as_posix()}::", max_zip_members=max_zip_members)
    return out


def _read_zip(zp: Path, out: dict[str, bytes], *, prefix: str = "", max_zip_members: int = 200) -> None:
    try:
        with zipfile.ZipFile(zp, "r") as zf:
            count = 0
            for info in zf.infolist():
                if info.is_dir():
                    continue
                if count >= max_zip_members:
                    break
                if info.file_size > 25_000_000:
                    continue
                name = info.filename.lstrip("/")
                if not name or "__MACOSX" in name:
                    continue
                out[f"{prefix}{name}"] = zf.read(info)
                count += 1
    except (OSError, zipfile.BadZipFile):
        return


def iter_by_ext(artifacts: dict[str, bytes], *exts: str) -> list[tuple[str, bytes]]:
    lower_exts = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in exts}
    return [(k, v) for k, v in artifacts.items() if Path(k.split("::")[-1]).suffix.lower() in lower_exts]


def _is_nonfinite_token(cell: Any) -> bool:
    if is_nonfinite_cell(cell):
        return True
    if isinstance(cell, str):
        return cell.strip().lower() in ("inf", "+inf", "-inf", "infinity", "+infinity", "-infinity", "nan", "-nan")
    return False


def scan_xlsx_integrity(artifacts: dict[str, bytes]) -> tuple[list[str], list[str], dict[str, dict[str, list[list[Any]]]]]:
    """Scan all ``.xlsx`` artifacts for formula errors and non-finite numeric cells."""
    errors: list[str] = []
    directives: list[str] = []
    parsed: dict[str, dict[str, list[list[Any]]]] = {}
    for name, data in iter_by_ext(artifacts, ".xlsx"):
        sheets, formula_errs = extract_xlsx_sheets(data, name)
        parsed[name] = sheets
        if formula_errs:
            sample = ", ".join(formula_errs[:3])
            errors.append(f"Excel error(s) in {name}: {sample}")
            directives.append(f"Fix spreadsheet formula errors in {name} so zero #REF!/#DIV/0!/#VALUE!/#N/A cells remain.")
        nan_hits = 0
        for sname, rows in sheets.items():
            for r_idx, row in enumerate(rows, 1):
                for c_idx, cell in enumerate(row, 1):
                    if _is_nonfinite_token(cell):
                        nan_hits += 1
                        if nan_hits <= 3:
                            errors.append(f"Non-finite cell in {name}[{sname}!R{r_idx}C{c_idx}]: {cell!r}")
        if nan_hits:
            directives.append(f"Replace NaN/Inf numeric cells in {name} with valid finite values.")
    return errors, directives, parsed


def scan_text_placeholders(
    artifacts: dict[str, bytes],
    final_message: str = "",
) -> tuple[list[str], list[str]]:
    """Scan text/markdown artifacts and final_message for unresolved placeholders."""
    hits: list[str] = []
    directives: list[str] = []
    sources: list[tuple[str, str]] = []
    for name, data in iter_by_ext(artifacts, ".md", ".txt", ".rst"):
        sources.append((name, data.decode("utf-8", "replace")))
    if final_message and final_message.strip():
        sources.append(("final_message", final_message))
    for name, text in sources:
        for tok in EXCEL_ERROR_TOKENS:
            if tok in text:
                hits.append(f"Spreadsheet error token '{tok}' leaked into {name}.")
                directives.append(f"Remove '{tok}' from {name} and verify underlying calculation output.")
                break
        m = PLACEHOLDER_RE.search(text)
        if m:
            hits.append(f"Unresolved placeholder '{m.group(0)}' in {name}.")
            directives.append(f"Replace unresolved placeholder '{m.group(0)}' in {name} with verified engineering content.")
    return hits, directives


def collect_prose_corpus(artifacts: dict[str, bytes], final_message: str = "") -> str:
    parts: list[str] = []
    for _, data in iter_by_ext(artifacts, ".md", ".txt", ".rst"):
        parts.append(data.decode("utf-8", "replace"))
    if final_message:
        parts.append(final_message)
    return "\n\n".join(parts)


def parse_structured_tables(artifacts: dict[str, bytes]) -> list[tuple[str, list[dict[str, Any]]]]:
    """Parse generic row tables from JSON and CSV artifacts."""
    tables: list[tuple[str, list[dict[str, Any]]]] = []
    for name, data in iter_by_ext(artifacts, ".json"):
        try:
            obj = json.loads(data.decode("utf-8", "replace"))
        except Exception:
            continue
        if isinstance(obj, list) and all(isinstance(r, dict) for r in obj):
            tables.append((name, obj))
        elif isinstance(obj, dict):
            for k, v in obj.items():
                if isinstance(v, list) and v and all(isinstance(r, dict) for r in v):
                    tables.append((f"{name}:{k}", v))
    for name, data in iter_by_ext(artifacts, ".csv"):
        try:
            reader = csv.DictReader(io.StringIO(data.decode("utf-8", "replace")))
            rows = [dict(r) for r in reader if any(str(v or "").strip() for v in r.values())]
            if rows:
                tables.append((name, rows))
        except Exception:
            continue
    return tables


def to_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace(",", "")
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def make_result(
    spec: dict[str, Any],
    checks: list[dict[str, Any]],
    blocking_errors: list[str],
    repair_directives: list[str],
) -> dict[str, Any]:
    total = len(checks)
    passed_count = sum(1 for c in checks if c.get("passed"))
    score = round(passed_count / total, 4) if total else 0.0
    passed = (len(blocking_errors) == 0) and (total > 0)
    dedup_dirs: list[str] = []
    for d in repair_directives:
        text = str(d).strip()
        if text and text not in dedup_dirs:
            dedup_dirs.append(text)
    return {
        "matched": True,
        "task_id": str(spec.get("id") or ""),
        "domain": str(spec.get("domain") or ""),
        "grading": str(spec.get("grading") or ""),
        "passed": passed,
        "score_estimate": score,
        "checks": checks,
        "blocking_errors": blocking_errors,
        "repair_directives": dedup_dirs,
        "governing_standards": list(spec.get("governing_standards") or ()),
    }


def is_finite_num(value: Any) -> bool:
    f = to_float(value)
    return f is not None and math.isfinite(f)


_SPEC_TEXT_EXTS = frozenset({".md", ".txt", ".json", ".yaml", ".yml", ".csv"})
_SPEC_ARCHIVE_DIRS = frozenset({"90_archive", "archive", "superseded", "old"})


def _extract_pdf_text_bounded(pdf_path: Path, max_chars: int = 12_000, timeout_s: float = 5.0) -> str:
    """Extract plain text from a PDF via pdftotext (shell=False), pypdf, or fitz. Never raises."""
    try:
        proc = subprocess.run(
            ["pdftotext", "-layout", str(pdf_path), "-"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout[:max_chars]
    except Exception:
        pass
    try:
        import pypdf  # type: ignore[import-not-found]

        reader = pypdf.PdfReader(str(pdf_path))
        chunks: list[str] = []
        used = 0
        for page in reader.pages[:20]:
            txt = page.extract_text() or ""
            if txt:
                chunks.append(txt)
                used += len(txt)
                if used >= max_chars:
                    break
        if chunks:
            return "\n".join(chunks)[:max_chars]
    except Exception:
        pass
    try:
        import fitz  # type: ignore[import-not-found]

        doc = fitz.open(str(pdf_path))
        chunks = []
        used = 0
        for page in list(doc)[:20]:
            txt = page.get_text("text") or ""
            if txt:
                chunks.append(txt)
                used += len(txt)
                if used >= max_chars:
                    break
        doc.close()
        if chunks:
            return "\n".join(chunks)[:max_chars]
    except Exception:
        pass
    return ""


def _extract_xlsx_text_bounded(xlsx_path: Path, max_chars: int = 10_000, max_rows: int = 80) -> str:
    """Extract bounded plain text from an input XLSX workbook. Never raises."""
    try:
        data = xlsx_path.read_bytes()
        sheets, _ = extract_xlsx_sheets(data, xlsx_path.name)
    except Exception:
        return ""
    lines: list[str] = []
    used = 0
    for sname, rows in sheets.items():
        lines.append(f"[SHEET: {sname}]")
        for row in rows[:max_rows]:
            vals = [str(v).strip() for v in row if v is not None and str(v).strip()]
            if not vals:
                continue
            line = " | ".join(vals)
            lines.append(line)
            used += len(line) + 1
            if used >= max_chars:
                return "\n".join(lines)[:max_chars]
    return "\n".join(lines)[:max_chars]


def collect_workspace_spec_text(
    workspace: Path | str,
    exclude_paths: Iterable[Path | str] | None = None,
    max_files: int = 16,
    max_total_chars: int = 80_000,
) -> str:
    """Collect bounded domain-general specification text from workspace input files.

    Scans `.md`, `.txt`, `.json`, `.yaml`, `.yml`, `.csv`, `.pdf` (via `pdftotext`
    with `shell=False` and 5s timeout, fallback to `pypdf`/`fitz`), and `.xlsx`.
    Skips VCS/cache directories, archived/superseded subdirectories, `output/`,
    and any paths explicitly listed in `exclude_paths`.
    """
    root = Path(workspace)
    if not root.is_dir():
        return ""

    excl_resolved: set[Path] = set()
    for ep in exclude_paths or ():
        try:
            excl_resolved.add(Path(ep).resolve())
        except OSError:
            continue

    candidates: list[tuple[int, Path]] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        try:
            rel_parts = p.relative_to(root).parts
        except ValueError:
            continue
        lower_parts = {part.lower() for part in rel_parts}
        if lower_parts & _SKIP_DIRS or lower_parts & _SPEC_ARCHIVE_DIRS:
            continue
        if "output" in lower_parts or "tests" in lower_parts or "library" in lower_parts:
            continue
        if excl_resolved:
            try:
                rp = p.resolve()
                if rp in excl_resolved or any(er in rp.parents for er in excl_resolved):
                    continue
            except OSError:
                continue
        suf = p.suffix.lower()
        if suf not in _SPEC_TEXT_EXTS and suf not in (".pdf", ".xlsx"):
            continue
        if p.stat().st_size > 5_000_000:
            continue
        # Prioritize top-level instruction/task/spec markdown, then PDFs/XLSX/other specs
        fname_low = p.name.lower()
        if fname_low in ("instruction.md", "task.md", "requirements.md", "spec.md", "basis.md", "readme.md"):
            prio = 0
        elif suf == ".pdf":
            prio = 1
        elif suf == ".xlsx":
            prio = 2
        else:
            prio = 3
        candidates.append((prio, p))

    candidates.sort(key=lambda item: (item[0], item[1].as_posix()))

    parts: list[str] = []
    total_chars = 0
    files_read = 0
    per_file_cap = min(15_000, max(2_000, max_total_chars // 4))
    for _, path in candidates:
        if files_read >= max_files or total_chars >= max_total_chars:
            break
        remaining = max_total_chars - total_chars
        cap = min(per_file_cap, remaining)
        suf = path.suffix.lower()
        if suf == ".pdf":
            txt = _extract_pdf_text_bounded(path, max_chars=cap, timeout_s=5.0)
        elif suf == ".xlsx":
            txt = _extract_xlsx_text_bounded(path, max_chars=cap)
        else:
            try:
                txt = path.read_text(encoding="utf-8", errors="replace")[:cap]
            except OSError:
                continue
        if txt and txt.strip():
            parts.append(txt)
            total_chars += len(txt)
            files_read += 1

    return "\n\n".join(parts)[:max_total_chars]
