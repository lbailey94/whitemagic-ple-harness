"""Typed Code Mode sandbox and engineering file inspectors."""

from __future__ import annotations

import csv
import hashlib
import importlib
import json
import os
import re
import subprocess
import sys
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from harness.exec_recovery import diagnose_exec_error


@dataclass(frozen=True)
class CodeRunResult:
    """Result of executing Python code inside the bounded CodeSandbox."""

    ok: bool
    exit_code: int
    stdout: str
    stderr: str
    truncated: bool
    spill_path: str | None
    duration_ms: float
    timed_out: bool
    code_sha256: str
    stdout_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _cap_text_bytes(text: str, max_bytes: int, spill_marker: str = "") -> tuple[str, bool]:
    encoded = text.encode("utf-8", errors="replace")
    if len(encoded) <= max_bytes:
        return text, False
    marker_bytes = spill_marker.encode("utf-8", errors="replace")
    budget = max(0, max_bytes - len(marker_bytes))
    clipped = encoded[:budget].decode("utf-8", errors="ignore") + spill_marker
    return clipped, True


_UNIT_TOKEN_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:kN\*m|kip\*ft|MPa|GPa|kPa|Pa|psi|ksi|kN|MN|kip|mm|cm|m|in|ft|kW|W|V|A|Ohm)\b"
)


class CodeSandbox:
    """Subprocess Python execution sandbox with timeout, byte cap, and file inspectors."""

    def __init__(
        self,
        workdir: Path,
        timeout_seconds: float = 15.0,
        inline_max_bytes: int = 8192,
        spill_dir: Path | None = None,
    ) -> None:
        self.workdir = Path(workdir).resolve()
        self.timeout_seconds = timeout_seconds
        self.inline_max_bytes = inline_max_bytes
        self.spill_dir = Path(spill_dir).resolve() if spill_dir else (self.workdir / ".code_spills")

    def run_python(
        self,
        code: str,
        env_overrides: dict[str, str] | None = None,
        installed_packages: dict[str, str] | None = None,
        missing_packages: list[str] | None = None,
    ) -> CodeRunResult:
        """Execute Python snippet in isolated subprocess with strict timeout and <=8KB inline output."""
        code_sha = hashlib.sha256(code.encode("utf-8")).hexdigest()
        safe_env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "LC_ALL": "C.UTF-8",
            "LANG": "C.UTF-8",
        }
        if "VIRTUAL_ENV" in os.environ:
            safe_env["VIRTUAL_ENV"] = os.environ["VIRTUAL_ENV"]
        if env_overrides:
            safe_env.update(env_overrides)

        self.workdir.mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()
        timed_out = False
        try:
            proc = subprocess.run(
                [sys.executable, "-c", code],
                cwd=str(self.workdir),
                env=safe_env,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
                check=False,
            )
            exit_code = proc.returncode
            raw_out = proc.stdout or ""
            raw_err = proc.stderr or ""
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            exit_code = -1
            raw_out = (exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or ""))
            raw_err = (exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or ""))
            raw_err = f"{raw_err}\n[TIMEOUT after {self.timeout_seconds:.2f}s]".strip()

        duration_ms = round((time.monotonic() - t0) * 1000.0, 3)
        stdout_sha = hashlib.sha256(raw_out.encode("utf-8")).hexdigest()

        out_bytes = len(raw_out.encode("utf-8", errors="replace"))
        err_bytes = len(raw_err.encode("utf-8", errors="replace"))
        spill_path: str | None = None
        truncated = False

        if out_bytes > self.inline_max_bytes or err_bytes > self.inline_max_bytes:
            truncated = True
            self.spill_dir.mkdir(parents=True, exist_ok=True)
            sp_file = self.spill_dir / f"spill_{code_sha[:12]}_{stdout_sha[:8]}.log"
            sp_file.write_text(
                f"=== STDOUT ({out_bytes} bytes) ===\n{raw_out}\n\n=== STDERR ({err_bytes} bytes) ===\n{raw_err}\n",
                encoding="utf-8",
            )
            spill_path = str(sp_file)
            marker_out = f"\n...[SPILLED {out_bytes}B -> {sp_file.name}]"
            marker_err = f"\n...[SPILLED {err_bytes}B -> {sp_file.name}]"
            inline_out, _ = _cap_text_bytes(raw_out, self.inline_max_bytes, marker_out)
            inline_err, _ = _cap_text_bytes(raw_err, self.inline_max_bytes, marker_err)
        else:
            inline_out = raw_out
            inline_err = raw_err

        if not timed_out and exit_code != 0:
            hint = diagnose_exec_error(
                code,
                raw_err or inline_err,
                exit_code=exit_code,
                installed_packages=installed_packages,
                missing_packages=missing_packages,
            )
            if hint:
                hint_bytes = len(hint.encode("utf-8", errors="replace")) + 1
                base_budget = max(0, self.inline_max_bytes - hint_bytes)
                clipped_err, _ = _cap_text_bytes(inline_err, base_budget)
                inline_err = f"{clipped_err.rstrip()}\n{hint}" if clipped_err else hint

        return CodeRunResult(
            ok=(not timed_out and exit_code == 0),
            exit_code=exit_code,
            stdout=inline_out,
            stderr=inline_err,
            truncated=truncated,
            spill_path=spill_path,
            duration_ms=duration_ms,
            timed_out=timed_out,
            code_sha256=code_sha,
            stdout_sha256=stdout_sha,
        )

    def inspect_file(self, path: Path) -> dict[str, Any]:
        """Inspect an engineering input file (CSV/JSON/text/DXF/PDF/XLSX) safely."""
        p = Path(path)
        if not p.exists():
            return {"path": str(p), "exists": False, "error": "file not found"}

        ext = p.suffix.lower()
        size_bytes = p.stat().st_size
        base: dict[str, Any] = {"path": p.name, "ext": ext, "size_bytes": size_bytes, "exists": True}

        if ext in (".csv", ".tsv"):
            return {**base, **self._inspect_csv(p, delimiter="\t" if ext == ".tsv" else ",")}
        if ext == ".json":
            return {**base, **self._inspect_json(p)}
        if ext == ".dxf":
            return {**base, **self._inspect_dxf(p)}
        if ext == ".pdf":
            return {**base, **self._inspect_pdf(p)}
        if ext in (".xlsx", ".xlsm"):
            return {**base, **self._inspect_xlsx(p)}
        return {**base, **self._inspect_text(p)}

    def _inspect_csv(self, path: Path, delimiter: str = ",") -> dict[str, Any]:
        with path.open("r", encoding="utf-8", errors="replace", newline="") as f:
            reader = csv.reader(f, delimiter=delimiter)
            rows = list(reader)
        headers = rows[0] if rows else []
        data_rows = rows[1:] if len(rows) > 1 else []
        numeric_stats: dict[str, dict[str, float]] = {}
        for col_idx, col_name in enumerate(headers):
            vals: list[float] = []
            for row in data_rows:
                if col_idx < len(row):
                    try:
                        vals.append(float(row[col_idx]))
                    except ValueError:
                        pass
            if vals:
                numeric_stats[col_name] = {"min": min(vals), "max": max(vals), "count": float(len(vals))}
        return {
            "kind": "csv",
            "headers": headers,
            "row_count": len(data_rows),
            "sample_rows": data_rows[:5],
            "numeric_stats": numeric_stats,
        }

    def _inspect_json(self, path: Path) -> dict[str, Any]:
        raw = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        if isinstance(raw, dict):
            return {"kind": "json", "top_type": "dict", "keys": list(raw.keys())[:30]}
        if isinstance(raw, list):
            return {"kind": "json", "top_type": "list", "length": len(raw), "sample": raw[:3]}
        return {"kind": "json", "top_type": type(raw).__name__, "value": str(raw)[:200]}

    def _inspect_text(self, path: Path) -> dict[str, Any]:
        text = path.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        unit_hits = list(dict.fromkeys(_UNIT_TOKEN_RE.findall(text)))[:20]
        return {
            "kind": "text",
            "line_count": len(lines),
            "head_lines": lines[:12],
            "detected_unit_values": unit_hits,
        }

    def _inspect_dxf(self, path: Path) -> dict[str, Any]:
        try:
            import ezdxf  # type: ignore[import-not-found]

            doc = ezdxf.readfile(str(path))
            msp = doc.modelspace()
            counts: dict[str, int] = {}
            for ent in msp:
                etype = ent.dxftype()
                counts[etype] = counts.get(etype, 0) + 1
            return {
                "kind": "dxf",
                "parser": "ezdxf",
                "layers": [layer.dxf.name for layer in doc.layers],
                "entity_counts": counts,
            }
        except ImportError:
            # Lightweight ASCII DXF fallback without external deps
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            entity_counts: dict[str, int] = {}
            for idx, line in enumerate(lines[:-1]):
                if line.strip() == "0":
                    tag = lines[idx + 1].strip()
                    if tag in {"LINE", "CIRCLE", "ARC", "LWPOLYLINE", "POLYLINE", "TEXT", "MTEXT", "INSERT"}:
                        entity_counts[tag] = entity_counts.get(tag, 0) + 1
            return {
                "kind": "dxf",
                "parser": "stdlib_ascii_fallback",
                "optional_extra": "ezdxf",
                "entity_counts": entity_counts,
            }

    def _inspect_pdf(self, path: Path) -> dict[str, Any]:
        try:
            import pypdf  # type: ignore[import-not-found]

            reader = pypdf.PdfReader(str(path))
            preview = (reader.pages[0].extract_text() or "")[:400] if reader.pages else ""
            return {"kind": "pdf", "parser": "pypdf", "pages": len(reader.pages), "preview": preview}
        except ImportError:
            pass
        for mod_name in ("pymupdf", "fitz"):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    mod = importlib.import_module(mod_name)
                doc = mod.open(str(path))
                try:
                    pages = len(doc)
                    preview = (doc[0].get_text() or "")[:400] if pages else ""
                finally:
                    doc.close()
                return {"kind": "pdf", "parser": "pymupdf", "pages": pages, "preview": preview}
            except Exception:
                continue
        return {"kind": "pdf", "available": False, "optional_extra": "pymupdf/pypdf"}

    def _inspect_xlsx(self, path: Path) -> dict[str, Any]:
        try:
            import openpyxl  # type: ignore[import-not-found]

            wb = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
            sheets = {name: {"max_row": wb[name].max_row, "max_col": wb[name].max_column} for name in wb.sheetnames}
            wb.close()
            return {"kind": "xlsx", "parser": "openpyxl", "sheets": sheets}
        except ImportError:
            return {"kind": "xlsx", "available": False, "optional_extra": "openpyxl"}

    def inspect_workspace(self, root: Path | None = None, max_files: int = 100) -> list[dict[str, Any]]:
        target = Path(root).resolve() if root else self.workdir
        if not target.exists():
            return []
        results: list[dict[str, Any]] = []
        for path in sorted(target.rglob("*")):
            if path.is_file() and ".code_spills" not in path.parts:
                results.append(self.inspect_file(path))
                if len(results) >= max_files:
                    break
        return results
