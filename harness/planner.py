"""General-purpose multi-file workspace indexer and DAG planner for PLE tasks."""

from __future__ import annotations

import base64
import csv
import email
import email.parser
import email.policy
import hashlib
import importlib
import json
import re
import warnings
import xml.etree.ElementTree as ET
import zipfile
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from harness.context_waterfall import CrystalWaterfall, Span

_UNIT_TOKEN_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:kN\*m|kip\*ft|MPa|GPa|kPa|Pa|psi|ksi|kN|MN|kip|mm|cm|m|in|ft|kW|W|MW|V|kV|A|kA|Ohm)\b"
)
_CLAUSE_RE = re.compile(
    r"\b(?:ASCE[- ]?7|AISC[- ]?360|ACI[- ]?318|NEC[- ]?(?:Ch\.?\s*\d+|\d{3}(?:\.\d+)?)|NFPA[- ]?\d+|ASHRAE[- ]?\d+(?:\.\d+)?|IBC[- ]?\d+|ASME[- ]?[A-Z0-9-]+|ASTM[- ]?[A-Z]\d+|IEEE[- ]?\d+)\b"
)

_SKIP_DIRS = {".git", ".code_spills", "__pycache__", ".pytest_cache", ".venv", "venv", "node_modules"}


@dataclass(frozen=True)
class FileIndexEntry:
    """Normalized metadata and extracted summary for a single workspace file."""

    rel_path: str
    ext: str
    size_bytes: int
    sha256: str
    kind: str
    parser_used: str
    summary: str
    unit_hits: tuple[str, ...] = ()
    clause_hits: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["unit_hits"] = list(self.unit_hits)
        d["clause_hits"] = list(self.clause_hits)
        return d


@dataclass
class WorkspaceIndex:
    """Structured inventory of a multi-file engineering workspace."""

    root: str
    total_files: int
    total_bytes: int
    by_ext: dict[str, int]
    entries: list[FileIndexEntry]
    warnings: list[str] = field(default_factory=list)
    truncated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "root": self.root,
            "total_files": self.total_files,
            "total_bytes": self.total_bytes,
            "by_ext": dict(self.by_ext),
            "entries": [e.to_dict() for e in self.entries],
            "warnings": list(self.warnings),
            "truncated": self.truncated,
        }

    def compact_manifest(self, max_chars: int = 12_000) -> str:
        """Render a bounded, high-signal manifest suitable for context injection."""
        lines = [
            f"Workspace: {self.total_files} file(s), {self.total_bytes} bytes, "
            f"types={json.dumps(self.by_ext, sort_keys=True)}"
        ]
        if self.warnings:
            lines.append("Warnings: " + "; ".join(self.warnings[:5]))
        for entry in self.entries:
            clauses = f" clauses={','.join(entry.clause_hits[:4])}" if entry.clause_hits else ""
            units = f" units={','.join(entry.unit_hits[:4])}" if entry.unit_hits else ""
            lines.append(
                f"- {entry.rel_path} ({entry.kind}, {entry.size_bytes}B, {entry.parser_used}): "
                f"{entry.summary}{clauses}{units}"
            )
        manifest = "\n".join(lines)
        if len(manifest) <= max_chars:
            return manifest
        return manifest[: max_chars - 64] + f"\n[... manifest truncated at {max_chars} chars ...]"

    def to_waterfall_spans(self, waterfall: CrystalWaterfall, turn: int = 0, chunk_size: int = 20) -> list[Span]:
        """Emit workspace index chunks as CrystalWaterfall spans so NOOA folding can compact them."""
        spans: list[Span] = []
        if not self.entries:
            spans.append(waterfall.add_span("index", f"Empty workspace ({self.root})", turn=turn))
            return spans
        for i in range(0, len(self.entries), chunk_size):
            batch = self.entries[i : i + chunk_size]
            body = "\n".join(
                f"{e.rel_path} [{e.kind}|{e.size_bytes}B]: {e.summary}"
                + (f" clauses={','.join(e.clause_hits[:3])}" if e.clause_hits else "")
                for e in batch
            )
            spans.append(waterfall.add_span("index", body, turn=turn))
        return spans


def _extract_hits(text: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    units = tuple(dict.fromkeys(_UNIT_TOKEN_RE.findall(text)))[:16]
    clauses = tuple(dict.fromkeys(_CLAUSE_RE.findall(text)))[:12]
    return units, clauses


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(65536):
            h.update(chunk)
    return h.hexdigest()


class WorkspaceIndexer:
    """Indexes heterogeneous engineering directories (PDF/EML/CSV/XLSX/DXF/JSON/YAML/TXT)."""

    def index_directory(self, root: Path, max_files: int = 500) -> WorkspaceIndex:
        target = Path(root).resolve()
        if not target.exists():
            return WorkspaceIndex(
                root=str(target),
                total_files=0,
                total_bytes=0,
                by_ext={},
                entries=[],
                warnings=[f"Workspace path does not exist: {target}"],
            )

        entries: list[FileIndexEntry] = []
        by_ext: dict[str, int] = {}
        warnings: list[str] = []
        total_bytes = 0
        truncated = False

        all_files = [
            p for p in sorted(target.rglob("*"))
            if p.is_file() and not (set(p.relative_to(target).parts) & _SKIP_DIRS)
        ]

        for p in all_files:
            if len(entries) >= max_files:
                truncated = True
                warnings.append(f"Indexed first {max_files} of {len(all_files)} files.")
                break
            entry = self.index_file(p, base_dir=target)
            entries.append(entry)
            ext_key = entry.ext or "<none>"
            by_ext[ext_key] = by_ext.get(ext_key, 0) + 1
            total_bytes += entry.size_bytes

        return WorkspaceIndex(
            root=target.name or ".",
            total_files=len(all_files),
            total_bytes=total_bytes,
            by_ext=by_ext,
            entries=entries,
            warnings=warnings,
            truncated=truncated,
        )

    def index_file(self, path: Path, base_dir: Path | None = None) -> FileIndexEntry:
        p = Path(path)
        rel = p.relative_to(base_dir).as_posix() if base_dir is not None else p.name
        ext = p.suffix.lower()
        size_bytes = p.stat().st_size
        digest = _sha256_file(p)

        if ext == ".pdf":
            return self._index_pdf(p, rel, ext, size_bytes, digest)
        if ext == ".eml":
            return self._index_eml(p, rel, ext, size_bytes, digest)
        if ext in (".csv", ".tsv"):
            return self._index_csv(p, rel, ext, size_bytes, digest, delimiter="\t" if ext == ".tsv" else ",")
        if ext in (".xlsx", ".xlsm"):
            return self._index_xlsx(p, rel, ext, size_bytes, digest)
        if ext == ".dxf":
            return self._index_dxf(p, rel, ext, size_bytes, digest)
        if ext == ".json":
            return self._index_json(p, rel, ext, size_bytes, digest)
        if ext in (".yaml", ".yml"):
            return self._index_yaml(p, rel, ext, size_bytes, digest)
        if ext in (".docx", ".pptx", ".zip"):
            return self._index_zip_office(p, rel, ext, size_bytes, digest)
        return self._index_text_or_binary(p, rel, ext, size_bytes, digest)

    def _index_pdf(self, p: Path, rel: str, ext: str, size_bytes: int, digest: str) -> FileIndexEntry:
        try:
            import pypdf  # type: ignore[import-not-found]

            reader = pypdf.PdfReader(str(p))
            pages = len(reader.pages)
            sample = "\n".join((page.extract_text() or "")[:600] for page in reader.pages[:3])
            units, clauses = _extract_hits(sample)
            preview = " ".join(sample.split())[:180]
            return FileIndexEntry(
                rel_path=rel,
                ext=ext,
                size_bytes=size_bytes,
                sha256=digest,
                kind="pdf",
                parser_used="pypdf",
                summary=f"{pages} page(s); {preview or '(no extractable text)'}",
                unit_hits=units,
                clause_hits=clauses,
                metadata={"pages": pages},
            )
        except Exception:
            pass

        for mod_name in ("pymupdf", "fitz"):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    mod = importlib.import_module(mod_name)
                doc = mod.open(str(p))
                try:
                    pages = len(doc)
                    sample = "\n".join((doc[i].get_text() or "")[:600] for i in range(min(3, pages)))
                finally:
                    doc.close()
                units, clauses = _extract_hits(sample)
                preview = " ".join(sample.split())[:180]
                return FileIndexEntry(
                    rel_path=rel,
                    ext=ext,
                    size_bytes=size_bytes,
                    sha256=digest,
                    kind="pdf",
                    parser_used="pymupdf",
                    summary=f"{pages} page(s); {preview or '(no extractable text)'}",
                    unit_hits=units,
                    clause_hits=clauses,
                    metadata={"pages": pages},
                )
            except Exception:
                continue

        raw = p.read_bytes()[:262144]
        text_ascii = raw.decode("latin-1", errors="ignore")
        page_est = len(re.findall(r"/Type\s*/Page\b", text_ascii))
        title_m = re.search(r"/Title\s*\(([^)]{1,120})\)", text_ascii)
        title = title_m.group(1) if title_m else ""
        units, clauses = _extract_hits(text_ascii)
        summary = f"PDF (~{page_est or '?'} pages)"
        if title:
            summary += f" title={title!r}"
        summary += " [optional: pymupdf/pypdf]"
        return FileIndexEntry(
            rel_path=rel,
            ext=ext,
            size_bytes=size_bytes,
            sha256=digest,
            kind="pdf",
            parser_used="stdlib_pdf_fallback",
            summary=summary,
            unit_hits=units,
            clause_hits=clauses,
            metadata={"estimated_pages": page_est, "optional_extra": "pymupdf/pypdf"},
        )

    def _index_eml(self, p: Path, rel: str, ext: str, size_bytes: int, digest: str) -> FileIndexEntry:
        raw = p.read_bytes()
        msg = email.parser.BytesParser(policy=email.policy.default).parsebytes(raw)
        subject = str(msg.get("Subject") or "").strip()
        sender = str(msg.get("From") or "").strip()
        date = str(msg.get("Date") or "").strip()
        attachments: list[str] = []
        body_parts: list[str] = []
        if msg.is_multipart():
            for part in msg.walk():
                fname = part.get_filename()
                if fname:
                    attachments.append(fname)
                elif part.get_content_type() == "text/plain":
                    try:
                        body_parts.append(part.get_content())
                    except Exception:
                        payload = part.get_payload(decode=True) or b""
                        body_parts.append(payload.decode("utf-8", errors="replace"))
        else:
            try:
                body_parts.append(str(msg.get_content()))
            except Exception:
                payload = msg.get_payload(decode=True) or b""
                body_parts.append(payload.decode("utf-8", errors="replace"))
        body_text = "\n".join(body_parts)
        units, clauses = _extract_hits(f"{subject}\n{body_text[:8000]}")
        preview = " ".join(body_text.split())[:140]
        att_note = f" attachments={attachments}" if attachments else ""
        return FileIndexEntry(
            rel_path=rel,
            ext=ext,
            size_bytes=size_bytes,
            sha256=digest,
            kind="eml",
            parser_used="stdlib_email",
            summary=f"Subject={subject!r} From={sender!r}{att_note} | {preview}",
            unit_hits=units,
            clause_hits=clauses,
            metadata={"subject": subject, "from": sender, "date": date, "attachments": attachments},
        )

    def _index_csv(
        self, p: Path, rel: str, ext: str, size_bytes: int, digest: str, delimiter: str
    ) -> FileIndexEntry:
        with p.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            rows = list(csv.reader(fh, delimiter=delimiter))
        headers = rows[0] if rows else []
        data_rows = rows[1:] if len(rows) > 1 else []
        sample_text = "\n".join(",".join(r) for r in rows[:25])
        units, clauses = _extract_hits(sample_text)
        return FileIndexEntry(
            rel_path=rel,
            ext=ext,
            size_bytes=size_bytes,
            sha256=digest,
            kind="csv",
            parser_used="stdlib_csv",
            summary=f"{len(data_rows)} row(s), cols={headers[:8]}",
            unit_hits=units,
            clause_hits=clauses,
            metadata={"headers": headers, "row_count": len(data_rows)},
        )

    def _index_xlsx(self, p: Path, rel: str, ext: str, size_bytes: int, digest: str) -> FileIndexEntry:
        try:
            import openpyxl  # type: ignore[import-not-found]

            wb = openpyxl.load_workbook(str(p), read_only=True, data_only=True)
            sheets: dict[str, dict[str, Any]] = {}
            preview_bits: list[str] = []
            for name in wb.sheetnames:
                ws = wb[name]
                sheets[name] = {"max_row": ws.max_row, "max_col": ws.max_column}
                for row in ws.iter_rows(min_row=1, max_row=3, max_col=8, values_only=True):
                    vals = [str(v) for v in row if v is not None]
                    if vals:
                        preview_bits.append(" ".join(vals))
            wb.close()
            units, clauses = _extract_hits("\n".join(preview_bits))
            return FileIndexEntry(
                rel_path=rel,
                ext=ext,
                size_bytes=size_bytes,
                sha256=digest,
                kind="xlsx",
                parser_used="openpyxl",
                summary=f"sheets={list(sheets.keys())}",
                unit_hits=units,
                clause_hits=clauses,
                metadata={"sheets": sheets},
            )
        except Exception:
            sheet_names: list[str] = []
            try:
                with zipfile.ZipFile(p, "r") as zf:
                    if "xl/workbook.xml" in zf.namelist():
                        root_xml = ET.fromstring(zf.read("xl/workbook.xml"))
                        for elem in root_xml.iter():
                            if elem.tag.endswith("sheet") and "name" in elem.attrib:
                                sheet_names.append(elem.attrib["name"])
            except Exception:
                pass
            return FileIndexEntry(
                rel_path=rel,
                ext=ext,
                size_bytes=size_bytes,
                sha256=digest,
                kind="xlsx",
                parser_used="stdlib_zip_xml_fallback",
                summary=f"sheets={sheet_names or ['unknown']} [optional: openpyxl]",
                metadata={"sheets": sheet_names, "optional_extra": "openpyxl"},
            )

    def _index_dxf(self, p: Path, rel: str, ext: str, size_bytes: int, digest: str) -> FileIndexEntry:
        try:
            import ezdxf  # type: ignore[import-not-found]

            doc = ezdxf.readfile(str(p))
            counts: dict[str, int] = {}
            for ent in doc.modelspace():
                t = ent.dxftype()
                counts[t] = counts.get(t, 0) + 1
            layers = [layer.dxf.name for layer in doc.layers]
            return FileIndexEntry(
                rel_path=rel,
                ext=ext,
                size_bytes=size_bytes,
                sha256=digest,
                kind="dxf",
                parser_used="ezdxf",
                summary=f"layers={len(layers)}, entities={counts}",
                metadata={"layers": layers[:30], "entity_counts": counts},
            )
        except Exception:
            lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
            counts: dict[str, int] = {}
            for idx, line in enumerate(lines[:-1]):
                if line.strip() == "0":
                    tag = lines[idx + 1].strip()
                    if tag in {"LINE", "CIRCLE", "ARC", "LWPOLYLINE", "POLYLINE", "TEXT", "MTEXT", "INSERT"}:
                        counts[tag] = counts.get(tag, 0) + 1
            return FileIndexEntry(
                rel_path=rel,
                ext=ext,
                size_bytes=size_bytes,
                sha256=digest,
                kind="dxf",
                parser_used="stdlib_ascii_fallback",
                summary=f"entities={counts} [optional: ezdxf]",
                metadata={"entity_counts": counts, "optional_extra": "ezdxf"},
            )

    def _index_json(self, p: Path, rel: str, ext: str, size_bytes: int, digest: str) -> FileIndexEntry:
        text = p.read_text(encoding="utf-8", errors="replace")
        units, clauses = _extract_hits(text[:16000])
        try:
            data = json.loads(text)
            if isinstance(data, dict):
                summary = f"dict keys={list(data.keys())[:10]}"
                meta: dict[str, Any] = {"top_type": "dict", "keys": list(data.keys())[:30]}
            elif isinstance(data, list):
                summary = f"list len={len(data)}"
                meta = {"top_type": "list", "length": len(data)}
            else:
                summary = f"{type(data).__name__}: {str(data)[:120]}"
                meta = {"top_type": type(data).__name__}
        except ValueError as exc:
            summary = f"invalid JSON ({exc})"
            meta = {"parse_error": str(exc)}
        return FileIndexEntry(
            rel_path=rel,
            ext=ext,
            size_bytes=size_bytes,
            sha256=digest,
            kind="json",
            parser_used="stdlib_json",
            summary=summary,
            unit_hits=units,
            clause_hits=clauses,
            metadata=meta,
        )

    def _index_yaml(self, p: Path, rel: str, ext: str, size_bytes: int, digest: str) -> FileIndexEntry:
        text = p.read_text(encoding="utf-8", errors="replace")
        units, clauses = _extract_hits(text[:16000])
        try:
            import yaml  # type: ignore[import-not-found]

            data = yaml.safe_load(text)
            if isinstance(data, dict):
                summary = f"YAML mapping keys={list(data.keys())[:10]}"
                meta: dict[str, Any] = {"top_type": "dict", "keys": list(data.keys())[:30]}
            elif isinstance(data, list):
                summary = f"YAML sequence len={len(data)}"
                meta = {"top_type": "list", "length": len(data)}
            else:
                summary = f"YAML {type(data).__name__}"
                meta = {"top_type": type(data).__name__}
            parser = "pyyaml"
        except Exception:
            keys = [
                ln.split(":", 1)[0].strip()
                for ln in text.splitlines()
                if ln and not ln.lstrip().startswith("#") and ":" in ln and not ln[0].isspace()
            ]
            summary = f"YAML top keys={keys[:10]} [optional: pyyaml]"
            meta = {"keys": keys[:30], "optional_extra": "pyyaml"}
            parser = "stdlib_yaml_fallback"
        return FileIndexEntry(
            rel_path=rel,
            ext=ext,
            size_bytes=size_bytes,
            sha256=digest,
            kind="yaml",
            parser_used=parser,
            summary=summary,
            unit_hits=units,
            clause_hits=clauses,
            metadata=meta,
        )

    def _index_zip_office(self, p: Path, rel: str, ext: str, size_bytes: int, digest: str) -> FileIndexEntry:
        kind = ext.lstrip(".")
        try:
            with zipfile.ZipFile(p, "r") as zf:
                names = zf.namelist()
            return FileIndexEntry(
                rel_path=rel,
                ext=ext,
                size_bytes=size_bytes,
                sha256=digest,
                kind=kind,
                parser_used="stdlib_zipfile",
                summary=f"archive with {len(names)} entries: {names[:6]}",
                metadata={"entries": names[:30]},
            )
        except Exception:
            return FileIndexEntry(
                rel_path=rel,
                ext=ext,
                size_bytes=size_bytes,
                sha256=digest,
                kind=kind,
                parser_used="binary_stat",
                summary=f"binary {kind} file ({size_bytes} bytes)",
            )

    def _index_text_or_binary(
        self, p: Path, rel: str, ext: str, size_bytes: int, digest: str
    ) -> FileIndexEntry:
        sample_bytes = p.read_bytes()[:65536]
        if b"\x00" in sample_bytes[:4096]:
            return FileIndexEntry(
                rel_path=rel,
                ext=ext,
                size_bytes=size_bytes,
                sha256=digest,
                kind="binary",
                parser_used="binary_stat",
                summary=f"binary file ({size_bytes} bytes)",
            )
        text = sample_bytes.decode("utf-8", errors="replace")
        lines = text.splitlines()
        units, clauses = _extract_hits(text)
        head = " | ".join(ln.strip() for ln in lines[:3] if ln.strip())[:160]
        return FileIndexEntry(
            rel_path=rel,
            ext=ext,
            size_bytes=size_bytes,
            sha256=digest,
            kind="text",
            parser_used="stdlib_text",
            summary=f"{len(lines)} lines; {head or '(empty)'}",
            unit_hits=units,
            clause_hits=clauses,
            metadata={"line_count": len(lines)},
        )


def build_remote_index_command(workdir: str = ".", max_files: int = 200) -> str:
    """Build a read-only stdlib python3 command to index a task container workspace cleanly."""
    script = "\n".join([
        "import email, email.parser, email.policy, json, pathlib, zipfile",
        f"root = pathlib.Path({workdir!r})",
        "files = [p for p in sorted(root.rglob('*')) if p.is_file() and '.git' not in p.parts]",
        "by_ext = {}",
        "entries = []",
        f"for p in files[:{int(max_files)}]:",
        "    ext = p.suffix.lower() or '<none>'",
        "    by_ext[ext] = by_ext.get(ext, 0) + 1",
        "    rel = p.relative_to(root).as_posix()",
        "    sz = p.stat().st_size",
        "    info = ''",
        "    try:",
        "        if ext == '.eml':",
        "            m = email.parser.BytesParser(policy=email.policy.default).parsebytes(p.read_bytes())",
        "            info = f\"subj={m.get('Subject', '')!r}\"",
        "        elif ext in ('.csv', '.tsv'):",
        "            lines = p.read_text(errors='replace').splitlines()[:2]",
        "            info = ' | '.join(lines)[:120]",
        "        elif ext in ('.xlsx', '.xlsm'):",
        "            with zipfile.ZipFile(p) as z:",
        "                info = f'zip_items={len(z.namelist())}'",
        "        else:",
        "            b = p.read_bytes()[:2048]",
        "            info = 'binary' if b'\\x00' in b else ' '.join(b.decode('utf-8', 'replace').splitlines()[:2])[:120]",
        "    except Exception as e:",
        "        info = str(e)[:80]",
        "    entries.append({'path': rel, 'ext': ext, 'bytes': sz, 'info': info})",
        "print(json.dumps({'total_files': len(files), 'by_ext': by_ext, 'entries': entries}))",
    ])
    b64 = base64.b64encode(script.encode("utf-8")).decode("ascii")
    return f"python3 -c 'import base64;exec(base64.b64decode(\"{b64}\").decode())'"


@dataclass
class DAGNode:
    """Single dependency-tracked step in an engineering execution DAG."""

    node_id: str
    phase: str
    description: str
    depends_on: tuple[str, ...] = ()
    status: str = "pending"
    outputs: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["depends_on"] = list(self.depends_on)
        return d


class ExecutionDAG:
    """Acyclic task graph for structured plan-verify-optimize execution."""

    def __init__(self) -> None:
        self._nodes: dict[str, DAGNode] = {}

    def add_node(self, node: DAGNode) -> None:
        if node.node_id in self._nodes:
            raise ValueError(f"Duplicate DAG node '{node.node_id}'.")
        self._nodes[node.node_id] = node

    def get_node(self, node_id: str) -> DAGNode:
        return self._nodes[node_id]

    def topological_order(self) -> list[DAGNode]:
        """Return nodes in valid topological order; raises ValueError on cycle or missing dep."""
        in_degree: dict[str, int] = {nid: 0 for nid in self._nodes}
        children: dict[str, list[str]] = {nid: [] for nid in self._nodes}
        for nid, node in self._nodes.items():
            for dep in node.depends_on:
                if dep not in self._nodes:
                    raise ValueError(f"DAG node '{nid}' depends on unknown node '{dep}'.")
                in_degree[nid] += 1
                children[dep].append(nid)

        q: deque[str] = deque(nid for nid, deg in in_degree.items() if deg == 0)
        ordered: list[DAGNode] = []
        while q:
            curr = q.popleft()
            ordered.append(self._nodes[curr])
            for child in children[curr]:
                in_degree[child] -= 1
                if in_degree[child] == 0:
                    q.append(child)
        if len(ordered) != len(self._nodes):
            raise ValueError("ExecutionDAG contains a cycle.")
        return ordered

    def ready_nodes(self) -> list[DAGNode]:
        return [
            node
            for node in self.topological_order()
            if node.status == "pending"
            and all(self._nodes[d].status == "done" for d in node.depends_on)
        ]

    def mark_done(self, node_id: str, outputs: dict[str, Any] | None = None) -> None:
        node = self._nodes[node_id]
        node.status = "done"
        if outputs:
            node.outputs.update(outputs)

    def mark_failed(self, node_id: str, error: str = "") -> None:
        node = self._nodes[node_id]
        node.status = "failed"
        if error:
            node.outputs["error"] = error

    def to_dict(self) -> dict[str, Any]:
        return {"nodes": [n.to_dict() for n in self.topological_order()]}


class EngineeringPlanner:
    """Generates a structured execution DAG aligned with s = 0.4*p + 0.6*G*O' scoring."""

    def build_plan(
        self,
        task_spec: dict[str, Any],
        workspace_index: WorkspaceIndex | None = None,
    ) -> ExecutionDAG:
        dag = ExecutionDAG()
        file_count = workspace_index.total_files if workspace_index else 0
        dag.add_node(
            DAGNode(
                node_id="index_workspace",
                phase="index",
                description=f"Index workspace files ({file_count} discovered) and locate specs/drawings/data.",
            )
        )
        dag.add_node(
            DAGNode(
                node_id="extract_invariants",
                phase="extract",
                description="Pin immutable units, code clauses, boundary conditions, and deliverable paths.",
                depends_on=("index_workspace",),
            )
        )
        dag.add_node(
            DAGNode(
                node_id="synthesize_g1_baseline",
                phase="core_calc",
                description="Compute compliant baseline design satisfying all hard constraints (G=1).",
                depends_on=("extract_invariants",),
            )
        )
        dag.add_node(
            DAGNode(
                node_id="verify_hard_gate_g1",
                phase="unit_check",
                description="Run deterministic unit/equation/schema checks and blind skeptic audit (G=1 gate).",
                depends_on=("synthesize_g1_baseline",),
            )
        )
        dag.add_node(
            DAGNode(
                node_id="checkpoint_g1",
                phase="checkpoint",
                description="Persist early-write verified G=1 deliverable snapshot before objective optimization.",
                depends_on=("verify_hard_gate_g1",),
            )
        )
        dag.add_node(
            DAGNode(
                node_id="optimize_objective",
                phase="optimize",
                description="Iteratively improve O' -> 1 while re-verifying G=1 and rolling back on regression.",
                depends_on=("checkpoint_g1",),
            )
        )
        dag.add_node(
            DAGNode(
                node_id="final_audit",
                phase="adversarial_verify",
                description="Re-read final deliverables from disk, confirm G=1, and emit Merkle SHA-256 receipt.",
                depends_on=("optimize_objective",),
            )
        )
        return dag

    def render_plan_prompt(
        self,
        dag: ExecutionDAG,
        workspace_index: WorkspaceIndex | None = None,
    ) -> str:
        lines = ["## EXECUTION PLAN (s = 0.4*p + 0.6*G*O')"]
        for idx, node in enumerate(dag.topological_order(), start=1):
            lines.append(f"{idx}. [{node.phase}] {node.node_id}: {node.description}")
        if workspace_index is not None:
            lines.append("")
            lines.append("## WORKSPACE MANIFEST")
            lines.append(workspace_index.compact_manifest())
        return "\n".join(lines)
