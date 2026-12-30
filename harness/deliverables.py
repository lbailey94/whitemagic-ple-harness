# Copyright 2026 WhiteMagic Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""General-purpose deliverable discovery, Turn-0 manifest, and disk self-checks.

All container probe commands are pure-stdlib Python one-liners with optional-library
fallbacks (`pymupdf`/`pypdf`/`pdfinfo`, `openpyxl`, `ezdxf`, `PIL`, `ifcopenshell`),
zero task-specific hardcoding, and bounded output sizes.
"""

from __future__ import annotations

from dataclasses import dataclass
import base64
import fnmatch
import json
import posixpath
import re
from typing import Any

MANIFEST_BEGIN = "__WM_MANIFEST_BEGIN__"
MANIFEST_END = "__WM_MANIFEST_END__"
CHECK_BEGIN = "__WM_CHECK_BEGIN__"
CHECK_END = "__WM_CHECK_END__"
SELF_CHECK_BEGIN = "__WM_SELF_CHECK_BEGIN__"
SELF_CHECK_END = "__WM_SELF_CHECK_END__"
PY_SMOKE_BEGIN = "__WM_PY_SMOKE_BEGIN__"
PY_SMOKE_END = "__WM_PY_SMOKE_END__"

BINARY_DOCUMENT_EXTENSIONS = frozenset({
    ".pdf",
    ".xlsx",
    ".xls",
    ".xlsm",
    ".zip",
    ".docx",
    ".pptx",
    ".ods",
    ".tar",
    ".gz",
    ".7z",
    ".rar",
    ".bin",
    ".pyc",
})

_SYSTEM_ROOT_PREFIXES = (
    "/dev",
    "/proc",
    "/sys",
    "/etc",
    "/usr",
    "/bin",
    "/sbin",
    "/lib",
    "/lib64",
    "/opt",
    "/var",
    "/boot",
    "/root",
    "/run",
)

_ABS_PATH_RE = re.compile(r"(?<![A-Za-z0-9_.:@/-])(/[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*)")
_OUTPUT_SPEC_RE = re.compile(
    r"(?<![A-Za-z0-9_.-])((?:/[A-Za-z0-9_.*-]+)*/?output/[A-Za-z0-9_.*-]+(?:/[A-Za-z0-9_.*-]+)*)"
)
_OUTPUT_DIR_RE = re.compile(
    r"(?<![A-Za-z0-9_.-])(?:/[A-Za-z0-9_.-]+)*/?output/?(?![A-Za-z0-9_.-])|\boutput\s+(?:directory|folder)\b",
    re.I,
)
_TRAILING_PUNCT = ".,;:)\"'`]}"
_PROJECT_SUBDIRS = ("output", "input", "templates", "project")
_ROUTING_KEYWORDS_RE = re.compile(
    r"\b(?:rout(?:e|ed|ing)|segment|mep|pipe|piping|duct|conduit|cable\s*tray|hvac)\b",
    re.I,
)


_OPTIONAL_CONTEXT_RE = re.compile(
    r"\b(?:optional|optionally|if\s+applicable|if\s+needed|if\s+modelled|if\s+modeled|may\s+also)\b",
    re.I,
)


@dataclass(frozen=True)
class ExpectedDeliverable:
    """Normalized expected deliverable specification extracted from task instruction."""

    raw_spec: str
    candidates: tuple[str, ...]
    is_glob: bool = False
    is_absolute: bool = False
    optional: bool = False


def _clean_token(tok: str) -> str:
    return tok.strip().rstrip(_TRAILING_PUNCT)


def _is_system_path(path: str) -> bool:
    norm = posixpath.normpath(path)
    return norm == "/" or any(norm == p or norm.startswith(p + "/") for p in _SYSTEM_ROOT_PREFIXES)


def extract_project_roots(instruction: str, workdir: str) -> list[str]:
    """Return deduplicated container roots to inspect (`workdir` + roots in instruction)."""
    norm_wd = posixpath.normpath(workdir or "/")
    wd_prefix = norm_wd.rstrip("/") + "/"
    explicit_candidates: list[str] = []

    for match in _ABS_PATH_RE.finditer(instruction or ""):
        raw = _clean_token(match.group(1))
        if not raw or raw.startswith("//") or _is_system_path(raw):
            continue
        norm = posixpath.normpath(raw)
        if _is_system_path(norm):
            continue

        # If path traverses /output/, /input/, /templates/, or /project/, root at its parent
        parts = [p for p in norm.split("/") if p]
        root_cand = norm
        for idx, part in enumerate(parts):
            if part in _PROJECT_SUBDIRS:
                root_cand = "/" + "/".join(parts[:idx]) if idx > 0 else "/"
                break
        else:
            base = posixpath.basename(norm)
            if "." in base and not base.startswith("."):
                root_cand = posixpath.dirname(norm)

        if root_cand and not _is_system_path(root_cand):
            norm_rc = posixpath.normpath(root_cand)
            if norm_rc not in explicit_candidates:
                explicit_candidates.append(norm_rc)

    has_nested_under_wd = bool(norm_wd) and any(
        rc != norm_wd and rc.startswith(wd_prefix) for rc in explicit_candidates
    )

    candidates: list[str] = []
    if norm_wd and not _is_system_path(norm_wd) and not has_nested_under_wd:
        candidates.append(norm_wd)
    for rc in explicit_candidates:
        if has_nested_under_wd and rc == norm_wd:
            continue
        if rc not in candidates:
            candidates.append(rc)

    # Drop paths nested strictly inside another surviving root
    pruned: list[str] = []
    for cand in candidates:
        if any(
            other != cand and cand.startswith(other.rstrip("/") + "/")
            for other in candidates
        ):
            continue
        pruned.append(cand)

    if not pruned and norm_wd:
        return [norm_wd]
    return pruned


def extract_expected_deliverables(
    instruction: str,
    workdir: str,
    project_roots: list[str] | None = None,
) -> tuple[list[ExpectedDeliverable], bool]:
    """Extract expected `output/` deliverable specs and whether `output/` deliverables are expected."""
    text = instruction or ""
    norm_wd = posixpath.normpath(workdir or "/")
    wd_prefix = norm_wd.rstrip("/") + "/"
    roots = project_roots if project_roots is not None else extract_project_roots(text, workdir)
    if not roots:
        roots = [norm_wd]

    # Collect deeper explicit project roots mentioned in the instruction for candidate resolution
    cand_roots: list[str] = []
    for match in _ABS_PATH_RE.finditer(text):
        raw = _clean_token(match.group(1))
        if not raw or raw.startswith("//") or _is_system_path(raw):
            continue
        norm = posixpath.normpath(raw)
        if _is_system_path(norm):
            continue
        parts = [p for p in norm.split("/") if p]
        rc = norm
        for idx, part in enumerate(parts):
            if part in _PROJECT_SUBDIRS:
                rc = "/" + "/".join(parts[:idx]) if idx > 0 else "/"
                break
        else:
            base = posixpath.basename(norm)
            if "." in base and not base.startswith("."):
                rc = posixpath.dirname(norm)
        if rc and not _is_system_path(rc) and rc not in cand_roots:
            cand_roots.append(posixpath.normpath(rc))
    for r in roots:
        if r not in cand_roots:
            cand_roots.append(r)

    if bool(norm_wd) and any(r != norm_wd and r.startswith(wd_prefix) for r in cand_roots):
        cand_roots = [r for r in cand_roots if r != norm_wd]

    def _is_shallower_ancestor_cand(cand_path: str, ref_cands: list[str]) -> bool:
        if "/output/" not in cand_path:
            return False
        cand_root = cand_path.split("/output/", 1)[0] or "/"
        prefix = cand_root.rstrip("/") + "/"
        return any(rc != cand_path and rc.startswith(prefix) for rc in ref_cands)

    # Group mentions by canonical `output/<tail>` so `/proj/output/foo` & `output/foo` merge into one spec
    grouped: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for match in _OUTPUT_SPEC_RE.finditer(text):
        spec = _clean_token(match.group(1))
        if not spec:
            continue
        ctx_start = max(0, match.start() - 180)
        ctx_end = min(len(text), match.end() + 80)
        is_opt_mention = bool(_OPTIONAL_CONTEXT_RE.search(text[ctx_start:ctx_end]))

        tail = spec.split("output/", 1)[1] if "output/" in spec else spec
        key = tail
        is_abs = spec.startswith("/")
        is_glob = any(ch in spec for ch in ("*", "?", "["))
        cands: list[str] = []
        if is_abs:
            cands.append(posixpath.normpath(spec))
        else:
            rel = spec.lstrip("./")
            for root in cand_roots:
                joined = posixpath.normpath(posixpath.join(root, rel))
                if joined not in cands:
                    cands.append(joined)

        if key not in grouped:
            order.append(key)
            grouped[key] = {
                "raw_spec": spec,
                "candidates": list(cands),
                "is_glob": is_glob,
                "is_absolute": is_abs,
                "optional": is_opt_mention,
            }
        else:
            entry = grouped[key]
            if is_abs and not entry["is_absolute"]:
                entry["raw_spec"] = spec
                entry["is_absolute"] = True
                entry["candidates"] = [
                    ec for ec in entry["candidates"] if not _is_shallower_ancestor_cand(ec, cands)
                ]
            for c in cands:
                if entry["is_absolute"] and not is_abs and _is_shallower_ancestor_cand(c, entry["candidates"]):
                    continue
                if c not in entry["candidates"]:
                    entry["candidates"].append(c)
            entry["is_glob"] = entry["is_glob"] or is_glob
            entry["optional"] = entry["optional"] and is_opt_mention

    deliverables = [
        ExpectedDeliverable(
            raw_spec=grouped[k]["raw_spec"],
            candidates=tuple(grouped[k]["candidates"]),
            is_glob=grouped[k]["is_glob"],
            is_absolute=grouped[k]["is_absolute"],
            optional=grouped[k]["optional"],
        )
        for k in order
    ]
    expects_output = bool(deliverables) or bool(_OUTPUT_DIR_RE.search(text))
    return deliverables, expects_output


def _wrap_python3_script(script: str) -> str:
    """Wrap a multi-line Python script in base64 so bash never alters quotes, newlines, or $vars."""
    b64 = base64.b64encode(script.encode("utf-8")).decode("ascii")
    return f"python3 -c 'import base64;exec(base64.b64decode(\"{b64}\").decode())' 2>/dev/null"


def is_deliverable_path(
    raw_path: str,
    cpath: str,
    workdir: str,
    expected_deliverables: list[ExpectedDeliverable],
    expects_output: bool,
) -> bool:
    """Determine if writing `cpath` counts as creating/updating a deliverable."""
    norm_cpath = posixpath.normpath(cpath)
    norm_raw = (raw_path or "").strip()
    norm_wd = posixpath.normpath(workdir or "/")

    if expects_output:
        if not norm_wd.startswith("/tmp/") and (
            norm_raw.startswith("/tmp/") or norm_cpath.startswith("/tmp/")
        ):
            return False
        if expected_deliverables:
            for exp in expected_deliverables:
                for cand in exp.candidates:
                    if exp.is_glob:
                        if fnmatch.fnmatch(norm_cpath, cand):
                            return True
                    elif norm_cpath == cand:
                        return True
            anchored_roots: list[str] = []
            for exp in expected_deliverables:
                for cand in exp.candidates:
                    if "/output/" in cand:
                        root = cand.split("/output/", 1)[0] or "/"
                        if root not in anchored_roots:
                            anchored_roots.append(root)
            if anchored_roots:
                return any(
                    norm_cpath.startswith((r.rstrip("/") or "") + "/output/")
                    for r in anchored_roots
                )
            return False
        if norm_raw.lstrip("./").startswith("output/") or "/output/" in norm_cpath:
            return True
        return False

    workdir_prefix = norm_wd.rstrip("/") + "/"
    if norm_cpath.startswith(workdir_prefix):
        return True
    return not norm_raw.startswith("/tmp/") and not norm_cpath.startswith("/tmp/")


def detect_binary_read_rejection(path: str, data: bytes) -> str | None:
    """Return actionable rejection message for binary/document containers, else None."""
    ext = posixpath.splitext(path.lower())[1]
    magic_kind: str | None = None
    if data.startswith(b"%PDF"):
        magic_kind = "PDF document"
    elif data.startswith((b"PK\x03\x04", b"PK\x05\x06")):
        magic_kind = f"ZIP/OpenXML container ({ext or 'zip'})"
    elif data.startswith(b"\xd0\xcf\x11\xe0"):
        magic_kind = f"OLE2 compound document ({ext or 'ole2'})"
    elif b"\x00" in data[:8192]:
        magic_kind = f"binary payload ({ext or 'binary'})"
    elif ext in BINARY_DOCUMENT_EXTENSIONS:
        magic_kind = f"document/archive container ({ext})"

    if magic_kind is None:
        return None

    return (
        f"error: {path} is a binary file ({magic_kind}, {len(data)} bytes); "
        "do NOT call read_file on binary/document containers. "
        "Run ONE batch Python extraction script via `bash` "
        "(`pymupdf`/`pdftotext`/`pypdf` for PDF — prefer `import pymupdf` over `fitz`, "
        "`openpyxl` for XLSX/XLSM, `ezdxf` for DXF, `zipfile` for ZIP) — and use "
        "`view_image(path, page=N, crop=...)` ONLY for scanned/graphical pages without embedded text."
    )


def extract_marker_json(output: str, begin_marker: str, end_marker: str) -> dict[str, Any] | None:
    """Parse JSON payload enclosed between `begin_marker` and `end_marker`."""
    if not output:
        return None
    start = output.find(begin_marker)
    if start == -1:
        return None
    start += len(begin_marker)
    end = output.find(end_marker, start)
    if end == -1:
        return None
    raw = output[start:end].strip()
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else None
    except ValueError:
        return None


def build_turn0_manifest_command(
    roots: list[str],
    expected_deliverables: list[ExpectedDeliverable] | None = None,
    max_files: int = 250,
    max_chars: int = 11_000,
) -> str:
    """Build ONE fast container python3 command for Turn-0 workspace manifest + output baselines."""
    extra_cands: list[str] = []
    for exp in expected_deliverables or []:
        if not exp.is_glob:
            extra_cands.extend(exp.candidates)

    payload = {
        "roots": roots,
        "extra_candidates": extra_cands,
        "max_files": int(max_files),
        "max_chars": int(max_chars),
        "begin": MANIFEST_BEGIN,
        "end": MANIFEST_END,
    }
    script = f"""
import hashlib, importlib, importlib.metadata, importlib.util, json, os, pathlib, re, shutil, struct, time, warnings, zipfile
cfg = json.loads({json.dumps(json.dumps(payload))})
t0 = time.monotonic()
SKIP_DIRS = {{'.git', '__pycache__', '.pytest_cache', '.venv', 'venv', 'node_modules', '.mypy_cache', '.ruff_cache'}}
HIGHLIGHT_DIRS = ('templates', 'input', 'output', 'project')
KEY_PACKAGES = ('openpyxl', 'ezdxf', 'ifcopenshell', 'pymupdf', 'fitz', 'pypdf', 'pdfplumber', 'pandas', 'numpy', 'scipy', 'reportlab', 'shapely', 'trimesh')
KEY_TOOLS = ('pdftotext', 'pdftoppm', 'libreoffice')
DIST_ALIAS = {{'pymupdf': 'PyMuPDF', 'fitz': 'PyMuPDF'}}

installed_packages = {{}}
missing_packages = []
for pkg in KEY_PACKAGES:
    spec = None
    try:
        spec = importlib.util.find_spec(pkg)
    except Exception:
        spec = None
    if spec is None:
        missing_packages.append(pkg)
        continue
    ver = ''
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            mod = importlib.import_module(pkg)
        raw_v = getattr(mod, '__version__', None) or getattr(mod, 'version', None)
        if raw_v is not None and not callable(raw_v):
            ver = str(raw_v)
    except Exception:
        pass
    if not ver:
        for dist in (DIST_ALIAS.get(pkg, pkg), pkg):
            try:
                ver = importlib.metadata.version(dist)
                break
            except Exception:
                pass
    installed_packages[pkg] = ver or 'installed'

installed_tools = {{}}
missing_tools = []
for tool_name in KEY_TOOLS:
    which_p = shutil.which(tool_name)
    if which_p:
        installed_tools[tool_name] = which_p
    else:
        missing_tools.append(tool_name)

def sha256_file(p):
    h = hashlib.sha256()
    with p.open('rb') as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()

def inspect_pdf(p):
    for mod_name in ('pymupdf', 'fitz'):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                mod = importlib.import_module(mod_name)
            doc = mod.open(str(p))
            n = len(doc)
            txt = ''.join((doc[i].get_text() or '')[:400] for i in range(min(3, n))).strip()
            doc.close()
            return f'pdf {{n}}p text={{bool(txt)}} sample_chars={{len(txt)}}'
        except Exception:
            pass
    try:
        import pypdf
        r = pypdf.PdfReader(str(p))
        n = len(r.pages)
        txt = ''.join((r.pages[i].extract_text() or '')[:400] for i in range(min(3, n))).strip()
        return f'pdf {{n}}p text={{bool(txt)}} sample_chars={{len(txt)}}'
    except Exception:
        pass
    try:
        if shutil.which('pdfinfo'):
            out = subprocess.check_output(['pdfinfo', str(p)], stderr=subprocess.DEVNULL, text=True, timeout=5)
            m = re.search(r'^Pages:\\s+(\\d+)', out, re.M)
            pages = m.group(1) if m else '?'
            has_txt = '?'
            if shutil.which('pdftotext'):
                tout = subprocess.check_output(['pdftotext', '-l', '2', str(p), '-'], stderr=subprocess.DEVNULL, text=True, timeout=5)
                has_txt = str(bool(tout.strip()))
            return f'pdf {{pages}}p text={{has_txt}}'
    except Exception:
        pass
    raw = p.read_bytes()[:262144].decode('latin-1', errors='ignore')
    pages = len(re.findall(r'/Type\\s*/Page\\b', raw))
    return f'pdf ~{{pages or "?"}}p'

def inspect_xlsx(p):
    try:
        import openpyxl
        wb = openpyxl.load_workbook(str(p), read_only=True, data_only=True)
        parts = []
        for sname in wb.sheetnames[:8]:
            ws = wb[sname]
            hdr = []
            for row in ws.iter_rows(min_row=1, max_row=4, values_only=True):
                vals = [str(v)[:24] for v in row[:8] if v is not None and str(v).strip()]
                if vals:
                    hdr = vals
                    break
            parts.append(f'{{sname}}[hdr={{hdr[:6]}}]')
        wb.close()
        more = f' (+{{len(wb.sheetnames)-8}} more)' if len(wb.sheetnames) > 8 else ''
        return 'xlsx sheets: ' + ', '.join(parts) + more
    except Exception:
        try:
            with zipfile.ZipFile(p, 'r') as zf:
                names = []
                if 'xl/workbook.xml' in zf.namelist():
                    xml = zf.read('xl/workbook.xml').decode('utf-8', 'replace')
                    names = re.findall(r'name="([^"]+)"', xml)
                return f'xlsx sheets={{names[:8]}} items={{len(zf.namelist())}}'
        except Exception:
            return 'xlsx'

def inspect_dxf(p):
    try:
        import ezdxf
        doc = ezdxf.readfile(str(p))
        layers = [l.dxf.name for l in doc.layers][:15]
        counts = {{}}
        for ent in doc.modelspace():
            t = ent.dxftype()
            counts[t] = counts.get(t, 0) + 1
        top = sorted(counts.items(), key=lambda x: -x[1])[:8]
        return f'dxf layers={{layers}} entities={{dict(top)}}'
    except Exception:
        txt = p.read_text('utf-8', 'ignore')
        lines = txt.splitlines()
        layers = []
        counts = {{}}
        in_ent = False
        i = 0
        while i + 1 < len(lines):
            code, val = lines[i].strip(), lines[i+1].strip()
            if code == '2' and val == 'ENTITIES':
                in_ent = True
            elif code == '0' and val == 'ENDSEC':
                in_ent = False
            elif in_ent and code == '0':
                counts[val] = counts.get(val, 0) + 1
            elif in_ent and code == '8' and val and val not in layers and len(layers) < 15:
                layers.append(val)
            i += 2
        top = sorted(counts.items(), key=lambda x: -x[1])[:8]
        return f'dxf layers={{layers}} entities={{dict(top)}}'

def inspect_zip(p):
    try:
        with zipfile.ZipFile(p, 'r') as zf:
            infos = [f'{{i.filename}}({{i.file_size}}B)' for i in zf.infolist()[:12]]
            more = f' (+{{len(zf.infolist())-12}} more)' if len(zf.infolist()) > 12 else ''
            return f'zip {{len(zf.infolist())}} items: ' + ', '.join(infos) + more
    except Exception as e:
        return f'zip (unreadable: {{e}})'

def inspect_image(p):
    try:
        from PIL import Image
        with Image.open(p) as im:
            return f'img {{im.size[0]}}x{{im.size[1]}}'
    except Exception:
        pass
    try:
        head = p.read_bytes()[:65536]
        if head.startswith(b'\\x89PNG\\r\\n\\x1a\\n') and len(head) >= 24:
            w, h = struct.unpack('>II', head[16:24])
            return f'img {{w}}x{{h}}'
        if head.startswith((b'GIF87a', b'GIF89a')) and len(head) >= 10:
            w, h = struct.unpack('<HH', head[6:10])
            return f'img {{w}}x{{h}}'
        if head.startswith(b'\\xff\\xd8'):
            idx = 2
            while idx + 4 < len(head):
                if head[idx] != 0xFF:
                    break
                marker = head[idx+1]
                if marker in (0xC0, 0xC1, 0xC2, 0xC3):
                    h, w = struct.unpack('>HH', head[idx+5:idx+9])
                    return f'img {{w}}x{{h}}'
                if idx + 4 > len(head):
                    break
                seglen = struct.unpack('>H', head[idx+2:idx+4])[0]
                idx += 2 + seglen
    except Exception:
        pass
    return 'img'

def inspect_ifc(p):
    try:
        import ifcopenshell
        f = ifcopenshell.open(str(p))
        prods = f.by_type('IfcProduct')
        return f'ifc schema={{f.schema}} products={{len(prods)}}'
    except Exception:
        txt = p.read_text('latin-1', errors='ignore')
        sm = re.search(r"FILE_SCHEMA\\s*\\(\\s*\\(\\s*'([^']+)'", txt)
        schema = sm.group(1) if sm else '?'
        ents = len(re.findall(r'^#\\d+\\s*=\\s*IFC', txt, re.M))
        return f'ifc schema={{schema}} entities={{ents}}'

def inspect_file(p):
    ext = p.suffix.lower()
    try:
        if time.monotonic() - t0 > 18.0:
            return 'stat-only (time budget)'
        if ext == '.pdf':
            return inspect_pdf(p)
        if ext in ('.xlsx', '.xlsm'):
            return inspect_xlsx(p)
        if ext == '.dxf':
            return inspect_dxf(p)
        if ext == '.zip':
            return inspect_zip(p)
        if ext in ('.png', '.jpg', '.jpeg', '.gif', '.webp'):
            return inspect_image(p)
        if ext == '.ifc':
            return inspect_ifc(p)
        if ext in ('.csv', '.tsv'):
            lines = p.read_text('utf-8', 'replace').splitlines()
            hdr = lines[0][:100] if lines else ''
            return f'{{ext[1:]}} {{len(lines)}}L hdr={{hdr!r}}'
        if ext == '.json':
            obj = json.loads(p.read_text('utf-8', 'replace'))
            if isinstance(obj, dict):
                return f'json keys={{list(obj.keys())[:8]}}'
            if isinstance(obj, list):
                return f'json list[{{len(obj)}}]'
        if ext in ('.py', '.yaml', '.yml', '.md', '.txt'):
            raw = p.read_bytes()[:32768]
            if b'\\x00' not in raw[:4096]:
                lines = raw.decode('utf-8', 'replace').splitlines()
                return f'{{ext[1:]}} {{len(lines)}}L'
    except Exception as e:
        return f'err={{str(e)[:60]}}'
    return ext.lstrip('.') or 'file'

inst_pkgs_s = ', '.join(f'{{k}}=={{v}}' if v and v != 'installed' else k for k, v in installed_packages.items()) or 'none'
miss_pkgs_s = ', '.join(missing_packages) or 'none'
inst_tools_s = ', '.join(installed_tools.keys()) or 'none'
miss_tools_s = ', '.join(missing_tools) or 'none'
lines = [
    f'Python packages: installed=[{{inst_pkgs_s}}]; missing=[{{miss_pkgs_s}}] (do NOT import missing packages)',
    f'CLI tools: installed=[{{inst_tools_s}}]; missing=[{{miss_tools_s}}]',
]
baselines = {{}}
seen_files = 0
seen_exts = set()
for r_str in cfg['roots']:
    rp = pathlib.Path(r_str)
    if not rp.exists():
        lines.append(f'Root {{r_str}}: (does not exist)')
        continue
    if str(rp) == '/':
        continue
    all_files = []
    for dp, dnames, fnames in os.walk(rp):
        dnames[:] = sorted(d for d in dnames if d not in SKIP_DIRS)
        for fn in sorted(fnames):
            all_files.append(pathlib.Path(dp) / fn)
    def sort_key(fp):
        rel = fp.relative_to(rp).as_posix()
        top = rel.split('/', 1)[0]
        prio = HIGHLIGHT_DIRS.index(top) if top in HIGHLIGHT_DIRS else 99
        return (prio, rel)
    all_files.sort(key=sort_key)
    highlights = sorted({{fp.relative_to(rp).as_posix().split('/', 1)[0] for fp in all_files if fp.relative_to(rp).as_posix().split('/', 1)[0] in HIGHLIGHT_DIRS}})
    lines.append(f'Root {{rp}}: {{len(all_files)}} file(s); key_dirs={{highlights}}')
    for fp in all_files:
        rel = fp.relative_to(rp).as_posix()
        if fp.suffix:
            seen_exts.add(fp.suffix.lower())
        sz = fp.stat().st_size
        abs_p = str(fp)
        if '/output/' in abs_p or rel.startswith('output/'):
            baselines[abs_p] = {{'size': sz, 'sha256': sha256_file(fp)}}
        if seen_files < cfg['max_files']:
            seen_files += 1
            meta = inspect_file(fp)
            tag = '[HIGHLIGHT] ' if rel.split('/', 1)[0] in HIGHLIGHT_DIRS else ''
            lines.append(f'  - {{tag}}{{rel}} ({{sz}}B): {{meta}}')
    if len(all_files) > cfg['max_files']:
        lines.append(f'  ... ({{len(all_files) - cfg["max_files"]}} more files omitted)')

for cand in cfg['extra_candidates']:
    cp = pathlib.Path(cand)
    if cp.suffix:
        seen_exts.add(cp.suffix.lower())
    if cp.is_file() and str(cp) not in baselines:
        baselines[str(cp)] = {{'size': cp.stat().st_size, 'sha256': sha256_file(cp)}}

text = '\\n'.join(lines)
if len(text) > cfg['max_chars']:
    text = text[:cfg['max_chars'] - 64] + f'\\n[... manifest truncated at {{cfg["max_chars"]}} chars ...]'
print(cfg['begin'])
print(json.dumps({{
    'manifest_text': text,
    'output_baselines': baselines,
    'installed_packages': installed_packages,
    'missing_packages': missing_packages,
    'installed_tools': installed_tools,
    'missing_tools': missing_tools,
    'extensions': sorted(seen_exts),
}}))
print(cfg['end'])
"""
    return _wrap_python3_script(script)


def format_turn0_api_reminders(
    instruction: str,
    expected_deliverables: list[ExpectedDeliverable] | None = None,
    installed_packages: dict[str, str] | None = None,
    missing_packages: list[str] | None = None,
    extensions: list[str] | None = None,
    manifest_text: str = "",
) -> str:
    """Return concise verified API quick-reference reminders relevant to task file types."""
    hay = (instruction or "").lower()
    cand_texts = " ".join(
        str(cand).lower()
        for exp in (expected_deliverables or [])
        for cand in getattr(exp, "candidates", ())
    )
    exts = set(extensions or [])
    inst = installed_packages or {}
    miss = set(missing_packages or [])

    def _pkg_available(pkg: str) -> bool:
        if pkg in inst:
            return True
        if pkg in miss:
            return False
        return True

    reminders: list[str] = []
    wants_ifc = (
        ".ifc" in exts
        or ".ifc" in hay
        or ".ifc" in cand_texts
        or "ifcopenshell" in hay
        or ".ifc" in (manifest_text or "").lower()
    )
    wants_dxf = (
        ".dxf" in exts
        or ".dxf" in hay
        or ".dxf" in cand_texts
        or "ezdxf" in hay
        or ".dxf" in (manifest_text or "").lower()
    )
    wants_xlsx = (
        ".xlsx" in exts
        or ".xlsm" in exts
        or ".xlsx" in hay
        or ".xlsx" in cand_texts
        or "openpyxl" in hay
        or ".xlsx" in (manifest_text or "").lower()
    )

    # Evolution #7: Do NOT inject bloated Turn-0 ifcopenshell quickrefs.
    # Reactive micro-hints for IFC API errors live in harness/exec_recovery.py.
    if wants_dxf and _pkg_available("ezdxf"):
        reminders.append(
            "[API-QUICKREF ezdxf]\n"
            '- Text placement: `msp.add_text("...", dxfattribs={"height": 5.0, "insert": (x, y)})` or `.set_placement((x, y))` (NOT `.set_pos()` / `.set_location()`).\n'
            '- Layers: `doc.layers.add(name, dxfattribs={"color": 7})` (NOT `doc.layers.new(..., dxftype=...)`).'
        )
    if wants_xlsx and _pkg_available("openpyxl"):
        reminders.append(
            "[API-QUICKREF openpyxl]\n"
            "- Save on the Workbook (`wb.save(path)`), never on a Worksheet (`ws.save`)."
        )
    return "\n\n".join(reminders)


def build_disk_check_command(
    roots: list[str],
    expected_deliverables: list[ExpectedDeliverable],
    baselines: dict[str, dict[str, Any]],
    expects_output: bool = True,
    workdir: str | None = None,
) -> str:
    """Build container python3 probe checking expected deliverables & output/ non-starter files."""
    expected_payload: list[dict[str, Any]] = []
    for e in expected_deliverables:
        allowed_roots: list[str] = []
        for cand in e.candidates:
            if "/output/" in cand:
                ar = cand.split("/output/", 1)[0] or "/"
                if ar not in allowed_roots:
                    allowed_roots.append(ar)
        expected_payload.append({
            "raw_spec": e.raw_spec,
            "candidates": list(e.candidates),
            "allowed_roots": allowed_roots,
            "is_glob": e.is_glob,
            "optional": e.optional,
            "output_tail": e.raw_spec.split("output/", 1)[1] if "output/" in e.raw_spec else "",
        })

    payload = {
        "roots": roots,
        "workdir": posixpath.normpath(workdir) if workdir else "",
        "expected": expected_payload,
        "baselines": baselines,
        "expects_output": bool(expects_output),
        "begin": CHECK_BEGIN,
        "end": CHECK_END,
    }
    script = f"""
import fnmatch, glob, hashlib, json, os, pathlib
cfg = json.loads({json.dumps(json.dumps(payload))})
SKIP_DIRS = {{'.git', '__pycache__', '.pytest_cache', '.venv', 'venv', 'node_modules'}}

def sha256_file(p):
    h = hashlib.sha256()
    with p.open('rb') as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()

def file_state(p_str):
    p = pathlib.Path(p_str)
    if not p.is_file():
        return {{'path': p_str, 'exists': False, 'size': 0, 'sha256': None, 'unmodified_starter': False, 'valid': False}}
    sz = p.stat().st_size
    digest = sha256_file(p)
    base = cfg['baselines'].get(p_str)
    unmod = bool(base and base.get('size') == sz and base.get('sha256') == digest)
    return {{'path': p_str, 'exists': True, 'size': sz, 'sha256': digest, 'unmodified_starter': unmod, 'valid': sz > 0 and not unmod}}

output_files = []
seen_out = set()
for r_str in cfg['roots']:
    rp = pathlib.Path(r_str)
    if not rp.exists() or str(rp) == '/':
        continue
    for dp, dnames, fnames in os.walk(rp):
        dnames[:] = sorted(d for d in dnames if d not in SKIP_DIRS)
        parts = pathlib.Path(dp).parts
        if 'output' in parts:
            for fn in sorted(fnames):
                fp = str(pathlib.Path(dp) / fn)
                if fp not in seen_out:
                    seen_out.add(fp)
                    output_files.append(file_state(fp))

expected_results = []
all_satisfied = True
required_count = 0
for exp in cfg['expected']:
    matched = []
    seen_m = set()
    for cand in exp['candidates']:
        if exp['is_glob']:
            for hit in sorted(glob.glob(cand)):
                if pathlib.Path(hit).is_file() and hit not in seen_m:
                    seen_m.add(hit)
                    matched.append(file_state(hit))
        else:
            st = file_state(cand)
            if st['exists'] and cand not in seen_m:
                seen_m.add(cand)
                matched.append(st)
    tail = exp.get('output_tail') or ''
    allowed_roots = exp.get('allowed_roots') or cfg['roots']
    if tail:
        suffix = '/output/' + tail
        for of in output_files:
            op = of['path']
            if op in seen_m:
                continue
            if not any((op.startswith(ar.rstrip('/') + '/') if ar != '/' else op.startswith('/')) for ar in allowed_roots):
                continue
            if (exp['is_glob'] and fnmatch.fnmatch(op, '*' + suffix)) or (not exp['is_glob'] and op.endswith(suffix)):
                seen_m.add(op)
                matched.append(of)
    valid_hits = [m for m in matched if m['valid']]
    sat = bool(valid_hits)
    is_opt = bool(exp.get('optional', False))
    if not is_opt:
        required_count += 1
        if not sat:
            all_satisfied = False
    expected_results.append({{
        'raw_spec': exp['raw_spec'],
        'candidates': exp['candidates'],
        'optional': is_opt,
        'satisfied': sat,
        'hits': matched,
    }})

if required_count == 0 and cfg['expects_output']:
    valid_out = [f for f in output_files if f['valid']]
    if not valid_out:
        all_satisfied = False

stray_files = []
seen_stray = set()
wd = cfg.get('workdir') or ''
if not all_satisfied and wd and wd != '/':
    wd_prefix = wd.rstrip('/') + '/'
    anchored = list(cfg['roots'])
    for exp in cfg['expected']:
        for ar in (exp.get('allowed_roots') or []):
            if ar not in anchored:
                anchored.append(ar)
    if any(r != wd and r.startswith(wd_prefix) for r in anchored):
        for er, exp in zip(expected_results, cfg['expected']):
            if er['satisfied'] or er['optional']:
                continue
            tail = exp.get('output_tail') or ''
            if not tail:
                continue
            stray_pat = wd.rstrip('/') + '/output/' + tail
            stray_hits = sorted(glob.glob(stray_pat)) if exp['is_glob'] else [stray_pat]
            for sp in stray_hits:
                st = file_state(sp)
                if st['valid'] and sp not in seen_stray:
                    seen_stray.add(sp)
                    stray_files.append({{
                        'path': sp,
                        'size': st['size'],
                        'expected_spec': er['raw_spec'],
                        'expected_candidates': er['candidates'],
                    }})
        if not cfg['expected']:
            stray_out = pathlib.Path(wd.rstrip('/') + '/output')
            if stray_out.is_dir():
                for dp, dnames, fnames in os.walk(stray_out):
                    dnames[:] = sorted(d for d in dnames if d not in SKIP_DIRS)
                    for fn in sorted(fnames):
                        sp = str(pathlib.Path(dp) / fn)
                        st = file_state(sp)
                        if st['valid'] and sp not in seen_stray:
                            seen_stray.add(sp)
                            stray_files.append({{
                                'path': sp,
                                'size': st['size'],
                                'expected_spec': 'output/',
                                'expected_candidates': [r.rstrip('/') + '/output/' for r in anchored],
                            }})

valid_files = []
seen_vf = set()
for item in output_files + [h for er in expected_results for h in er['hits']]:
    if item['valid'] and item['path'] not in seen_vf:
        seen_vf.add(item['path'])
        valid_files.append({{'path': item['path'], 'size': item['size'], 'sha256': item['sha256']}})

print(cfg['begin'])
print(json.dumps({{
    'all_satisfied': all_satisfied,
    'expected_results': expected_results,
    'output_files': output_files,
    'valid_files': valid_files,
    'stray_files': stray_files,
}}))
print(cfg['end'])
"""
    return _wrap_python3_script(script)


def _infer_zip_expected_extensions(instruction: str) -> list[str]:
    """Infer explicitly requested multi-artifact extensions from instruction text."""
    if not instruction:
        return []
    found: list[str] = []
    for ext in (".xlsx", ".dxf", ".pdf", ".json"):
        if re.search(rf"(?<![A-Za-z0-9_]){re.escape(ext)}\b", instruction, re.I):
            found.append(ext)
    if len(found) >= 2:
        return found
    return []


_NONFINITE_SCALAR_TOKENS = frozenset(
    {"inf", "+inf", "-inf", "infinity", "+infinity", "-infinity", "nan"}
)
_GUARDED_SCALAR_RE = re.compile(r"cost|defl|drift|ratio|util", re.I)
_RAW_NONFINITE_SCALAR_RE = re.compile(
    r"""(?P<k>["']?[A-Za-z][A-Za-z0-9_ ]{0,40}(?:cost|defl\w*|drift\w*|ratio|util\w*)[A-Za-z0-9_ ]{0,20}["']?)"""
    r"""\s*[:=]\s*["']?(?P<v>[+-]?(?:inf(?:inity)?|nan))["']?\b""",
    re.I,
)


def _scalar_header_guarded(header: str) -> bool:
    return bool(_GUARDED_SCALAR_RE.search(header or ""))


def audit_submission_archive(
    path: str,
    *,
    instruction: str = "",
    required_extensions: list[str] | None = None,
) -> list[str]:
    """Pre-submission guard: finite cost/deflection/ratio and required zip extensions.

    Zero answer leakage: rejects non-finite scalars and missing ``.xlsx`` /
    ``.dxf`` / ``.pdf`` (and ``.json`` when named) only. It does not compare
    magnitudes to expected answers. Returns ``[]`` when ``path`` is not a
    readable local zip (container-only paths stay on the in-container check).
    """
    import math
    import zipfile
    from pathlib import Path

    from harness.xlsx_utils import extract_xlsx_sheets, is_nonfinite_cell

    src = Path(path)
    if not src.is_file() or src.suffix.lower() != ".zip":
        return []
    issues: list[str] = []
    req = (
        [str(e).lower() for e in required_extensions if str(e).strip()]
        if required_extensions is not None
        else _infer_zip_expected_extensions(instruction)
    )
    try:
        with zipfile.ZipFile(src, "r") as zf:
            names = [n for n in zf.namelist() if n and not n.endswith("/")]
            present: set[str] = set()
            for name in names:
                base = name.rsplit("/", 1)[-1].lower()
                if "." in base:
                    present.add("." + base.rsplit(".", 1)[-1])
            if req:
                missing = [ext for ext in req if ext not in present and not (ext == ".xlsx" and ".xlsm" in present)]
                if missing:
                    issues.append(
                        "missing expected artifact extension(s) "
                        + ", ".join(missing)
                        + f" in submission.zip (present={sorted(present)})"
                    )
            for name in names:
                low = name.lower()
                if low.endswith((".xlsx", ".xlsm")) and zf.getinfo(name).file_size <= 20_000_000:
                    try:
                        sheets, sheet_issues = extract_xlsx_sheets(zf.read(name), name)
                    except Exception as exc:
                        issues.append(f"{name}: could not parse workbook ({exc})")
                        continue
                    for sheet_issue in sheet_issues:
                        if "non-finite" in sheet_issue.lower():
                            issues.append(f"{name}: {sheet_issue}")
                    for sname, rows in sheets.items():
                        if not rows:
                            continue
                        headers = [str(h or "").strip().lower() for h in rows[0]]
                        cols = [i for i, h in enumerate(headers) if _scalar_header_guarded(h)]
                        for r_idx, row in enumerate(rows[1:], start=2):
                            for col in cols:
                                if col >= len(row) or not is_nonfinite_cell(row[col]):
                                    continue
                                hdr = headers[col]
                                kind = "cost" if "cost" in hdr else "deflection/ratio"
                                issues.append(
                                    f"{name} sheet {sname} R{r_idx} {hdr}={row[col]!s} "
                                    f"is non-finite ({kind}; require cost < inf and finite deflection/ratio)"
                                )
                                if len(issues) >= 12:
                                    return issues
                elif low.endswith(".json") and zf.getinfo(name).file_size <= 5_000_000:
                    text = zf.read(name).decode("utf-8", "replace")
                    for match in _RAW_NONFINITE_SCALAR_RE.finditer(text):
                        issues.append(
                            f"{name}: non-finite scalar {match.group('k').strip()}="
                            f"{match.group('v')} (require cost < inf and finite deflection/ratio)"
                        )
                    try:
                        obj = json.loads(text)
                    except json.JSONDecodeError:
                        continue

                    def _walk(node: Any, key: str = "") -> None:
                        if len(issues) >= 12:
                            return
                        if isinstance(node, dict):
                            for k, val in node.items():
                                _walk(val, str(k))
                        elif isinstance(node, list):
                            for val in node[:500]:
                                _walk(val, key)
                        elif _scalar_header_guarded(key):
                            bad = False
                            if isinstance(node, float) and not math.isfinite(node):
                                bad = True
                            elif isinstance(node, str) and node.strip().lower() in _NONFINITE_SCALAR_TOKENS:
                                bad = True
                            if bad:
                                issues.append(
                                    f"{name}: non-finite scalar {key}={node} "
                                    "(require cost < inf and finite deflection/ratio)"
                                )

                    _walk(obj)
    except zipfile.BadZipFile:
        issues.append(f"{src.name}: invalid zip archive")
    if len(issues) > 12:
        return issues[:12]
    return issues


def _infer_cost_bound(instruction: str) -> float | None:
    """Extract explicit finite cost upper bound from instruction text if present."""
    if not instruction:
        return None
    m = re.search(
        r"\b(?:cost|installed_cost|total_cost|budget)\s*(?:<=?|<|under|below)\s*\$?\s*([0-9][0-9,]*(?:\.[0-9]+)?)\b",
        instruction,
        re.I,
    )
    if not m:
        return None
    try:
        val = float(m.group(1).replace(",", ""))
        return val if val > 0 else None
    except ValueError:
        return None


def _infer_expected_scenarios(instruction: str) -> list[str]:
    """Extract explicit scenario ranges like W02..W06 or S02..S10 from instruction text."""
    if not instruction:
        return []
    scenarios: list[str] = []
    for m in re.finditer(r"\b([A-Z])(\d{2})\s*(?:\.\.|-|to)\s*\1(\d{2})\b", instruction):
        prefix = m.group(1)
        lo, hi = int(m.group(2)), int(m.group(3))
        if 0 <= lo < hi and (hi - lo) <= 30:
            for idx in range(lo, hi + 1):
                tok = f"{prefix}{idx:02d}"
                if tok not in scenarios:
                    scenarios.append(tok)
    return scenarios


def build_self_check_command(
    file_paths: list[str],
    instruction: str = "",
    *,
    task_id: str = "",
    cost_bound: float | None = None,
    expected_scenarios: list[str] | None = None,
    expected_extensions: list[str] | None = None,
) -> str:
    """Build general-purpose container python3 self-check command for output deliverables."""
    routing_expected = bool(_ROUTING_KEYWORDS_RE.search(instruction or ""))
    inferred_bound = cost_bound if cost_bound is not None else _infer_cost_bound(instruction)
    inferred_scenarios = (
        list(expected_scenarios)
        if expected_scenarios is not None
        else _infer_expected_scenarios(instruction)
    )
    inferred_exts = (
        list(expected_extensions)
        if expected_extensions is not None
        else _infer_zip_expected_extensions(instruction)
    )
    payload = {
        "paths": file_paths,
        "routing_expected": routing_expected,
        "task_id": task_id,
        "cost_bound": inferred_bound,
        "expected_scenarios": inferred_scenarios,
        "expected_extensions": inferred_exts,
        "begin": SELF_CHECK_BEGIN,
        "end": SELF_CHECK_END,
    }
    script = (
        "import csv, io, json, math, pathlib, py_compile, re, tempfile, zipfile\n"
        f"cfg = json.loads({json.dumps(json.dumps(payload))})\n"
        + _CHECK_IFC_BODY
        + "\n"
        + _SELF_CHECK_BODY
    )
    return _wrap_python3_script(script)


_CHECK_IFC_BODY = r"""
ERROR_TOKENS = ('#REF!', '#DIV/0!', '#VALUE!', '#NAME?', '#N/A', '#NUM!', '#NULL!')
SPATIAL_TYPES = {'IfcSite', 'IfcBuilding', 'IfcBuildingStorey', 'IfcSpace', 'IfcSpatialElement', 'IfcSpatialStructureElement'}
FLOW_TYPES = ('IfcFlowSegment', 'IfcPipeSegment', 'IfcCableCarrierSegment', 'IfcCableSegment', 'IfcDuctSegment', 'IfcDistributionFlowElement', 'IfcFlowFitting', 'IfcFlowTerminal', 'IfcEnergyConversionDevice')
SEGMENT_TYPES = ('IfcFlowSegment', 'IfcPipeSegment', 'IfcCableCarrierSegment', 'IfcCableSegment', 'IfcDuctSegment')
FITTING_TYPES = ('IfcFlowFitting', 'IfcPipeFitting', 'IfcDuctFitting', 'IfcCableCarrierFitting')
CONSUMER_TYPES = ('IfcFlowTerminal', 'IfcEnergyConversionDevice', 'IfcUnitaryEquipment')
EXCLUDED_CONSUMER_TYPES = ('IfcFireSuppressionTerminal',)

def _pt_dist(a, b):
    n = min(len(a), len(b), 3)
    return math.sqrt(sum((float(a[i]) - float(b[i])) ** 2 for i in range(n)))

def _pt_to_seg_dist(p, a, b):
    ax, ay = float(a[0]), float(a[1])
    az = float(a[2]) if len(a) > 2 else 0.0
    bx, by = float(b[0]), float(b[1])
    bz = float(b[2]) if len(b) > 2 else 0.0
    px, py = float(p[0]), float(p[1])
    pz = float(p[2]) if len(p) > 2 else 0.0
    dx, dy, dz = bx - ax, by - ay, bz - az
    l2_xy = dx * dx + dy * dy
    t_xy = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / l2_xy)) if l2_xy > 1e-9 else 0.0
    d_xy = math.hypot(px - (ax + t_xy * dx), py - (ay + t_xy * dy))
    l2_3d = l2_xy + dz * dz
    t_3d = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy + (pz - az) * dz) / l2_3d)) if l2_3d > 1e-9 else 0.0
    d_3d = math.sqrt((px - (ax + t_3d * dx)) ** 2 + (py - (ay + t_3d * dy)) ** 2 + (pz - (az + t_3d * dz)) ** 2)
    return d_xy, d_3d

def _add_pts(a, b):
    return (
        float(a[0]) + float(b[0]),
        float(a[1]) + float(b[1]),
        (float(a[2]) if len(a) > 2 else 0.0) + (float(b[2]) if len(b) > 2 else 0.0),
    )

def _ifc_unit_scale_mm(f):
    try:
        for ua in f.by_type('IfcUnitAssignment'):
            for u in getattr(ua, 'Units', None) or ():
                if u.is_a('IfcSIUnit') and getattr(u, 'UnitType', None) == 'LENGTHUNIT':
                    pref = getattr(u, 'Prefix', None)
                    if pref == 'MILLI':
                        return 1.0
                    if pref == 'CENTI':
                        return 10.0
                    if pref is None:
                        return 1000.0
                if u.is_a('IfcConversionBasedUnit') and getattr(u, 'UnitType', None) == 'LENGTHUNIT':
                    nm = str(getattr(u, 'Name', '') or '').lower()
                    if 'foot' in nm or 'feet' in nm:
                        return 304.8
                    if 'inch' in nm:
                        return 25.4
    except Exception:
        pass
    return 1.0

def _norm3(v):
    mag = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    return (v[0] / mag, v[1] / mag, v[2] / mag) if mag > 1e-12 else (0.0, 0.0, 1.0)

def _cross3(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])

def _rot_mat_from_axes(axis_z, ref_x):
    z = _norm3(axis_z) if axis_z is not None else (0.0, 0.0, 1.0)
    if ref_x is not None:
        dot_xz = ref_x[0] * z[0] + ref_x[1] * z[1] + ref_x[2] * z[2]
        rx = (ref_x[0] - dot_xz * z[0], ref_x[1] - dot_xz * z[1], ref_x[2] - dot_xz * z[2])
        if math.sqrt(rx[0] * rx[0] + rx[1] * rx[1] + rx[2] * rx[2]) < 1e-9:
            rx = (1.0, 0.0, 0.0) if abs(z[0]) < 0.9 else (0.0, 1.0, 0.0)
        x = _norm3(rx)
    else:
        fb = (1.0, 0.0, 0.0) if abs(z[0]) < 0.9 else (0.0, 1.0, 0.0)
        dot_xz = fb[0] * z[0] + fb[1] * z[1] + fb[2] * z[2]
        x = _norm3((fb[0] - dot_xz * z[0], fb[1] - dot_xz * z[1], fb[2] - dot_xz * z[2]))
    y = _norm3(_cross3(z, x))
    return (x, y, z)

def _rot_apply(rot, v):
    x, y, z = rot
    return (
        x[0] * v[0] + y[0] * v[1] + z[0] * v[2],
        x[1] * v[0] + y[1] * v[1] + z[1] * v[2],
        x[2] * v[0] + y[2] * v[1] + z[2] * v[2],
    )

def _rot_mul(a, b):
    c0 = _rot_apply(a, (b[0][0], b[1][0], b[2][0]))
    c1 = _rot_apply(a, (b[0][1], b[1][1], b[2][1]))
    c2 = _rot_apply(a, (b[0][2], b[1][2], b[2][2]))
    return (
        (c0[0], c1[0], c2[0]),
        (c0[1], c1[1], c2[1]),
        (c0[2], c1[2], c2[2]),
    )

def _ifc_placement_frame(ent, scale_mm):
    frames = []
    pl = getattr(ent, 'ObjectPlacement', None)
    depth = 0
    while pl is not None and depth < 12:
        depth += 1
        rel = getattr(pl, 'RelativePlacement', None)
        loc = getattr(rel, 'Location', None) if rel is not None else None
        coords = getattr(loc, 'Coordinates', None) if loc is not None else None
        t = tuple(float(c) * scale_mm for c in coords[:3]) if coords and len(coords) >= 2 else (0.0, 0.0, 0.0)
        if len(t) == 2:
            t = (t[0], t[1], 0.0)
        ax = getattr(rel, 'Axis', None) if rel is not None else None
        ax_r = getattr(ax, 'DirectionRatios', None) if ax is not None else None
        az = (float(ax_r[0]), float(ax_r[1]), float(ax_r[2]) if len(ax_r) > 2 else 0.0) if ax_r and len(ax_r) >= 2 else None
        rx_obj = getattr(rel, 'RefDirection', None) if rel is not None else None
        rx_r = getattr(rx_obj, 'DirectionRatios', None) if rx_obj is not None else None
        rx = (float(rx_r[0]), float(rx_r[1]), float(rx_r[2]) if len(rx_r) > 2 else 0.0) if rx_r and len(rx_r) >= 2 else None
        frames.append((t, _rot_mat_from_axes(az, rx)))
        pl = getattr(pl, 'PlacementRelTo', None)
    origin = (0.0, 0.0, 0.0)
    rot = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    for t, r in reversed(frames):
        origin = _add_pts(origin, _rot_apply(rot, t))
        rot = _rot_mul(rot, r)
    return origin, rot

def _ifc_placement_origin(ent, scale_mm):
    origin, _ = _ifc_placement_frame(ent, scale_mm)
    return origin

def _ifc_item_length_and_endpoints(item, origin, scale_mm, seen=None, rot=None):
    if seen is None:
        seen = set()
    if rot is None:
        rot = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    iid = getattr(item, 'id', lambda: id(item))()
    if iid in seen:
        return 0.0, []
    seen.add(iid)
    total = 0.0
    pts_out = []
    try:
        if item.is_a('IfcMappedItem'):
            src = getattr(item, 'MappingSource', None)
            mrep = getattr(src, 'MappedRepresentation', None) if src is not None else None
            sub_origin = origin
            morg = getattr(src, 'MappingOrigin', None) if src is not None else None
            mloc = getattr(morg, 'Location', None) if morg is not None else None
            if mloc and getattr(mloc, 'Coordinates', None):
                sub_origin = _add_pts(sub_origin, _rot_apply(rot, tuple(float(c) * scale_mm for c in mloc.Coordinates[:3])))
            mtgt = getattr(item, 'MappingTarget', None)
            torg = getattr(mtgt, 'LocalOrigin', None) if mtgt is not None else None
            if torg and getattr(torg, 'Coordinates', None):
                sub_origin = _add_pts(sub_origin, _rot_apply(rot, tuple(float(c) * scale_mm for c in torg.Coordinates[:3])))
            for sub in getattr(mrep, 'Items', None) or ():
                l, epts = _ifc_item_length_and_endpoints(sub, sub_origin, scale_mm, seen, rot=rot)
                total += l
                pts_out.extend(epts)
            return total, pts_out
        if item.is_a('IfcBooleanResult'):
            op1 = getattr(item, 'FirstOperand', None)
            if op1 is not None:
                return _ifc_item_length_and_endpoints(op1, origin, scale_mm, seen, rot=rot)
        if item.is_a('IfcExtrudedAreaSolid'):
            d = float(getattr(item, 'Depth', 0.0) or 0.0) * scale_mm
            pos = getattr(item, 'Position', None)
            loc = getattr(pos, 'Location', None) if pos is not None else None
            p0 = origin
            if loc and getattr(loc, 'Coordinates', None):
                lc = tuple(float(c) * scale_mm for c in loc.Coordinates[:3])
                if len(lc) == 2:
                    lc = (lc[0], lc[1], 0.0)
                p0 = _add_pts(origin, _rot_apply(rot, lc))
            edir = getattr(item, 'ExtrudedDirection', None)
            ratios = getattr(edir, 'DirectionRatios', None) if edir is not None else None
            vec = (0.0, 0.0, 1.0)
            if ratios and len(ratios) >= 2:
                rx = float(ratios[0])
                ry = float(ratios[1])
                rz = float(ratios[2]) if len(ratios) > 2 else 0.0
                mag = math.sqrt(rx * rx + ry * ry + rz * rz)
                if mag > 1e-12:
                    vec = (rx / mag, ry / mag, rz / mag)
            wvec = _rot_apply(rot, vec)
            p1 = (p0[0] + wvec[0] * d, p0[1] + wvec[1] * d, p0[2] + wvec[2] * d)
            if d > 0.0:
                total += d
                pts_out.extend([p0, p1])
            return total, pts_out
        if item.is_a('IfcSweptDiskSolid'):
            dir_curve = getattr(item, 'Directrix', None)
            if dir_curve is not None:
                return _ifc_item_length_and_endpoints(dir_curve, origin, scale_mm, seen, rot=rot)
        if item.is_a('IfcPolyline'):
            raw_pts = []
            for pt in (getattr(item, 'Points', None) or ()):
                if getattr(pt, 'Coordinates', None):
                    lc = tuple(float(c) * scale_mm for c in pt.Coordinates[:3])
                    if len(lc) == 2:
                        lc = (lc[0], lc[1], 0.0)
                    raw_pts.append(_add_pts(origin, _rot_apply(rot, lc)))
            for i in range(len(raw_pts) - 1):
                total += _pt_dist(raw_pts[i], raw_pts[i + 1])
            if len(raw_pts) >= 2:
                for i in range(len(raw_pts) - 1):
                    pts_out.extend([raw_pts[i], raw_pts[i + 1]])
            elif raw_pts:
                pts_out.extend([raw_pts[0], raw_pts[0]])
            return total, pts_out
        if item.is_a('IfcIndexedPolyCurve'):
            plist = getattr(item, 'Points', None)
            coords = getattr(plist, 'CoordList', None) or getattr(plist, 'Coords', None) or ()
            raw_pts = [_add_pts(origin, tuple(float(c) * scale_mm for c in pt[:3])) for pt in coords]
            segs = getattr(item, 'Segments', None) or ()
            if segs:
                for seg in segs:
                    idx_list = getattr(seg, 'wrappedValue', None)
                    if isinstance(idx_list, (list, tuple)) and len(idx_list) >= 2:
                        for i in range(len(idx_list) - 1):
                            a_i, b_i = int(idx_list[i]) - 1, int(idx_list[i + 1]) - 1
                            if 0 <= a_i < len(raw_pts) and 0 <= b_i < len(raw_pts):
                                total += _pt_dist(raw_pts[a_i], raw_pts[b_i])
            else:
                for i in range(len(raw_pts) - 1):
                    total += _pt_dist(raw_pts[i], raw_pts[i + 1])
            if raw_pts:
                pts_out.extend([raw_pts[0], raw_pts[-1]])
            return total, pts_out
        if item.is_a('IfcTrimmedCurve'):
            basis = getattr(item, 'BasisCurve', None)
            if basis is not None:
                return _ifc_item_length_and_endpoints(basis, origin, scale_mm, seen)
        if item.is_a('IfcCompositeCurve'):
            for seg in getattr(item, 'Segments', None) or ():
                pc = getattr(seg, 'ParentCurve', None)
                if pc is not None:
                    l, epts = _ifc_item_length_and_endpoints(pc, origin, scale_mm, seen)
                    total += l
                    pts_out.extend(epts)
            return total, pts_out
        if item.is_a('IfcTessellatedFaceSet') or item.is_a('IfcTriangulatedFaceSet'):
            coords_obj = getattr(item, 'Coordinates', None)
            coords = getattr(coords_obj, 'CoordList', None) or ()
            raw_pts = [_add_pts(origin, tuple(float(c) * scale_mm for c in pt[:3])) for pt in coords]
            if len(raw_pts) >= 2:
                xs = [p[0] for p in raw_pts]
                ys = [p[1] for p in raw_pts]
                zs = [p[2] for p in raw_pts]
                p_min = (min(xs), min(ys), min(zs))
                p_max = (max(xs), max(ys), max(zs))
                total += max(abs(p_max[0] - p_min[0]), abs(p_max[1] - p_min[1]), abs(p_max[2] - p_min[2]))
                pts_out.extend([p_min, p_max])
            return total, pts_out
    except Exception:
        pass
    return total, pts_out

def _consumer_label(ent):
    for attr in ('Name', 'Tag', 'GlobalId'):
        v = getattr(ent, attr, None)
        if v is not None and str(v).strip():
            return str(v).strip()
    try:
        return f'#{ent.id()}'
    except Exception:
        return 'consumer'

def _surface_unreached(ids):
    # Names only. No coordinates, target length, or route geometry.
    return sorted((str(s) for s in ids), key=lambda s: (0 if s.upper().startswith('CRAH') else 1, s))

def _check_ifc_text_fallback(txt, label):
    issues = []
    sm = re.search(r"FILE_SCHEMA\s*\(\s*\(\s*'([^']+)'", txt)
    schema = sm.group(1) if sm else '?'
    scale_mm = 1.0
    if re.search(r"IFCSIUNIT\s*\([^)]*'LENGTHUNIT'\s*,\s*\$\s*,\s*\.METRE\.", txt, re.I):
        scale_mm = 1000.0
    elif re.search(r"IFCSIUNIT\s*\([^)]*'LENGTHUNIT'\s*,\s*\.CENTI\.", txt, re.I):
        scale_mm = 10.0

    entities = {}
    for m in re.finditer(r'#(\d+)\s*=\s*(IFC[A-Z0-9_]+)\s*\(([^;]*?)\)\s*;', txt, re.I | re.S):
        entities[int(m.group(1))] = (m.group(2).upper(), m.group(3))

    def _parse_refs(s):
        return [int(x) for x in re.findall(r'#(\d+)', s)]

    def _split_top_args(s):
        args, buf, depth, in_q = [], [], 0, False
        for ch in s:
            if ch == "'":
                in_q = not in_q
                buf.append(ch)
            elif not in_q and ch == '(':
                depth += 1
                buf.append(ch)
            elif not in_q and ch == ')':
                depth = max(0, depth - 1)
                buf.append(ch)
            elif not in_q and depth == 0 and ch == ',':
                args.append(''.join(buf).strip())
                buf = []
            else:
                buf.append(ch)
        if buf:
            args.append(''.join(buf).strip())
        return args

    def _point(pid):
        ent = entities.get(pid)
        if not ent or ent[0] != 'IFCCARTESIANPOINT':
            return None
        nums = [float(x) * scale_mm for x in re.findall(r'[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?', ent[1])]
        if len(nums) >= 2:
            return (nums[0], nums[1], nums[2] if len(nums) > 2 else 0.0)
        return None

    def _placement_frame(pid, depth=0):
        if depth > 10 or pid not in entities:
            return None, ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        tp, body = entities[pid]
        if tp != 'IFCLOCALPLACEMENT':
            return None, ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        args = _split_top_args(body)
        origin = (0.0, 0.0, 0.0)
        parent_rot = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        if len(args) >= 1 and args[0].startswith('#'):
            p_parent, r_parent = _placement_frame(int(args[0][1:]), depth + 1)
            if p_parent is not None:
                origin = p_parent
                parent_rot = r_parent
        rel_t = (0.0, 0.0, 0.0)
        rel_rot = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        if len(args) >= 2 and args[1].startswith('#'):
            ax = entities.get(int(args[1][1:]))
            if ax and ax[0].startswith('IFCAXIS2PLACEMENT'):
                ax_args = _split_top_args(ax[1])
                if ax_args and ax_args[0].startswith('#'):
                    pt = _point(int(ax_args[0][1:]))
                    if pt is not None:
                        rel_t = pt
                az = None
                if len(ax_args) >= 2 and ax_args[1].startswith('#'):
                    d_ent = entities.get(int(ax_args[1][1:]))
                    if d_ent and d_ent[0] == 'IFCDIRECTION':
                        nums = [float(x) for x in re.findall(r'[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?', d_ent[1])]
                        if len(nums) >= 3:
                            az = (nums[0], nums[1], nums[2])
                rx = None
                if len(ax_args) >= 3 and ax_args[2].startswith('#'):
                    d_ent = entities.get(int(ax_args[2][1:]))
                    if d_ent and d_ent[0] == 'IFCDIRECTION':
                        nums = [float(x) for x in re.findall(r'[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?', d_ent[1])]
                        if len(nums) >= 3:
                            rx = (nums[0], nums[1], nums[2])
                rel_rot = _rot_mat_from_axes(az, rx)
        return _add_pts(origin, _rot_apply(parent_rot, rel_t)), _rot_mul(parent_rot, rel_rot)

    def _placement_pos(pid, depth=0):
        pos, _ = _placement_frame(pid, depth)
        return pos

    def _item_len_pts(iid, origin, rot=None):
        if rot is None:
            rot = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        ent = entities.get(iid)
        if not ent:
            return 0.0, []
        tp, body = ent
        args = _split_top_args(body)
        if tp == 'IFCEXTRUDEDAREASOLID':
            try:
                d = float(args[3]) * scale_mm if len(args) >= 4 else 0.0
            except ValueError:
                d = 0.0
            p0 = origin
            if len(args) >= 2 and args[1].startswith('#'):
                ax = entities.get(int(args[1][1:]))
                if ax:
                    ax_args = _split_top_args(ax[1])
                    if ax_args and ax_args[0].startswith('#'):
                        pt = _point(int(ax_args[0][1:]))
                        if pt is not None:
                            p0 = _add_pts(origin, _rot_apply(rot, pt))
            vec = (0.0, 0.0, 1.0)
            if len(args) >= 3 and args[2].startswith('#'):
                d_ent = entities.get(int(args[2][1:]))
                if d_ent and d_ent[0] == 'IFCDIRECTION':
                    nums = [float(x) for x in re.findall(r'[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?', d_ent[1])]
                    if len(nums) >= 2:
                        vec = _norm3((nums[0], nums[1], nums[2] if len(nums) > 2 else 0.0))
            wvec = _rot_apply(rot, vec)
            p1 = (p0[0] + wvec[0] * d, p0[1] + wvec[1] * d, p0[2] + wvec[2] * d)
            return (d, [p0, p1]) if d > 0.0 else (0.0, [])
        if tp == 'IFCPOLYLINE':
            pts = [p for pid in _parse_refs(body) for p in [_point(pid)] if p is not None]
            pts = [_add_pts(origin, _rot_apply(rot, p)) for p in pts]
            l = sum(_pt_dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1))
            epts = []
            for i in range(len(pts) - 1):
                epts.extend([pts[i], pts[i + 1]])
            return l, epts
        if tp == 'IFCSWEPTDISKSOLID' and args and args[0].startswith('#'):
            return _item_len_pts(int(args[0][1:]), origin, rot=rot)
        return 0.0, []

    shapes = len(re.findall(r'=\s*IFCSHAPEREPRESENTATION\b', txt, re.I))
    segs = len(re.findall(r'=\s*IFC(?:FLOW|PIPE|DUCT|CABLE|CABLECARRIER)SEGMENT\b', txt, re.I))
    proxies = len(re.findall(r'=\s*IFCBUILDINGELEMENTPROXY\b', txt, re.I))

    adj = {}
    def _link(a, b):
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)

    for eid, (tp, body) in entities.items():
        if tp in ('IFCRELCONNECTSPORTS', 'IFCRELCONNECTSPORTTOELEMENT', 'IFCRELCONNECTSELEMENTS'):
            refs = _parse_refs(body)
            for i in range(len(refs) - 1):
                _link(refs[i], refs[i + 1])
        elif tp in ('IFCRELNESTS', 'IFCRELAGGREGATES'):
            args = _split_top_args(body)
            if len(args) >= 6:
                rel_o = _parse_refs(args[4])
                rel_m = _parse_refs(args[5])
                for o in rel_o:
                    for m_id in rel_m:
                        _link(o, m_id)

    routed_length_mm = 0.0
    seg_endpoints = []
    seg_pairs = []
    seg_ids = set()
    consumers = []
    seg_types_u = tuple(t.upper() for t in SEGMENT_TYPES)
    fit_types_u = tuple(t.upper() for t in FITTING_TYPES)
    flow_types_u = tuple(t.upper() for t in FLOW_TYPES)
    cons_types_u = tuple(t.upper() for t in CONSUMER_TYPES)
    excl_cons_u = tuple(t.upper() for t in EXCLUDED_CONSUMER_TYPES)

    for eid, (tp, body) in entities.items():
        args = _split_top_args(body)
        origin = (0.0, 0.0, 0.0)
        rot = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        if len(args) >= 6 and args[5].startswith('#'):
            ppos, prot = _placement_frame(int(args[5][1:]))
            if ppos is not None:
                origin = ppos
                rot = prot
        if tp in cons_types_u and tp not in excl_cons_u:
            cid = f'#{eid}'
            if len(args) >= 3 and args[2].startswith("'") and len(args[2]) >= 2:
                nm = args[2].strip("'").strip()
                if nm:
                    cid = nm
            elif len(args) >= 1 and args[0].startswith("'") and len(args[0]) >= 2:
                gid = args[0].strip("'").strip()
                if gid:
                    cid = gid
            cpos = _placement_pos(int(args[5][1:])) if len(args) >= 6 and args[5].startswith('#') else None
            consumers.append((eid, cid, cpos))
        elif tp in seg_types_u or tp in fit_types_u or (segs == 0 and tp in flow_types_u):
            seg_ids.add(eid)
            if len(args) >= 7 and args[6].startswith('#'):
                pds = entities.get(int(args[6][1:]))
                if pds and pds[0] == 'IFCPRODUCTDEFINITIONSHAPE':
                    for rid in _parse_refs(pds[1]):
                        rep = entities.get(rid)
                        if rep and rep[0] == 'IFCSHAPEREPRESENTATION':
                            rep_args = _split_top_args(rep[1])
                            items_str = rep_args[3] if len(rep_args) >= 4 else rep[1]
                            for iid in _parse_refs(items_str):
                                l, epts = _item_len_pts(iid, origin, rot=rot)
                                routed_length_mm += l
                                seg_endpoints.extend(epts)
                                for k in range(0, len(epts) - 1, 2):
                                    seg_pairs.append((epts[k], epts[k + 1]))

    reached_ids = set(seg_ids)
    q = list(seg_ids)
    while q:
        cur = q.pop()
        for nxt in adj.get(cur, ()):
            if nxt not in reached_ids:
                reached_ids.add(nxt)
                q.append(nxt)

    unreached_consumers = []
    for eid, cid, cpos in consumers:
        ok = eid in reached_ids
        if not ok and cpos is not None:
            if seg_pairs:
                if any(_pt_to_seg_dist(cpos, sa, sb)[0] <= 2500.0 for sa, sb in seg_pairs):
                    ok = True
            elif seg_endpoints:
                if any(_pt_dist(cpos, ep) <= 2500.0 for ep in seg_endpoints):
                    ok = True
        if not ok:
            unreached_consumers.append(cid)
    unreached_consumers = _surface_unreached(unreached_consumers)

    connectivity_ok = bool(routed_length_mm > 0.0 and not unreached_consumers)
    if shapes == 0:
        issues.append(f'{label}: IFC contains 0 IfcShapeRepresentation entities (zero 3D geometry)')
    elif cfg['routing_expected'] and segs == 0:
        issues.append(f'{label}: IFC contains 0 typed flow/pipe/duct/cable-carrier segment entities (proxies={proxies})')
    elif cfg['routing_expected']:
        if routed_length_mm <= 0.0:
            issues.append(
                f'{label}: IFC routed_length_mm={routed_length_mm:.1f} <= 0 '
                f'(empty-segment / zero-length IfcFlowSegment/IfcFlowFitting geometry / ERR_CONNECTIVITY)'
            )
        if unreached_consumers:
            issues.append(
                f'{label}: IFC connectivity_ok=False; {len(unreached_consumers)} unreached consumer(s): '
                + ', '.join(unreached_consumers[:25])
            )
    return {
        'kind': 'ifc_text',
        'schema': schema,
        'shapes': shapes,
        'segments': segs,
        'proxies': proxies,
        'routed_length_mm': round(routed_length_mm, 3),
        'unreached_consumers': unreached_consumers,
        'connectivity_ok': connectivity_ok,
    }, issues

def check_ifc(p, label):
    issues = []
    try:
        import ifcopenshell
        f = ifcopenshell.open(str(p))
        scale_mm = _ifc_unit_scale_mm(f)
        prods = f.by_type('IfcProduct')
        by_cls = {}
        non_spatial = 0
        non_spatial_geom = 0
        flow_geom = 0
        seg_geom = 0
        routed_length_mm = 0.0
        seg_endpoints = []
        seg_pairs = []
        seg_ids = set()
        consumers = []

        adj = {}
        def _link(a, b):
            if a is not None and b is not None:
                adj.setdefault(a, set()).add(b)
                adj.setdefault(b, set()).add(a)

        for rel_type in ('IfcRelConnectsPorts', 'IfcRelConnectsPortToElement', 'IfcRelConnectsElements'):
            try:
                for rel in f.by_type(rel_type):
                    vals = [
                        getattr(rel, attr, None)
                        for attr in ('RelatingPort', 'RelatedPort', 'RelatedElement', 'RelatingElement')
                    ]
                    rids = [v.id() for v in vals if v is not None and hasattr(v, 'id')]
                    for i in range(len(rids) - 1):
                        _link(rids[i], rids[i + 1])
            except Exception:
                pass
        for rel_type in ('IfcRelNests', 'IfcRelAggregates'):
            try:
                for rel in f.by_type(rel_type):
                    ro = getattr(rel, 'RelatingObject', None)
                    if ro is not None and hasattr(ro, 'id'):
                        for obj in getattr(rel, 'RelatedObjects', None) or ():
                            if hasattr(obj, 'id'):
                                _link(ro.id(), obj.id())
            except Exception:
                pass

        for e in prods:
            cls = e.is_a()
            by_cls[cls] = by_cls.get(cls, 0) + 1
            if cls in SPATIAL_TYPES:
                continue
            non_spatial += 1
            is_excl_consumer = any(
                (lambda ct: (e.is_a(ct) if hasattr(e, 'is_a') else False))(ct)
                for ct in EXCLUDED_CONSUMER_TYPES
            )
            is_consumer = (not is_excl_consumer) and any(
                (lambda ct: (e.is_a(ct) if hasattr(e, 'is_a') else False))(ct)
                for ct in CONSUMER_TYPES
            )
            if is_consumer:
                cpos = _ifc_placement_origin(e, scale_mm) if getattr(e, 'ObjectPlacement', None) is not None else None
                consumers.append((e.id(), _consumer_label(e), cpos))
            rep = getattr(e, 'Representation', None)
            reps = getattr(rep, 'Representations', None) if rep is not None else None
            has_geom = bool(reps and any(bool(getattr(r, 'Items', None)) for r in reps))
            if has_geom:
                non_spatial_geom += 1
                is_flow = False
                for ft in FLOW_TYPES:
                    try:
                        if e.is_a(ft):
                            is_flow = True
                            break
                    except RuntimeError:
                        pass
                if is_flow:
                    flow_geom += 1
                is_seg = False
                for st in SEGMENT_TYPES:
                    try:
                        if e.is_a(st):
                            is_seg = True
                            break
                    except RuntimeError:
                        pass
                is_fit = False
                for ft_name in FITTING_TYPES:
                    try:
                        if e.is_a(ft_name):
                            is_fit = True
                            break
                    except RuntimeError:
                        pass
                if is_seg:
                    seg_geom += 1
                    seg_ids.add(e.id())
                elif is_fit:
                    seg_ids.add(e.id())
                if is_seg or is_fit or (not is_consumer and not is_excl_consumer and is_flow):
                    origin, rot = _ifc_placement_frame(e, scale_mm)
                    ent_len = 0.0
                    ent_pts = []
                    for r in reps or ():
                        for item in getattr(r, 'Items', None) or ():
                            l, epts = _ifc_item_length_and_endpoints(item, origin, scale_mm, rot=rot)
                            ent_len += l
                            ent_pts.extend(epts)
                    if (is_seg or is_fit) and ent_len > 0.0:
                        routed_length_mm += ent_len
                        seg_endpoints.extend(ent_pts)
                        for k in range(0, len(ent_pts) - 1, 2):
                            seg_pairs.append((ent_pts[k], ent_pts[k + 1]))
                    elif (not is_seg and not is_fit) and seg_geom == 0 and ent_len > 0.0:
                        routed_length_mm += ent_len
                        seg_endpoints.extend(ent_pts)
                        for k in range(0, len(ent_pts) - 1, 2):
                            seg_pairs.append((ent_pts[k], ent_pts[k + 1]))

        reached_ids = set(seg_ids)
        q = list(seg_ids)
        while q:
            cur = q.pop()
            for nxt in adj.get(cur, ()):
                if nxt not in reached_ids:
                    reached_ids.add(nxt)
                    q.append(nxt)

        unreached_consumers = []
        for cid_int, cid_label, cpos in consumers:
            ok = cid_int in reached_ids
            if not ok and cpos is not None:
                if seg_pairs:
                    if any(_pt_to_seg_dist(cpos, sa, sb)[0] <= 2500.0 for sa, sb in seg_pairs):
                        ok = True
                elif seg_endpoints:
                    if any(_pt_dist(cpos, ep) <= 2500.0 for ep in seg_endpoints):
                        ok = True
            if not ok:
                unreached_consumers.append(cid_label)
        unreached_consumers = _surface_unreached(unreached_consumers)

        connectivity_ok = bool(routed_length_mm > 0.0 and not unreached_consumers)
        if not prods or non_spatial == 0:
            issues.append(f'{label}: IFC has 0 non-spatial IfcProduct entities (classes={by_cls})')
        elif non_spatial_geom == 0:
            issues.append(
                f'{label}: ALL {non_spatial} non-spatial IFC product(s) have Representation=None / zero 3D geometry '
                f'(placement-only stubs give zero bounding box / zero routed length; classes={by_cls})'
            )
        elif cfg['routing_expected'] and flow_geom == 0 and seg_geom == 0:
            issues.append(
                f'{label}: 0 typed flow/segment entities (IfcFlowSegment/IfcPipeSegment/IfcCableCarrierSegment/IfcDuctSegment) '
                f'with 3D geometry (classes={by_cls}). Do not emit placement-only or IfcBuildingElementProxy stubs for routed segments!'
            )
        elif cfg['routing_expected']:
            if routed_length_mm <= 0.0:
                issues.append(
                    f'{label}: IFC routed_length_mm={routed_length_mm:.1f} <= 0 '
                    f'(empty-segment / zero-length IfcFlowSegment/IfcFlowFitting geometry / ERR_CONNECTIVITY)'
                )
            if unreached_consumers:
                issues.append(
                    f'{label}: IFC connectivity_ok=False; {len(unreached_consumers)} unreached consumer(s): '
                    + ', '.join(unreached_consumers[:25])
                )
        aabb_clashes = 0
        try:
            from harness.cgr_oracle import check_ifc_aabbs as _cgr_check_ifc_aabbs
            _crep = _cgr_check_ifc_aabbs(p, tol_mm=2.0, top_k=5, mep_vertical_gap_mm=300.0)
            aabb_clashes = int(getattr(_crep, 'total_clashes', 0) or 0)
            if aabb_clashes > 0 and getattr(_crep, 'top_clashes', None):
                _samples = '; '.join(
                    f'{c.id_a} x {c.id_b} (overlap={c.overlap_mm}mm)'
                    for c in _crep.top_clashes[:3]
                )
                issues.append(
                    f'{label}: IFC hard AABB clash(es) detected: {aabb_clashes} pair(s) [{_samples}]'
                )
        except Exception:
            pass
        return {
            'kind': 'ifc',
            'schema': f.schema,
            'total_products': len(prods),
            'non_spatial_products': non_spatial,
            'non_spatial_with_geometry': non_spatial_geom,
            'flow_with_geometry': flow_geom,
            'segments_with_geometry': seg_geom,
            'routed_length_mm': round(routed_length_mm, 3),
            'unreached_consumers': unreached_consumers,
            'connectivity_ok': connectivity_ok,
            'aabb_clashes': aabb_clashes,
            'classes': by_cls,
        }, issues
    except ImportError:
        txt = p.read_text('latin-1', errors='ignore')
        return _check_ifc_text_fallback(txt, label)
    except Exception as e:
        issues.append(f'{label}: failed to inspect IFC ({e})')
        return {'kind': 'ifc', 'error': str(e)}, issues
"""


_SELF_CHECK_BODY = r"""
META_TEXT_NAMES = {'manifest.txt', 'version.txt', 'checksums.txt', 'sha256.txt', 'metadata.txt'}

def _cell_nonfinite(v):
    if isinstance(v, bool) or isinstance(v, int):
        return False
    if isinstance(v, float):
        return not math.isfinite(v)
    if isinstance(v, str):
        return v.strip().lower() in {'inf', '-inf', '+inf', 'infinity', '-infinity', '+infinity', 'nan'}
    return False

def _norm_scalar_key(raw_key):
    s = re.sub(r'[^a-z0-9]+', '_', str(raw_key or '').strip().lower()).strip('_')
    return s

def _as_finite_float(v):
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v) if math.isfinite(float(v)) else None
    if isinstance(v, str):
        s = v.strip().replace(',', '').lstrip('$')
        if not s:
            return None
        try:
            fv = float(s)
            return fv if math.isfinite(fv) else None
        except ValueError:
            return None
    return None

def _extract_text_scalars(text):
    scalars = {}
    for m in re.finditer(
        r'\b([A-Za-z][A-Za-z0-9_ ]{2,36})\s*[:=]\s*\$?\s*([-+]?\d[\d,]*(?:\.\d+)?)\b',
        text or '',
    ):
        k = _norm_scalar_key(m.group(1))
        if not k or len(k) < 3:
            continue
        fv = _as_finite_float(m.group(2))
        if fv is not None and any(tok in k for tok in ('cost', 'shear', 'chord', 'drift', 'util', 'ratio', 'length', 'area', 'force', 'load', 'moment', 'pressure')):
            scalars[k] = fv
    return scalars

def check_xlsx_bytes(raw_bytes, label):
    issues = []
    sheet_info = {}
    empty_sheets = []
    scalars = {}
    seen_scenarios = set()
    cost_bound = cfg.get('cost_bound')
    expected_scenarios = [str(s).strip() for s in (cfg.get('expected_scenarios') or []) if str(s).strip()]
    try:
        import openpyxl
        wb_f = openpyxl.load_workbook(io.BytesIO(raw_bytes), read_only=True, data_only=False)
        wb_v = openpyxl.load_workbook(io.BytesIO(raw_bytes), read_only=True, data_only=True)
        if not wb_f.sheetnames:
            issues.append(f'{label}: workbook has 0 sheets')
        total_data_rows = 0
        skeleton_sheets = 0
        for sname in wb_f.sheetnames:
            ws_f = wb_f[sname]
            ws_v = wb_v[sname]
            non_empty_rows = 0
            err_hits = []
            nonfinite_hits = []
            bound_hits = []
            headers = []
            sheet_l = sname.lower()
            is_design_basis = any(kw in sheet_l for kw in ('designbasis', 'design_basis', 'design basis'))
            is_scenario_sheet = any(kw in sheet_l for kw in ('scenario', 'loadcase', 'load_case', 'drift', 'calc', 'summary', 'cost'))
            blank_db_params = []
            blank_scenarios = 0
            for r_idx, row in enumerate(ws_f.iter_rows(values_only=True), start=1):
                if any(v is not None and str(v).strip() != '' for v in row):
                    non_empty_rows += 1
                    if r_idx == 1:
                        headers = [str(v).strip().lower() if v is not None else '' for v in row]
                if len(nonfinite_hits) < 5:
                    for c_idx, v in enumerate(row, start=1):
                        if _cell_nonfinite(v):
                            hit = f'{sname}!R{r_idx}C{c_idx}={v}'
                            if hit not in nonfinite_hits:
                                nonfinite_hits.append(hit)
                            if len(nonfinite_hits) >= 5:
                                break
                if non_empty_rows >= 5000:
                    break
            scen_cols = [idx for idx, h in enumerate(headers) if any(k in h for k in ('scenario', 'loadcase', 'load_case', 'case_id'))]
            cost_cols = [idx for idx, h in enumerate(headers) if any(k in h for k in ('cost', 'capex', 'npv', 'price')) and 'unit' not in h]
            ratio_cols = [idx for idx, h in enumerate(headers) if any(k in h for k in ('ratio', 'util', 'dc_', 'demand_capacity', 'drift', 'defl'))]
            phys_cols = [
                idx for idx, h in enumerate(headers)
                if any(k in h for k in ('line_load', 'unit_shear', 'shear', 'reaction', 'force', 'moment', 'drift', 'deflection', 'defl', 'pressure', 'qz', 'qh', 'demand', 'stress', 'velocity', 'flow_rate', 'flow_gpm', 'flow_cfs', 'head_loss', 'headloss', 'settlement'))
                and not any(ex in h for ex in ('station', 'ratio', 'limit', 'allowable', 'capacity', 'factor', 'coord', 'offset'))
            ]
            phys_counts = {pc: [0, 0] for pc in phys_cols}
            is_reg_sheet = any(kw in sheet_l for kw in ('register', 'constraint'))
            reg_val_idx = next((idx for idx, h in enumerate(headers) if h in ('value', 'val')), None)
            reg_superseded_rows = []
            reg_zero_phys_rows = []
            reg_phys_kws = ('ke', 'qh', 'qz', 'shear', 'drift', 'deflection', 'line_load', 'line load', 'chord', 'reaction')
            for r_idx, row in enumerate(ws_v.iter_rows(values_only=True), start=1):
                for c_idx, v in enumerate(row, start=1):
                    if isinstance(v, str) and any(tok in v for tok in ERROR_TOKENS):
                        err_hits.append(f'{sname}!R{r_idx}C{c_idx}={v}')
                        if len(err_hits) >= 5:
                            break
                    if _cell_nonfinite(v):
                        hit = f'{sname}!R{r_idx}C{c_idx}={v}'
                        if hit not in nonfinite_hits:
                            nonfinite_hits.append(hit)
                    if r_idx > 1 and isinstance(v, str):
                        for sc_tok in expected_scenarios:
                            if sc_tok in v:
                                seen_scenarios.add(sc_tok)
                    if len(err_hits) >= 5 and len(nonfinite_hits) >= 5:
                        break
                if r_idx > 1 and any(v is not None and str(v).strip() != '' for v in row):
                    if is_design_basis and len(row) >= 2:
                        p_name = str(row[0] or '').strip()
                        p_val = row[1]
                        if p_name and (p_val is None or str(p_val).strip() == '' or str(p_val).strip().upper() in ('TBD', 'TODO', 'N/A', 'NONE', '--')):
                            blank_db_params.append(p_name)
                        if p_name:
                            fv = _as_finite_float(p_val)
                            if fv is not None:
                                scalars[_norm_scalar_key(p_name)] = fv
                    for sc_col in scen_cols:
                        if sc_col < len(row):
                            sv = str(row[sc_col] or '').strip()
                            if not sv or sv.upper() in ('TBD', 'TODO', 'NONE', '--'):
                                blank_scenarios += 1
                            else:
                                seen_scenarios.add(sv)
                    for cc in cost_cols:
                        if cc < len(row):
                            if _cell_nonfinite(row[cc]):
                                bound_hits.append(f'{sname}!R{r_idx}C{cc + 1}=non-finite cost (require cost < inf)')
                            fv = _as_finite_float(row[cc])
                            if fv is not None and cost_bound is not None and fv >= float(cost_bound):
                                bound_hits.append(f'{sname}!R{r_idx}C{cc + 1}={fv} >= bound {cost_bound}')
                    for rc in ratio_cols:
                        if rc < len(row):
                            if _cell_nonfinite(row[rc]):
                                bound_hits.append(f'{sname}!R{r_idx}C{rc + 1}=non-finite deflection/ratio')
                            sv = str(row[rc] or '').strip().lower()
                            if sv in ('tbd', 'todo', 'n/a', '--'):
                                bound_hits.append(f'{sname}!R{r_idx}C{rc + 1}={sv}')
                    for pc in phys_cols:
                        if pc < len(row):
                            fv = _as_finite_float(row[pc])
                            if fv is not None:
                                phys_counts[pc][0] += 1
                                if abs(fv) > 0.0:
                                    phys_counts[pc][1] += 1
                    if is_reg_sheet:
                        row_txt = ' '.join(str(c) for c in row if c is not None).lower()
                        if 'superseded' in row_txt and len(reg_superseded_rows) < 5:
                            reg_superseded_rows.append(f'R{r_idx}')
                        if reg_val_idx is not None and reg_val_idx < len(row):
                            rv_f = _as_finite_float(row[reg_val_idx])
                            if rv_f is not None and abs(rv_f) <= 1e-3 and any(pk in row_txt for pk in reg_phys_kws) and len(reg_zero_phys_rows) < 5:
                                reg_zero_phys_rows.append(f'R{r_idx}={row[reg_val_idx]}')
                if r_idx >= 5000:
                    break
            data_rows = max(0, non_empty_rows - 1) if non_empty_rows > 0 else 0
            total_data_rows += data_rows
            sheet_info[sname] = {'non_empty_rows': non_empty_rows, 'data_rows': data_rows, 'headers': headers}
            for pc, (num_cnt, nz_cnt) in phys_counts.items():
                if num_cnt >= 1 and nz_cnt == 0:
                    issues.append(
                        f'{label} sheet {sname}: all-zero physics column "{headers[pc]}" ({num_cnt} numeric row(s) all == 0); '
                        f'verify load/elevation/stiffness inputs (e.g. Ke/Kz/pressure)'
                    )
            if reg_superseded_rows:
                issues.append(f'{label} sheet {sname}: register row(s) cite SUPERSEDED document: {reg_superseded_rows}')
            if reg_zero_phys_rows:
                issues.append(f'{label} sheet {sname}: register row(s) cite near-zero physics value: {reg_zero_phys_rows}')
            if data_rows == 0:
                empty_sheets.append(sname)
            if data_rows <= 1:
                skeleton_sheets += 1
            if any(kw in sheet_l for kw in ('register', 'constraint')) and data_rows < 8:
                issues.append(
                    f'{label} sheet {sname}: only {data_rows} data row(s) populated; '
                    f'register/constraint sheets need at least 8 non-trivial clause rows'
                )
            elif any(kw in sheet_l for kw in ('requirement', 'schedule')) and data_rows < 3:
                issues.append(
                    f'{label} sheet {sname}: only {data_rows} data row(s) populated; '
                    f'extract and populate all applicable requirements/items'
                )
            if is_design_basis and blank_db_params:
                issues.append(f'{label} sheet {sname}: unpopulated DesignBasis parameter(s): {blank_db_params[:5]}')
            if (is_design_basis or is_scenario_sheet) and blank_scenarios > 0:
                issues.append(f'{label} sheet {sname}: {blank_scenarios} row(s) have blank/placeholder scenario IDs')
            if err_hits:
                issues.append(f'{label} sheet {sname}: cached formula error(s): {err_hits}')
            if nonfinite_hits:
                issues.append(f'{label} sheet {sname}: non-finite value(s): {nonfinite_hits}')
            if bound_hits:
                issues.append(f'{label} sheet {sname}: cost/ratio bound violation(s): {bound_hits[:5]}')
        n_sheets = len(wb_f.sheetnames)
        if wb_f.sheetnames and total_data_rows == 0:
            issues.append(f'{label}: all sheets are empty or header-only (0 data rows)')
        if n_sheets >= 2 and empty_sheets:
            listed = empty_sheets[:8]
            more = f' (+{len(empty_sheets) - 8} more)' if len(empty_sheets) > 8 else ''
            issues.append(
                f'{label}: {len(empty_sheets)}/{n_sheets} empty/header-only sheet(s) '
                f'(data_rows=0): {listed}{more}'
            )
        if n_sheets >= 4 and (skeleton_sheets / n_sheets) >= 0.5:
            issues.append(
                f'{label}: {skeleton_sheets}/{n_sheets} sheets have <= 1 data row; '
                f'workbook appears to contain minimal 1-row placeholder stubs and must be populated '
                f'with complete computed engineering results across all sheets/scenarios before finalizing'
            )
        wb_f.close()
        wb_v.close()
        try:
            with zipfile.ZipFile(io.BytesIO(raw_bytes), 'r') as zf:
                for wf in zf.namelist():
                    if wf.startswith('xl/worksheets/') and wf.endswith('.xml'):
                        xml = zf.read(wf).decode('utf-8', 'replace')
                        if re.search(r'>\s*[+-]?(?:inf(?:inity)?|nan)\s*<', xml, re.I):
                            issues.append(f'{label} {wf}: non-finite cell value in worksheet XML')
                            break
        except Exception:
            pass
        return {
            'kind': 'xlsx',
            'sheets': sheet_info,
            'empty_sheets': empty_sheets,
            'seen_scenarios': sorted(seen_scenarios),
            'scalars': scalars,
        }, issues
    except ImportError:
        try:
            with zipfile.ZipFile(io.BytesIO(raw_bytes), 'r') as zf:
                names = zf.namelist()
                ws_files = [n for n in names if n.startswith('xl/worksheets/') and n.endswith('.xml')]
                if not ws_files:
                    issues.append(f'{label}: missing xl/worksheets XML')
                for wf in ws_files:
                    xml = zf.read(wf).decode('utf-8', 'replace')
                    for tok in ERROR_TOKENS:
                        if tok in xml:
                            issues.append(f'{label} {wf}: formula error token {tok}')
                            break
                    if re.search(r'>\s*[+-]?(?:inf(?:inity)?|nan)\s*<', xml, re.I):
                        issues.append(f'{label} {wf}: non-finite cell value')
                return {'kind': 'xlsx_xml', 'worksheets': len(ws_files), 'seen_scenarios': [], 'scalars': {}}, issues
        except Exception as e:
            issues.append(f'{label}: invalid xlsx archive ({e})')
            return {'kind': 'xlsx', 'error': str(e)}, issues
    except Exception as e:
        issues.append(f'{label}: failed to parse xlsx ({e})')
        return {'kind': 'xlsx', 'error': str(e)}, issues

def check_json_text(text, label):
    issues = []
    scalars = {}
    seen_scenarios = set()
    for m in re.finditer(
        r'["\']?([A-Za-z][A-Za-z0-9_ ]{0,40}(?:cost|defl\w*|drift\w*|ratio|util\w*)[A-Za-z0-9_ ]{0,20})["\']?\s*[:=]\s*["\']?([+-]?(?:inf(?:inity)?|nan))["\']?\b',
        text or '',
        re.I,
    ):
        issues.append(
            f'{label}: non-finite scalar {m.group(1).strip()}={m.group(2)} (require cost < inf and finite deflection/ratio)'
        )
    cost_bound = cfg.get('cost_bound')
    expected_scenarios = [str(s).strip() for s in (cfg.get('expected_scenarios') or []) if str(s).strip()]
    try:
        obj = json.loads(text)
        if obj in ({}, [], None, ''):
            issues.append(f'{label}: JSON content is empty ({type(obj).__name__})')
            return {'kind': 'json', 'type': type(obj).__name__, 'len': 0, 'seen_scenarios': [], 'scalars': {}}, issues

        nonfinite_keys = []
        bound_hits = []
        schema_issues = []

        def _walk(node, path=''):
            if isinstance(node, dict):
                for k, v in node.items():
                    kl = str(k).lower()
                    sub = f'{path}.{k}' if path else str(k)
                    if kl in ('designbasis', 'design_basis') and v in ({}, [], None, ''):
                        schema_issues.append(f'{sub}: DesignBasis is empty')
                    if kl == 'scenarios':
                        if isinstance(v, list):
                            if not v:
                                schema_issues.append(f'{sub}: scenarios list is empty')
                            for idx, item in enumerate(v):
                                if isinstance(item, dict):
                                    sid = None
                                    for sk in ('scenario_id', 'id', 'name', 'case', 'scenario'):
                                        if item.get(sk) is not None and str(item.get(sk)).strip():
                                            sid = str(item.get(sk)).strip()
                                            break
                                    if not sid:
                                        schema_issues.append(f'{sub}[{idx}]: missing scenario ID')
                                    else:
                                        seen_scenarios.add(sid)
                        elif isinstance(v, dict):
                            if not v:
                                schema_issues.append(f'{sub}: scenarios map is empty')
                            for sk in v.keys():
                                if str(sk).strip():
                                    seen_scenarios.add(str(sk).strip())
                    if _cell_nonfinite(v):
                        nonfinite_keys.append(f'{sub}={v}')
                    elif isinstance(v, (int, float)) and not isinstance(v, bool):
                        fv = float(v)
                        if any(tok in kl for tok in ('cost', 'capex', 'npv')) and cost_bound is not None and fv >= float(cost_bound):
                            bound_hits.append(f'{sub}={fv} >= bound {cost_bound}')
                        if any(tok in kl for tok in ('cost', 'shear', 'chord', 'drift', 'util', 'ratio', 'length', 'area', 'force', 'moment')):
                            scalars[_norm_scalar_key(k)] = fv
                    else:
                        _walk(v, sub)
            elif isinstance(node, list):
                for idx, item in enumerate(node[:500]):
                    _walk(item, f'{path}[{idx}]')

        _walk(obj)
        for tok in expected_scenarios:
            if tok in text:
                seen_scenarios.add(tok)
        if nonfinite_keys:
            issues.append(f'{label}: non-finite numeric value(s): {nonfinite_keys[:5]}')
        if bound_hits:
            issues.append(f'{label}: cost bound violation(s): {bound_hits[:5]}')
        for si in schema_issues[:5]:
            issues.append(f'{label}: {si}')
        return {
            'kind': 'json',
            'type': type(obj).__name__,
            'len': len(obj) if hasattr(obj, '__len__') else 1,
            'seen_scenarios': sorted(seen_scenarios),
            'scalars': scalars,
        }, issues
    except Exception as e:
        issues.append(f'{label}: invalid JSON ({e})')
        return {'kind': 'json', 'error': str(e)}, issues

def check_csv_text(text, label, delim=','):
    issues = []
    try:
        rows = [r for r in csv.reader(io.StringIO(text), delimiter=delim) if any(c.strip() for c in r)]
        if len(rows) <= 1:
            issues.append(f'{label}: CSV has {len(rows)} non-empty row(s) (missing data rows)')
        return {'kind': 'csv', 'rows': len(rows)}, issues
    except Exception as e:
        issues.append(f'{label}: invalid CSV ({e})')
        return {'kind': 'csv', 'error': str(e)}, issues

def check_dxf_bytes(raw_bytes, label):
    issues = []
    scalars = {}
    if not raw_bytes or len(raw_bytes) < 60:
        issues.append(f'{label}: DXF file is empty or stub ({len(raw_bytes)} bytes)')
        return {'kind': 'dxf', 'entities': 0, 'scalars': {}}, issues
    try:
        import ezdxf
        doc = ezdxf.read(io.StringIO(raw_bytes.decode('utf-8', 'replace')))
        cnt = 0
        texts = []
        for ent in doc.modelspace():
            cnt += 1
            t = ent.dxftype()
            if t in ('TEXT', 'MTEXT'):
                val = getattr(ent.dxf, 'text', '') if t == 'TEXT' else getattr(ent, 'text', '')
                if val:
                    texts.append(str(val))
        if cnt == 0:
            issues.append(f'{label}: DXF modelspace has 0 entities')
        scalars = _extract_text_scalars('\n'.join(texts))
        return {'kind': 'dxf', 'entities': cnt, 'scalars': scalars}, issues
    except ImportError:
        txt = raw_bytes.decode('latin-1', 'ignore')
        up = txt.upper()
        if 'SECTION' not in up or 'ENTITIES' not in up:
            issues.append(f'{label}: DXF missing SECTION/ENTITIES')
            return {'kind': 'dxf', 'entities': 0, 'scalars': {}}, issues
        lines = txt.splitlines()
        in_ent = False
        cnt = 0
        texts = []
        i = 0
        while i + 1 < len(lines):
            c, v = lines[i].strip(), lines[i + 1].strip()
            if c == '2' and v.upper() == 'ENTITIES':
                in_ent = True
            elif c == '0' and v.upper() == 'ENDSEC':
                in_ent = False
            elif in_ent and c == '0' and v:
                cnt += 1
            elif in_ent and c in ('1', '3') and v:
                texts.append(v)
            i += 2
        if cnt == 0:
            issues.append(f'{label}: DXF ENTITIES section has 0 entities')
        scalars = _extract_text_scalars('\n'.join(texts))
        return {'kind': 'dxf', 'entities': cnt, 'scalars': scalars}, issues
    except Exception as e:
        issues.append(f'{label}: invalid DXF ({e})')
        return {'kind': 'dxf', 'error': str(e), 'scalars': {}}, issues

def check_pdf_bytes(raw_bytes, label):
    issues = []
    scalars = {}
    if not raw_bytes or len(raw_bytes) < 120 or b'%PDF' not in raw_bytes[:1024]:
        issues.append(f'{label}: PDF is invalid or stub ({len(raw_bytes)} bytes)')
        return {'kind': 'pdf', 'pages': 0, 'scalars': {}}, issues
    text_buf = ''
    pages = 0
    for mod_name in ('pymupdf', 'fitz'):
        try:
            import importlib
            mod = importlib.import_module(mod_name)
            doc = mod.open(stream=raw_bytes, filetype='pdf')
            pages = len(doc)
            text_buf = '\n'.join((doc[i].get_text() or '') for i in range(min(10, pages)))
            doc.close()
            break
        except Exception:
            pass
    if pages == 0:
        try:
            import pypdf
            r = pypdf.PdfReader(io.BytesIO(raw_bytes))
            pages = len(r.pages)
            text_buf = '\n'.join((r.pages[i].extract_text() or '') for i in range(min(10, pages)))
        except Exception:
            pass
    if pages == 0:
        raw_txt = raw_bytes.decode('latin-1', 'ignore')
        pages = len(re.findall(r'/Type\s*/Page\b', raw_txt))
        text_buf = raw_txt
        if pages == 0 and len(raw_bytes) >= 200:
            pages = 1
    if pages == 0:
        issues.append(f'{label}: PDF contains 0 pages')
    scalars = _extract_text_scalars(text_buf)
    return {'kind': 'pdf', 'pages': pages, 'scalars': scalars}, issues

def check_zip(p, label):
    issues = []
    members_meta = {}
    scalars_by_ext = {}
    all_seen_scenarios = set()
    try:
        with zipfile.ZipFile(p, 'r') as zf:
            bad = zf.testzip()
            if bad is not None:
                issues.append(f'{label}: corrupt zip member {bad}')
            infos = [i for i in zf.infolist() if not i.filename.endswith('/')]
            if not infos:
                issues.append(f'{label}: zip archive is empty (0 files)')
            zero_bytes = [i.filename for i in infos if i.file_size == 0]
            if zero_bytes:
                issues.append(f'{label}: 0-byte zip member(s): {zero_bytes[:5]}')
            present_exts = set()
            xlsx_headers_by_member = {}
            dxf_texts_by_member = {}
            for info in infos[:40]:
                members_meta[info.filename] = info.file_size
                low = info.filename.lower()
                if '.' in low.rsplit('/', 1)[-1]:
                    present_exts.add('.' + low.rsplit('.', 1)[-1])
                if info.file_size > 0 and info.file_size <= 20_000_000:
                    base_low = low.rsplit('/', 1)[-1]
                    if low.endswith(('.md', '.txt')) and base_low not in META_TEXT_NAMES and info.file_size < 400:
                        issues.append(
                            f'{label}!{info.filename}: report/memo member is a stub ({info.file_size} bytes); '
                            f'populate with full engineering documentation and calculations'
                        )
                    elif low.endswith(('.xlsx', '.xlsm')):
                        sub_meta, sub_iss = check_xlsx_bytes(zf.read(info.filename), f'{label}!{info.filename}')
                        issues.extend(sub_iss)
                        all_seen_scenarios.update(sub_meta.get('seen_scenarios') or ())
                        if isinstance(sub_meta.get('sheets'), dict):
                            xlsx_headers_by_member[base_low] = sub_meta['sheets']
                        if sub_meta.get('scalars'):
                            scalars_by_ext.setdefault('.xlsx', {}).update(sub_meta['scalars'])
                    elif low.endswith('.json'):
                        sub_meta, sub_iss = check_json_text(zf.read(info.filename).decode('utf-8', 'replace'), f'{label}!{info.filename}')
                        issues.extend(sub_iss)
                        all_seen_scenarios.update(sub_meta.get('seen_scenarios') or ())
                        if sub_meta.get('scalars'):
                            scalars_by_ext.setdefault('.json', {}).update(sub_meta['scalars'])
                    elif low.endswith(('.csv', '.tsv')):
                        _, sub_iss = check_csv_text(zf.read(info.filename).decode('utf-8', 'replace'), f'{label}!{info.filename}', '\t' if low.endswith('.tsv') else ',')
                        issues.extend(sub_iss)
                    elif low.endswith('.dxf'):
                        dxf_raw = zf.read(info.filename)
                        sub_meta, sub_iss = check_dxf_bytes(dxf_raw, f'{label}!{info.filename}')
                        issues.extend(sub_iss)
                        dxf_texts_by_member[base_low] = dxf_raw.decode('latin-1', errors='ignore')
                        if sub_meta.get('scalars'):
                            scalars_by_ext.setdefault('.dxf', {}).update(sub_meta['scalars'])
                    elif low.endswith('.pdf'):
                        sub_meta, sub_iss = check_pdf_bytes(zf.read(info.filename), f'{label}!{info.filename}')
                        issues.extend(sub_iss)
                        if sub_meta.get('scalars'):
                            scalars_by_ext.setdefault('.pdf', {}).update(sub_meta['scalars'])

            req_exts = [str(e).lower() for e in (cfg.get('expected_extensions') or []) if str(e).strip()]
            if req_exts:
                missing_exts = [e for e in req_exts if e not in present_exts]
                if missing_exts:
                    issues.append(
                        f'{label}: missing expected artifact extension(s) {missing_exts} in zip '
                        f'(present={sorted(present_exts)})'
                    )

            exp_scens = [str(s).strip() for s in (cfg.get('expected_scenarios') or []) if str(s).strip()]
            if exp_scens:
                missing_scens = [s for s in exp_scens if s not in all_seen_scenarios]
                if missing_scens:
                    issues.append(
                        f'{label}: missing expected scenario ID(s) {missing_scens[:10]} across workbook/JSON members'
                    )

            all_keys = set()
            for sc_map in scalars_by_ext.values():
                all_keys.update(sc_map.keys())
            for sk in sorted(all_keys):
                vals = [(ext, sc_map[sk]) for ext, sc_map in sorted(scalars_by_ext.items()) if sk in sc_map]
                if len(vals) >= 2:
                    ref_ext, ref_val = vals[0]
                    for oth_ext, oth_val in vals[1:]:
                        denom = max(abs(ref_val), abs(oth_val), 1e-9)
                        if abs(ref_val - oth_val) > 1e-3 and (abs(ref_val - oth_val) / denom) > 0.05:
                            issues.append(
                                f'{label}: [CROSS-ARTIFACT-PARITY] scalar "{sk}" disagrees between '
                                f'{ref_ext}={ref_val} and {oth_ext}={oth_val}'
                            )
            for td in (p.parent.parent / 'templates', p.parent / 'templates'):
                if not td.is_dir():
                    continue
                for tp in sorted(td.iterdir()):
                    tname_low = tp.name.lower()
                    if 'template' not in tname_low:
                        continue
                    stem_norm = re.sub(r'[_-]?template$', '', tp.stem, flags=re.I).lower()
                    if tp.suffix.lower() in ('.xlsx', '.xlsm'):
                        matched_member = next(
                            (m for m in xlsx_headers_by_member if m.rsplit('.', 1)[0] == stem_norm),
                            None,
                        )
                        if matched_member is not None:
                            t_meta, _ = check_xlsx_bytes(tp.read_bytes(), tp.name)
                            t_sheets = t_meta.get('sheets') or {}
                            sub_sheets = xlsx_headers_by_member[matched_member]
                            for t_sname, t_info in t_sheets.items():
                                if t_sname not in sub_sheets:
                                    issues.append(f'{label}!{matched_member}: missing template sheet "{t_sname}" from {tp.name}')
                                    continue
                                t_hdrs = [h for h in (t_info.get('headers') or []) if h]
                                s_hdrs = set(sub_sheets[t_sname].get('headers') or [])
                                miss_cols = [h for h in t_hdrs if h not in s_hdrs]
                                if miss_cols:
                                    issues.append(f'{label}!{matched_member} sheet {t_sname}: missing template column(s) {miss_cols[:6]}')
                    elif tp.suffix.lower() == '.dxf' and dxf_texts_by_member:
                        t_txt = tp.read_text('utf-8', 'replace')
                        req_layers = sorted({
                            m.strip()
                            for m in re.findall(r'AcDbLayerTableRecord\s*\r?\n\s*2\s*\r?\n([^\r\n]+)', t_txt)
                            if m.strip() and m.strip().lower() not in ('0', 'defpoints')
                        })
                        if req_layers:
                            matched_dxf = next(
                                (m for m in dxf_texts_by_member if m.rsplit('.', 1)[0] == stem_norm),
                                next(iter(dxf_texts_by_member)),
                            )
                            sub_dxf_txt = dxf_texts_by_member[matched_dxf]
                            miss_layers = [ly for ly in req_layers if ly not in sub_dxf_txt]
                            if miss_layers:
                                issues.append(f'{label}!{matched_dxf}: missing template DXF layer(s) {miss_layers[:6]}')
                break
            return {
                'kind': 'zip',
                'file_count': len(infos),
                'members': members_meta,
                'extensions': sorted(present_exts),
                'seen_scenarios': sorted(all_seen_scenarios),
            }, issues
    except Exception as e:
        issues.append(f'{label}: invalid zip archive ({e})')
        return {'kind': 'zip', 'error': str(e)}, issues

results = {}
all_issues = []
expanded = []
seen = set()
for raw in cfg['paths']:
    if raw not in seen:
        seen.add(raw)
        expanded.append(raw)
    pp = pathlib.Path(raw)
    if pp.suffix.lower() == '.py' and pp.parent.name == 'output' and pp.parent.is_dir():
        for sib in sorted(pp.parent.iterdir()):
            if sib.is_file() and str(sib) not in seen and sib.suffix.lower() in ('.ifc', '.xlsx', '.xlsm', '.zip', '.json', '.csv', '.tsv'):
                seen.add(str(sib))
                expanded.append(str(sib))

for raw in expanded:
    p = pathlib.Path(raw)
    if not p.is_file():
        all_issues.append(f'{raw}: file does not exist')
        continue
    sz = p.stat().st_size
    if sz == 0:
        all_issues.append(f'{raw}: file is 0 bytes')
        results[raw] = {'size': 0}
        continue
    ext = p.suffix.lower()
    if ext == '.zip':
        meta, iss = check_zip(p, raw)
    elif ext in ('.xlsx', '.xlsm'):
        meta, iss = check_xlsx_bytes(p.read_bytes(), raw)
    elif ext == '.py':
        iss = []
        try:
            py_compile.compile(str(p), doraise=True)
            meta = {'kind': 'py', 'syntax_ok': True}
        except Exception as e:
            iss.append(f'{raw}: Python syntax error: {e}')
            meta = {'kind': 'py', 'syntax_ok': False, 'error': str(e)}
    elif ext == '.ifc':
        meta, iss = check_ifc(p, raw)
    elif ext == '.json':
        meta, iss = check_json_text(p.read_text('utf-8', 'replace'), raw)
    elif ext in ('.csv', '.tsv'):
        meta, iss = check_csv_text(p.read_text('utf-8', 'replace'), raw, '\t' if ext == '.tsv' else ',')
    elif ext == '.dxf':
        meta, iss = check_dxf_bytes(p.read_bytes(), raw)
    elif ext == '.pdf':
        meta, iss = check_pdf_bytes(p.read_bytes(), raw)
    else:
        meta, iss = {'kind': ext.lstrip('.') or 'file'}, []
    meta['size'] = sz
    results[raw] = meta
    all_issues.extend(iss)

print(cfg['begin'])
print(json.dumps({'files': results, 'critical_issues': all_issues}))
print(cfg['end'])
"""


def build_py_smoke_run_command(py_path: str, timeout_sec: int = 30, instruction: str = "") -> str:
    """Compile and smoke-run a `.py` deliverable, then `check_ifc` any emitted `.ifc` before cleanup."""
    routing_expected = bool(_ROUTING_KEYWORDS_RE.search(instruction or ""))
    payload = {
        "py_path": py_path,
        "out_dir": "/tmp/wm_py_smoke_out",
        "timeout_sec": max(1, int(timeout_sec)),
        "routing_expected": routing_expected,
        "begin": PY_SMOKE_BEGIN,
        "end": PY_SMOKE_END,
    }
    script = (
        "import json, math, pathlib, py_compile, re, shutil, subprocess, sys\n"
        "cfg = json.loads(" + json.dumps(json.dumps(payload)) + ")\n"
        + _CHECK_IFC_BODY
        + "\n"
        + _PY_SMOKE_BODY
    )
    return _wrap_python3_script(script)


_PY_SMOKE_BODY = r"""
def collect_ifc_issues(py_path, out_dir):
    issues = []
    seen = set()
    paths = []
    outp = pathlib.Path(out_dir)
    if outp.is_dir():
        paths.extend(p for p in outp.rglob('*') if p.is_file() and p.suffix.lower() == '.ifc')
    parent = pathlib.Path(py_path).parent
    if parent.is_dir():
        paths.extend(p for p in parent.iterdir() if p.is_file() and p.suffix.lower() == '.ifc')
    for ifc in paths:
        key = str(ifc)
        if key in seen:
            continue
        seen.add(key)
        _meta, iss = check_ifc(ifc, str(ifc))
        issues.extend(iss)
    return issues

p = pathlib.Path(cfg['py_path'])
res = {'path': cfg['py_path'], 'ok': False, 'exit_code': 1, 'stage': 'init', 'stderr_tail': ''}
if not p.is_file():
    res['stderr_tail'] = 'file does not exist'
else:
    try:
        py_compile.compile(str(p), doraise=True)
    except Exception as e:
        res['stage'] = 'py_compile'
        res['stderr_tail'] = str(e)[-2000:]
    else:
        out_dir = pathlib.Path(cfg['out_dir'])
        shutil.rmtree(out_dir, ignore_errors=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        try:
            proc = subprocess.run(
                [sys.executable, str(p), str(out_dir)],
                capture_output=True,
                text=True,
                timeout=cfg['timeout_sec'],
            )
            res['stage'] = 'run'
            res['exit_code'] = int(proc.returncode)
            res['ok'] = proc.returncode == 0
            res['stderr_tail'] = (proc.stderr or '')[-2000:]
            res['stdout_tail'] = (proc.stdout or '')[-1000:]
            if res['ok']:
                ifc_issues = collect_ifc_issues(p, out_dir)
                if ifc_issues:
                    res['ok'] = False
                    res['stage'] = 'check_ifc'
                    res['ifc_issues'] = ifc_issues[:12]
                    res['stderr_tail'] = '; '.join(ifc_issues)[-2000:]
        except subprocess.TimeoutExpired as exc:
            res['stage'] = 'run'
            res['exit_code'] = 124
            raw_err = exc.stderr.decode('utf-8', 'replace') if isinstance(exc.stderr, bytes) else (exc.stderr or '')
            res['stderr_tail'] = 'timeout after ' + str(cfg['timeout_sec']) + 's: ' + raw_err[-1500:]
        except Exception as exc:
            res['stage'] = 'run'
            res['stderr_tail'] = str(exc)[-2000:]
        finally:
            shutil.rmtree(out_dir, ignore_errors=True)
print(cfg['begin'])
print(json.dumps(res))
print(cfg['end'])
"""
