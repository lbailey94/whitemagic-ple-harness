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

    if wants_ifc and _pkg_available("ifcopenshell"):
        ver = inst.get("ifcopenshell", "")
        ver_tag = f" ({ver})" if ver and ver != "installed" else ""
        reminders.append(
            f"[API-QUICKREF ifcopenshell{ver_tag}]\n"
            '- Units: `ifcopenshell.api.run("unit.add_si_unit", m, unit_type="LENGTHUNIT", prefix="MILLI")` (NOT `unit_type="LENGTH"`, `name="MILLIMETRE"`).\n'
            '- Hierarchy & containment: `aggregate.assign_object(m, products=[child], relating_object=parent)` for Project->Site->Building->Storey; `spatial.assign_container(m, products=[elem], relating_structure=storey)` (plural `products=[...]`, never assign elements to `IfcProject`).\n'
            '- Geometry: `geometry.assign_representation(m, product=elem, representation=rep)` (NOT `aggregate.assign_representation`). Use float tuples for `IfcCartesianPoint((0.0,0.0,0.0))` / `IfcDirection((0.0,0.0,1.0))` and `createIfcRectangleProfileDef("AREA", None, pos2d, w, d)`.\n'
            '- Schema introspection: never call `m.by_type()` on enum types (e.g. `IfcProfileType`) or `.get_enumerations()` on entity methods; use `ifcopenshell.ifcopenshell_wrapper.schema_by_name("IFC4").declaration_by_name(...)`.'
        )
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


def build_self_check_command(
    file_paths: list[str],
    instruction: str = "",
) -> str:
    """Build general-purpose container python3 self-check command for output deliverables."""
    routing_expected = bool(_ROUTING_KEYWORDS_RE.search(instruction or ""))
    payload = {
        "paths": file_paths,
        "routing_expected": routing_expected,
        "begin": SELF_CHECK_BEGIN,
        "end": SELF_CHECK_END,
    }
    script = f"""
import csv, io, json, math, pathlib, py_compile, re, zipfile
cfg = json.loads({json.dumps(json.dumps(payload))})
ERROR_TOKENS = ('#REF!', '#DIV/0!', '#VALUE!', '#NAME?', '#N/A', '#NUM!', '#NULL!')
SPATIAL_TYPES = {{'IfcSite', 'IfcBuilding', 'IfcBuildingStorey', 'IfcSpace', 'IfcSpatialElement', 'IfcSpatialStructureElement'}}
FLOW_TYPES = ('IfcFlowSegment', 'IfcPipeSegment', 'IfcCableCarrierSegment', 'IfcDuctSegment', 'IfcDistributionFlowElement', 'IfcFlowFitting', 'IfcFlowTerminal', 'IfcEnergyConversionDevice')
SEGMENT_TYPES = ('IfcFlowSegment', 'IfcPipeSegment', 'IfcCableCarrierSegment', 'IfcDuctSegment')

def _cell_nonfinite(v):
    if isinstance(v, bool) or isinstance(v, int):
        return False
    if isinstance(v, float):
        return not math.isfinite(v)
    if isinstance(v, str):
        return v.strip().lower() in {{'inf', '-inf', '+inf', 'infinity', '-infinity', '+infinity', 'nan'}}
    return False

def check_xlsx_bytes(raw_bytes, label):
    issues = []
    sheet_info = {{}}
    empty_sheets = []
    try:
        import openpyxl
        wb_f = openpyxl.load_workbook(io.BytesIO(raw_bytes), read_only=True, data_only=False)
        wb_v = openpyxl.load_workbook(io.BytesIO(raw_bytes), read_only=True, data_only=True)
        if not wb_f.sheetnames:
            issues.append(f'{{label}}: workbook has 0 sheets')
        total_data_rows = 0
        skeleton_sheets = 0
        for sname in wb_f.sheetnames:
            ws_f = wb_f[sname]
            ws_v = wb_v[sname]
            non_empty_rows = 0
            err_hits = []
            nonfinite_hits = []
            for r_idx, row in enumerate(ws_f.iter_rows(values_only=True), start=1):
                if any(v is not None and str(v).strip() != '' for v in row):
                    non_empty_rows += 1
                if len(nonfinite_hits) < 5:
                    for c_idx, v in enumerate(row, start=1):
                        if _cell_nonfinite(v):
                            hit = f'{{sname}}!R{{r_idx}}C{{c_idx}}={{v}}'
                            if hit not in nonfinite_hits:
                                nonfinite_hits.append(hit)
                            if len(nonfinite_hits) >= 5:
                                break
                if non_empty_rows >= 5000:
                    break
            for r_idx, row in enumerate(ws_v.iter_rows(values_only=True), start=1):
                for c_idx, v in enumerate(row, start=1):
                    if isinstance(v, str) and any(tok in v for tok in ERROR_TOKENS):
                        err_hits.append(f'{{sname}}!R{{r_idx}}C{{c_idx}}={{v}}')
                        if len(err_hits) >= 5:
                            break
                    if _cell_nonfinite(v):
                        hit = f'{{sname}}!R{{r_idx}}C{{c_idx}}={{v}}'
                        if hit not in nonfinite_hits:
                            nonfinite_hits.append(hit)
                    if len(err_hits) >= 5 and len(nonfinite_hits) >= 5:
                        break
                if r_idx >= 5000 or (len(err_hits) >= 5 and len(nonfinite_hits) >= 5):
                    break
            data_rows = max(0, non_empty_rows - 1) if non_empty_rows > 0 else 0
            total_data_rows += data_rows
            sheet_info[sname] = {{'non_empty_rows': non_empty_rows, 'data_rows': data_rows}}
            if data_rows == 0:
                empty_sheets.append(sname)
            if data_rows <= 1:
                skeleton_sheets += 1
            sheet_l = sname.lower()
            if any(kw in sheet_l for kw in ('register', 'constraint')) and data_rows < 8:
                issues.append(
                    f'{{label}} sheet {{sname}}: only {{data_rows}} data row(s) populated; '
                    f'register/constraint sheets need at least 8 non-trivial clause rows'
                )
            elif any(kw in sheet_l for kw in ('requirement', 'schedule')) and data_rows < 3:
                issues.append(
                    f'{{label}} sheet {{sname}}: only {{data_rows}} data row(s) populated; '
                    f'extract and populate all applicable requirements/items'
                )
            if err_hits:
                issues.append(f'{{label}} sheet {{sname}}: cached formula error(s): {{err_hits}}')
            if nonfinite_hits:
                issues.append(f'{{label}} sheet {{sname}}: non-finite value(s): {{nonfinite_hits}}')
        n_sheets = len(wb_f.sheetnames)
        if wb_f.sheetnames and total_data_rows == 0:
            issues.append(f'{{label}}: all sheets are empty or header-only (0 data rows)')
        if n_sheets >= 2 and empty_sheets:
            listed = empty_sheets[:8]
            more = f' (+{{len(empty_sheets) - 8}} more)' if len(empty_sheets) > 8 else ''
            issues.append(
                f'{{label}}: {{len(empty_sheets)}}/{{n_sheets}} empty/header-only sheet(s) '
                f'(data_rows=0): {{listed}}{{more}}'
            )
        if n_sheets >= 4 and (skeleton_sheets / n_sheets) >= 0.5:
            issues.append(
                f'{{label}}: {{skeleton_sheets}}/{{n_sheets}} sheets have <= 1 data row; '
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
                        if re.search(r'>\\s*[+-]?(?:inf(?:inity)?|nan)\\s*<', xml, re.I):
                            issues.append(f'{{label}} {{wf}}: non-finite cell value in worksheet XML')
                            break
        except Exception:
            pass
        return {{'kind': 'xlsx', 'sheets': sheet_info, 'empty_sheets': empty_sheets}}, issues
    except ImportError:
        try:
            with zipfile.ZipFile(io.BytesIO(raw_bytes), 'r') as zf:
                names = zf.namelist()
                ws_files = [n for n in names if n.startswith('xl/worksheets/') and n.endswith('.xml')]
                if not ws_files:
                    issues.append(f'{{label}}: missing xl/worksheets XML')
                for wf in ws_files:
                    xml = zf.read(wf).decode('utf-8', 'replace')
                    for tok in ERROR_TOKENS:
                        if tok in xml:
                            issues.append(f'{{label}} {{wf}}: formula error token {{tok}}')
                            break
                    if re.search(r'>\\s*[+-]?(?:inf(?:inity)?|nan)\\s*<', xml, re.I):
                        issues.append(f'{{label}} {{wf}}: non-finite cell value')
                return {{'kind': 'xlsx_xml', 'worksheets': len(ws_files)}}, issues
        except Exception as e:
            issues.append(f'{{label}}: invalid xlsx archive ({{e}})')
            return {{'kind': 'xlsx', 'error': str(e)}}, issues
    except Exception as e:
        issues.append(f'{{label}}: failed to parse xlsx ({{e}})')
        return {{'kind': 'xlsx', 'error': str(e)}}, issues

def check_json_text(text, label):
    issues = []
    try:
        obj = json.loads(text)
        if obj in ({{}}, [], None, ''):
            issues.append(f'{{label}}: JSON content is empty ({{type(obj).__name__}})')
        return {{'kind': 'json', 'type': type(obj).__name__, 'len': len(obj) if hasattr(obj, '__len__') else 1}}, issues
    except Exception as e:
        issues.append(f'{{label}}: invalid JSON ({{e}})')
        return {{'kind': 'json', 'error': str(e)}}, issues

def check_csv_text(text, label, delim=','):
    issues = []
    try:
        rows = [r for r in csv.reader(io.StringIO(text), delimiter=delim) if any(c.strip() for c in r)]
        if len(rows) <= 1:
            issues.append(f'{{label}}: CSV has {{len(rows)}} non-empty row(s) (missing data rows)')
        return {{'kind': 'csv', 'rows': len(rows)}}, issues
    except Exception as e:
        issues.append(f'{{label}}: invalid CSV ({{e}})')
        return {{'kind': 'csv', 'error': str(e)}}, issues

def check_ifc(p, label):
    issues = []
    try:
        import ifcopenshell
        f = ifcopenshell.open(str(p))
        prods = f.by_type('IfcProduct')
        by_cls = {{}}
        non_spatial = 0
        non_spatial_geom = 0
        flow_geom = 0
        seg_geom = 0
        for e in prods:
            cls = e.is_a()
            by_cls[cls] = by_cls.get(cls, 0) + 1
            if cls in SPATIAL_TYPES:
                continue
            non_spatial += 1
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
                if is_seg:
                    seg_geom += 1
        if not prods or non_spatial == 0:
            issues.append(f'{{label}}: IFC has 0 non-spatial IfcProduct entities (classes={{by_cls}})')
        elif non_spatial_geom == 0:
            issues.append(
                f'{{label}}: ALL {{non_spatial}} non-spatial IFC product(s) have Representation=None / zero 3D geometry '
                f'(placement-only stubs give zero bounding box / zero routed length; classes={{by_cls}})'
            )
        elif cfg['routing_expected'] and flow_geom == 0 and seg_geom == 0:
            issues.append(
                f'{{label}}: 0 typed flow/segment entities (IfcFlowSegment/IfcPipeSegment/IfcCableCarrierSegment/IfcDuctSegment) '
                f'with 3D geometry (classes={{by_cls}}). Do not emit placement-only or IfcBuildingElementProxy stubs for routed segments!'
            )
        return {{
            'kind': 'ifc',
            'schema': f.schema,
            'total_products': len(prods),
            'non_spatial_products': non_spatial,
            'non_spatial_with_geometry': non_spatial_geom,
            'flow_with_geometry': flow_geom,
            'segments_with_geometry': seg_geom,
            'classes': by_cls,
        }}, issues
    except ImportError:
        txt = p.read_text('latin-1', errors='ignore')
        sm = re.search(r"FILE_SCHEMA\\s*\\(\\s*\\(\\s*'([^']+)'", txt)
        schema = sm.group(1) if sm else '?'
        shapes = len(re.findall(r'=\\s*IFCSHAPEREPRESENTATION\\b', txt, re.I))
        segs = len(re.findall(r'=\\s*IFC(?:FLOW|PIPE|DUCT|CABLECARRIER)SEGMENT\\b', txt, re.I))
        proxies = len(re.findall(r'=\\s*IFCBUILDINGELEMENTPROXY\\b', txt, re.I))
        if shapes == 0:
            issues.append(f'{{label}}: IFC contains 0 IfcShapeRepresentation entities (zero 3D geometry)')
        elif cfg['routing_expected'] and segs == 0:
            issues.append(f'{{label}}: IFC contains 0 typed flow/pipe/duct/cable-carrier segment entities (proxies={{proxies}})')
        return {{'kind': 'ifc_text', 'schema': schema, 'shapes': shapes, 'segments': segs, 'proxies': proxies}}, issues
    except Exception as e:
        issues.append(f'{{label}}: failed to inspect IFC ({{e}})')
        return {{'kind': 'ifc', 'error': str(e)}}, issues

META_TEXT_NAMES = {{'manifest.txt', 'version.txt', 'checksums.txt', 'sha256.txt', 'metadata.txt'}}

def check_zip(p, label):
    issues = []
    members_meta = {{}}
    try:
        with zipfile.ZipFile(p, 'r') as zf:
            bad = zf.testzip()
            if bad is not None:
                issues.append(f'{{label}}: corrupt zip member {{bad}}')
            infos = [i for i in zf.infolist() if not i.filename.endswith('/')]
            if not infos:
                issues.append(f'{{label}}: zip archive is empty (0 files)')
            zero_bytes = [i.filename for i in infos if i.file_size == 0]
            if zero_bytes:
                issues.append(f'{{label}}: 0-byte zip member(s): {{zero_bytes[:5]}}')
            for info in infos[:30]:
                members_meta[info.filename] = info.file_size
                low = info.filename.lower()
                if info.file_size > 0 and info.file_size <= 20_000_000:
                    base_low = low.rsplit('/', 1)[-1]
                    if low.endswith(('.md', '.txt')) and base_low not in META_TEXT_NAMES and info.file_size < 400:
                        issues.append(
                            f'{{label}}!{{info.filename}}: report/memo member is a stub ({{info.file_size}} bytes); '
                            f'populate with full engineering documentation and calculations'
                        )
                    elif low.endswith(('.xlsx', '.xlsm')):
                        _, sub_iss = check_xlsx_bytes(zf.read(info.filename), f'{{label}}!{{info.filename}}')
                        issues.extend(sub_iss)
                    elif low.endswith('.json'):
                        _, sub_iss = check_json_text(zf.read(info.filename).decode('utf-8', 'replace'), f'{{label}}!{{info.filename}}')
                        issues.extend(sub_iss)
                    elif low.endswith(('.csv', '.tsv')):
                        _, sub_iss = check_csv_text(zf.read(info.filename).decode('utf-8', 'replace'), f'{{label}}!{{info.filename}}', '\\t' if low.endswith('.tsv') else ',')
                        issues.extend(sub_iss)
            return {{'kind': 'zip', 'file_count': len(infos), 'members': members_meta}}, issues
    except Exception as e:
        issues.append(f'{{label}}: invalid zip archive ({{e}})')
        return {{'kind': 'zip', 'error': str(e)}}, issues

results = {{}}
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
        all_issues.append(f'{{raw}}: file does not exist')
        continue
    sz = p.stat().st_size
    if sz == 0:
        all_issues.append(f'{{raw}}: file is 0 bytes')
        results[raw] = {{'size': 0}}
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
            meta = {{'kind': 'py', 'syntax_ok': True}}
        except Exception as e:
            iss.append(f'{{raw}}: Python syntax error: {{e}}')
            meta = {{'kind': 'py', 'syntax_ok': False, 'error': str(e)}}
    elif ext == '.ifc':
        meta, iss = check_ifc(p, raw)
    elif ext == '.json':
        meta, iss = check_json_text(p.read_text('utf-8', 'replace'), raw)
    elif ext in ('.csv', '.tsv'):
        meta, iss = check_csv_text(p.read_text('utf-8', 'replace'), raw, '\\t' if ext == '.tsv' else ',')
    else:
        meta, iss = {{'kind': ext.lstrip('.') or 'file'}}, []
    meta['size'] = sz
    results[raw] = meta
    all_issues.extend(iss)

print(cfg['begin'])
print(json.dumps({{'files': results, 'critical_issues': all_issues}}))
print(cfg['end'])
"""
    return _wrap_python3_script(script)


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
        "import json, pathlib, py_compile, re, shutil, subprocess, sys\n"
        "cfg = json.loads(" + json.dumps(json.dumps(payload)) + ")\n"
        + _PY_SMOKE_BODY
    )
    return _wrap_python3_script(script)


_PY_SMOKE_BODY = r"""
SPATIAL_TYPES = {'IfcSite', 'IfcBuilding', 'IfcBuildingStorey', 'IfcSpace', 'IfcSpatialElement', 'IfcSpatialStructureElement'}
FLOW_TYPES = ('IfcFlowSegment', 'IfcPipeSegment', 'IfcCableCarrierSegment', 'IfcDuctSegment', 'IfcDistributionFlowElement', 'IfcFlowFitting', 'IfcFlowTerminal', 'IfcEnergyConversionDevice')
SEGMENT_TYPES = ('IfcFlowSegment', 'IfcPipeSegment', 'IfcCableCarrierSegment', 'IfcDuctSegment')

def check_ifc(p, label):
    issues = []
    try:
        import ifcopenshell
        f = ifcopenshell.open(str(p))
        prods = f.by_type('IfcProduct')
        by_cls = {}
        non_spatial = 0
        non_spatial_geom = 0
        flow_geom = 0
        seg_geom = 0
        for e in prods:
            cls = e.is_a()
            by_cls[cls] = by_cls.get(cls, 0) + 1
            if cls in SPATIAL_TYPES:
                continue
            non_spatial += 1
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
                if is_seg:
                    seg_geom += 1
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
        return {'kind': 'ifc', 'non_spatial_products': non_spatial, 'non_spatial_with_geometry': non_spatial_geom}, issues
    except ImportError:
        txt = p.read_text('latin-1', errors='ignore')
        shapes = len(re.findall(r'=\s*IFCSHAPEREPRESENTATION\b', txt, re.I))
        segs = len(re.findall(r'=\s*IFC(?:FLOW|PIPE|DUCT|CABLECARRIER)SEGMENT\b', txt, re.I))
        proxies = len(re.findall(r'=\s*IFCBUILDINGELEMENTPROXY\b', txt, re.I))
        if shapes == 0:
            issues.append(f'{label}: IFC contains 0 IfcShapeRepresentation entities (zero 3D geometry)')
        elif cfg['routing_expected'] and segs == 0:
            issues.append(f'{label}: IFC contains 0 typed flow/pipe/duct/cable-carrier segment entities (proxies={proxies})')
        return {'kind': 'ifc_text', 'shapes': shapes, 'segments': segs}, issues
    except Exception as e:
        issues.append(f'{label}: failed to inspect IFC ({e})')
        return {'kind': 'ifc', 'error': str(e)}, issues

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
