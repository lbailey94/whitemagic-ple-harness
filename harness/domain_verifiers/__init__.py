# Copyright 2026 WhiteMagic Contributors
# SPDX-License-Identifier: Apache-2.0

"""Discover Apache-2.0 domain verifiers and match them by engineering guardrails.

Matching uses task ids, deliverable path patterns, governing-standard codes, and
domain/title keywords. It never injects answer keys.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib
import importlib.util
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Mapping, Sequence

_DEFAULT_REGISTRY: dict[str, DomainVerifierEntry] | None = None

_GENERIC_PARTS = frozenset({
    "filesystem",
    "app",
    "files",
    "tools",
    ".apps_data",
    "output",
    "submission.zip",
})

_ORGS = (
    "NFPA",
    "IEEE",
    "ASCE",
    "AISI",
    "ACI",
    "ASTM",
    "ASHRAE",
    "IBC",
    "AISC",
    "NEC",
    "IEC",
    "ASME",
    "API",
    "AWWA",
    "ICC",
    "NEMA",
    "UL",
    "OSHA",
    "AASHTO",
    "ANSI",
    "IMC",
    "IPC",
    "IECC",
    "TMS",
)
_ORG_ALT = "|".join(_ORGS)
_CODE_RE = re.compile(
    rf"\b({_ORG_ALT})\s*[-:]?\s*([A-Z]{{0,4}}\s?-?\d+(?:\.\d+)?(?:[-/]\d+)?)\b",
    re.IGNORECASE,
)
_ORG_RE = re.compile(rf"\b({_ORG_ALT})\b", re.IGNORECASE)
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9\-]{3,}")

_STOPWORDS = frozenset({
    "with", "from", "that", "this", "into", "your", "have", "will", "must",
    "shall", "using", "based", "task", "design", "analysis", "system",
    "systems", "report", "engineering", "project", "general", "study",
    "model", "data", "file", "files", "complete", "review", "check",
    "checks", "notes", "code", "codes", "standard", "standards",
    "requirement", "requirements", "output", "submission", "deliverable",
    "deliverables", "write", "create", "provide", "calculation",
    "calculations", "specification", "specifications", "version", "first",
    "full", "final", "draft", "document", "documents", "section",
    "chapter", "part", "type", "types", "case", "cases",
})


@dataclass(frozen=True)
class DomainVerifierEntry:
    """One discovered ``verifier_*.py`` module and its task spec."""

    task_id: str
    module_name: str
    title: str
    domain: str
    grading: str
    deliverables: tuple[str, ...]
    governing_standards: tuple[str, ...]
    fatal_traps: tuple[str, ...]
    module: ModuleType


def load_domain_verifiers(
    package_dir: Path | None = None,
    force_reload: bool = False,
) -> dict[str, DomainVerifierEntry]:
    """Load ``verifier_*.py`` modules from the package directory or ``package_dir``."""
    global _DEFAULT_REGISTRY
    if package_dir is None:
        if _DEFAULT_REGISTRY is not None and not force_reload:
            return _DEFAULT_REGISTRY
        registry = _discover(Path(__file__).parent, packaged=True, reload=force_reload)
        _DEFAULT_REGISTRY = registry
        return registry
    return _discover(Path(package_dir), packaged=False, reload=force_reload)


def list_domain_verifiers() -> list[DomainVerifierEntry]:
    """Return discovered verifiers sorted by ``task_id``."""
    registry = load_domain_verifiers()
    return [registry[key] for key in sorted(registry)]


def get_domain_verifier(task_id: str) -> DomainVerifierEntry | None:
    """Return the verifier registered under ``task_id``, if any."""
    if not task_id:
        return None
    return load_domain_verifiers().get(str(task_id))


def match_domain_verifiers(
    instruction: str = "",
    deliverable_paths: Sequence[str] = (),
    task_id: str | None = None,
    max_matches: int = 2,
    min_score: float = 1.5,
    registry: Mapping[str, DomainVerifierEntry] | None = None,
) -> list[DomainVerifierEntry]:
    """Rank verifiers by guardrail overlap. Fair-play: no answer keys."""
    if max_matches <= 0:
        return []
    entries = list((registry if registry is not None else load_domain_verifiers()).values())
    paths = _coerce_paths(deliverable_paths)
    scored: list[tuple[float, DomainVerifierEntry]] = []
    for entry in entries:
        score = (
            _score_task_id(entry, instruction, task_id)
            + _score_paths(entry, paths, instruction)
            + _score_standards(entry, instruction)
            + _score_keywords(entry, instruction)
        )
        if score >= min_score:
            scored.append((score, entry))
    scored.sort(key=lambda item: (-item[0], item[1].task_id))
    return [entry for _, entry in scored[:max_matches]]


def format_domain_guard_brief(
    entries: Sequence[DomainVerifierEntry],
    max_chars: int = 1600,
) -> str:
    """Format a Turn-0 ``[DOMAIN-GUARD]`` brief bounded to ``max_chars``."""
    limit = max(0, int(max_chars))
    if not entries or limit <= 0:
        return ""
    lines = [
        "[DOMAIN-GUARD] Engineering guardrails for the matched domain. "
        "Use the standards and fatal traps below; do not treat this brief as an answer key.",
    ]
    matched = []
    for entry in entries:
        label = entry.domain.strip() or "domain"
        title = entry.title.strip()
        matched.append(f"{label}: {title}" if title else label)
    lines.append("Matched: " + "; ".join(matched))
    standards: list[str] = []
    seen_standards: set[str] = set()
    traps: list[str] = []
    seen_traps: set[str] = set()
    for entry in entries:
        for standard in entry.governing_standards:
            if standard and standard not in seen_standards:
                seen_standards.add(standard)
                standards.append(standard)
        for trap in entry.fatal_traps:
            if trap and trap not in seen_traps:
                seen_traps.add(trap)
                traps.append(trap)
    if standards:
        lines.append("Governing standards: " + "; ".join(standards))
    if traps:
        lines.append("Fatal traps:")
        lines.extend(f"- {trap}" for trap in traps)
    text = "\n".join(lines).strip()
    if len(text) <= limit:
        return text
    if limit == 1:
        return text[:1]
    return text[: limit - 1].rstrip() + "…"


def normalize_domain_result(
    raw: Mapping[str, Any],
    task_id: str = "",
    entry: DomainVerifierEntry | None = None,
) -> dict[str, Any]:
    """Coerce a verifier payload, including dataclass checks, into JSON-ready dicts."""
    data = raw if isinstance(raw, Mapping) else {}
    checks_raw = data.get("checks") or []
    checks = [_check_to_dict(item) for item in checks_raw]
    blocking = [str(item) for item in (data.get("blocking_errors") or [])]
    repair_directives = [
        str(item) for item in (data.get("repair_directives") or []) if str(item).strip()
    ]
    if entry is not None:
        standards = list(entry.governing_standards)
        domain = entry.domain
        resolved_id = task_id or entry.task_id
    else:
        standards = [str(item) for item in (data.get("governing_standards") or [])]
        domain = str(data.get("domain") or "")
        resolved_id = task_id or str(data.get("task_id") or "")
    try:
        score = float(data.get("score_estimate", 0.0) or 0.0)
    except (TypeError, ValueError):
        score = 0.0
    return {
        "matched": bool(data.get("matched", True)),
        "task_id": resolved_id,
        "domain": domain,
        "grading": entry.grading if entry is not None else str(data.get("grading") or ""),
        "passed": bool(data.get("passed", False)),
        "score_estimate": score,
        "checks": checks,
        "blocking_errors": blocking,
        "repair_directives": repair_directives,
        "governing_standards": standards,
    }


def _discover(package_dir: Path, *, packaged: bool, reload: bool) -> dict[str, DomainVerifierEntry]:
    registry: dict[str, DomainVerifierEntry] = {}
    if not package_dir.is_dir():
        return registry
    for path in sorted(package_dir.glob("verifier_*.py")):
        if not path.is_file():
            continue
        if packaged and __package__:
            module = _import_packaged(path.stem, reload)
        else:
            module = _import_file(path)
        entry = _entry_from_module(module)
        if entry is not None:
            registry[entry.task_id] = entry
    return registry


def _import_packaged(stem: str, reload: bool) -> ModuleType:
    qualname = f"{__package__}.{stem}"
    if reload and qualname in sys.modules:
        return importlib.reload(sys.modules[qualname])
    return importlib.import_module(qualname)


def _import_file(path: Path) -> ModuleType:
    """Load a file module, registering it before exec so 3.12 dataclasses resolve."""
    token = hashlib.sha256(str(path.resolve()).encode()).hexdigest()[:10]
    mod_name = f"_wm_domain_{path.stem}_{token}"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load domain verifier from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(mod_name, None)
        raise
    return module


def _entry_from_module(module: ModuleType) -> DomainVerifierEntry | None:
    spec = getattr(module, "TASK_SPEC", None)
    verify = getattr(module, "verify_deliverables", None)
    if not isinstance(spec, dict) or not callable(verify):
        return None
    task_id = str(spec.get("id") or "").strip()
    if not task_id:
        return None
    return DomainVerifierEntry(
        task_id=task_id,
        module_name=str(getattr(module, "__name__", "") or ""),
        title=str(spec.get("title") or ""),
        domain=str(spec.get("domain") or ""),
        grading=str(spec.get("grading") or ""),
        deliverables=_as_tuple(spec.get("deliverables")),
        governing_standards=_as_tuple(spec.get("governing_standards")),
        fatal_traps=_as_tuple(spec.get("fatal_traps")),
        module=module,
    )


def _as_tuple(value: Any) -> tuple[str, ...]:
    if not value:
        return ()
    return tuple(str(item) for item in value)


def _coerce_paths(deliverable_paths: Sequence[Any] | None) -> list[str]:
    paths: list[str] = []
    for item in deliverable_paths or ():
        if item is None:
            continue
        if isinstance(item, str):
            paths.append(item)
            continue
        candidates = getattr(item, "candidates", None)
        if candidates:
            paths.extend(str(candidate) for candidate in candidates if candidate)
            continue
        path = getattr(item, "path", None)
        if path:
            paths.append(str(path))
            continue
        raw = getattr(item, "raw_spec", None)
        if isinstance(raw, str) and raw:
            paths.append(raw)
            continue
        paths.append(str(item))
    return paths


def _meaningful_parts(path: str) -> list[str]:
    parts: list[str] = []
    for raw in str(path).replace("\\", "/").split("/"):
        seg = raw.strip()
        if not seg or seg in {".", ".."}:
            continue
        if seg.casefold() in _GENERIC_PARTS:
            continue
        parts.append(seg.casefold())
    return parts


def _score_task_id(entry: DomainVerifierEntry, instruction: str, task_id: str | None) -> float:
    eid = entry.task_id.strip()
    if not eid:
        return 0.0
    el = eid.casefold()
    score = 0.0
    if task_id:
        tl = str(task_id).strip().casefold()
        if tl == el:
            score += 6.0
        elif len(el) >= 8 and (el in tl or (len(tl) >= 8 and tl in el)):
            score += 4.0
    if len(el) >= 8 and el in (instruction or "").casefold():
        score += 4.0
    return score


def _score_paths(entry: DomainVerifierEntry, paths: Sequence[str], instruction: str) -> float:
    best = 0.0
    haystack = (instruction or "").casefold()
    entry_rels = [parts for parts in (_meaningful_parts(item) for item in entry.deliverables) if parts]
    query_rels = [parts for parts in (_meaningful_parts(item) for item in paths) if parts]
    for parts in entry_rels:
        base = parts[-1]
        rel = "/".join(parts)
        if len(base) >= 5 and base in haystack:
            best = max(best, 1.6)
        if len(rel) >= 8 and rel in haystack:
            best = max(best, 2.2)
        for query in query_rels:
            part = 0.0
            if base == query[-1]:
                part += 1.6
            qrel = "/".join(query)
            if len(parts) >= 2 and (rel in qrel or qrel in rel):
                part += 0.6
            best = max(best, part)
    return best


def _norm_code(code: str) -> str:
    return re.sub(r"\s+", "", code).upper()


def _standards_index(texts: Sequence[str]) -> tuple[set[str], set[tuple[str, str]]]:
    blob = "\n".join(texts)
    orgs: set[str] = set()
    codes: set[tuple[str, str]] = set()
    for match in _CODE_RE.finditer(blob):
        org = match.group(1).upper()
        orgs.add(org)
        codes.add((org, _norm_code(match.group(2))))
    for match in _ORG_RE.finditer(blob):
        orgs.add(match.group(1).upper())
    return orgs, codes


def _score_standards(entry: DomainVerifierEntry, instruction: str) -> float:
    inst_orgs, inst_codes = _standards_index([instruction or ""])
    if not inst_orgs:
        return 0.0
    score = 0.0
    for standard in entry.governing_standards:
        org_set, code_set = _standards_index([standard])
        if code_set & inst_codes:
            score += 2.5
        elif org_set & inst_orgs:
            score += 1.5
    return score


def _keywords(*texts: str) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for text in texts:
        for token in _WORD_RE.findall(text or ""):
            pieces = [token.casefold()]
            if "-" in token:
                pieces.extend(part.casefold() for part in token.split("-"))
            for piece in pieces:
                if len(piece) < 4 or piece in _STOPWORDS or piece in seen:
                    continue
                seen.add(piece)
                found.append(piece)
    return found


def _score_keywords(entry: DomainVerifierEntry, instruction: str) -> float:
    inst = (instruction or "").casefold()
    score = 0.0
    title = entry.title.strip()
    if len(title) >= 8 and title.casefold() in inst:
        score += 3.0
    domain = entry.domain.strip()
    if len(domain) >= 4 and domain.casefold() in inst:
        score += 1.5
    hits = 0
    for keyword in _keywords(entry.domain, entry.title):
        if re.search(rf"(?<![a-z0-9]){re.escape(keyword)}(?![a-z0-9])", inst):
            hits += 1
    if hits:
        score += min(3.0, 0.8 * hits)
    return score


def _check_to_dict(check: Any) -> dict[str, Any]:
    if isinstance(check, Mapping):
        return {str(key): _jsonify(value) for key, value in check.items()}
    as_dict = getattr(check, "as_dict", None)
    if callable(as_dict):
        raw = as_dict()
        if isinstance(raw, Mapping):
            return {str(key): _jsonify(value) for key, value in raw.items()}
    if dataclasses.is_dataclass(check) and not isinstance(check, type):
        return {str(key): _jsonify(value) for key, value in dataclasses.asdict(check).items()}
    if hasattr(check, "__dict__"):
        return {
            str(key): _jsonify(value)
            for key, value in vars(check).items()
            if not str(key).startswith("_")
        }
    return {"value": _jsonify(check)}


def _jsonify(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _jsonify(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonify(item) for item in value]
    as_dict = getattr(value, "as_dict", None)
    if callable(as_dict):
        raw = as_dict()
        if isinstance(raw, Mapping):
            return _jsonify(dict(raw))
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _jsonify(dataclasses.asdict(value))
    return str(value)


__all__ = [
    "DomainVerifierEntry",
    "format_domain_guard_brief",
    "get_domain_verifier",
    "list_domain_verifiers",
    "load_domain_verifiers",
    "match_domain_verifiers",
    "normalize_domain_result",
]
