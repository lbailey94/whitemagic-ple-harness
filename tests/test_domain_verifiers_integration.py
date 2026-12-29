"""Integration tests for dynamically discovered Apache-2.0 domain verifiers."""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import pytest

import harness
import harness.domain_verifiers as domain_verifiers
import serve
from harness.domain_verifiers import (
    DomainVerifierEntry,
    format_domain_guard_brief,
    get_domain_verifier,
    list_domain_verifiers,
    load_domain_verifiers,
    match_domain_verifiers,
    normalize_domain_result,
)
from harness.verifier import EngineeringVerifier
from tests.test_protocol import _text_turn
from tests.test_vision_and_pacing import _run_ws_agent

_DICT_MODULE = '''
TASK_SPEC = {
    "id": "dict-task-alpha",
    "title": "Photovoltaic interconnection study",
    "domain": "electrical-pv",
    "grading": "rubric",
    "deliverables": ["reports/pv_interconnect.pdf"],
    "governing_standards": ["IEEE 1547", "NFPA 70"],
    "fatal_traps": ["Do not mix line-to-line and line-to-neutral voltages."],
}

def verify_deliverables(root_dir, final_message=""):
    return {
        "passed": True,
        "score_estimate": 0.82,
        "checks": [{"name": "voltage_base", "passed": True, "detail": "ok"}],
        "blocking_errors": [],
    }
'''

_DATACLASS_MODULE = '''
from __future__ import annotations

from dataclasses import dataclass

TASK_SPEC = {
    "id": "dc-task-beta",
    "title": "Cold-formed steel wall stud design",
    "domain": "structural-cfs",
    "grading": "numeric",
    "deliverables": ["calcs/stud_schedule.xlsx"],
    "governing_standards": ["AISI S100", "IBC"],
    "fatal_traps": [
        "Do not use ASD and LRFD factors in the same check.",
        "Track vs stud thickness mixup.",
    ],
}

@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str

def verify_deliverables(root_dir, final_message=""):
    return {
        "passed": False,
        "score_estimate": 0.4,
        "checks": [CheckResult(name="thickness", passed=False, detail="gauge mismatch")],
        "blocking_errors": ["stud thickness inconsistent with designation"],
    }
'''


def _write_synthetic_package(tmp_path: Path) -> Path:
    package = tmp_path / "synthetic_verifiers"
    package.mkdir()
    (package / "discipline_alpha.py").write_text(_DICT_MODULE, encoding="utf-8")
    (package / "discipline_beta.py").write_text(_DATACLASS_MODULE, encoding="utf-8")
    (package / "not_a_verifier.py").write_text("x = 1\n", encoding="utf-8")
    (package / "discipline_incomplete.py").write_text(
        'TASK_SPEC = {"id": "missing-verify"}\n',
        encoding="utf-8",
    )
    return package


def test_harness_reexports_domain_verifier_api() -> None:
    assert harness.DomainVerifierEntry is DomainVerifierEntry
    assert harness.format_domain_guard_brief is format_domain_guard_brief
    assert harness.get_domain_verifier is get_domain_verifier
    assert harness.list_domain_verifiers is list_domain_verifiers
    assert harness.match_domain_verifiers is match_domain_verifiers


def test_load_synthetic_verifiers_dict_and_dataclass(tmp_path: Path) -> None:
    registry = load_domain_verifiers(_write_synthetic_package(tmp_path))
    assert set(registry) == {"dict-task-alpha", "dc-task-beta"}

    alpha = registry["dict-task-alpha"]
    assert alpha.title == "Photovoltaic interconnection study"
    assert alpha.domain == "electrical-pv"
    assert alpha.deliverables == ("reports/pv_interconnect.pdf",)
    assert alpha.governing_standards == ("IEEE 1547", "NFPA 70")
    assert alpha.module.verify_deliverables(tmp_path)["checks"][0]["name"] == "voltage_base"

    beta = registry["dc-task-beta"]
    raw = beta.module.verify_deliverables(tmp_path, final_message="done")
    assert raw["checks"][0].name == "thickness"
    assert raw["checks"][0].passed is False

    empty = tmp_path / "empty_verifiers"
    empty.mkdir()
    assert load_domain_verifiers(empty) == {}


def test_match_domain_verifiers_by_standards_keywords_and_paths(tmp_path: Path) -> None:
    registry = load_domain_verifiers(_write_synthetic_package(tmp_path))
    session_id = str(uuid.uuid4())

    by_standard = match_domain_verifiers(
        instruction="Apply IEEE 1547 and NFPA 70 for the photovoltaic interconnection.",
        task_id=session_id,
        registry=registry,
    )
    assert [entry.task_id for entry in by_standard] == ["dict-task-alpha"]

    by_keyword = match_domain_verifiers(
        instruction="Size the cold-formed steel wall stud.",
        task_id=session_id,
        registry=registry,
    )
    assert by_keyword and by_keyword[0].task_id == "dc-task-beta"

    class _Expected:
        candidates = ("/filesystem/project/model/layout.ifc",)

    ifc_matches = match_domain_verifiers(
        instruction="Check model geometry.",
        deliverable_paths=[_Expected()],  # type: ignore[list-item]
        task_id=session_id,
        max_matches=2,
    )
    assert "mep-spatial" in {e.task_id for e in ifc_matches}

    generic = match_domain_verifiers(
        instruction="Write the output.",
        deliverable_paths=["/app/output/submission.zip", "/filesystem/output/submission.zip"],
        task_id=session_id,
        registry=registry,
    )
    assert generic == []


def test_format_domain_guard_brief_is_bounded(tmp_path: Path) -> None:
    registry = load_domain_verifiers(_write_synthetic_package(tmp_path))
    entries = [registry["dict-task-alpha"], registry["dc-task-beta"]]
    brief = format_domain_guard_brief(entries, max_chars=1600)
    assert len(brief) <= 1600
    assert brief.startswith("[DOMAIN-GUARD]")
    assert "electrical-pv" in brief
    assert "Cold-formed steel wall stud design" in brief
    assert "IEEE 1547" in brief
    assert "AISI S100" in brief
    assert "line-to-neutral" in brief
    assert "answer key" in brief

    tiny = format_domain_guard_brief(entries, max_chars=64)
    assert len(tiny) <= 64
    assert tiny.startswith("[DOMAIN-GUARD]")


def test_verify_domain_matched_dict_dataclass_and_unmatched(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    registry = load_domain_verifiers(_write_synthetic_package(tmp_path))
    monkeypatch.setattr(domain_verifiers, "load_domain_verifiers", lambda *args, **kwargs: registry)

    verifier = EngineeringVerifier()
    root = tmp_path / "workspace"
    root.mkdir()

    matched_dict = verifier.verify_domain(
        root,
        final_message="done",
        instruction="Apply IEEE 1547 and NFPA 70 for photovoltaic interconnection.",
    )
    assert matched_dict["matched"] is True
    assert matched_dict["task_id"] == "dict-task-alpha"
    assert matched_dict["domain"] == "electrical-pv"
    assert matched_dict["passed"] is True
    assert matched_dict["score_estimate"] == 0.82
    assert matched_dict["checks"] == [{"name": "voltage_base", "passed": True, "detail": "ok"}]
    assert matched_dict["governing_standards"] == ["IEEE 1547", "NFPA 70"]
    json.dumps(matched_dict)

    matched_dc = verifier.verify_domain(
        root,
        instruction="Cold-formed steel wall stud design under AISI S100.",
    )
    assert matched_dc["matched"] is True
    assert matched_dc["passed"] is False
    assert matched_dc["score_estimate"] == 0.4
    assert matched_dc["checks"][0] == {"name": "thickness", "passed": False, "detail": "gauge mismatch"}
    assert matched_dc["blocking_errors"] == ["stud thickness inconsistent with designation"]
    assert matched_dc["governing_standards"] == ["AISI S100", "IBC"]
    json.dumps(matched_dc)

    unknown = str(uuid.uuid4())
    unmatched = verifier.verify_domain(root, task_id=unknown, instruction="zzzz-unrelated-qqqq")
    assert unmatched == {
        "matched": False,
        "task_id": unknown,
        "domain": "",
        "passed": False,
        "score_estimate": 0.0,
        "checks": [],
        "blocking_errors": [],
        "repair_directives": [],
        "governing_standards": [],
    }


def test_normalize_and_verify_domain_preserve_repair_directives(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    norm = normalize_domain_result(
        {
            "passed": False,
            "score_estimate": 0.5,
            "checks": [],
            "blocking_errors": ["bad calc"],
            "repair_directives": ["Fix A", "  ", "Fix B"],
        },
        task_id="synth-task",
    )
    assert norm["repair_directives"] == ["Fix A", "Fix B"]

    pkg = _write_synthetic_package(tmp_path)
    (pkg / "discipline_gamma.py").write_text(
        '''
TASK_SPEC = {
    "id": "gamma-directives",
    "title": "Directive preservation check",
    "domain": "structural",
    "grading": "checks",
    "deliverables": [".xlsx", ".zip"],
    "governing_standards": ["ASCE 7-22"],
}

def verify_deliverables(root_dir, final_message=""):
    return {
        "passed": False,
        "score_estimate": 0.25,
        "checks": [{"name": "chord", "passed": False, "detail": "out of band"}],
        "blocking_errors": ["chord_error"],
        "repair_directives": ["  Set chord_force_kip in band  ", "Set chord_force_kip in band", ""],
    }
''',
        encoding="utf-8",
    )
    registry = load_domain_verifiers(pkg)
    monkeypatch.setattr(domain_verifiers, "load_domain_verifiers", lambda *args, **kwargs: registry)

    verifier = EngineeringVerifier()
    root = tmp_path / "ws_gamma"
    root.mkdir()
    res = verifier.verify_domain(root, instruction="ASCE 7-22 directive preservation check")
    assert res["matched"] is True
    assert res["passed"] is False
    assert res["repair_directives"] == ["Set chord_force_kip in band"]


@pytest.mark.asyncio
async def test_agent_run_injects_domain_guard_into_turn0_user_prompt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry = load_domain_verifiers(_write_synthetic_package(tmp_path))
    entry = registry["dict-task-alpha"]

    def _match(**kwargs: object) -> list[DomainVerifierEntry]:
        assert kwargs["instruction"]
        assert "task_id" not in kwargs
        assert kwargs["max_matches"] == 2
        return [entry]

    monkeypatch.setattr(serve, "match_domain_verifiers", _match)

    workdir = tmp_path / "filesystem"
    workdir.mkdir()
    fake_client, frames, agent = await _run_ws_agent(
        workdir,
        tmp_path / "state",
        [_text_turn("Completed the interconnection note.")],
        instruction="Apply IEEE 1547 and NFPA 70 for the photovoltaic interconnection.",
        max_turns=2,
    )
    assert any(frame.get("type") == "done" for frame in frames)

    messages = fake_client.chat.completions.calls[0]["messages"]
    system = next(message for message in messages if message["role"] == "system")
    user = next(message for message in messages if message["role"] == "user")
    assert "[DOMAIN-GUARD]" not in system["content"]
    assert "[DOMAIN-GUARD]" in user["content"]
    assert "IEEE 1547" in user["content"]
    assert "electrical-pv" in user["content"]
    assert any(span.kind == "domain_guard" for span in agent.waterfall.list_spans())


def test_staged_package_loads_and_matches_when_present() -> None:
    entries = list_domain_verifiers()
    assert len(entries) == 6
    assert {entry.task_id for entry in entries} == {
        "electrical",
        "fire-cfd",
        "geotech-civil",
        "mep-spatial",
        "rubric-memo",
        "structural",
    }
    assert [entry.task_id for entry in entries] == sorted(entry.task_id for entry in entries)
    for entry in entries:
        assert isinstance(entry.module.TASK_SPEC, dict)
        assert entry.module.TASK_SPEC["id"] == entry.task_id
        assert callable(entry.module.verify_deliverables)
        bits = [entry.title, entry.domain, *entry.governing_standards[:2]]
        hits = match_domain_verifiers(
            instruction=" ".join(bit for bit in bits if bit),
            deliverable_paths=list(entry.deliverables[:2]),
            task_id="hidden-test-999",
            max_matches=2,
        )
        assert any(hit.task_id == entry.task_id for hit in hits), entry.task_id
