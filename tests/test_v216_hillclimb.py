# Copyright 2026 WhiteMagic Contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit and regression tests for PLE #080 v2.16 forensic hill-climb fixes."""

from __future__ import annotations

import asyncio
import json
import types
import zipfile
from pathlib import Path
from typing import Any

import pytest

import serve
from harness.cgr_oracle import EntityAABB, check_aabbs_clashes
from harness.domain_verifiers import (
    discipline_mep_spatial,
    discipline_rubric_memo,
    discipline_structural,
)
from harness.domain_verifiers._common import collect_artifacts
from tests.test_deliverables_v22 import _make_minimal_xlsx_bytes
from tests.test_protocol import _text_turn
from tests.test_v210_serve_guards import _FlakyClient, _StatusErr, _make_local_session
from tests.test_vision_and_pacing import _run_ws_agent


class InternalServerError(Exception):
    pass


class APIConnectionError(Exception):
    pass


class RemoteProtocolError(Exception):
    pass


class MidStreamFallbackError(Exception):
    pass


class _CustomStream:
    """Async stream yielding pre-built chunks and optionally raising mid-stream."""

    def __init__(self, items: list[Any]) -> None:
        self._items = list(items)

    def __aiter__(self) -> _CustomStream:
        return self

    async def __anext__(self) -> Any:
        if not self._items:
            raise StopAsyncIteration
        nxt = self._items.pop(0)
        if isinstance(nxt, BaseException):
            raise nxt
        return nxt


class _CustomCompletions:
    def __init__(self, outcomes: list[Any]) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        nxt = self._outcomes.pop(0)
        if isinstance(nxt, BaseException):
            raise nxt
        if callable(nxt):
            return nxt(kwargs)
        return nxt


class _CustomClient:
    def __init__(self, outcomes: list[Any]) -> None:
        self.chat = types.SimpleNamespace(completions=_CustomCompletions(outcomes))


def _chunk(
    content: str = "",
    finish_reason: str | None = None,
    error: Any = None,
) -> Any:
    delta = types.SimpleNamespace(content=content, reasoning_content=None, tool_calls=None)
    choice = types.SimpleNamespace(delta=delta, finish_reason=finish_reason)
    return types.SimpleNamespace(choices=[choice], usage=None, error=error)


def _nonstream_resp(
    content: str = "",
    finish_reason: str | None = "stop",
    error: Any = None,
) -> Any:
    msg = types.SimpleNamespace(content=content, reasoning_content=None, tool_calls=None)
    choice = types.SimpleNamespace(message=msg, finish_reason=finish_reason)
    return types.SimpleNamespace(choices=[choice], usage=None, error=error)


@pytest.mark.asyncio
async def test_retry_500_midstream_fallback_and_connection_errors_across_5_failures(
    tmp_path: Path,
) -> None:
    workdir = tmp_path / "ws_500"
    workdir.mkdir()
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    wrapped_500 = _StatusErr(
        500,
        "litellm.MidStreamFallbackError: litellm.APIConnectionError: "
        "Cannot connect to host 127.0.0.1:39871",
    )
    mid_drop_stream = _CustomStream([
        _chunk(content="PARTIAL_GARBAGE_NEVER_KEEP"),
        RemoteProtocolError("peer closed connection without sending complete message body"),
    ])
    no_finish_stream = _CustomStream([
        _chunk(content="INCOMPLETE_NO_FINISH_REASON"),
    ])
    inband_err_stream = _CustomStream([
        _chunk(content="PARTIAL_BEFORE_ERROR"),
        _chunk(error={"message": "Internal upstream failure", "code": 503}),
    ])
    good_stream = _CustomStream([
        _chunk(content="Clean final answer.", finish_reason="stop"),
    ])

    client = _CustomClient([
        wrapped_500,
        InternalServerError("502 Bad Gateway"),
        APIConnectionError("connection reset by peer"),
        mid_drop_stream,
        no_finish_stream,
        inband_err_stream,
        good_stream,
    ])
    session = _make_local_session(workdir, "Return a brief note.", time_left_val=900.0)
    agent = serve.Agent(
        session,
        client=client,
        model_name="gemini-4-hydrogen",
        state_dir=tmp_path / "st_500",
        sleep_fn=fake_sleep,
    )
    agent.messages = [{"role": "user", "content": "hi"}]
    reply = await agent.complete()

    assert reply.text == "Clean final answer."
    assert reply.finish == "stop"
    assert sleeps == [2.0, 5.0, 10.0, 20.0, 40.0, 60.0]
    assert "PARTIAL" not in json.dumps(agent.messages)
    assert "INCOMPLETE" not in json.dumps(agent.messages)


@pytest.mark.asyncio
async def test_inner_socket_timeout_retries_instead_of_premature_cutoff(tmp_path: Path) -> None:
    workdir = tmp_path / "ws_timeout"
    workdir.mkdir()
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    client = _CustomClient([
        TimeoutError("socket read timed out"),
        _CustomStream([_chunk(content="Recovered after socket timeout.", finish_reason="stop")]),
    ])
    session = _make_local_session(workdir, "Test socket timeout.", time_left_val=600.0)
    agent = serve.Agent(
        session,
        client=client,
        model_name="gemini-4-hydrogen",
        state_dir=tmp_path / "st_timeout",
        sleep_fn=fake_sleep,
    )
    agent.messages = [{"role": "user", "content": "hi"}]
    reply = await agent.complete(reserve=60.0)
    assert reply.text == "Recovered after socket timeout."
    assert sleeps == [2.0]


@pytest.mark.asyncio
async def test_non_streaming_retries_5xx_incomplete_and_never_retries_400(tmp_path: Path) -> None:
    workdir = tmp_path / "ws_nonstream"
    workdir.mkdir()
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    client = _CustomClient([
        _StatusErr(504, "Gateway Timeout"),
        MidStreamFallbackError("Cannot connect to host 127.0.0.1:4000"),
        _nonstream_resp(content="partial", finish_reason=None),
        _nonstream_resp(content="Non-stream recovered.", finish_reason="stop"),
    ])
    session = _make_local_session(workdir, "Test non-streaming.", time_left_val=600.0)
    agent = serve.Agent(
        session,
        client=client,
        model_name="gemini-4-hydrogen",
        state_dir=tmp_path / "st_nonstream",
        sleep_fn=fake_sleep,
    )
    agent.messages = [{"role": "user", "content": "hi"}]
    reply = await agent.complete(stream=False)
    assert reply.text == "Non-stream recovered."
    assert sleeps == [2.0, 5.0, 10.0]

    bad_client = _CustomClient([_StatusErr(400, "invalid request payload")])
    agent2 = serve.Agent(
        session,
        client=bad_client,
        model_name="gemini-4-hydrogen",
        state_dir=tmp_path / "st_nonstream_400",
        sleep_fn=fake_sleep,
    )
    agent2.messages = [{"role": "user", "content": "hi"}]
    with pytest.raises(serve._APIStatusError):
        await agent2.complete(stream=False)


def test_argon_clamps_max_reasoning_effort_to_high(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REASONING_EFFORT", "max")
    workdir = tmp_path / "ws_argon"
    workdir.mkdir()
    session = _make_local_session(workdir, "Run calculation.")
    agent = serve.Agent(
        session,
        client=_FlakyClient([]),
        model_name="gemini-4-argon",
        state_dir=tmp_path / "st_argon",
    )
    assert agent.effort == {"reasoning_effort": "high"}


def test_cgr_mep_vertical_gap_and_same_service_clash_detection(tmp_path: Path) -> None:
    # 1. MEP stacked gap 131mm < 300mm flagged, while 0mm joint & non-MEP rack-on-floor ignored
    boxes = [
        EntityAABB("SLAB", "IFCSLAB", 0, 0, -50, 5000, 5000, 0),
        EntityAABB("RACK-1", "IFCFURNITURE", 100, 100, 0, 700, 1100, 2100),
        EntityAABB("CHW-TRUNK", "IFCPIPESEGMENT", 0, 500, 2600, 2000, 670, 2769),
        EntityAABB("CHW-DROP", "IFCPIPESEGMENT", 1800, 500, 2000, 1970, 670, 2600),
        EntityAABB("CT-ENTRY", "IFCCABLECARRIERSEGMENT", 0, 400, 2900, 2000, 900, 3027),
    ]
    rep = check_aabbs_clashes(boxes, tol_mm=2.0, top_k=5, mep_vertical_gap_mm=300.0)
    assert not rep.ok
    assert rep.total_clashes == 0
    assert rep.total_vertical_gap_violations == 1
    assert rep.top_gap_violations[0].id_a == "CHW-TRUNK"
    assert rep.top_gap_violations[0].id_b == "CT-ENTRY"
    assert "131.0 mm < 300.0 mm" in rep.top_gap_violations[0].detail

    # 2. discipline_mep_spatial detects same-service IFC overlap + stacked vertical gap
    ifc_text = "\n".join([
        "ISO-10303-21;",
        "HEADER;",
        "FILE_DESCRIPTION((''),'2;1');",
        "FILE_NAME('m.ifc','',(''),(''),'','','');",
        "FILE_SCHEMA(('IFC4'));",
        "ENDSEC;",
        "DATA;",
        "#1=IFCSIUNIT(*,.LENGTHUNIT.,.MILLI.,.METRE.);",
        "#2=IFCCARTESIANPOINT((0.,0.,0.));",
        "#3=IFCDIRECTION((0.,0.,1.));",
        "#4=IFCDIRECTION((1.,0.,0.));",
        "#5=IFCAXIS2PLACEMENT3D(#2,#3,#4);",
        "#6=IFCLOCALPLACEMENT($,#5);",
        "#7=IFCCARTESIANPOINT((0.,0.));",
        "#8=IFCDIRECTION((1.,0.));",
        "#9=IFCAXIS2PLACEMENT2D(#7,#8);",
        "#10=IFCRECTANGLEPROFILEDEF(.AREA.,$,#9,200.,2000.);",
        "#11=IFCEXTRUDEDAREASOLID(#10,#5,#3,168.);",
        "#12=IFCSHAPEREPRESENTATION($,'Body','SweptSolid',(#11));",
        "#13=IFCPRODUCTDEFINITIONSHAPE($,$,(#12));",
        "#14=IFCPIPESEGMENT('g1',$,'PIPE-TRUNK',$,'Pipe',#6,#13,$,$);",
        "#20=IFCCARTESIANPOINT((0.,0.,0.));",
        "#21=IFCAXIS2PLACEMENT3D(#20,#3,#4);",
        "#22=IFCLOCALPLACEMENT($,#21);",
        "#23=IFCRECTANGLEPROFILEDEF(.AREA.,$,#9,200.,2000.);",
        "#24=IFCEXTRUDEDAREASOLID(#23,#5,#3,168.);",
        "#25=IFCSHAPEREPRESENTATION($,'Body','SweptSolid',(#24));",
        "#26=IFCPRODUCTDEFINITIONSHAPE($,$,(#25));",
        "#27=IFCPIPESEGMENT('g2',$,'PIPE-ROW-A',$,'Pipe',#22,#26,$,$);",
        "#30=IFCCARTESIANPOINT((0.,0.,299.));",
        "#31=IFCAXIS2PLACEMENT3D(#30,#3,#4);",
        "#32=IFCLOCALPLACEMENT($,#31);",
        "#33=IFCCABLECARRIERSEGMENT('g3',$,'TRAY-1',$,'Tray',#32,#13,$,$);",
        "ENDSEC;",
        "END-ISO-10303-21;",
    ])
    mep_root = tmp_path / "mep_case"
    (mep_root / "output").mkdir(parents=True)
    (mep_root / "output" / "model.ifc").write_text(ifc_text, encoding="utf-8")
    res = discipline_mep_spatial.verify_deliverables(mep_root)
    assert res["passed"] is False
    assert any("PIPE-TRUNK x PIPE-ROW-A" in err for err in res["blocking_errors"])
    assert any("131.0 mm < 300.0 mm" in err for err in res["blocking_errors"])


def test_discipline_structural_runs_check_workbook_argmax(tmp_path: Path) -> None:
    xlsx = _make_minimal_xlsx_bytes({
        "CalcSummary": [
            ["zone_id", "governing_scenario", "shear_demand_plf"],
            ["Z1", "S04", 936.5],
        ],
        "Diaphragm": [
            ["scenario", "max_shear_plf"],
            ["S05", 343.0],
            ["S08", 936.5],
        ],
    })
    root = tmp_path / "struct_argmax"
    (root / "output").mkdir(parents=True)
    with zipfile.ZipFile(root / "output" / "submission.zip", "w") as zf:
        zf.writestr("calc.xlsx", xlsx)
    res = discipline_structural.verify_deliverables(root)
    assert res["passed"] is False
    assert any("argmax mismatch" in e.lower() and "S08" in e for e in res["blocking_errors"])


def test_collect_artifacts_skips_input_template_and_project_dirs(tmp_path: Path) -> None:
    (tmp_path / "templates").mkdir()
    (tmp_path / "templates" / "blank_TEMPLATE.xlsx").write_bytes(
        _make_minimal_xlsx_bytes({"Summary": [["Cost"], ["#N/A"]]})
    )
    (tmp_path / "input").mkdir()
    (tmp_path / "input" / "baseline.json").write_text(json.dumps({"total_cost": 100.0}), encoding="utf-8")
    (tmp_path / "project").mkdir()
    (tmp_path / "project" / "notes.md").write_text("TODO: baseline note\n", encoding="utf-8")
    (tmp_path / "output").mkdir()
    (tmp_path / "output" / "estimate.json").write_text(
        json.dumps({"total_cost": 250.0, "basis": "ASCE 7-22"}), encoding="utf-8"
    )
    (tmp_path / "output" / "memo.md").write_text(
        "Basis per ASCE 7-22: total cost = 250.0 USD (100 sf).\n", encoding="utf-8"
    )

    arts = collect_artifacts(tmp_path)
    assert all(not k.startswith(("templates/", "input/", "project/")) for k in arts)
    assert discipline_rubric_memo.verify_deliverables(tmp_path)["passed"] is True


@pytest.mark.asyncio
async def test_finish_synthesizes_nonempty_final_message_and_rubric_skips_empty_guard(
    tmp_path: Path,
) -> None:
    # 1. finish() on OutOfTime/error still emits structured non-empty final_message
    workdir = tmp_path / "ws_finish"
    workdir.mkdir()
    session = _make_local_session(workdir, "Provide design summary.", time_left_val=5.0)
    agent = serve.Agent(
        session,
        client=_CustomClient([_StatusErr(500, "down")]),
        model_name="gemini-4-hydrogen",
        state_dir=tmp_path / "st_finish",
        max_api_retries=0,
    )
    await agent.pin_invariant("GOVERNING_CODE", "ASCE 7-22", "", "Cl 1.1")
    agent.last_deliverable = {
        "summary": "Roof diaphragm verified.",
        "quantities": {"max_shear": {"value": 936.5, "unit": "plf"}},
    }
    msg = await agent.finish("Time is almost up.")
    assert "Engineering Deliverable Summary" in msg
    assert "936.5 plf" in msg
    assert "ASCE 7-22" in msg
    assert session.final_message == msg

    # 2. Substantive rubric answer in late turns is NOT falsely blocked by NO-EMPTY-TOOL-GUARD
    rubric_ws = tmp_path / "ws_rubric"
    rubric_ws.mkdir()
    long_memo = (
        "# Engineering Review Memorandum\n\n"
        "Basis: Analysis follows IBC 2024 and ASCE 7-22 criteria with explicit units.\n"
        "Design wind pressure = 29.93 psf, roof shear = 566.8 plf, deflection = 0.882 in <= 1.60 in.\n"
        "All checks satisfy governing code limits with zero unresolved items.\n"
    )
    client, frames, _ = await _run_ws_agent(
        rubric_ws,
        tmp_path / "st_rubric",
        [_text_turn(long_memo)],
        instruction="Prepare an engineering review memorandum citing IBC and ASCE 7-22.",
        max_turns=35,
    )
    assert len(client.chat.completions.calls) == 1
    assert any(f.get("type") == "done" and f.get("final_message") == long_memo.strip() for f in frames)
