"""Unit tests for Crystal Waterfall v3: immutable pins, NOOA folding, and lesson pruning."""

from __future__ import annotations

import pytest

from harness.context_waterfall import CrystalWaterfall, PinImmutabilityError


def test_immutable_pins_cannot_be_mutated() -> None:
    wf = CrystalWaterfall()
    p1 = wf.pin("load_factor_dead", 1.2, unit="ratio", source_clause="ASCE-7-2.3.1")
    # Idempotent identical re-pin succeeds
    p2 = wf.pin("load_factor_dead", 1.2, unit="ratio", source_clause="ASCE-7-2.3.1")
    assert p1 == p2

    # Conflicting value or unit raises PinImmutabilityError
    with pytest.raises(PinImmutabilityError):
        wf.pin("load_factor_dead", 1.4, unit="ratio", source_clause="ASCE-7-2.3.1")
    with pytest.raises(PinImmutabilityError):
        wf.pin("load_factor_dead", 1.2, unit="%", source_clause="ASCE-7-2.3.1")


def test_nooa_span_folding_preserves_pins_and_reduces_tokens() -> None:
    wf = CrystalWaterfall(max_tokens=300, fold_trigger_ratio=0.5, min_span_tokens_to_fold=30)
    wf.pin("f_c", 35.0, unit="MPa", source_clause="ACI-318-19.2")
    wf.pin("gamma_s", 1.15, unit="ratio", source_clause="EC2-2.4.2")

    verbose_text = (
        "Indexed beam_schedule.csv and spec.txt\n"
        + "Detected member load 245.5 kN at span 6.0 m with moment 180.0 kN*m.\n" * 12
    )
    wf.add_span("index", verbose_text, turn=1, artifact_ref="spills/idx1.log")
    wf.add_span("tool", "Running section check\n" + "iteration line ok 120.0 MPa\n" * 10, turn=2)
    wf.add_span("extract", "Extracted table rows", turn=3)
    wf.add_span("reasoning", "Final check active", turn=4)

    before = wf.total_tokens()
    stats = wf.compact(current_turn=4)
    after = wf.total_tokens()

    assert stats["spans_folded"] >= 2
    assert after < before
    assert stats["pins_preserved"] == 2
    assert wf.get_pin("f_c") is not None
    assert wf.get_pin("f_c").value == 35.0
    rendered = wf.render_prompt_context()
    assert "f_c: 35.0 MPa" in rendered
    assert "spills/idx1.log" in rendered


def test_unused_lesson_pruning_and_serialization_roundtrip() -> None:
    wf = CrystalWaterfall(max_tokens=100, fold_trigger_ratio=0.5, lesson_stale_turns=2)
    wf.pin("V_sys", 480.0, unit="V", source_clause="NEC-220")
    wf.add_lesson("unused_stale", "Remember old obsolete table lookup for section A " * 4, turn=0)
    wf.add_lesson("active_used", "Always verify line-to-line sqrt(3) factor in 3-phase power", turn=0)
    wf.mark_lesson_used("active_used", turn=2)

    stats = wf.compact(current_turn=3)
    assert "unused_stale" in stats["lessons_pruned"]
    remaining_ids = {l.lesson_id for l in wf.list_lessons()}
    assert "unused_stale" not in remaining_ids
    assert "active_used" in remaining_ids

    restored = CrystalWaterfall.from_dict(wf.to_dict())
    assert restored.get_pin("V_sys") == wf.get_pin("V_sys")
    assert [l.lesson_id for l in restored.list_lessons()] == [l.lesson_id for l in wf.list_lessons()]
