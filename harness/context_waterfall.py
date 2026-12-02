"""Crystal Waterfall v3: immutable invariant pins, NOOA span folding, and unused-lesson pruning."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any


class PinImmutabilityError(ValueError):
    """Raised when code attempts to mutate an existing immutable invariant pin."""


def estimate_tokens(text: str) -> int:
    """Fast deterministic token approximation (~4 chars/token)."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


@dataclass(frozen=True)
class Pin:
    """Immutable engineering invariant pin preserved across context compaction."""

    key: str
    value: Any
    unit: str = ""
    source_clause: str = ""
    pinned_at: str = "turn:0"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Pin":
        return cls(
            key=str(data["key"]),
            value=data["value"],
            unit=str(data.get("unit", "")),
            source_clause=str(data.get("source_clause", "")),
            pinned_at=str(data.get("pinned_at", "turn:0")),
        )


@dataclass
class Span:
    """Working context span that can be folded NOOA-style without touching pins."""

    span_id: str
    kind: str
    content: str
    turn: int
    tokens: int = 0
    folded: bool = False
    summary: str = ""
    artifact_ref: str = ""

    def __post_init__(self) -> None:
        if self.tokens <= 0:
            self.tokens = estimate_tokens(self.summary if self.folded else self.content)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Span":
        return cls(**data)


@dataclass
class Lesson:
    """Tracked heuristic or lesson subject to usage-based pruning under token pressure."""

    lesson_id: str
    text: str
    created_turn: int
    last_used_turn: int
    use_count: int = 0
    tokens: int = 0
    tags: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.tokens <= 0:
            self.tokens = estimate_tokens(self.text)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["tags"] = list(self.tags)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Lesson":
        return cls(
            lesson_id=str(data["lesson_id"]),
            text=str(data["text"]),
            created_turn=int(data["created_turn"]),
            last_used_turn=int(data["last_used_turn"]),
            use_count=int(data.get("use_count", 0)),
            tokens=int(data.get("tokens", 0)),
            tags=tuple(data.get("tags", ())),
        )


_NUM_UNIT_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:kN\*m|kip\*ft|MPa|GPa|kPa|Pa|psi|ksi|kN|MN|kip|mm|cm|m|in|ft|kW|W|V|A|Ohm)\b"
)
_FILE_RE = re.compile(r"\b[\w./-]+\.(?:py|csv|json|pdf|xlsx|dxf|txt|md)\b")


def _summarize_span_nooa(span: Span, max_chars: int = 240) -> str:
    """Produce a compact typed NOOA summary preserving numbers, units, and file pointers."""
    lines = [ln.strip() for ln in span.content.splitlines() if ln.strip()]
    head = lines[0][:100] if lines else ""
    nums = list(dict.fromkeys(_NUM_UNIT_RE.findall(span.content)))[:6]
    files = list(dict.fromkeys(_FILE_RE.findall(span.content)))[:4]
    parts = [f"[{span.kind}@t{span.turn}]"]
    if head:
        parts.append(head)
    if nums:
        parts.append("vals=" + ",".join(nums))
    if files:
        parts.append("files=" + ",".join(files))
    if span.artifact_ref:
        parts.append(f"ref={span.artifact_ref}")
    summary = " | ".join(parts)
    if len(summary) > max_chars:
        summary = summary[: max_chars - 3] + "..."
    return summary


class CrystalWaterfall:
    """Manages immutable invariant pins, NOOA span folding, and unused-lesson pruning."""

    def __init__(
        self,
        max_tokens: int = 16_000,
        fold_trigger_ratio: float = 0.75,
        min_span_tokens_to_fold: int = 80,
        lesson_stale_turns: int = 3,
    ) -> None:
        self.max_tokens = max_tokens
        self.fold_trigger_ratio = fold_trigger_ratio
        self.min_span_tokens_to_fold = min_span_tokens_to_fold
        self.lesson_stale_turns = lesson_stale_turns
        self._pins: dict[str, Pin] = {}
        self._spans: list[Span] = []
        self._lessons: dict[str, Lesson] = {}
        self._span_seq = 0
        self.pruned_lesson_ids: list[str] = []

    def pin(
        self,
        key: str,
        value: Any,
        unit: str = "",
        source_clause: str = "",
        pinned_at: str = "turn:0",
    ) -> Pin:
        """Register an immutable engineering invariant; rejects conflicting re-pins."""
        if not key or not key.strip():
            raise ValueError("Pin key cannot be empty.")
        candidate = Pin(
            key=key.strip(),
            value=value,
            unit=unit.strip(),
            source_clause=source_clause.strip(),
            pinned_at=pinned_at or "turn:0",
        )
        existing = self._pins.get(candidate.key)
        if existing is not None:
            if (
                existing.value == candidate.value
                and existing.unit == candidate.unit
                and existing.source_clause == candidate.source_clause
            ):
                return existing
            raise PinImmutabilityError(
                f"Immutable pin '{candidate.key}' cannot be overwritten "
                f"(existing={existing.value} {existing.unit!r}, new={candidate.value} {candidate.unit!r})."
            )
        self._pins[candidate.key] = candidate
        return candidate

    def get_pin(self, key: str) -> Pin | None:
        return self._pins.get(key)

    def list_pins(self) -> list[Pin]:
        return list(self._pins.values())

    def add_span(
        self,
        kind: str,
        content: str,
        turn: int,
        artifact_ref: str = "",
        span_id: str | None = None,
    ) -> Span:
        self._span_seq += 1
        sid = span_id or f"span-{self._span_seq}"
        span = Span(
            span_id=sid,
            kind=kind,
            content=content,
            turn=turn,
            tokens=estimate_tokens(content),
            artifact_ref=artifact_ref,
        )
        self._spans.append(span)
        return span

    def add_lesson(
        self,
        lesson_id: str,
        text: str,
        turn: int,
        tags: tuple[str, ...] = (),
    ) -> Lesson:
        lesson = Lesson(
            lesson_id=lesson_id,
            text=text,
            created_turn=turn,
            last_used_turn=turn,
            use_count=0,
            tokens=estimate_tokens(text),
            tags=tags,
        )
        self._lessons[lesson_id] = lesson
        return lesson

    def mark_lesson_used(self, lesson_id: str, turn: int) -> None:
        if lesson_id in self._lessons:
            lesson = self._lessons[lesson_id]
            lesson.use_count += 1
            lesson.last_used_turn = max(lesson.last_used_turn, turn)

    def list_spans(self) -> list[Span]:
        return list(self._spans)

    def list_lessons(self) -> list[Lesson]:
        return list(self._lessons.values())

    def total_tokens(self) -> int:
        pin_toks = sum(
            estimate_tokens(f"{p.key}={p.value} {p.unit} ({p.source_clause})")
            for p in self._pins.values()
        )
        span_toks = sum(s.tokens for s in self._spans)
        lesson_toks = sum(l.tokens for l in self._lessons.values())
        return pin_toks + span_toks + lesson_toks

    def fold_spans(self, keep_recent: int = 2) -> int:
        """Fold older verbose spans into compact NOOA summaries while keeping pins untouched."""
        if len(self._spans) <= keep_recent:
            return 0
        foldable_end = len(self._spans) - max(0, keep_recent)
        folded_count = 0
        for span in self._spans[:foldable_end]:
            if span.folded:
                continue
            if span.tokens < self.min_span_tokens_to_fold and span.kind not in ("tool", "search", "index"):
                continue
            summary = _summarize_span_nooa(span)
            new_tokens = estimate_tokens(summary)
            if new_tokens < span.tokens or span.kind in ("tool", "search", "index"):
                span.summary = summary
                span.content = summary
                span.tokens = new_tokens
                span.folded = True
                folded_count += 1
        return folded_count

    def prune_unused_lessons(self, current_turn: int, aggressive: bool = False) -> list[str]:
        """Evict stale unused lessons first; under aggressive pressure evict lowest-utility lessons."""
        pruned: list[str] = []
        stale_keys = [
            lid
            for lid, lesson in self._lessons.items()
            if lesson.use_count == 0 and (current_turn - lesson.last_used_turn) >= self.lesson_stale_turns
        ]
        for lid in stale_keys:
            del self._lessons[lid]
            pruned.append(lid)
            self.pruned_lesson_ids.append(lid)

        if aggressive and self.total_tokens() > self.max_tokens and self._lessons:
            ordered = sorted(
                self._lessons.values(),
                key=lambda item: (item.use_count, item.last_used_turn, -item.tokens),
            )
            for lesson in ordered:
                if self.total_tokens() <= self.max_tokens:
                    break
                del self._lessons[lesson.lesson_id]
                pruned.append(lesson.lesson_id)
                self.pruned_lesson_ids.append(lesson.lesson_id)
        return pruned

    def compact(self, current_turn: int) -> dict[str, Any]:
        """Run NOOA span folding and unused-lesson pruning when approaching token budget."""
        before_tokens = self.total_tokens()
        trigger_tokens = int(self.max_tokens * self.fold_trigger_ratio)
        spans_folded = 0
        pruned: list[str] = []

        if before_tokens >= trigger_tokens:
            spans_folded = self.fold_spans(keep_recent=2)
            pruned.extend(self.prune_unused_lessons(current_turn, aggressive=False))

        if self.total_tokens() > self.max_tokens:
            spans_folded += self.fold_spans(keep_recent=1)
            pruned.extend(self.prune_unused_lessons(current_turn, aggressive=True))

        return {
            "before_tokens": before_tokens,
            "after_tokens": self.total_tokens(),
            "spans_folded": spans_folded,
            "lessons_pruned": pruned,
            "pins_preserved": len(self._pins),
        }

    def render_prompt_context(self) -> str:
        """Render deterministic prompt block with immutable pins first."""
        sections: list[str] = []
        if self._pins:
            pin_lines = [
                f"- {p.key}: {p.value}"
                + (f" {p.unit}" if p.unit else "")
                + (f" [{p.source_clause}]" if p.source_clause else "")
                for p in self._pins.values()
            ]
            sections.append("## IMMUTABLE INVARIANT PINS\n" + "\n".join(pin_lines))

        if self._lessons:
            lesson_lines = [
                f"- ({l.lesson_id}, uses={l.use_count}): {l.text}"
                for l in self._lessons.values()
            ]
            sections.append("## ACTIVE LESSONS\n" + "\n".join(lesson_lines))

        if self._spans:
            span_lines = [
                f"- {s.span_id} ({s.kind}, {'folded' if s.folded else 'raw'}): {s.summary if s.folded else s.content}"
                for s in self._spans
            ]
            sections.append("## WORKING SPANS\n" + "\n".join(span_lines))

        return "\n\n".join(sections)

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_tokens": self.max_tokens,
            "fold_trigger_ratio": self.fold_trigger_ratio,
            "min_span_tokens_to_fold": self.min_span_tokens_to_fold,
            "lesson_stale_turns": self.lesson_stale_turns,
            "pins": [p.to_dict() for p in self._pins.values()],
            "spans": [s.to_dict() for s in self._spans],
            "lessons": [l.to_dict() for l in self._lessons.values()],
            "span_seq": self._span_seq,
            "pruned_lesson_ids": list(self.pruned_lesson_ids),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CrystalWaterfall":
        wf = cls(
            max_tokens=int(data.get("max_tokens", 16_000)),
            fold_trigger_ratio=float(data.get("fold_trigger_ratio", 0.75)),
            min_span_tokens_to_fold=int(data.get("min_span_tokens_to_fold", 80)),
            lesson_stale_turns=int(data.get("lesson_stale_turns", 3)),
        )
        for p in data.get("pins", []):
            pin = Pin.from_dict(p)
            wf._pins[pin.key] = pin
        wf._spans = [Span.from_dict(s) for s in data.get("spans", [])]
        for l_data in data.get("lessons", []):
            lesson = Lesson.from_dict(l_data)
            wf._lessons[lesson.lesson_id] = lesson
        wf._span_seq = int(data.get("span_seq", len(wf._spans)))
        wf.pruned_lesson_ids = list(data.get("pruned_lesson_ids", []))
        return wf


DEFAULT_MAX_ACTIVE_IMAGES = 3


def _extract_image_label(content: list[Any], part_idx: int) -> str:
    """Infer a concise human-readable label for an image_url block from its preceding text part."""
    if part_idx > 0 and isinstance(content[part_idx - 1], dict) and content[part_idx - 1].get("type") == "text":
        prev = str(content[part_idx - 1].get("text", "")).strip()
        if prev.startswith("Image: "):
            body = prev[len("Image: "):]
            # Strip trailing size metadata like " (800x600, orig 1600x1200)"
            idx = body.rfind(" (")
            label = body[:idx] if idx > 0 else body
            if label.strip():
                return label.strip()
        if prev:
            return prev[:80]
    return "image"


def count_active_images(messages: list[dict[str, Any]]) -> int:
    """Count active `image_url` blocks currently retained in chat messages."""
    total = 0
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    total += 1
    return total


def evict_old_images(
    messages: list[dict[str, Any]],
    max_active_images: int = DEFAULT_MAX_ACTIVE_IMAGES,
) -> int:
    """Crystal Image Eviction: retain only the newest `max_active_images` raw base64 payloads.

    Older `image_url` blocks are replaced in place with a concise text placeholder reminding
    the model that extracted values should already be pinned via `pin_invariant` (or can be
    re-inspected via `view_image`). Guarantees O(1) vision token footprint across long runs.
    """
    keep = max(0, int(max_active_images))
    locations: list[tuple[list[Any], int, str]] = []
    for msg in messages:
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for idx, part in enumerate(content):
            if isinstance(part, dict) and part.get("type") == "image_url":
                locations.append((content, idx, _extract_image_label(content, idx)))

    evict_count = len(locations) - keep
    if evict_count <= 0:
        return 0

    for content, idx, label in locations[:evict_count]:
        content[idx] = {
            "type": "text",
            "text": (
                f"[Evicted visual attachment: {label} — values should be in pinned invariants; "
                "call view_image again if needed]"
            ),
        }
    return evict_count
