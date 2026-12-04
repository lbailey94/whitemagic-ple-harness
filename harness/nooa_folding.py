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

"""NVIDIA NOOA Model-Curated Span Folding + HKUST Unused-Lesson Deletion.

Implements:
- NOOA (`arXiv:2611.34147`): explicit `fold_span(messages, start_turn, end_turn, summary_pin)`
  that replaces a contiguous turn span with a compact pinned summary block while leaving
  Turn-0 prefix and the untouched suffix verbatim for suffix-KV cache reuse.
- HKUST (`arXiv:2611.28244`): Turn-15+ unused-lesson deletion (`prune_unused_spans`) that
  deletes unreferenced intermediate scratch/discovery turns outright rather than merging
  stale chatter into rolling summaries.
- Deterministic 32K-budget Gemma Turn-22 Cliff A/B simulator (`simulate_turn22_cliff_ab`).
"""

from __future__ import annotations

import copy
import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any

DEFAULT_32K_BUDGET = 32_768
DEFAULT_TURN_PRUNE_THRESHOLD = 15

_ARTIFACT_RE = re.compile(
    r"(?:output/|inputs?/|project/|templates?/)?[\w./-]+\.(?:py|json|csv|xlsx|dxf|pdf|zip|ifc|md|txt|log|yaml|yml)\b"
)
_SYMBOL_RE = re.compile(r"\b(?:[A-Z][A-Z0-9_]{2,}|[a-z]+_[a-z0-9_]+)\b")
_ERROR_RE = re.compile(
    r"(?:Traceback|SyntaxError|ModuleNotFoundError|FileNotFoundError|RuntimeError|"
    r"ValueError|G=0|ERR_[A-Z0-9_]+|\[OUTPUT-SELF-CHECK\]|\[DELIVERABLE-MISSING\]|"
    r"exit code [1-9]\d*|critical_issues)",
    re.I,
)
_DELIVERABLE_TOOL_RE = re.compile(
    r"\b(?:write_file|edit_file|pin_invariant|verify_and_checkpoint|optimize_objective)\b"
)
_SCRATCH_CMD_RE = re.compile(
    r"\b(?:ls\b|find\b|head\b|tail\b|cat\b|wc\b|pwd\b|echo\b|inspect_|probe|check_env|which\b)",
    re.I,
)


def estimate_message_tokens(msg: dict[str, Any]) -> int:
    """Fast deterministic token count (~4 UTF-8 bytes per token) for a chat message."""
    payload = {k: v for k, v in msg.items() if k not in ("output_items", "turn")}
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return max(1, (len(raw.encode("utf-8")) + 3) // 4)


def estimate_messages_tokens(messages: list[dict[str, Any]]) -> int:
    """Sum token estimate across a chat message list."""
    return sum(estimate_message_tokens(m) for m in messages)


def _message_text(msg: dict[str, Any]) -> str:
    """Flatten text, tool calls, and content parts into a searchable string."""
    parts: list[str] = []
    content = msg.get("content")
    if isinstance(content, str):
        parts.append(content)
    elif isinstance(content, list):
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
    tool_calls = msg.get("tool_calls")
    if isinstance(tool_calls, list):
        for tc in tool_calls:
            if isinstance(tc, dict):
                fn = tc.get("function") or {}
                parts.append(str(fn.get("name", "")))
                parts.append(str(fn.get("arguments", "")))
    return "\n".join(parts)


_FOLDED_HEADER_RE = re.compile(r"^\[NOOA_FOLDED_SPAN\s+turns=(\d+)\.\.(\d+)\]")


def group_messages_by_turn(messages: list[dict[str, Any]]) -> list[tuple[int, list[int]]]:
    """Group message indices by logical turn id while keeping Turn-0 prefix intact.

    Turn 0 always owns the leading `system` and initial `user` prompt (if present).
    Subsequent `assistant` messages begin working turns, along with their paired `tool`
    responses and any immediate steering `user` messages. `[NOOA_FOLDED_SPAN turns=a..b]`
    blocks advance the logical turn cursor to `b` so subsequent `fold_span` calls
    continue to address original turn numbers stably without mutating message schemas.
    """
    if not messages:
        return []

    explicit_turns = [
        m.get("turn") for i, m in enumerate(messages) if i >= 2 and isinstance(m.get("turn"), int)
    ]
    if explicit_turns and len(explicit_turns) == max(0, len(messages) - 2):
        grouped: dict[int, list[int]] = {}
        for idx, msg in enumerate(messages):
            t_id = 0 if idx < 2 else max(1, int(msg["turn"]))
            grouped.setdefault(t_id, []).append(idx)
        return sorted(grouped.items(), key=lambda kv: kv[0])

    groups: list[tuple[int, list[int]]] = []
    turn0_indices: list[int] = []
    start_idx = 0
    if messages[0].get("role") == "system":
        turn0_indices.append(0)
        start_idx = 1
        if len(messages) > 1 and messages[1].get("role") == "user":
            turn0_indices.append(1)
            start_idx = 2
    elif messages[0].get("role") == "user":
        turn0_indices.append(0)
        start_idx = 1

    if turn0_indices:
        groups.append((0, turn0_indices))

    current_turn = 0
    current_indices: list[int] = []
    for idx in range(start_idx, len(messages)):
        role = messages[idx].get("role")
        content = messages[idx].get("content")
        folded_match = (
            _FOLDED_HEADER_RE.match(content.strip())
            if role == "user" and isinstance(content, str)
            else None
        )
        if folded_match:
            if current_indices:
                groups.append((current_turn, current_indices))
                current_indices = []
            span_end = int(folded_match.group(2))
            current_turn = max(current_turn + 1, span_end)
            groups.append((current_turn, [idx]))
        elif role == "assistant":
            if current_indices:
                groups.append((current_turn, current_indices))
                current_indices = []
            current_turn += 1
            current_indices.append(idx)
        elif role == "tool":
            if current_turn == 0:
                current_turn = 1
            current_indices.append(idx)
        else:
            # User steering or image attachment attached after a turn or starting a turn
            if current_indices:
                current_indices.append(idx)
            else:
                current_turn += 1
                current_indices.append(idx)
    if current_indices:
        groups.append((current_turn, current_indices))
    return groups


@dataclass
class TurnReference:
    """Tracked artifacts, symbols, errors, and utility metadata for one logical turn."""

    turn_id: int
    message_indices: list[int]
    tokens: int
    artifacts: set[str] = field(default_factory=set)
    symbols: set[str] = field(default_factory=set)
    errors: list[str] = field(default_factory=list)
    tool_names: set[str] = field(default_factory=set)
    has_deliverable_action: bool = False
    has_folded_summary: bool = False
    is_scratch_discovery: bool = False

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["artifacts"] = sorted(self.artifacts)
        d["symbols"] = sorted(self.symbols)
        d["tool_names"] = sorted(self.tool_names)
        return d


class SpanFoldingManager:
    """Tracks per-turn references and executes NOOA span folding + HKUST unused-turn deletion."""

    def __init__(self, prune_turn_threshold: int = DEFAULT_TURN_PRUNE_THRESHOLD) -> None:
        self.prune_turn_threshold = max(1, int(prune_turn_threshold))
        self.turn_records: dict[int, TurnReference] = {}
        self.fold_history: list[dict[str, Any]] = []
        self.last_metrics: dict[str, Any] = {}

    def analyze_turns(self, messages: list[dict[str, Any]]) -> list[TurnReference]:
        """Extract artifacts, symbols, errors, and scratch signals per logical turn."""
        groups = group_messages_by_turn(messages)
        records: list[TurnReference] = []
        self.turn_records.clear()

        for turn_id, indices in groups:
            combined_parts: list[str] = []
            toks = 0
            tool_names: set[str] = set()
            has_folded = False
            for idx in indices:
                msg = messages[idx]
                toks += estimate_message_tokens(msg)
                txt = _message_text(msg)
                combined_parts.append(txt)
                if "[NOOA_FOLDED_SPAN" in txt:
                    has_folded = True
                for tc in msg.get("tool_calls") or []:
                    if isinstance(tc, dict):
                        fn_name = str((tc.get("function") or {}).get("name") or "")
                        if fn_name:
                            tool_names.add(fn_name)

            blob = "\n".join(combined_parts)
            artifacts = {m.strip() for m in _ARTIFACT_RE.findall(blob)}
            symbols = {s for s in _SYMBOL_RE.findall(blob) if len(s) <= 48}
            errors = [m.strip() for m in _ERROR_RE.findall(blob)][:6]
            has_deliverable_action = bool(
                tool_names & {"write_file", "edit_file", "pin_invariant", "verify_and_checkpoint", "optimize_objective"}
                or _DELIVERABLE_TOOL_RE.search(blob)
                or "output/" in blob
                or "G=1 persisted" in blob
            )
            is_scratch = (
                turn_id >= 1
                and not has_deliverable_action
                and not has_folded
                and not errors
                and (
                    bool(_SCRATCH_CMD_RE.search(blob))
                    or bool(tool_names & {"bash", "read_file", "index_workspace"})
                    or "scratch" in blob.lower()
                )
            )
            rec = TurnReference(
                turn_id=turn_id,
                message_indices=list(indices),
                tokens=toks,
                artifacts=artifacts,
                symbols=symbols,
                errors=errors,
                tool_names=tool_names,
                has_deliverable_action=has_deliverable_action,
                has_folded_summary=has_folded,
                is_scratch_discovery=is_scratch,
            )
            self.turn_records[turn_id] = rec
            records.append(rec)
        return records

    @staticmethod
    def _referenced_in_records(
        rec: TurnReference,
        downstream_records: list[TurnReference],
    ) -> bool:
        """Return True if any artifact/symbol produced in `rec` is referenced downstream."""
        if rec.has_deliverable_action or rec.has_folded_summary or rec.errors:
            return True
        if not downstream_records:
            return False

        # Prefer checking references from non-scratch/active downstream turns first,
        # while still honoring explicit shared file artifacts anywhere downstream.
        active_downstream = [d for d in downstream_records if not d.is_scratch_discovery]
        downstream_artifacts: set[str] = set()
        for d in downstream_records:
            downstream_artifacts.update(d.artifacts)

        if rec.artifacts & downstream_artifacts:
            return True

        if not active_downstream:
            return False

        active_symbols: set[str] = set()
        for d in active_downstream:
            active_symbols.update(d.symbols)

        boilerplate = {"tool_calls", "exit_code", "read_file", "write_file", "type_text"}
        meaningful_syms = {s for s in rec.symbols if s not in boilerplate}
        return len(meaningful_syms & active_symbols) >= 2

    def fold_span(
        self,
        messages: list[dict[str, Any]],
        start_turn: int,
        end_turn: int,
        summary_pin: str,
        drop_unused: bool = True,
        *,
        inplace: bool = False,
    ) -> dict[str, Any]:
        """NOOA model-curated span folding over `[start_turn, end_turn]` with suffix-KV preservation."""
        if not messages:
            return {
                "ok": False,
                "messages": messages if inplace else [],
                "reason": "empty_messages",
                "tokens_before": 0,
                "tokens_after": 0,
                "tokens_saved": 0,
                "suffix_preserved_ratio": 0.0,
                "kv_reuse_ratio": 0.0,
                "folded_turns": [],
                "dropped_unused_turns": [],
                "kept_referenced_turns": [],
            }

        s_turn = max(1, int(start_turn))
        e_turn = max(s_turn, int(end_turn))
        records = self.analyze_turns(messages)
        tokens_before = estimate_messages_tokens(messages)

        prefix_records = [r for r in records if r.turn_id < s_turn]
        target_records = [r for r in records if s_turn <= r.turn_id <= e_turn]
        suffix_records = [r for r in records if r.turn_id > e_turn]

        if not target_records:
            out_msgs = messages if inplace else copy.deepcopy(messages)
            prefix_toks = sum(r.tokens for r in prefix_records)
            suffix_toks = sum(r.tokens for r in suffix_records)
            metrics = {
                "ok": False,
                "messages": out_msgs,
                "reason": "no_matching_turns",
                "start_turn": s_turn,
                "end_turn": e_turn,
                "folded_turns": [],
                "dropped_unused_turns": [],
                "kept_referenced_turns": [],
                "tokens_before": tokens_before,
                "tokens_after": tokens_before,
                "tokens_saved": 0,
                "prefix_tokens": prefix_toks,
                "suffix_tokens": suffix_toks,
                "suffix_preserved_ratio": 1.0 if suffix_toks > 0 else 0.0,
                "kv_reuse_ratio": round((prefix_toks + suffix_toks) / max(1, tokens_before), 4),
                "summary_pin": summary_pin,
            }
            self.last_metrics = {k: v for k, v in metrics.items() if k != "messages"}
            return metrics

        dropped_turns: list[int] = []
        kept_turns: list[int] = []
        kept_artifacts: list[str] = []
        kept_errors: list[str] = []

        for r in target_records:
            referenced = self._referenced_in_records(r, suffix_records)
            if drop_unused and not referenced and r.is_scratch_discovery:
                dropped_turns.append(r.turn_id)
            else:
                kept_turns.append(r.turn_id)
                for art in sorted(r.artifacts):
                    if art not in kept_artifacts:
                        kept_artifacts.append(art)
                for err in r.errors:
                    if err not in kept_errors:
                        kept_errors.append(err)

        pin_body = summary_pin.strip() or f"Folded turns {s_turn}..{e_turn}"
        meta_parts = [f"[NOOA_FOLDED_SPAN turns={s_turn}..{e_turn}] {pin_body}"]
        if kept_artifacts:
            meta_parts.append("artifacts=" + ",".join(kept_artifacts[:8]))
        if kept_errors:
            meta_parts.append("errors=" + "; ".join(kept_errors[:3]))
        if dropped_turns:
            meta_parts.append(f"pruned_unused_turns={dropped_turns}")
        folded_msg = {"role": "user", "content": "\n".join(meta_parts)}

        prefix_msgs = [
            messages[i] if inplace else copy.deepcopy(messages[i])
            for r in prefix_records
            for i in r.message_indices
        ]
        suffix_msgs = [
            messages[i] if inplace else copy.deepcopy(messages[i])
            for r in suffix_records
            for i in r.message_indices
        ]

        new_messages = prefix_msgs + [folded_msg] + suffix_msgs
        if inplace:
            messages[:] = new_messages
            out_msgs = messages
        else:
            out_msgs = new_messages

        prefix_toks = sum(estimate_message_tokens(m) for m in prefix_msgs)
        suffix_toks_before = sum(r.tokens for r in suffix_records)
        suffix_toks_after = sum(estimate_message_tokens(m) for m in suffix_msgs)
        tokens_after = estimate_messages_tokens(out_msgs)
        suffix_preserved_ratio = (
            round(min(suffix_toks_before, suffix_toks_after) / suffix_toks_before, 4)
            if suffix_toks_before > 0
            else 0.0
        )
        kv_reuse_ratio = round((prefix_toks + suffix_toks_after) / max(1, tokens_after), 4)

        result = {
            "ok": True,
            "messages": out_msgs,
            "start_turn": s_turn,
            "end_turn": e_turn,
            "folded_turns": [r.turn_id for r in target_records],
            "dropped_unused_turns": dropped_turns,
            "kept_referenced_turns": kept_turns,
            "tokens_before": tokens_before,
            "tokens_after": tokens_after,
            "tokens_saved": max(0, tokens_before - tokens_after),
            "prefix_tokens": prefix_toks,
            "suffix_tokens": suffix_toks_after,
            "suffix_preserved_ratio": suffix_preserved_ratio,
            "kv_reuse_ratio": kv_reuse_ratio,
            "summary_pin": pin_body,
        }
        record_meta = {k: v for k, v in result.items() if k != "messages"}
        self.fold_history.append(record_meta)
        self.last_metrics = record_meta
        return result

    def prune_unused_spans(
        self,
        messages: list[dict[str, Any]],
        current_turn: int,
        min_turn_threshold: int | None = None,
        keep_recent_turns: int = 4,
        *,
        inplace: bool = False,
    ) -> dict[str, Any]:
        """HKUST Turn-15+ unused-lesson deletion: delete unreferenced scratch turns without re-summarizing."""
        threshold = self.prune_turn_threshold if min_turn_threshold is None else int(min_turn_threshold)
        tokens_before = estimate_messages_tokens(messages)
        if current_turn < threshold or not messages:
            out_msgs = messages if inplace else copy.deepcopy(messages)
            return {
                "triggered": False,
                "messages": out_msgs,
                "pruned_turns": [],
                "kept_turns": [],
                "tokens_before": tokens_before,
                "tokens_after": tokens_before,
                "tokens_saved": 0,
                "suffix_preserved_ratio": 1.0,
                "kv_reuse_ratio": 1.0,
            }

        records = self.analyze_turns(messages)
        if not records:
            out_msgs = messages if inplace else copy.deepcopy(messages)
            return {
                "triggered": False,
                "messages": out_msgs,
                "pruned_turns": [],
                "kept_turns": [],
                "tokens_before": tokens_before,
                "tokens_after": tokens_before,
                "tokens_saved": 0,
                "suffix_preserved_ratio": 1.0,
                "kv_reuse_ratio": 1.0,
            }

        max_turn = max(r.turn_id for r in records)
        cutoff_turn = max(1, max_turn - max(1, int(keep_recent_turns)))
        suffix_records = [r for r in records if r.turn_id > cutoff_turn]

        pruned_turns: list[int] = []
        kept_turns: list[int] = []
        kept_indices: list[int] = []

        for r in records:
            if r.turn_id == 0 or r.turn_id > cutoff_turn:
                kept_turns.append(r.turn_id)
                kept_indices.extend(r.message_indices)
                continue
            downstream = [d for d in records if d.turn_id > r.turn_id]
            if self._referenced_in_records(r, downstream):
                kept_turns.append(r.turn_id)
                kept_indices.extend(r.message_indices)
            else:
                pruned_turns.append(r.turn_id)

        new_messages = [
            messages[i] if inplace else copy.deepcopy(messages[i]) for i in kept_indices
        ]
        if inplace:
            messages[:] = new_messages
            out_msgs = messages
        else:
            out_msgs = new_messages

        tokens_after = estimate_messages_tokens(out_msgs)
        prefix_toks = sum(r.tokens for r in records if r.turn_id == 0)
        suffix_toks = sum(r.tokens for r in suffix_records)
        result = {
            "triggered": True,
            "messages": out_msgs,
            "pruned_turns": pruned_turns,
            "kept_turns": kept_turns,
            "tokens_before": tokens_before,
            "tokens_after": tokens_after,
            "tokens_saved": max(0, tokens_before - tokens_after),
            "prefix_tokens": prefix_toks,
            "suffix_tokens": suffix_toks,
            "suffix_preserved_ratio": 1.0 if suffix_toks > 0 else 0.0,
            "kv_reuse_ratio": round((prefix_toks + suffix_toks) / max(1, tokens_after), 4),
        }
        self.last_metrics = {k: v for k, v in result.items() if k != "messages"}
        return result


def fold_span(
    messages: list[dict[str, Any]],
    start_turn: int,
    end_turn: int,
    summary_pin: str,
    drop_unused: bool = True,
    *,
    inplace: bool = False,
) -> dict[str, Any]:
    """Convenience function executing NOOA model-curated span folding."""
    return SpanFoldingManager().fold_span(
        messages=messages,
        start_turn=start_turn,
        end_turn=end_turn,
        summary_pin=summary_pin,
        drop_unused=drop_unused,
        inplace=inplace,
    )


def _build_synthetic_gemma_turn(turn: int) -> list[dict[str, Any]]:
    """Generate a realistic PLE engineering turn (~1,350 tok/turn discovery vs deliverable step)."""
    if turn in (1, 2, 3, 4, 5, 6, 8, 9, 11, 12, 13, 15, 16, 17, 19, 20):
        # Unreferenced intermediate discovery/scratch probe (~1,350 tokens/turn, matching PDF/DXF trace size)
        scratch_payload = (
            f"ls -la /filesystem/project/scratch_probe_{turn}.log\n"
            + (f"probe_row_{turn}: grid_node={turn * 10} raw_val=0.000 status=skip_unused_table_entry\n" * 80)
        )
        call_id = f"call_t{turn}"
        return [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": "bash", "arguments": json.dumps({"command": f"ls -la && head scratch_probe_{turn}.log"})},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": call_id, "content": scratch_payload},
        ]

    # Critical deliverable/verification turns (referenced later)
    call_id = f"call_t{turn}"
    if turn == 7:
        cmd = "write_file output/design_params.json"
        out = "Saved output/design_params.json with V_wind=42.5 kN, f_c=35.0 MPa, L_span=6.0 m\n" + ("param_check=ok\n" * 65)
        tool_name = "write_file"
    elif turn == 14:
        cmd = "verify_and_checkpoint output/solution.py"
        out = "G=1 persisted s=0.842 p=0.90 O'=0.805 for output/solution.py and output/design_params.json\n" + ("constraint_pass=true\n" * 60)
        tool_name = "verify_and_checkpoint"
    elif turn == 22:
        cmd = "python3 output/solution.py --optimize"
        out = "Verified output/solution.py and output/submission.zip against output/design_params.json: G=1, O'=0.91\n" + ("check_ok\n" * 40)
        tool_name = "bash"
    else:
        cmd = f"python3 output/solution.py --step {turn}"
        out = f"Updated output/solution.py using output/design_params.json at turn {turn}: G=1\n" + ("verified_row=ok\n" * 40)
        tool_name = "bash"

    return [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": tool_name, "arguments": json.dumps({"command": cmd})},
                }
            ],
        },
        {"role": "tool", "tool_call_id": call_id, "content": out},
    ]


def simulate_turn22_cliff_ab(
    context_budget: int = DEFAULT_32K_BUDGET,
    total_turns: int = 24,
) -> dict[str, Any]:
    """Deterministic 32K-budget Gemma Turn-22 Cliff A/B simulation.

    Compares:
    - Arm A (`passive_rolling`): passive harness compaction that truncates middle tool results
      in-place (breaking downstream KV cache) and merges stale scratch discoveries into a growing
      rolling summary, hitting the 30.7k-32.7k Turn-22 cliff / output starvation threshold.
    - Arm B (`nooa_hkust`): NVIDIA NOOA `fold_span` + HKUST Turn-15+ `prune_unused_spans`
      deleting unreferenced scratch/discovery turns while preserving Turn-0 prefix + suffix KV.
    """
    min_output_reserve = 2_048
    turn0 = [
        {"role": "system", "content": "Engineering agent system prompt. " * 190},
        {"role": "user", "content": "Build verified output/solution.py and output/submission.zip. " * 210},
    ]

    # --- Arm A: Passive rolling compaction ---
    msgs_a = copy.deepcopy(turn0)
    peak_a = estimate_messages_tokens(msgs_a)
    turn22_a = 0
    survived_a = 0
    cliff_hit_a = False
    kv_reused_tokens_a = 0
    kv_total_tokens_a = 0
    rolling_notes_chars = 0
    compactions_a = 0
    compact_trigger = int(context_budget * 0.935)  # ~30,638 tokens -> Turn-22 30.7k cliff zone

    for t in range(1, total_turns + 1):
        msgs_a.extend(_build_synthetic_gemma_turn(t))
        pre_toks = estimate_messages_tokens(msgs_a)
        peak_a = max(peak_a, pre_toks)
        if t == 22 or (not cliff_hit_a and (context_budget - pre_toks) < min_output_reserve):
            if t == 22:
                turn22_a = pre_toks

        if (context_budget - pre_toks) < min_output_reserve and not cliff_hit_a:
            cliff_hit_a = True
            survived_a = t - 1

        toks = pre_toks
        if pre_toks > compact_trigger:
            compactions_a += 1
            # Passive rolling compaction mutates older tool outputs in-place (invalidating downstream KV)
            tool_indices = [idx for idx, m in enumerate(msgs_a) if m.get("role") == "tool"]
            for idx in tool_indices[:-4]:
                if len(msgs_a[idx]["content"]) > 320:
                    msgs_a[idx]["content"] = msgs_a[idx]["content"][:220] + "\n[... removed to save context ...]"
            rolling_notes_chars += 2_600
            if len(msgs_a) > 10:
                cut = len(msgs_a) - 6
                while cut > 2 and msgs_a[cut].get("role") == "tool":
                    cut -= 1
                if cut > 4:
                    msgs_a = msgs_a[:2] + [{"role": "user", "content": "Rolling notes: " + ("summary_item; " * (rolling_notes_chars // 14))}] + msgs_a[cut:]
            toks = estimate_messages_tokens(msgs_a)

        # KV reuse only covers Turn-0 prefix once middle turns are rewritten/rolled
        prefix_toks = estimate_messages_tokens(msgs_a[:2])
        kv_reused_tokens_a += prefix_toks if compactions_a > 0 else int(toks * 0.35)
        kv_total_tokens_a += toks

        if not cliff_hit_a:
            survived_a = t

    final_a = estimate_messages_tokens(msgs_a)
    if turn22_a == 0:
        turn22_a = peak_a

    # --- Arm B: NOOA Span Folding + HKUST Unused-Lesson Pruning ---
    manager = SpanFoldingManager(prune_turn_threshold=15)
    msgs_b = copy.deepcopy(turn0)
    peak_b = estimate_messages_tokens(msgs_b)
    turn22_b = 0
    survived_b = 0
    cliff_hit_b = False
    kv_reused_tokens_b = 0
    kv_total_tokens_b = 0
    folded_spans_b = 0
    pruned_turns_total_b = 0

    for t in range(1, total_turns + 1):
        msgs_b.extend(_build_synthetic_gemma_turn(t))
        if t == 10:
            res = manager.fold_span(
                msgs_b,
                start_turn=1,
                end_turn=7,
                summary_pin="Pinned output/design_params.json (V_wind=42.5 kN, f_c=35.0 MPa, L_span=6.0 m).",
                drop_unused=True,
                inplace=True,
            )
            folded_spans_b += 1
            pruned_turns_total_b += len(res["dropped_unused_turns"])
        elif t >= 15 and t % 4 == 0:
            prune_res = manager.prune_unused_spans(
                msgs_b,
                current_turn=t,
                keep_recent_turns=3,
                inplace=True,
            )
            pruned_turns_total_b += len(prune_res["pruned_turns"])
            if t == 16:
                fold_res = manager.fold_span(
                    msgs_b,
                    start_turn=8,
                    end_turn=14,
                    summary_pin="G=1 persisted for output/solution.py & output/design_params.json.",
                    drop_unused=True,
                    inplace=True,
                )
                folded_spans_b += 1
                pruned_turns_total_b += len(fold_res["dropped_unused_turns"])
            elif t == 20:
                fold_res = manager.fold_span(
                    msgs_b,
                    start_turn=15,
                    end_turn=19,
                    summary_pin="Refinement step 18 verified against output/design_params.json (G=1).",
                    drop_unused=True,
                    inplace=True,
                )
                folded_spans_b += 1
                pruned_turns_total_b += len(fold_res["dropped_unused_turns"])

        toks = estimate_messages_tokens(msgs_b)
        peak_b = max(peak_b, toks)
        if t == 22:
            turn22_b = toks

        # Under NOOA, Turn-0 prefix + untouched suffix turns stay verbatim for KV reuse
        prefix_toks = estimate_messages_tokens(msgs_b[:2])
        suffix_toks = max(0, toks - prefix_toks - 250)
        kv_reused_tokens_b += prefix_toks + suffix_toks
        kv_total_tokens_b += toks

        if (context_budget - toks) < min_output_reserve:
            cliff_hit_b = True
        if not cliff_hit_b:
            survived_b = t

    final_b = estimate_messages_tokens(msgs_b)
    if turn22_b == 0:
        turn22_b = final_b

    peak_reduction_pct = round(((peak_a - peak_b) / max(1, peak_a)) * 100.0, 2)

    return {
        "budget_tokens": context_budget,
        "total_turns": total_turns,
        "min_output_reserve": min_output_reserve,
        "passive_rolling": {
            "peak_tokens": peak_a,
            "turn22_tokens": turn22_a,
            "final_tokens": final_a,
            "headroom_tokens": context_budget - peak_a,
            "suffix_kv_reuse_pct": round((kv_reused_tokens_a / max(1, kv_total_tokens_a)) * 100.0, 2),
            "survived_turns": survived_a,
            "cliff_hit": cliff_hit_a,
            "compactions": compactions_a,
        },
        "nooa_hkust": {
            "peak_tokens": peak_b,
            "turn22_tokens": turn22_b,
            "final_tokens": final_b,
            "headroom_tokens": context_budget - peak_b,
            "suffix_kv_reuse_pct": round((kv_reused_tokens_b / max(1, kv_total_tokens_b)) * 100.0, 2),
            "survived_turns": survived_b,
            "cliff_hit": cliff_hit_b,
            "folded_spans": folded_spans_b,
            "pruned_unused_turns": pruned_turns_total_b,
        },
        "peak_token_reduction_pct": peak_reduction_pct,
    }
