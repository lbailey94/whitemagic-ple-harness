"""Timestamp-independent canonical Merkle SHA-256 execution receipts and cost ledger."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def canonical_json(obj: Any) -> str:
    """Serialize any JSON-compatible structure canonically with sorted keys."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_canonical(obj: Any) -> str:
    """Compute SHA-256 hex digest of canonical JSON representation."""
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ExecutionReceipt:
    """Cryptographic audit receipt for a single task execution."""

    schema_version: str
    task_id: str
    model_set: list[str]
    hashes: dict[str, str]
    receipt_sha256: str
    cost_summary: dict[str, Any]
    created_at_utc: str

    def verify_integrity(self) -> bool:
        """Return True iff receipt_sha256 equals sha256(canonical_json(hashes))."""
        return self.receipt_sha256 == sha256_canonical(self.hashes)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_receipt(
    task_id: str,
    task_spec: dict[str, Any],
    pins: list[dict[str, Any]],
    code_runs: list[dict[str, Any]],
    verifier_result: dict[str, Any],
    cost_summary: dict[str, Any],
    deliverable: dict[str, Any],
    model_set: list[str],
    created_at_utc: str | None = None,
) -> ExecutionReceipt:
    """Construct a canonical, timestamp-independent Merkle SHA-256 receipt."""
    # Strip volatile wall-clock durations from code runs inside the deterministic hash
    deterministic_code_runs = [
        {
            "ok": r.get("ok"),
            "exit_code": r.get("exit_code"),
            "code_sha256": r.get("code_sha256"),
            "stdout_sha256": r.get("stdout_sha256"),
            "truncated": r.get("truncated"),
        }
        for r in code_runs
    ]
    hashes = {
        "task_spec_sha256": sha256_canonical(task_spec),
        "invariants_sha256": sha256_canonical(pins),
        "code_runs_sha256": sha256_canonical(deterministic_code_runs),
        "verifier_sha256": sha256_canonical(verifier_result),
        "cost_summary_sha256": sha256_canonical(cost_summary),
        "deliverable_sha256": sha256_canonical(deliverable),
    }
    receipt_sha256 = sha256_canonical(hashes)
    ts = created_at_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return ExecutionReceipt(
        schema_version="ple-receipt/1.0",
        task_id=task_id,
        model_set=sorted(set(model_set)),
        hashes=hashes,
        receipt_sha256=receipt_sha256,
        cost_summary=cost_summary,
        created_at_utc=ts,
    )


def write_receipt(receipt: ExecutionReceipt, path: Path) -> Path:
    """Persist receipt JSON deterministically to disk."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(receipt.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path
