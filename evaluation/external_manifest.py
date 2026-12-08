"""Validation helpers for frozen external-test manifests."""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path
from typing import Iterable


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_external_manifest(
    path: Path,
    *,
    expected_sha256: str,
    expected_events: Iterable[str],
    training_events: Iterable[str],
) -> str:
    """Return the verified manifest hash or raise on any protocol violation."""
    path = path.resolve()
    expected_sha256 = expected_sha256.strip().lower()
    if len(expected_sha256) != 64 or any(
        character not in "0123456789abcdef" for character in expected_sha256
    ):
        raise ValueError("External manifest SHA256 must be 64 lowercase hex characters")

    actual_sha256 = sha256_file(path)
    if actual_sha256 != expected_sha256:
        raise RuntimeError(
            "External test manifest SHA256 differs from the frozen expectation"
        )

    with path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("External test manifest contains no rows")

    split_values = {row.get("split") for row in rows}
    if split_values != {"test"}:
        raise ValueError(
            f"External manifest must contain only split=test; got {sorted(split_values)}"
        )

    actual_events = {row.get("event") for row in rows}
    expected_event_set = set(expected_events)
    if not expected_event_set:
        raise ValueError("At least one expected external test event is required")
    if actual_events != expected_event_set:
        raise ValueError(
            "External manifest events differ from the frozen event set: "
            f"expected={sorted(expected_event_set)}, actual={sorted(actual_events)}"
        )

    overlap = actual_events & set(training_events)
    if overlap:
        raise ValueError(
            f"External test events overlap the training protocol: {sorted(overlap)}"
        )
    return actual_sha256
