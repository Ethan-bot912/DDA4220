"""Build the final 19-event event-held-out manifest.

The source is the frozen 19-event event-CV fold whose validation side contains
four complete, diverse events. Those four events remain sealed as ``test``.
Every other event is split internally by ``(event, tile_id)`` into train and
validation, so no tile crosses a split and no test event is used for fitting or
checkpoint selection.

Run from the repository root:

    python tools/build_final_event_holdout.py

The generated manifest and split map are local data products and are ignored
by Git. Their SHA256 values are printed and must match the final configs.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CLASSES = ("no_damage", "minor", "major", "destroyed")
DEFAULT_SOURCE = Path(
    "dataset/expanded_19events_eventcv/folds/"
    "fold_01_portugal_joplin_sunda_guatemala/manifest_classification.csv"
)
DEFAULT_OUTPUT = Path("dataset/final_event_holdout_19")
TEST_EVENTS = (
    "guatemala-volcano",
    "joplin-tornado",
    "portugal-wildfire",
    "sunda-tsunami",
)
# Twenty percent of each training event is reserved for checkpoint selection.
# The held-out events remain a separate, untouched test split.
VAL_RATIO = 0.20
SPLITS = ("train", "val", "test")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_key(event: str, tile: str) -> str:
    return hashlib.sha256(f"final-event-holdout-v1|{event}|{tile}".encode()).hexdigest()


def choose_validation_tiles(tile_rows: dict[str, list[dict]]) -> set[str]:
    """Greedily choose a deterministic 15% tile-level validation subset.

    The objective balances total rows and class counts against proportional
    targets. Test events are never passed to this function.
    """
    total = Counter()
    for rows in tile_rows.values():
        total.update(row["damage"] for row in rows)
    total_rows = sum(total.values())
    target_rows = round(total_rows * VAL_RATIO)
    selected: set[str] = set()
    current = Counter()

    # Use a stable hash order and stop at the target. This keeps every tile
    # intact, gives a close 80/20 split, and makes the output independent of
    # dict iteration or platform hash randomization.
    order = sorted(
        tile_rows,
        key=lambda tile: stable_key("", tile),
    )
    for tile in order:
        vector = Counter(row["damage"] for row in tile_rows[tile])
        if current.total() >= target_rows:
            break
        selected.add(tile)
        current.update(vector)
    return selected


def build(source: Path, output: Path) -> dict:
    rows = []
    with source.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames
        if not fieldnames or fieldnames[0] != "split":
            raise ValueError("Manifest must have split as its first column")
        for row in reader:
            if row.get("damage") not in CLASSES:
                continue
            rows.append(row)

    events = sorted({row["event"] for row in rows})
    missing = set(TEST_EVENTS) - set(events)
    if missing:
        raise ValueError(f"Missing configured test events: {sorted(missing)}")

    grouped: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        grouped[row["event"]][row["tile_id"]].append(row)

    val_tiles: dict[str, set[str]] = {}
    for event in events:
        if event not in TEST_EVENTS:
            val_tiles[event] = choose_validation_tiles(grouped[event])

    split_rows = []
    split_map = []
    for row in rows:
        event, tile = row["event"], row["tile_id"]
        if event in TEST_EVENTS:
            split = "test"
        elif tile in val_tiles[event]:
            split = "val"
        else:
            split = "train"
        new_row = dict(row)
        new_row["split"] = split
        split_rows.append(new_row)
    for event in events:
        for tile, tile_records in sorted(grouped[event].items()):
            if event in TEST_EVENTS:
                split = "test"
            elif tile in val_tiles[event]:
                split = "val"
            else:
                split = "train"
            split_map.append(
                {"event": event, "tile_id": tile, "split": split, "rows_in_tile": len(tile_records)}
            )

    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest_classification.csv"
    split_map_path = output / "split_map.csv"
    report_path = output / "split_report.json"
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(split_rows)
    with split_map_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["event", "tile_id", "split", "rows_in_tile"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(split_map)

    split_counts = Counter(row["split"] for row in split_rows)
    class_counts = {split: Counter(row["damage"] for row in split_rows if row["split"] == split) for split in SPLITS}
    event_counts = {
        split: Counter(row["event"] for row in split_rows if row["split"] == split)
        for split in SPLITS
    }
    try:
        source_display = str(source.relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        source_display = str(source)
    report = {
        "protocol": "DDA4220 final event-held-out v1",
        "source_manifest": source_display,
        "source_manifest_sha256": sha256_file(source),
        "all_events": events,
        "test_events": list(TEST_EVENTS),
        "train_events": [event for event in events if event not in TEST_EVENTS],
        "val_events": [event for event in events if event not in TEST_EVENTS],
        "within_event_val_ratio": VAL_RATIO,
        "split_unit": "event,tile_id",
        "rows": dict(split_counts),
        "class_counts": {split: dict(counts) for split, counts in class_counts.items()},
        "event_counts": {split: dict(counts) for split, counts in event_counts.items()},
        "manifest_sha256": sha256_file(manifest_path),
        "split_map_sha256": sha256_file(split_map_path),
        "test_prepared": False,
    }
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    build((ROOT / args.source).resolve(), (ROOT / args.output).resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
