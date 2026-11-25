"""Create the frozen seed42 variant of the champion-style experiment."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "configs/within_event_7events_b2_champion_maskpool_v1.json"
OUTPUT = ROOT / "configs/within_event_7events_b2_champion_maskpool_seed42.json"


def replace_seed(value):
    if isinstance(value, str):
        return value.replace("seed2026", "seed42")
    if isinstance(value, list):
        return [replace_seed(item) for item in value]
    if isinstance(value, dict):
        return {key: replace_seed(item) for key, item in value.items()}
    return value


def main() -> int:
    config = json.loads(SOURCE.read_text(encoding="utf-8"))
    config = replace_seed(config)
    config["experiment_id"] = "within_event_7events_b2_champion_maskpool_seed42_v1"
    config["seed"] = 42
    config["status"] = "implemented_pending_pilot"
    config["controls"]["b1"] = "configs/within_event_7events_b1_seed42.json"
    OUTPUT.write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(OUTPUT.relative_to(ROOT).as_posix())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
