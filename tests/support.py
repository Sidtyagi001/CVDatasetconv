"""Shared helpers for the test suite (sample data only)."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "samples"


def hash_tree(path: Path) -> dict[str, str]:
    """Map relative POSIX path -> SHA-256 for every file under ``path``."""
    result: dict[str, str] = {}
    for item in sorted(path.rglob("*")):
        if item.is_file():
            digest = hashlib.sha256(item.read_bytes()).hexdigest()
            result[item.relative_to(path).as_posix()] = digest
    return result


def copy_sample(tmp: Path, sample_name: str, local_name: str | None = None) -> Path:
    destination = tmp / (local_name or sample_name)
    shutil.copytree(SAMPLES / sample_name, destination)
    return destination


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def edit_json(path: Path, change: Callable[[Any], None]) -> None:
    data = load_json(path)
    change(data)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def sample_facts() -> dict[str, Any]:
    """Shared expected facts for the committed synthetic samples."""
    return {
        "images": 3,
        "shapes": 4,
        "labels": {"car": 1, "dog": 2, "person": 1},
        "street_person_box": [40.5, 30.25, 110.75, 220.5],
        "yard_dog_box": [220.0, 100.0, 310.0, 220.0],
        "street_car_polygon": [
            [140.5, 110.0], [285.0, 110.25], [305.5, 190.0], [170.0, 205.75], [135.25, 165.5]
        ],
        "yard_dog_polygon": [
            [50.0, 80.0], [150.0, 70.5], [190.25, 140.0], [140.0, 200.0], [60.0, 180.5]
        ],
    }
