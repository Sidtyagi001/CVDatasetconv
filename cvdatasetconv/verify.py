"""Loss-aware comparison between the expected output and the re-read output."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any

from .core import (
    COORD_TOLERANCE_PX,
    Box,
    Dataset,
    Geometry,
    VerificationError,
    geometry_coords,
)


@dataclass
class VerifyStats:
    annotations_checked: int
    images_checked: int
    coordinates_checked: int
    max_abs_coordinate_delta_px: float
    tolerance_px: float
    shape_counts_by_image: dict[str, int]
    shape_counts_by_label: dict[str, int]


def _kind(geometry: Geometry) -> str:
    return "box" if isinstance(geometry, Box) else "polygon"


def _rounded(value: float) -> float:
    return round(float(value), 9)


def verify_datasets(
    expected: Dataset,
    actual: Dataset,
    *,
    tolerance: float = COORD_TOLERANCE_PX,
) -> VerifyStats:
    """Check images, labels, shape counts, geometry kinds, and coordinates.

    Raises VerificationError with concrete differences if anything other than
    the planned (expected) output is found.
    """
    problems: list[str] = []

    exp_images = {image.file_name: image for image in expected.images}
    act_images = {image.file_name: image for image in actual.images}
    missing_images = sorted(set(exp_images) - set(act_images))
    extra_images = sorted(set(act_images) - set(exp_images))
    if missing_images:
        problems.append(f"missing images in output: {', '.join(missing_images)}")
    if extra_images:
        problems.append(f"unexpected images in output: {', '.join(extra_images)}")
    for name in sorted(set(exp_images) & set(act_images)):
        exp, act = exp_images[name], act_images[name]
        if (exp.width, exp.height) != (act.width, act.height):
            problems.append(
                f"image {name}: expected size {exp.width}x{exp.height}, got {act.width}x{act.height}"
            )

    exp_labels = {category.name for category in expected.categories}
    act_labels = {category.name for category in actual.categories}
    if exp_labels != act_labels:
        missing = sorted(exp_labels - act_labels)
        extra = sorted(act_labels - exp_labels)
        if missing:
            problems.append(f"missing categories in output: {', '.join(missing)}")
        if extra:
            problems.append(f"unexpected categories in output: {', '.join(extra)}")

    exp_names = {c.id: c.name for c in expected.categories}
    act_names = {c.id: c.name for c in actual.categories}
    exp_img_names = {i.id: i.file_name for i in expected.images}
    act_img_names = {i.id: i.file_name for i in actual.images}

    def grouped(dataset: Dataset, img_names: dict[int, str], cat_names: dict[int, str]):
        groups: dict[tuple[str, str], list[tuple[str, tuple[float, ...]]]] = defaultdict(list)
        for ann in dataset.annotations:
            key = (img_names.get(ann.image_id, f"<image-{ann.image_id}>"),
                   cat_names.get(ann.category_id, f"<category-{ann.category_id}>"))
            groups[key].append((_kind(ann.geometry), geometry_coords(ann.geometry)))
        return groups

    exp_groups = grouped(expected, exp_img_names, exp_names)
    act_groups = grouped(actual, act_img_names, act_names)
    exp_counts = Counter({key: len(v) for key, v in exp_groups.items()})
    act_counts = Counter({key: len(v) for key, v in act_groups.items()})
    for key in sorted(set(exp_counts) | set(act_counts)):
        if exp_counts[key] != act_counts[key]:
            problems.append(
                f"shape count for image={key[0]!r}, label={key[1]!r}: "
                f"expected {exp_counts[key]}, got {act_counts[key]}"
            )

    coordinates_checked = 0
    max_delta = 0.0
    coordinate_problems: list[str] = []
    if not problems:
        for key in sorted(exp_groups):
            image_name, label = key
            for index, (exp_rec, act_rec) in enumerate(zip(exp_groups[key], act_groups[key]), start=1):
                exp_kind, exp_coords = exp_rec
                act_kind, act_coords = act_rec
                if exp_kind != act_kind:
                    coordinate_problems.append(
                        f"{image_name} / {label} shape {index}: expected geometry {exp_kind}, got {act_kind}"
                    )
                    continue
                if len(exp_coords) != len(act_coords):
                    coordinate_problems.append(
                        f"{image_name} / {label} shape {index}: expected {len(exp_coords)} coordinate values, "
                        f"got {len(act_coords)}"
                    )
                    continue
                coordinates_checked += len(exp_coords)
                deltas = [abs(a - b) for a, b in zip(exp_coords, act_coords)]
                delta = max(deltas) if deltas else 0.0
                max_delta = max(max_delta, delta)
                if delta > tolerance:
                    coordinate_problems.append(
                        f"{image_name} / {label} shape {index}: max coordinate delta {delta:.6g} px exceeds "
                        f"tolerance {tolerance:g} px (expected {list(exp_coords)}, got {list(act_coords)})"
                    )
    problems.extend(coordinate_problems[:10])
    if len(coordinate_problems) > 10:
        problems.append(f"... and {len(coordinate_problems) - 10} more coordinate mismatches")
    if problems:
        raise VerificationError("verification failed:\n  - " + "\n  - ".join(problems[:15]))

    by_image = Counter(exp_img_names[a.image_id] for a in expected.annotations)
    by_label = Counter(exp_names[a.category_id] for a in expected.annotations)
    return VerifyStats(
        annotations_checked=len(expected.annotations),
        images_checked=len(expected.images),
        coordinates_checked=coordinates_checked,
        max_abs_coordinate_delta_px=_rounded(max_delta),
        tolerance_px=tolerance,
        shape_counts_by_image=dict(sorted(by_image.items())),
        shape_counts_by_label=dict(sorted(by_label.items())),
    )


def verification_dict(stats: VerifyStats, source_count: int) -> dict[str, Any]:
    return {
        "passed": True,
        "source_shape_count": source_count,
        "output_shape_count": stats.annotations_checked,
        "shape_count_match": source_count == stats.annotations_checked,
        "images_checked": stats.images_checked,
        "shape_counts_by_image": stats.shape_counts_by_image,
        "shape_counts_by_label": stats.shape_counts_by_label,
        "coordinates_checked": stats.coordinates_checked,
        "max_abs_coordinate_delta_px": stats.max_abs_coordinate_delta_px,
        "tolerance_px": stats.tolerance_px,
    }
