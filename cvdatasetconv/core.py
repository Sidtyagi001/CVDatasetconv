"""Shared model, geometry helpers, image probing, and errors."""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Union

EPS = 1e-9
COORD_TOLERANCE_PX = 1e-3
SUPPORTED_FORMATS = ("labelme", "coco", "yolo", "voc")
YOLO_TASKS = ("auto", "detect", "segment")
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp"}


class CVError(Exception):
    """Base error; exit_code follows the CLI contract."""

    exit_code = 2


class UsageError(CVError):
    pass


class InputError(CVError):
    pass


class OutputError(CVError):
    pass


class VerificationError(CVError):
    exit_code = 1


class StrictLossError(CVError):
    exit_code = 1


@dataclass(frozen=True)
class Box:
    xmin: float
    ymin: float
    xmax: float
    ymax: float


@dataclass(frozen=True)
class Polygon:
    points: tuple[tuple[float, float], ...]


Geometry = Union[Box, Polygon]


@dataclass
class ImageInfo:
    id: int
    file_name: str
    width: int
    height: int
    path: Path | None = field(default=None, repr=False, compare=False)


@dataclass
class Category:
    id: int
    name: str


@dataclass
class Annotation:
    image_id: int
    category_id: int
    geometry: Geometry
    attrs: dict[str, Any] = field(default_factory=dict)


@dataclass
class Dataset:
    images: list[ImageInfo]
    categories: list[Category]
    annotations: list[Annotation]
    source_format: str = ""
    source_meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class Loss:
    kind: str
    message: str
    image: str | None = None
    shape_index: int | None = None
    label: str | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"kind": self.kind, "message": self.message}
        if self.image is not None:
            out["image"] = self.image
        if self.shape_index is not None:
            out["shape_index"] = self.shape_index
        if self.label is not None:
            out["label"] = self.label
        if self.details:
            out["details"] = self.details
        return out


@dataclass
class WriteOptions:
    yolo_task: str = "auto"


@dataclass
class WriteResult:
    expected: Dataset
    losses: list[Loss] = field(default_factory=list)
    notes: list[dict[str, Any]] = field(default_factory=list)
    category_mapping: list[dict[str, Any]] = field(default_factory=list)
    yolo_task: str | None = None


def clean_file_name(name: str, where: str = "file_name") -> str:
    """Return a safe basename from a POSIX or Windows-style relative path."""
    if not isinstance(name, str) or not name.strip():
        raise InputError(f"{where}: expected a non-empty file name")
    base = name.replace("\\", "/").rstrip("/").split("/")[-1]
    if base in ("", ".", ".."):
        raise InputError(f"{where}: invalid file name {name!r}")
    return base


def _bounded(value: float, limit: int, where: str, axis: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
        raise InputError(f"{where}: {axis} must be a finite number")
    value = float(value)
    if value < -EPS or value > limit + EPS:
        raise InputError(f"{where}: {axis}={value:g} is outside image bounds [0, {limit}]")
    return min(max(value, 0.0), float(limit))


def validate_box(box: Box, width: int, height: int, where: str) -> Box:
    xmin = _bounded(box.xmin, width, where, "xmin")
    ymin = _bounded(box.ymin, height, where, "ymin")
    xmax = _bounded(box.xmax, width, where, "xmax")
    ymax = _bounded(box.ymax, height, where, "ymax")
    if xmax - xmin <= EPS:
        raise InputError(f"{where}: box must have positive width (xmin={xmin:g}, xmax={xmax:g})")
    if ymax - ymin <= EPS:
        raise InputError(f"{where}: box must have positive height (ymin={ymin:g}, ymax={ymax:g})")
    return Box(xmin, ymin, xmax, ymax)


def polygon_area(points: tuple[tuple[float, float], ...]) -> float:
    total = 0.0
    for i, (x1, y1) in enumerate(points):
        x2, y2 = points[(i + 1) % len(points)]
        total += x1 * y2 - x2 * y1
    return abs(total) / 2.0


def validate_polygon(poly: Polygon, width: int, height: int, where: str) -> Polygon:
    points = [(p[0], p[1]) for p in poly.points]
    if points and abs(points[0][0] - points[-1][0]) <= EPS and abs(points[0][1] - points[-1][1]) <= EPS:
        points.pop()  # tolerate a repeated closing vertex
    if len(points) < 3:
        raise InputError(f"{where}: polygon needs at least 3 distinct points, got {len(points)}")
    clean = [
        (_bounded(x, width, where, f"point[{i}].x"), _bounded(y, height, where, f"point[{i}].y"))
        for i, (x, y) in enumerate(points)
    ]
    xs = [p[0] for p in clean]
    ys = [p[1] for p in clean]
    if max(xs) - min(xs) <= EPS or max(ys) - min(ys) <= EPS:
        raise InputError(f"{where}: polygon has zero width or height")
    if polygon_area(tuple(clean)) <= EPS:
        raise InputError(f"{where}: polygon has zero area (degenerate)")
    return Polygon(tuple(clean))


def validate_geometry(geometry: Geometry, width: int, height: int, where: str) -> Geometry:
    if isinstance(geometry, Box):
        return validate_box(geometry, width, height, where)
    if isinstance(geometry, Polygon):
        return validate_polygon(geometry, width, height, where)
    raise InputError(f"{where}: unsupported geometry type {type(geometry).__name__}")


def geometry_bbox(geometry: Geometry) -> Box:
    if isinstance(geometry, Box):
        return geometry
    xs = [p[0] for p in geometry.points]
    ys = [p[1] for p in geometry.points]
    return Box(min(xs), min(ys), max(xs), max(ys))


def box_to_polygon(box: Box) -> Polygon:
    return Polygon(((box.xmin, box.ymin), (box.xmax, box.ymin), (box.xmax, box.ymax), (box.xmin, box.ymax)))


def geometry_coords(geometry: Geometry) -> tuple[float, ...]:
    if isinstance(geometry, Box):
        return (geometry.xmin, geometry.ymin, geometry.xmax, geometry.ymax)
    return tuple(v for point in geometry.points for v in point)


def geometries_close(a: Geometry, b: Geometry, tol: float = COORD_TOLERANCE_PX) -> bool:
    if type(a) is not type(b):
        return False
    ca, cb = geometry_coords(a), geometry_coords(b)
    return len(ca) == len(cb) and all(abs(x - y) <= tol for x, y in zip(ca, cb))


def snap_integer(value: float, eps: float = 1e-7) -> float:
    nearest = round(value)
    return float(nearest) if abs(value - nearest) <= eps else value


# ---------------------------------------------------------------------------
# Image header probing (no Pillow). Returns None when the format is unknown.
# ---------------------------------------------------------------------------

_JPEG_SOF = {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}


def _png_size(fh: BinaryIO) -> tuple[int, int] | None:
    header = fh.read(24)
    if len(header) < 24 or header[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    w, h = struct.unpack(">II", header[16:24])
    return (w, h) if w > 0 and h > 0 else None


def _gif_size(fh: BinaryIO) -> tuple[int, int] | None:
    header = fh.read(10)
    if len(header) < 10 or header[:6] not in (b"GIF87a", b"GIF89a"):
        return None
    w, h = struct.unpack("<HH", header[6:10])
    return (w, h) if w > 0 and h > 0 else None


def _bmp_size(fh: BinaryIO) -> tuple[int, int] | None:
    header = fh.read(26)
    if len(header) < 26 or header[:2] != b"BM":
        return None
    dib = struct.unpack("<I", header[14:18])[0]
    if dib == 12:
        w, h = struct.unpack("<HH", header[18:22])
    else:
        w, h = struct.unpack("<ii", header[18:26])
        w, h = abs(w), abs(h)
    return (w, h) if w > 0 and h > 0 else None


def _jpeg_size(fh: BinaryIO) -> tuple[int, int] | None:
    fh.seek(0)
    if fh.read(2) != b"\xff\xd8":
        return None
    while True:
        byte = fh.read(1)
        if not byte:
            return None
        if byte != b"\xff":
            continue
        marker_b = fh.read(1)
        while marker_b == b"\xff":
            marker_b = fh.read(1)
        if not marker_b:
            return None
        marker = marker_b[0]
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
            continue
        if marker == 0xD9:
            return None
        length_b = fh.read(2)
        if len(length_b) < 2:
            return None
        seg_len = struct.unpack(">H", length_b)[0]
        if seg_len < 2:
            return None
        if marker in _JPEG_SOF:
            payload = fh.read(5)
            if len(payload) < 5:
                return None
            h, w = struct.unpack(">HH", payload[1:5])
            return (w, h) if w > 0 and h > 0 else None
        fh.seek(seg_len - 2, 1)


def _webp_size(fh: BinaryIO) -> tuple[int, int] | None:
    header = fh.read(30)
    if len(header) < 30 or header[:4] != b"RIFF" or header[8:12] != b"WEBP":
        return None
    fourcc = header[12:16]
    if fourcc == b"VP8X":
        w = 1 + int.from_bytes(header[24:27], "little")
        h = 1 + int.from_bytes(header[27:30], "little")
        return (w, h) if w > 0 and h > 0 else None
    if fourcc == b"VP8 ":
        if header[23:26] != b"\x9d\x01\x2a":
            return None
        w = struct.unpack("<H", header[26:28])[0] & 0x3FFF
        h = struct.unpack("<H", header[28:30])[0] & 0x3FFF
        return (w, h) if w > 0 and h > 0 else None
    if fourcc == b"VP8L":
        if header[20] != 0x2F:
            return None
        bits = int.from_bytes(header[21:25], "little")
        w = (bits & 0x3FFF) + 1
        h = ((bits >> 14) & 0x3FFF) + 1
        return (w, h) if w > 0 and h > 0 else None
    return None


def image_size(path: Path | str) -> tuple[int, int] | None:
    """Read (width, height) from PNG/JPEG/GIF/BMP/WebP headers; None on failure."""
    try:
        with open(path, "rb") as fh:
            magic = fh.read(12)
            fh.seek(0)
            if magic.startswith(b"\x89PNG\r\n\x1a\n"):
                return _png_size(fh)
            if magic[:6] in (b"GIF87a", b"GIF89a"):
                return _gif_size(fh)
            if magic[:2] == b"BM":
                return _bmp_size(fh)
            if magic[:2] == b"\xff\xd8":
                return _jpeg_size(fh)
            if magic[:4] == b"RIFF" and magic[8:12] == b"WEBP":
                return _webp_size(fh)
            return None
    except (OSError, struct.error, ValueError):
        return None
