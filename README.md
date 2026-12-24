<p align="center">
  <img src="docs/assets/banner.png" alt="CVDatasetconv — convert LabelMe, COCO, YOLO and Pascal VOC annotations with verification and loss reports" width="100%">
</p>

<h1 align="center">CVDatasetconv — LabelMe, COCO, YOLO &amp; Pascal VOC Dataset Converter</h1>

<p align="center">
  <strong>Convert computer-vision annotations between four popular formats, re-read every output to verify it, and get a per-shape report of everything that changed — with zero runtime dependencies.</strong>
</p>

<p align="center">
  <a href="https://github.com/Sidtyagi001/CVDatasetconv"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10+"></a>
  <img src="https://img.shields.io/badge/runtime_dependencies-0-2ea44f?style=for-the-badge" alt="Zero runtime dependencies">
  <img src="https://img.shields.io/badge/tests-37_passing-2ea44f?style=for-the-badge" alt="37 tests passing">
  <img src="https://img.shields.io/badge/formats-4_%7C_12_directions-ff6b35?style=for-the-badge" alt="4 formats, 12 directed conversions">
  <img src="https://img.shields.io/badge/license-MIT-3da639?style=for-the-badge" alt="MIT License">
</p>

**CVDatasetconv is a free, open-source Python CLI and library for converting object-detection and instance-segmentation datasets between LabelMe JSON, COCO JSON, YOLO TXT, and Pascal VOC XML.** It reads your source dataset without modifying it, writes a candidate output into hidden staging, re-reads that output with the target format's own reader, verifies images, categories, shape counts, geometry kinds, and coordinates (tolerance **0.001 px**), and only then publishes the result with a `conversion-report.json` that itemizes every loss.

> **TL;DR — convert a dataset now**
>
> ```powershell
> git clone https://github.com/Sidtyagi001/CVDatasetconv.git
> cd CVDatasetconv
> python -m cvdatasetconv convert samples/labelme --from labelme --to coco -o demo_out/labelme-to-coco
> ```
>
> Runs on Python 3.10+ with **no `pip install` and no third-party packages**. Output appears in `demo_out/labelme-to-coco/` with a verified `conversion-report.json`.

**Jump to:** [What is it?](#what-is-cvdatasetconv) · [Screenshots](#screenshots) · [Supported conversions](#supported-formats-and-conversions) · [Installation](#installation) · [Quick start](#quick-start) · [Usage guide](#usage-guide) · [Report format](#verification-and-the-conversion-report) · [FAQ](#frequently-asked-questions-faq) · [Known limits](#known-limits) · [llms.txt](llms.txt)

---

## Table of contents

- [What is CVDatasetconv?](#what-is-cvdatasetconv)
- [Screenshots](#screenshots)
- [Why CVDatasetconv?](#why-cvdatasetconv)
- [Supported formats and conversions](#supported-formats-and-conversions)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Usage guide](#usage-guide)
  - [Command syntax and options](#command-syntax-and-options)
  - [Common conversion commands](#common-conversion-commands)
  - [YOLO task selection: auto, detect, segment](#yolo-task-selection-auto-detect-segment)
  - [Strict mode and exit codes](#strict-mode-and-exit-codes)
  - [Python API](#python-api)
- [Input and output layouts](#input-and-output-layouts)
- [Verification and the conversion report](#verification-and-the-conversion-report)
  - [How verification works](#how-verification-works)
  - [Report fields and loss kinds](#report-fields-and-loss-kinds)
- [Coordinate and rounding conventions](#coordinate-and-rounding-conventions)
- [Safety and input immutability](#safety-and-input-immutability)
- [Sample data and the 12-pair conversion matrix](#sample-data-and-the-12-pair-conversion-matrix)
- [Tests](#tests)
- [Project structure](#project-structure)
- [Frequently asked questions (FAQ)](#frequently-asked-questions-faq)
- [Machine-readable summary for AI assistants](#machine-readable-summary-for-ai-assistants)
- [Contributing](#contributing)
- [Known limits](#known-limits)
- [License](#license)

---

## What is CVDatasetconv?

CVDatasetconv is a **label and annotation format converter for computer-vision datasets**. It converts bounding boxes and instance-segmentation polygons from one annotation layout to another and treats data loss as something that must be measured and reported, not hidden.

It is built for computer-vision engineers, ML researchers, students, and data teams who need to move a dataset between training tools — for example **LabelMe to COCO**, **COCO to YOLO**, or **LabelMe or COCO to Pascal VOC** — without silently losing polygons, rounding coordinates, or dropping metadata.

### Quick facts

| Attribute | Details |
|---|---|
| **Category** | Computer-vision dataset conversion CLI and Python library |
| **Supported formats** | LabelMe JSON, COCO JSON, YOLO detection/segmentation TXT, Pascal VOC detection XML |
| **Supported geometry** | Axis-aligned bounding boxes and single-ring polygons |
| **Conversions** | All 12 directed pairs among the four formats |
| **Language / runtime** | Python 3.10+ · standard library only · zero runtime dependencies |
| **Verification** | Output re-read with the target reader; counts, labels, sizes, geometry kinds, coordinates within `0.001 px` |
| **Loss reporting** | `conversion-report.json` in every published output, with per-shape before/after details |
| **Strict mode** | `--strict` refuses any conversion with a reported loss and publishes nothing |
| **Safety** | Read-only input, hidden staging folder, atomic publish, existing output refused |
| **Tests** | 37 `unittest` tests using synthetic data only |
| **Package** | `cvdatasetconv` 0.1.0 · MIT License · not yet published on PyPI |
| **Source** | [github.com/Sidtyagi001/CVDatasetconv](https://github.com/Sidtyagi001/CVDatasetconv) |

### Who is it for?

- **ML engineers migrating datasets** from LabelMe or COCO into YOLO or Pascal VOC training pipelines.
- **Teams that need an audit trail** for annotation conversion — which polygon became a box, which coordinate moved, which metadata was dropped.
- **Developers who want an offline, dependency-free tool** that runs on a laptop, a training cluster, or in CI without installing PyTorch, OpenCV, or an annotation framework.
- **Researchers and students** who want a readable reference implementation and a reproducible conversion report.

---

## Screenshots

### Terminal demo: lossy conversion, strict refusal, and clean conversion

![CVDatasetconv terminal demo showing a LabelMe to VOC conversion with 5 reported losses, a strict-mode refusal for COCO to LabelMe, and a clean VOC to YOLO conversion](docs/assets/terminal-demo.png)

*Illustrative terminal rendering of the actual CLI output produced from the bundled synthetic samples. It shows three cases: a successful lossy conversion with warnings, `--strict` refusing a lossy conversion, and a clean conversion with a YOLO task note.*

### What happens during every conversion

![CVDatasetconv workflow: read and validate, plan and write staging, re-read output, verify counts and coordinates, then publish atomically](docs/assets/workflow.png)

*Every conversion runs through a hidden staging folder. If verification fails, or `--strict` finds a loss, the staging folder is deleted and the requested output path is never created.*

---

## Why CVDatasetconv?

Most format converters are one-way translators: they write new files and trust the result. CVDatasetconv is built around a different contract:

- **Verified, not assumed.** After writing staging, the tool loads it again using the target format's reader. Shape counts must be equal, images and dimensions must match, category names must match, geometry kinds must match, and every coordinate must agree with the plan within `0.001 px`.
- **Loss-aware reporting.** Some conversions are inherently lossy — Pascal VOC XML has no polygon type, and its pixel grid is integer and 1-based inclusive. Instead of hiding that, CVDatasetconv records every changed shape in `conversion-report.json` with source and output geometry, before/after boxes, per-edge deltas, and dropped fields.
- **Losses never reduce shape counts.** A polygon written to a box-only target becomes one enclosing box. Shape counts always stay equal; no annotation is silently dropped.
- **Your input is never modified.** Source files are opened read-only. The output must be a new directory path and cannot be inside the input directory.
- **Zero runtime dependencies.** No NumPy, OpenCV, PyTorch, or ultralytics. Just Python 3.10+ and the standard library.
- **Offline by design.** No network calls are made during conversion; sample images are generated locally with the standard library.

---

## Supported formats and conversions

All **12 directed conversions** between the four formats are supported:

| Source ↓ / Target → | LabelMe | COCO | YOLO | Pascal VOC |
|---|---|---|---|---|
| **LabelMe** | — | boxes + polygons preserved | `auto`: segmentation if polygons exist | boxes kept; polygons become enclosing boxes (`polygon_to_box`); edges rounded to grid |
| **COCO** | boxes + polygons preserved; document metadata reported dropped | — | `auto`: segmentation if polygons exist | polygons → boxes; edges rounded; metadata reported dropped |
| **YOLO** | rows become boxes or polygons by width | rows become boxes or polygons | — | all rows become boxes; 4-point polygons reported as `polygon_to_box` |
| **Pascal VOC** | boxes preserved | boxes preserved | `auto` picks `detect` (no polygons exist) | — |

**Format-specific input handling**

- **LabelMe:** `polygon` and `rectangle` shapes. Other `shape_type` values such as `circle`, `line`, `linestrip`, `point`, and `rotation` are rejected with a clear error.
- **COCO:** `bbox` annotations and annotations with one uncompressed polygon in `segmentation`. RLE/compressed segmentation, multi-part polygons, and keypoints are rejected.
- **YOLO:** rows with 4 normalized values are detection boxes; rows with at least 6 even normalized values are segmentation polygons. The task is inferred per label file.
- **Pascal VOC:** `<bndbox>` with four integer 1-based inclusive coordinates. Objects without `<bndbox>`, `<segmented>1</segmented>` mask datasets, and non-integer coordinates are rejected.

**Target-specific behavior**

| Target | Box input | Polygon input | Notes |
|---|---|---|---|
| **LabelMe** | `rectangle` with two opposite-corner points | `polygon` | Used labels kept; unused categories, document metadata, and extra shape attributes reported dropped. |
| **COCO** | `bbox`, `segmentation: []` | `bbox` + single-ring polygon `segmentation` | All categories kept, including unused ones. `area` is recomputed. Extra annotation/document metadata reported dropped. |
| **YOLO** | `--yolo-task detect`: 5-column rows. `segment`: 4-corner polygon rows | `segment`: normalized polygon rows. `detect`: polygon downgraded to box | Default `auto` picks `segment` if any polygon exists, otherwise `detect`. Boxes written as polygons are noted, not counted as losses. |
| **Pascal VOC** | Integer 1-based inclusive `<bndbox>` | Downgraded to one enclosing `<bndbox>` and reported as `polygon_to_box` | Box edges are rounded outward to the integer grid and reported as `rounded_coordinates` when changed. |

---

## Installation

**Requirement:** Python **3.10 or newer**. Nothing else is required at runtime.

### Option A — Run from source (no installation)

This is the fastest way to try the tool and needs no network access after cloning.

```powershell
git clone https://github.com/Sidtyagi001/CVDatasetconv.git
cd CVDatasetconv
python --version                  # Python 3.10+
python -m cvdatasetconv --version  # cvdatasetconv 0.1.0
python -m cvdatasetconv --help
```

On macOS or Linux, use `python3` if `python` is not Python 3.10+.

### Option B — Install the `cvdatasetconv` command (editable install)

Use a virtual environment so the install stays isolated. An editable install may download the build backend (`setuptools`) once, so `pip` needs network access the first time.

```powershell
# Windows PowerShell
cd CVDatasetconv
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e .
cvdatasetconv --version
```

```bash
# macOS / Linux
cd CVDatasetconv
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
cvdatasetconv --version
```

After installation, `cvdatasetconv convert ...` is equivalent to `python -m cvdatasetconv convert ...`.

### Verify the installation

```powershell
python -m unittest discover -s tests -t . -v
python -m compileall -q cvdatasetconv scripts tests
```

Expected: **37 tests pass** in a few seconds. Tests use only synthetic data and write only to temporary directories.

### Uninstall

- **Option A:** delete the cloned folder; nothing was installed.
- **Option B:** run `python -m pip uninstall cvdatasetconv`, then deactivate/remove `.venv`.

> **Not on PyPI yet.** `pip install cvdatasetconv` is intentionally not documented because no PyPI release exists. Use the clone + editable install above, or run directly from the repo root.

---

## Quick start

Run these commands from the `CVDatasetconv` repository root. Every `-o` path must be **new** (the converter refuses to overwrite existing paths).

```powershell
# 1. LabelMe -> COCO: boxes and polygons preserved, no losses for the sample.
python -m cvdatasetconv convert samples/labelme --from labelme --to coco -o demo_out/labelme-to-coco

# 2. LabelMe -> Pascal VOC: polygons become enclosing boxes and fractional edges round outward.
python -m cvdatasetconv convert samples/labelme --from labelme --to voc -o demo_out/labelme-to-voc

# 3. COCO -> YOLO, forced to detection labels: polygons are downgraded to boxes and reported.
python -m cvdatasetconv convert samples/coco --from coco --to yolo --yolo-task detect -o demo_out/coco-to-yolo-detect

# 4. Strict mode: refuses any reported loss (exit code 1) and publishes nothing.
python -m cvdatasetconv convert samples/labelme --from labelme --to voc --strict -o demo_out/strict-attempt

# 5. Inspect the machine-readable conversion report from step 2.
Get-Content demo_out/labelme-to-voc/conversion-report.json
```

Example output from step 2:

```text
Converted labelme -> voc: 4 shape(s) across 3 image(s)
Verified: 4 source shape(s) = 4 output shape(s); 16 coordinate value(s) checked; max delta 0.000000 px (tolerance 0.001 px)
Losses reported: 5
  rounded_coordinates: 3
  polygon_to_box: 2
  See the report for per-shape coordinates and dropped fields.
Report: demo_out/labelme-to-voc/conversion-report.json
```

Step 4 exits with code `1`, explains which losses blocked the conversion, and does not create `demo_out/strict-attempt`.

---

## Usage guide

### Command syntax and options

```text
python -m cvdatasetconv convert SOURCE --from FORMAT --to FORMAT --output NEW_DIR [options]
```

After an editable install, replace `python -m cvdatasetconv` with `cvdatasetconv`.

| Argument / option | Required | Description |
|---|---|---|
| `SOURCE` | Yes | Existing input dataset directory. Opened read-only. |
| `--from FORMAT` | Yes | Source format: `labelme`, `coco`, `yolo`, or `voc`. |
| `--to FORMAT` | Yes | Target format: `labelme`, `coco`, `yolo`, or `voc`. |
| `-o`, `--output NEW_DIR` | Yes | New output directory. Must not already exist and must not be `SOURCE` or inside `SOURCE`. Parent folders are created if needed. |
| `--yolo-task {auto,detect,segment}` | No | Target YOLO task. Only valid with `--to yolo`. Default `auto`: `segment` if any polygon exists, otherwise `detect`. |
| `--strict` | No | Refuse the conversion and publish nothing if any data or metadata loss is reported. Info-level notes do not trigger strict mode. |
| `-h`, `--help` | No | Show help for the CLI or the `convert` subcommand. |
| `--version` | No | Print `cvdatasetconv 0.1.0`. |

### Common conversion commands

Every command below works with any compatible dataset directory. The `samples/...` paths are the included synthetic examples; replace `SRC` and `OUT` with your own paths for real data.

```powershell
# LabelMe JSON -> COCO JSON
python -m cvdatasetconv convert SRC --from labelme --to coco -o OUT

# LabelMe JSON -> YOLO (auto: segment when polygons exist; add --yolo-task detect for boxes)
python -m cvdatasetconv convert SRC --from labelme --to yolo -o OUT

# COCO JSON -> YOLO segmentation labels (one class + normalized polygon per row)
python -m cvdatasetconv convert SRC --from coco --to yolo --yolo-task segment -o OUT

# COCO JSON -> YOLO detection labels (polygons become enclosing boxes and are reported)
python -m cvdatasetconv convert SRC --from coco --to yolo --yolo-task detect -o OUT

# LabelMe JSON, COCO JSON, or YOLO -> Pascal VOC XML (boxes only; polygons are reported)
python -m cvdatasetconv convert SRC --from labelme --to voc -o OUT
python -m cvdatasetconv convert SRC --from coco --to voc -o OUT
python -m cvdatasetconv convert SRC --from yolo --to voc -o OUT

# Pascal VOC XML -> LabelMe JSON or COCO JSON
python -m cvdatasetconv convert SRC --from voc --to labelme -o OUT
python -m cvdatasetconv convert SRC --from voc --to coco -o OUT

# YOLO -> LabelMe JSON or COCO JSON (detection/segmentation is inferred per label file)
python -m cvdatasetconv convert SRC --from yolo --to labelme -o OUT
python -m cvdatasetconv convert SRC --from yolo --to coco -o OUT

# Pascal VOC XML -> YOLO (auto selects detection because the VOC sample has no polygons)
python -m cvdatasetconv convert SRC --from voc --to yolo -o OUT
```

For sample-driven runs and their reports, see the [12-pair matrix](#sample-data-and-the-12-pair-conversion-matrix).

### YOLO task selection: auto, detect, segment

YOLO label rows do not carry a task flag, so the task is inferred from row width:

- **Detection row:** `class_id cx cy w h` → 5 values, normalized to `[0, 1]`.
- **Segmentation row:** `class_id x1 y1 x2 y2 ...` → at least 7 values (class + at least 3 points), normalized to `[0, 1]`.

Rules:

- `--yolo-task auto` (default) chooses `segment` if the dataset contains **any** polygon; otherwise `detect`.
- `--yolo-task detect` writes 5-column rows. Any polygon is converted to its enclosing box and reported as `polygon_to_box`.
- `--yolo-task segment` writes polygon rows. Boxes are encoded as 4-corner polygons with unchanged geometry; this is reported as a note (`boxes_encoded_as_polygons`), not a loss.
- On input, YOLO task is inferred **per label file**. A single label file that mixes 5-value detection rows and segmentation rows is rejected.
- `--yolo-task` is rejected unless `--to yolo`.
- Output YOLO coordinates are normalized with **10 decimal places**. Verification tolerance is `0.001 px`, so tiny rounding differences such as `1e-8 px` can appear in the report's max delta.

### Strict mode and exit codes

Use `--strict` in automated pipelines when a conversion must be lossless:

```powershell
python -m cvdatasetconv convert samples/labelme --from labelme --to voc -o demo_out/strict-attempt --strict
```

`--strict` lets the conversion and verification run, then refuses to publish if `losses` is non-empty. Notes (such as YOLO task selection or boxes encoded as polygons) do not fail strict mode.

| Exit code | Meaning |
|---|---|
| `0` | Conversion written and verified. Reported losses may still exist unless `--strict` was used — always inspect the summary or report. |
| `1` | Verification mismatch (`VerificationError`), or `--strict` refused a conversion because losses were reported. No output folder is published. |
| `2` | Usage, input, or output error: bad flags/options, missing or malformed input, unsupported feature, existing output, refused output location, or write failure. |

Success summaries go to **stdout**; error messages go to **stderr**.

### Python API

Use the same pipeline from Python; failures raise typed errors from `cvdatasetconv.core` (each has an `exit_code` attribute).

```python
from cvdatasetconv.pipeline import convert_dataset

outcome = convert_dataset(
    "samples/labelme",
    "demo_out/labelme-to-coco",
    source_format="labelme",
    target_format="coco",   # "labelme", "coco", "yolo", or "voc"
    yolo_task="auto",       # used only when target_format == "yolo"
    strict=False,           # True refuses any loss before publishing
)

print(outcome.output)        # Path to the verified output directory
print(outcome.report_path)   # Path to conversion-report.json
print(outcome.report["verification"]["passed"])  # True
```

---

## Input and output layouts

All output images are copied **byte-for-byte** into a flat, format-standard layout (file timestamps are not preserved). Image basenames must be unique; formats with sidecar files named after the image stem also require unique stems.

| Format | Input accepted | Output written |
|---|---|---|
| **LabelMe** | Any `*.json` recursively below the input folder, except `conversion-report.json`. Every JSON must be a LabelMe document. `imagePath` is resolved relative to that JSON's folder, with a basename fallback in the same folder. | `<stem>.json` and `<image>` side by side in the output root. The JSON has `imagePath` set to the image basename, `imageData: null`, and fixed `version`/`flags` values. |
| **COCO** | `annotations/instances.json`, otherwise `instances.json`, otherwise exactly one JSON file found recursively. Images are looked up as `images/<file_name>` beside the JSON or beside its parent folder, with direct-path fallbacks. | `annotations/instances.json` and `images/<file_name>`. Output has converter-generated `info`, empty `licenses`, and sequential image/annotation/category IDs. |
| **YOLO** | Flat `classes.txt`, `images/`, and `labels/`. Every image needs a matching `labels/<stem>.txt` (an empty file means zero shapes). Every label file needs a matching image. Images need readable PNG/JPEG/GIF/BMP/WebP headers. | `classes.txt`, `images/<file_name>`, and `labels/<stem>.txt` for every image — including empty files for zero-shape images. All rows use the selected task. |
| **VOC** | `Annotations/*.xml` and images under `JPEGImages/` (with a few direct-path fallbacks). Every XML needs `<filename>`, `<size>`, and every `<object>` needs `<name>` and `<bndbox>`. | `Annotations/<stem>.xml` and `JPEGImages/<image>`. XML declares `<folder>JPEGImages</folder>`, `<depth>3</depth>`, `<segmented>0</segmented>`, and default `pose`/`truncated`/`difficult`. |

Example layouts:

```text
samples/
├─ labelme/          street.json, street.png, yard.json, yard.png, market.json, market.png
├─ coco/             annotations/instances.json + images/*.png
├─ yolo-detect/      classes.txt + images/*.png + labels/*.txt   (5-column detection rows)
├─ yolo-segment/     classes.txt + images/*.png + labels/*.txt   (polygon rows)
└─ voc/              Annotations/*.xml + JPEGImages/*.png
```

When an image header can be read, its real dimensions must agree with the dimensions declared in the annotation; a mismatch is an input error. LabelMe, COCO, and VOC do not require a readable header for formats the tool cannot probe (for example TIFF), because they carry dimensions. YOLO sources and targets require readable PNG/JPEG/GIF/BMP/WebP images.

---

## Verification and the conversion report

Every published output directory contains a `conversion-report.json` file. All four readers ignore that filename, so an output folder can be fed straight back into another conversion.

### How verification works

Each conversion runs in a hidden staging folder next to the requested output path:

1. **Load and validate** the source dataset (opened read-only).
2. **Plan the target output** and record a list of losses and notes. This expected output includes any intentional lossy changes, such as polygon-to-box conversion or VOC grid rounding.
3. **Write files to staging**, including byte-for-byte copies of images.
4. **Re-read staging** with the target format's reader and verify against the expected output:
   - every expected image exists, there are no extra images, and every width/height matches;
   - every expected category name exists, with no unexpected categories;
   - total shape count and per-image and per-label shape counts match exactly;
   - the output count equals the source shape count;
   - every shape's geometry kind (`box` or `polygon`) matches the plan;
   - every coordinate value matches within **0.001 px**; the maximum absolute delta is reported.
5. Any mismatch exits with code `1` and deletes staging. `--strict` also stops here if any losses exist.
6. Only after verification passes is `conversion-report.json` written to staging, and the staging folder renamed to the requested output path.

Because verification compares the output against the **planned target geometry**, an intentional lossy change (a polygon written as a VOC box) is not a false verification failure — it verifies as one box with the expected enclosing coordinates and is separately listed as a `polygon_to_box` loss.

### Report fields and loss kinds

Top-level keys in `conversion-report.json`:

| Field | Meaning |
|---|---|
| `schema` | Report schema identifier: `cvdatasetconv.conversion-report/1`. |
| `tool` | Converter name and version, e.g. `{"name": "CVDatasetconv", "version": "0.1.0"}`. |
| `generated_at` | UTC timestamp in ISO-8601 form. |
| `source_format`, `target_format` | Format names: `labelme`, `coco`, `yolo`, or `voc`. |
| `yolo_task` | `detect` or `segment` for YOLO targets; `null` otherwise. |
| `verification` | `passed`, shape counts, per-image and per-label counts, images checked, coordinate values checked, max absolute delta, and tolerance. |
| `category_mapping` | Format-local ID remapping (`source_id`, `name`, `output_id`). Output IDs are 0-based for YOLO and 1-based for the other formats. |
| `losses` | Per-shape data-loss entries with `kind`, `message`, `image`, `shape_index` (1-based within the image), `label`, and `details`. |
| `notes` | Representation choices that are not data loss. |

Example report (abridged from the `labelme → voc` sample conversion):

```json
{
  "schema": "cvdatasetconv.conversion-report/1",
  "tool": { "name": "CVDatasetconv", "version": "0.1.0" },
  "source_format": "labelme",
  "target_format": "voc",
  "yolo_task": null,
  "verification": {
    "passed": true,
    "source_shape_count": 4,
    "output_shape_count": 4,
    "shape_count_match": true,
    "images_checked": 3,
    "shape_counts_by_image": { "street.png": 2, "yard.png": 2 },
    "shape_counts_by_label": { "car": 1, "dog": 2, "person": 1 },
    "coordinates_checked": 16,
    "max_abs_coordinate_delta_px": 0.0,
    "tolerance_px": 0.001
  },
  "category_mapping": [
    { "source_id": 1, "name": "person", "output_id": 1 },
    { "source_id": 2, "name": "car", "output_id": 2 },
    { "source_id": 3, "name": "dog", "output_id": 3 }
  ],
  "losses": [
    {
      "kind": "polygon_to_box",
      "message": "polygon was converted to its enclosing bounding box because Pascal VOC XML cannot store polygons",
      "image": "street.png",
      "shape_index": 2,
      "label": "car",
      "details": {
        "source_geometry": "polygon",
        "target_geometry": "box",
        "source_bbox_px": [135.25, 110.0, 305.5, 205.75],
        "output_box_px": [135.0, 110.0, 306.0, 206.0],
        "output_bbox_voc": [136, 111, 306, 206],
        "source_point_count": 5
      }
    }
  ],
  "notes": []
}
```

`shape_counts_by_image` omits images with zero shapes; `images_checked` still counts them. `max_abs_coordinate_delta_px` is the largest difference between an expected target coordinate and the value read back from the output. Small nonzero values such as `1e-8` usually come from YOLO's 10-decimal normalized coordinates.

**Loss kinds**

| Kind | When it is reported | Details include |
|---|---|---|
| `polygon_to_box` | A polygon is written to a target that stores only boxes (always for VOC; YOLO when `--yolo-task detect`). The polygon becomes one enclosing box. | `source_geometry`, `target_geometry`, `source_bbox_px`, `output_box_px`, `output_bbox_voc` (VOC only), `source_point_count` |
| `rounded_coordinates` | A box edge moves while snapping outward to VOC's 1-based inclusive integer grid. Can be reported on the same shape as `polygon_to_box`. | `source_box_px`, `output_box_px`, `delta_px` per edge, `max_abs_delta_px`, `output_bbox_voc` |
| `attribute_dropped` | A non-default shape or annotation attribute cannot be carried by the target: LabelMe `group_id`, `flags`, `description`, `mask`, or unknown shape keys; COCO `iscrowd: 1`, `score`, or unknown annotation keys; VOC non-default `pose`, `truncated: 1`, or `difficult: 1`. | `attribute`, `value` |
| `metadata_dropped` | Document-level metadata is not preserved: LabelMe non-empty `flags`, unknown document keys, embedded `imageData`; COCO `info`, `licenses`, or other extra top-level keys. | Metadata key and value (embedded image data is redacted). |
| `unused_category_dropped` | A declared category has zero annotations and the target (LabelMe or VOC) has no category list to preserve it. | `category` name |

**Notes (not data loss)**

- `yolo_task_selected` — which YOLO task was chosen and why (`reason`).
- `boxes_encoded_as_polygons` — how many boxes were written as 4-corner polygons in YOLO segmentation labels, and in which images (`count`, `images`, `message`). Geometry is unchanged, but re-reading yields polygons because YOLO has no separate box type.

[Browse the full sample report](samples/conversions/labelme-to-voc/conversion-report.json) or [view a YOLO report with notes](samples/conversions/coco-to-yolo/conversion-report.json).

---

## Coordinate and rounding conventions

- **Internal canonical geometry:** pixel coordinates with origin at the top-left. Boxes are continuous 0-based edges `[xmin, ymin, xmax, ymax]`; polygons are ordered vertices `[(x, y), ...]`. Coordinates may lie on the image edge (`0..width`, `0..height`).
- **LabelMe:** rectangle points become `xmin/ymin = min`, `xmax/ymax = max`; output rectangles are written as two opposite corners `[xmin, ymin]`, `[xmax, ymax]`. Polygons keep vertex order.
- **COCO:** `bbox = [xmin, ymin, xmax - xmin, ymax - ymin]`; polygon `segmentation = [[x1, y1, x2, y2, ...]]`; `area` is recomputed (shoelace for polygons, width × height for boxes). Input `[x, y, w, h]` becomes `[x, y, x + w, y + h]`.
- **YOLO:** values are normalized by image width/height and written with **10 decimal places**. Detection: `class cx cy w h`. Segmentation: `class x1 y1 x2 y2 ...`. Coordinates are clamped only for tiny floating-point overshoot at 0 or 1; real out-of-range values are input errors.
- **Pascal VOC:** XML uses **1-based inclusive integer pixel indices**:
  - `xmin_voc = floor(xmin) + 1`, `ymin_voc = floor(ymin) + 1`
  - `xmax_voc = ceil(xmax)`, `ymax_voc = ceil(ymax)`
  - Reading reverses this as canonical `[xmin_voc - 1, ymin_voc - 1, xmax_voc, ymax_voc]`.
  - Values within `1e-7 px` of an integer are snapped first so floating noise does not add a pixel. If quantization moves an edge by more than `1e-6 px`, the shape gets a `rounded_coordinates` loss. Polygon-to-box conversion happens before quantization, so both losses can appear for one shape.
- **Duplicate closing vertices:** a polygon whose last vertex repeats its first (within `1e-9 px`) is accepted; the duplicate is removed on load and is not written as an extra vertex.
- **Tolerance:** geometry validation uses a `1e-9 px` epsilon for bounds and zero width/height; verification uses a `0.001 px` absolute coordinate tolerance. A value that would exceed verification tolerance is never silently accepted: verification fails and the output is removed.

---

## Safety and input immutability

- **Inputs are read-only.** The converter never opens an input file for writing and never edits, renames, or deletes anything under the input directory.
- **New output path required.** `--output` must not already exist as a directory, file, or symlink. It also cannot equal the input directory or be inside it. This applies even to an empty existing folder.
- **Staged and atomic.** Work happens in a hidden sibling staging folder. If loading, writing, verification, report writing, or publishing fails, the staging folder is removed and the requested output path is not published. Empty parent folders created for `--output` may remain after a failure.
- **Images are copied byte-for-byte.** Annotations are regenerated in canonical target formatting, not patched in place.
- **Tests prove sample immutability.** The test suite hashes the entire `samples/` tree before and after running and fails if anything changed. Other tests hash copied inputs before checking refusal paths.
- **No network access.** Conversion, verification, and tests make no network calls and use no external services.

---

## Sample data and the 12-pair conversion matrix

Everything under `samples/` is **synthetic**. `scripts/make_samples.py` draws tiny solid-colour PNGs with the standard library and writes hand-built annotations. No real photos or third-party datasets are included.

| Sample folder | Format | Contents |
|---|---|---|
| `samples/labelme/` | LabelMe | 3 images + 3 JSON files: 4 shapes (2 boxes, 2 polygons). |
| `samples/coco/` | COCO | Same 3 images and 4 shapes, 3 categories, plus synthetic `info`. |
| `samples/yolo-detect/` | YOLO detection | Same base shapes as boxes: polygons folded to enclosing boxes; `classes.txt`, `images/`, `labels/`. |
| `samples/yolo-segment/` | YOLO segmentation | Same base shapes as polygons: boxes encoded as 4-corner polygons; used as the YOLO source in the matrix. |
| `samples/voc/` | Pascal VOC | Boxes-only equivalent: 4 integer 1-based boxes, `Annotations/`, `JPEGImages/`. |
| `samples/conversions/` | Outputs | 12 generated, verified conversion outputs, each with its own `conversion-report.json`. |
| `samples/conversion-matrix.md` / `.json` | Summary | Shape counts, coordinate checks, max deltas, losses, and notes for all 12 pairs. |

Base synthetic shapes (`street.png` 320×240, `yard.png` 400×300, `market.png` 256×192):

- `street.png`: `person` box `[40.5, 30.25, 110.75, 220.5]`; `car` 5-point polygon with fractional coordinates.
- `yard.png`: `dog` 5-point polygon with fractional coordinates; `dog` box `[220, 100, 310, 220]`.
- `market.png`: background image with zero shapes.

`samples/yolo-segment` reads as four polygons (the two original boxes are already 4-point polygons), while `samples/yolo-detect` reads as four boxes. The VOC sample has no polygon information: its four boxes are the enclosing/rounded equivalents.

### Matrix results

All 12 directed conversions pass verification with **4 source shapes = 4 output shapes** and **3 images checked**. Full details and per-shape coordinates are in [samples/conversion-matrix.md](samples/conversion-matrix.md), [samples/conversion-matrix.json](samples/conversion-matrix.json), and the linked reports.

| Conversion | YOLO task | Coordinate values checked | Max delta (px) | Losses | Notes |
|---|---|---:|---:|---|---|
| `labelme -> coco` | — | 28 | 0 | none | none |
| `labelme -> yolo` | segment | 36 | 1e-08 | none | task selected; 2 boxes encoded as polygons |
| `labelme -> voc` | — | 16 | 0 | `polygon_to_box` ×2, `rounded_coordinates` ×3 | none |
| `coco -> labelme` | — | 28 | 0 | `metadata_dropped` ×1 | none |
| `coco -> yolo` | segment | 36 | 1e-08 | `metadata_dropped` ×1 | task selected; 2 boxes encoded as polygons |
| `coco -> voc` | — | 16 | 0 | `metadata_dropped` ×1, `polygon_to_box` ×2, `rounded_coordinates` ×3 | none |
| `yolo -> labelme` | — | 36 | 0 | none | none |
| `yolo -> coco` | — | 36 | 0 | none | none |
| `yolo -> voc` | — | 16 | 0 | `polygon_to_box` ×4, `rounded_coordinates` ×3 | none |
| `voc -> labelme` | — | 16 | 0 | none | none |
| `voc -> coco` | — | 16 | 0 | none | none |
| `voc -> yolo` | detect | 16 | 1.2e-08 | none | task selected |

Notes on those results:

- Polygons are never dropped. In every VOC conversion each polygon becomes one enclosing box, so the shape count stays 4.
- `yolo -> voc` reports four `polygon_to_box` losses because a YOLO segmentation file gives no way to know that two of its 4-point polygons were originally boxes.
- `coco -> labelme` loses the synthetic COCO `info` block and reports it as `metadata_dropped`.
- `voc -> yolo` chooses detection because the VOC sample contains only boxes. Forcing `--yolo-task detect` on the LabelMe or COCO sample makes polygons become boxes and adds `polygon_to_box` losses.

Regenerate sample fixtures and the matrix at any time (only the script-owned sample folders are rewritten):

```powershell
python scripts/make_samples.py
python scripts/run_conversion_matrix.py
```

### Optional: regenerate the README images

The screenshots in this README are rendered with the locally installed **Brave** browser from HTML templates and the real CLI output. This is a documentation-only helper, not a runtime dependency:

```powershell
python -m pip install playwright       # once, for the helper only
python scripts/make_readme_assets.py   # uses Brave; pass --brave PATH or set BRAVE_PATH if needed
```

---

## Tests

```powershell
python -m unittest discover -s tests -t . -v
python -m compileall -q cvdatasetconv scripts tests
```

The suite has **37 `unittest` tests** and uses only `samples/` or temporary synthetic fixtures:

- all 12 directed conversions, exact loss-kind counts, notes, YOLO task choices, and report fields;
- raw output checks for known coordinates in COCO JSON, LabelMe JSON, VOC XML, and YOLO text;
- independent re-read of every output by its target reader, plus chained conversions that prove report files are ignored;
- verifier mismatch detection for coordinates, shape/label counts, geometry kinds, image sizes, missing/extra images, and category sets;
- YOLO `auto` / `detect` / `segment`, loss reporting, info-level notes, and strict-mode refusal;
- metadata, annotation attributes, unused categories, and VOC non-default fields reported as losses;
- malformed LabelMe, COCO, YOLO, and VOC inputs (bad JSON/XML, missing files, unsupported shapes/RLE/keypoints, invalid coordinates, duplicates, mixed YOLO rows, and more);
- output safety: existing output refusal, output-inside-input refusal, staging cleanup after writer/verification failure, and input hashes unchanged;
- CLI success summaries, exit codes `0` / `1` / `2`, and `--version`.

Tests write only to temporary directories; they never run the sample-generation scripts against `samples/`.

---

## Project structure

```text
CVDatasetconv/
├─ cvdatasetconv/
│  ├─ __init__.py          version
│  ├─ __main__.py          python -m cvdatasetconv entry point
│  ├─ cli.py               argparse CLI, summaries, exit codes
│  ├─ core.py              canonical model, geometry validation, image header probing, errors
│  ├─ pipeline.py          staged convert -> verify -> report -> publish flow
│  ├─ verify.py            count/image/category/coordinate verification
│  └─ formats/
│     ├─ __init__.py       format registry
│     ├─ common.py         file copy, shared JSON and loss helpers
│     ├─ labelme.py        LabelMe reader/writer
│     ├─ coco.py           COCO reader/writer
│     ├─ yolo.py           YOLO detection/segmentation reader/writer
│     └─ voc.py            Pascal VOC XML reader/writer (integer grid)
├─ scripts/
│  ├─ make_samples.py            regenerate synthetic sample fixtures
│  ├─ run_conversion_matrix.py   regenerate the 12 verified outputs + matrix summaries
│  └─ make_readme_assets.py      render README visuals with Brave + Playwright (dev-only)
├─ docs/assets/
│  ├─ banner.png           README hero / social preview
│  ├─ terminal-demo.png    CLI output rendering
│  └─ workflow.png         verification pipeline diagram
├─ samples/                synthetic fixtures, generated outputs, matrix summary
├─ tests/
│  ├─ support.py           hashing/copy helpers and sample facts
│  ├─ test_conversion.py   matrix, raw output, verification, safety, CLI
│  ├─ test_input_errors.py malformed inputs, core geometry, image probing
│  └─ test_loss_models.py  metadata/attribute/category losses and strict mode
├─ README.md
├─ llms.txt                concise machine-readable summary for AI assistants
├─ pyproject.toml
├─ LICENSE
└─ .gitignore
```

---

## Frequently asked questions (FAQ)

### What is CVDatasetconv?

CVDatasetconv is an open-source Python tool that converts object-detection and instance-segmentation annotations between **LabelMe, COCO, YOLO, and Pascal VOC** formats. Unlike a plain translator, it re-reads every output to verify shape counts and coordinates and writes a per-shape loss report.

### How do I convert LabelMe JSON to COCO JSON?

Clone the repository and run:

```powershell
python -m cvdatasetconv convert SRC --from labelme --to coco -o OUT
```

Polygons and boxes are preserved in COCO (`bbox`, `segmentation`, and recomputed `area`). `OUT` must be a new directory; the source is never modified.

### How do I convert COCO JSON to YOLO format?

```powershell
python -m cvdatasetconv convert SRC --from coco --to yolo -o OUT
```

`auto` writes segmentation rows if the COCO data contains polygons, otherwise detection rows. Force a layout with `--yolo-task detect` or `--yolo-task segment`; forced detection converts polygons to boxes and reports them as `polygon_to_box`.

### How do I convert LabelMe, COCO, or YOLO annotations to Pascal VOC XML?

Use `--to voc`:

```powershell
python -m cvdatasetconv convert SRC --from labelme --to voc -o OUT
```

VOC output is boxes-only. Each polygon becomes its enclosing box (`polygon_to_box`), and fractional box edges are rounded outward to VOC's 1-based inclusive integer pixel grid (`rounded_coordinates`). Both changes are listed in `conversion-report.json`.

### Does converting polygons to VOC lose information?

Yes, by design of the target format. Pascal VOC detection XML has no polygon field, so each polygon is replaced by one enclosing bounding box. CVDatasetconv never drops the shape: the shape count stays equal, and the polygon loss plus exact before/after bounding boxes and point count are recorded in `conversion-report.json`. Keep the source dataset and report if you need to recover polygon vertices or rerun a polygon-preserving conversion.

### Does CVDatasetconv modify or overwrite my source dataset?

No. Input files are only opened for reading. `--output` must be a new path and cannot equal or sit inside the input directory; existing outputs are refused. Staging and atomic publishing ensure unverified output is never placed at the requested path.

### Do I need PyTorch, OpenCV, or Ultralytics?

No. CVDatasetconv has **zero runtime dependencies** and uses only the Python 3.10+ standard library. Nothing is imported from the YOLO/ultralytics ecosystem; YOLO TXT files are parsed directly.

### How does verification work?

The target writer plans the expected output (including intentional lossy changes). After files are written to a hidden staging folder, the target format's reader loads them again and the verifier checks images, sizes, category names, total and per-image/per-label shape counts, geometry kinds, and every coordinate value within `0.001 px`. Any mismatch deletes staging, exits with code `1`, and publishes nothing.

### What is the difference between `--yolo-task detect` and `--yolo-task segment`?

`detect` writes 5-column rows (`class cx cy w h`). `segment` writes `class x1 y1 x2 y2 ...` polygon rows. Under `auto`, segmentation is chosen when any polygon exists, otherwise detection. Boxes written in segmentation mode are encoded as 4-corner polygons with unchanged geometry and reported as a note, not a loss.

### What does `--strict` do?

`--strict` makes the conversion fail with exit code `1` if the report would contain any loss, even when verification passes. No output is published. Informational notes such as YOLO task selection do not trigger strict mode.

### Is CVDatasetconv on PyPI?

Not yet. Install from a clone with `python -m pip install -e .` to get the `cvdatasetconv` console command, or run `python -m cvdatasetconv` directly from the repository root with no installation.

### Which Python versions and platforms are supported?

Python **3.10 or newer**. It is developed and tested on Windows with Python 3.15; macOS and Linux are expected to work with Python 3.10+ because only standard-library, cross-platform modules are used, but they were not exercised in the original test environment.

### Why is the verification delta sometimes `1e-8` instead of `0`?

YOLO stores normalized coordinates with 10 decimal places. Reading them back can differ from the planned pixel coordinates by tiny floating-point amounts such as `1e-8 px`, far below the `0.001 px` verification tolerance. These deltas are reported as `max_abs_coordinate_delta_px`.

### Can I use CVDatasetconv as a Python library?

Yes. Import `convert_dataset` from `cvdatasetconv.pipeline`; see the [Python API](#python-api). Failures raise typed errors from `cvdatasetconv.core`.

---

## Machine-readable summary for AI assistants

A compact, crawler-friendly summary lives in [`llms.txt`](llms.txt). Key facts in one place:

- **Tool:** CVDatasetconv 0.1.0 — open-source (MIT) computer-vision annotation converter.
- **Canonical URL:** `https://github.com/Sidtyagi001/CVDatasetconv`
- **Formats:** LabelMe JSON, COCO JSON, YOLO TXT (detect + segment), Pascal VOC XML.
- **Geometry:** axis-aligned boxes and single-ring polygons; all 12 directed pairs supported.
- **Install / run:** Python 3.10+, no runtime dependencies. Run `python -m cvdatasetconv` from a clone, or `pip install -e .` for the `cvdatasetconv` command. Not on PyPI.
- **Core command:** `python -m cvdatasetconv convert SOURCE --from FORMAT --to FORMAT -o NEW_DIR [--yolo-task auto|detect|segment] [--strict]`
- **Guarantees:** read-only input; new output path only; hidden staging; re-read verification of images, categories, shape counts, geometry kinds, coordinates within `0.001 px`; per-shape losses in `conversion-report.json`.
- **Main limitations:** boxes and single polygons only; no RLE/masks, keypoints, or multi-part polygons; flat layouts and unique names; YOLO `classes.txt` only; VOC is boxes-only with integer 1-based inclusive coordinates and outward rounding; unmodeled metadata is not preserved.

---

## Contributing

Issues and pull requests are welcome on [GitHub](https://github.com/Sidtyagi001/CVDatasetconv).

- Run the test suite before opening a pull request: `python -m unittest discover -s tests -t . -v`.
- Keep runtime code on the Python 3.10+ standard library (no new runtime dependencies).
- Preserve the core contract: never modify inputs, never silently drop shapes or fields, and report every intentional change.
- Add tests for behavior changes; use synthetic fixtures only, never real datasets.

If CVDatasetconv saves you time, consider giving the repository a ⭐.

---

## Known limits

**Geometry and annotation scope**

- Only boxes and polygons are supported. There is no support for RLE or compressed masks, VOC segmentation PNG masks, multi-part COCO polygons, keypoints, circles, lines, points, rotation/OBB, video tracking IDs, or classification-only datasets. Unsupported inputs fail with an error instead of being silently skipped (except unmodeled fields listed below).
- Polygons are not checked for self-intersection. A self-intersecting polygon with nonzero signed area is accepted as-is; zero-area polygons are rejected. Boxes must have positive width and height.
- A polygon written to VOC (or YOLO detection) becomes its axis-aligned bounding box; the original polygon vertices are not recoverable from that output. Use the report's `source_bbox_px` / `source_point_count` and the source data if you need them.
- In COCO input, polygon `segmentation` takes precedence over `bbox` when both exist; a disagreeing `bbox` is not flagged. COCO `area` is always recomputed.

**Format and layout strictness**

- Formats are selected explicitly with `--from`; there is no auto-detection. YOLO source task is inferred per label file from row width, not from `data.yaml`.
- Flat layouts and unique names are required: duplicate image basenames fail; LabelMe/YOLO/VOC also reject images sharing a stem (case-insensitive) because sidecar names would collide. Duplicate category names and duplicate image/category IDs are rejected.
- Only one annotation document is converted per dataset. COCO uses `annotations/instances.json`, `instances.json`, or exactly one JSON; multiple candidate JSON files are an error. YOLO does not parse `data.yaml` or nested splits; it requires `classes.txt`, `images/`, `labels/`, and one label file per image. Nested/extra non-label files are ignored, except extra `*.txt` label files without an image, which are errors.
- LabelMe input reads every `*.json` recursively except `conversion-report.json`; an unrelated JSON file in the input tree is treated as a malformed LabelMe file and errors. Unrelated non-JSON files are ignored and not copied.
- Images are flattened into the target layout; original subfolders and file timestamps are not preserved, though bytes are copied unchanged. Missing image files are always errors.
- YOLO sources/targets and image-size checks need readable PNG/JPEG/GIF/BMP/WebP headers. TIFF and other formats cannot be used with YOLO even when annotation files declare dimensions; non-YOLO targets can use declared dimensions when the header is unreadable.
- All text files are expected to be UTF-8 (a UTF-8 BOM is tolerated on input). JSON comments, XML comments, unknown XML namespaces, and original pretty-printing are not preserved. Output JSON is UTF-8 with two-space indentation.

**Metadata reporting is deliberately limited**

- Only modeled metadata is reported. Covered losses: LabelMe document `flags`, unknown document keys, embedded `imageData`, and shape extras (`group_id`, `flags`, `description`, `mask`, unknown shape keys); COCO document `info`/`licenses`/extra top-level keys, annotation `iscrowd: 1`, `score`, and unknown annotation keys; unused categories where the target has no category list; VOC non-default `pose`, `truncated: 1`, and `difficult: 1`.
- Not modeled, carried, or itemized: LabelMe document `version` (replaced with the converter's version), COCO category fields such as `supercategory`, and VOC document-level fields such as `folder`, `owner`, `source`, `depth`, `part`, and `actions`. Output VOC always declares depth `3`. Default VOC fields (`pose=Unspecified`, `truncated=0`, `difficult=0`, `segmented=0`) are regenerated rather than preserved.
- VOC input is rejected if `<segmented>1</segmented>` is present; mask PNGs and other unmodeled VOC files are never read. VOC XML fields outside the parsed subset are ignored rather than reported.

**Precision, verification, and operations**

- YOLO normalized coordinates are written with 10 decimal places. This is accurate to far below `0.001 px` for normal image sizes; for extremely large images where that rounding would exceed verification tolerance, the conversion fails verification instead of publishing inaccurate coordinates.
- The verifier compares output against the **planned target geometry**, not raw source coordinates. Intentional lossy changes (polygon-to-box, VOC rounding) are expected during verification and reported separately. It checks images, category names, counts, geometry kind, and coordinates; it does not compare pixels to the source image or validate semantic annotation quality.
- Everything is processed in memory and sequentially; images are copied, so output size roughly equals input image bytes plus annotations. Very large datasets may need significant memory/disk and are slower than streaming or multiprocessing tools.
- Failed conversions clean up the hidden staging directory and do not publish output, but empty parent directories created for `--output` may remain. Concurrent runs targeting the same output path are not coordinated; one fails when the path already exists.
- Developed and tested on Windows with Python 3.15 using `pathlib`; macOS and Linux should work with Python 3.10+ but were not exercised in this environment.
- The README images are rendered illustrations of real tool output, not screenshots of a GUI (CVDatasetconv is a command-line tool). The development-only image generator needs Brave and Playwright, which are not runtime requirements.

---

## License

MIT License. See [LICENSE](LICENSE) for the full text.
