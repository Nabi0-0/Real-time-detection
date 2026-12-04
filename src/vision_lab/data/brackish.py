"""Canonical Brackish dataset annotations.

CSV is the source of truth. Coordinates are retained in original pixel xyxy
format. Model-specific preparation must explicitly call clip_bbox().
"""
from __future__ import annotations

import csv
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

CLASS_TO_ID = {
    "fish": 0,
    "small_fish": 1,
    "crab": 2,
    "shrimp": 3,
    "jellyfish": 4,
    "starfish": 5,
}

DEFAULT_WIDTH = 960
DEFAULT_HEIGHT = 540
SPLITS = ("train", "valid", "test")


@dataclass(frozen=True)
class Annotation:
    image_filename: str
    split: str
    object_id: str
    class_name: str
    class_id: int
    bbox_xyxy: tuple[int, int, int, int]
    source_line: int


@dataclass(frozen=True)
class ValidationIssue:
    code: str
    message: str
    image_filename: str
    source_line: int


def validate_bbox(
    bbox: tuple[int, int, int, int],
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
) -> list[str]:
    """Return validation problems without modifying the supplied box."""
    x1, y1, x2, y2 = bbox
    problems = []

    if x1 >= x2 or y1 >= y2:
        problems.append("non_positive_area")
    if x1 < 0 or y1 < 0:
        problems.append("negative_start")
    if x2 > width or y2 > height:
        problems.append("exceeds_image_boundary")

    return problems


def clip_bbox(
    bbox: tuple[int, int, int, int],
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
) -> tuple[tuple[int, int, int, int] | None, bool]:
    """Clip a box for model preparation.

    Returns (clipped_box, was_clipped). A box with no remaining area returns
    (None, True). The original tuple is never modified.
    """
    x1, y1, x2, y2 = bbox
    clipped = (
        max(0, min(width, x1)),
        max(0, min(height, y1)),
        max(0, min(width, x2)),
        max(0, min(height, y2)),
    )

    if clipped[0] >= clipped[2] or clipped[1] >= clipped[3]:
        return None, True

    return clipped, clipped != bbox


def load_csv_annotations(
    archive_path: str | Path,
    splits: Iterable[str] = SPLITS,
) -> tuple[list[Annotation], list[ValidationIssue]]:
    """Load canonical annotations directly from the original ZIP archive."""
    annotations: list[Annotation] = []
    issues: list[ValidationIssue] = []
    seen_exact: set[tuple] = set()

    with zipfile.ZipFile(archive_path) as archive:
        archive_names = set(archive.namelist())

        for split in splits:
            if split not in SPLITS:
                raise ValueError(f"Unsupported split: {split}")

            member = f"annotations/annotations_AAU/{split}.csv"
            if member not in archive_names:
                raise FileNotFoundError(f"Missing archive member: {member}")

            with archive.open(member) as raw:
                text_stream = (
                    line.decode("utf-8-sig") for line in raw
                )
                reader = csv.DictReader(text_stream, delimiter=";")

                required = {
                    "Filename", "Object ID", "Annotation tag",
                    "Upper left corner X", "Upper left corner Y",
                    "Lower right corner X", "Lower right corner Y",
                }
                if not required.issubset(reader.fieldnames or []):
                    raise ValueError(
                        f"Unexpected CSV columns in {member}: "
                        f"{reader.fieldnames}"
                    )

                for line_number, row in enumerate(reader, start=2):
                    filename = (row.get("Filename") or "").strip()
                    class_name = (row.get("Annotation tag") or "").strip()
                    object_id = (row.get("Object ID") or "").strip()

                    if class_name not in CLASS_TO_ID:
                        issues.append(ValidationIssue(
                            "unknown_class", f"Unknown class: {class_name}",
                            filename, line_number
                        ))
                        continue

                    try:
                        bbox = tuple(int(row[key]) for key in (
                            "Upper left corner X",
                            "Upper left corner Y",
                            "Lower right corner X",
                            "Lower right corner Y",
                        ))
                    except (TypeError, ValueError):
                        issues.append(ValidationIssue(
                            "invalid_coordinates",
                            "Bounding-box coordinates must be integers",
                            filename, line_number
                        ))
                        continue

                    if not filename:
                        issues.append(ValidationIssue(
                            "missing_filename", "Image filename is empty",
                            filename, line_number
                        ))
                        continue

                    key = (split, filename, object_id, class_name, bbox)
                    if key in seen_exact:
                        issues.append(ValidationIssue(
                            "duplicate_annotation",
                            "Exact duplicate annotation record",
                            filename, line_number
                        ))
                        continue
                    seen_exact.add(key)

                    annotation = Annotation(
                        image_filename=filename,
                        split=split,
                        object_id=object_id,
                        class_name=class_name,
                        class_id=CLASS_TO_ID[class_name],
                        bbox_xyxy=bbox,
                        source_line=line_number,
                    )
                    annotations.append(annotation)

                    for problem in validate_bbox(bbox):
                        issues.append(ValidationIssue(
                            problem,
                            f"{problem}: {bbox}",
                            filename, line_number
                        ))

    return annotations, issues

def coco_bbox_to_xyxy(
    bbox: list | tuple,
) -> tuple[float, float, float, float]:
    """Convert COCO pixel xywh coordinates to canonical xyxy coordinates."""
    if len(bbox) != 4:
        raise ValueError("COCO bbox must contain four values")

    x, y, box_width, box_height = (float(value) for value in bbox)
    return (x, y, x + box_width, y + box_height)


def cross_check_coco(
    archive_path: str | Path,
    csv_annotations: list[Annotation],
) -> dict:
    """Compare CSV annotations against the corresponding COCO exports."""
    import json
    from collections import Counter

    csv_records = Counter()
    csv_images: dict[str, set[str]] = {split: set() for split in SPLITS}

    for annotation in csv_annotations:
        csv_images[annotation.split].add(annotation.image_filename)
        key = (
            annotation.split,
            annotation.image_filename,
            annotation.class_name,
            tuple(float(value) for value in annotation.bbox_xyxy),
        )
        csv_records[key] += 1

    coco_records = Counter()
    coco_images: dict[str, set[str]] = {split: set() for split in SPLITS}
    malformed_records = []
    coco_annotation_count = 0

    with zipfile.ZipFile(archive_path) as archive:
        for split in SPLITS:
            member = (
                f"annotations/annotations_COCO/{split}_groundtruth.json"
            )
            try:
                with archive.open(member) as raw:
                    dataset = json.load(raw)
            except KeyError as exc:
                raise FileNotFoundError(
                    f"Missing COCO archive member: {member}"
                ) from exc

            image_names = {}
            for image in dataset.get("images", []):
                image_id = image.get("id")
                filename = image.get("file_name")
                if image_id is None or not filename:
                    malformed_records.append({
                        "split": split,
                        "reason": "invalid_image_record",
                    })
                    continue
                image_names[image_id] = filename
                coco_images[split].add(filename)

            category_names = {
                category["id"]: category["name"]
                for category in dataset.get("categories", [])
                if "id" in category and "name" in category
            }

            for item in dataset.get("annotations", []):
                coco_annotation_count += 1
                filename = image_names.get(item.get("image_id"))
                class_name = category_names.get(item.get("category_id"))

                if filename is None or class_name is None:
                    malformed_records.append({
                        "split": split,
                        "annotation_id": item.get("id"),
                        "reason": "unresolved_image_or_category",
                    })
                    continue

                try:
                    bbox = coco_bbox_to_xyxy(item["bbox"])
                except (KeyError, TypeError, ValueError):
                    malformed_records.append({
                        "split": split,
                        "annotation_id": item.get("id"),
                        "reason": "invalid_bbox",
                    })
                    continue

                key = (split, filename, class_name, bbox)
                coco_records[key] += 1

    csv_only = csv_records - coco_records
    coco_only = coco_records - csv_records

    image_differences = {}
    for split in SPLITS:
        csv_only_images = sorted(csv_images[split] - coco_images[split])
        coco_only_images = sorted(coco_images[split] - csv_images[split])
        if csv_only_images or coco_only_images:
            image_differences[split] = {
                "csv_only_count": len(csv_only_images),
                "coco_only_count": len(coco_only_images),
                "csv_only_examples": csv_only_images[:10],
                "coco_only_examples": coco_only_images[:10],
            }

    def format_examples(counter):
        return [
            {
                "split": key[0],
                "image": key[1],
                "class_name": key[2],
                "bbox_xyxy": list(key[3]),
                "count": count,
            }
            for key, count in list(counter.items())[:20]
        ]

    return {
        "csv_annotation_count": sum(csv_records.values()),
        "coco_annotation_count": coco_annotation_count,
        "csv_image_counts": {
            split: len(csv_images[split]) for split in SPLITS
        },
        "coco_image_counts": {
            split: len(coco_images[split]) for split in SPLITS
        },
        "csv_only_annotation_records": sum(csv_only.values()),
        "coco_only_annotation_records": sum(coco_only.values()),
        "image_differences": image_differences,
        "malformed_coco_record_count": len(malformed_records),
        "malformed_coco_examples": malformed_records[:20],
        "csv_only_examples": format_examples(csv_only),
        "coco_only_examples": format_examples(coco_only),
        "match": (
            not csv_only
            and not coco_only
            and not image_differences
            and not malformed_records
        ),
    }
