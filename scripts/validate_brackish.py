"""Run canonical Brackish CSV validation and COCO cross-check."""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vision_lab.data.brackish import (
    CLASS_TO_ID,
    cross_check_coco,
    load_csv_annotations,
)

archive_path = ROOT / "archive.zip"
output_path = ROOT / "data" / "outputs" / "brackish_canonical_validation.json"

annotations, issues = load_csv_annotations(archive_path)
coco_check = cross_check_coco(archive_path, annotations)

split_counts = Counter(a.split for a in annotations)
class_counts = Counter(a.class_name for a in annotations)
issue_counts = Counter(i.code for i in issues)

report = {
    "dataset": "Brackish Underwater",
    "source": "annotations/annotations_AAU CSV files",
    "coordinate_format": "pixel_xyxy",
    "class_ids": CLASS_TO_ID,
    "annotation_count": len(annotations),
    "split_annotation_counts": dict(split_counts),
    "class_annotation_counts": dict(class_counts),
    "issue_counts": dict(issue_counts),
    "issues": [
        {
            "code": issue.code,
            "message": issue.message,
            "image": issue.image_filename,
            "source_line": issue.source_line,
        }
        for issue in issues
    ],
    "coco_cross_check": coco_check,
}

output_path.parent.mkdir(parents=True, exist_ok=True)
output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

print("Canonical annotation validation")
print("Annotations:", len(annotations))
print("Split counts:", dict(split_counts))
print("Class counts:", dict(class_counts))
print("Boundary and validation issues:", dict(issue_counts))
print()
print("CSV / COCO cross-check")
print("CSV annotations:", coco_check["csv_annotation_count"])
print("COCO annotations:", coco_check["coco_annotation_count"])
print("CSV-only records:", coco_check["csv_only_annotation_records"])
print("COCO-only records:", coco_check["coco_only_annotation_records"])
print("Image differences:", coco_check["image_differences"])
print("Malformed COCO records:", coco_check["malformed_coco_record_count"])
print("Exact cross-check match:", coco_check["match"])
print("Report:", output_path)
