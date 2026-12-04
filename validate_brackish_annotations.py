import csv
import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

ARCHIVE = Path("archive.zip")
REPORT = Path("data/outputs/brackish_annotation_validation.json")
WIDTH, HEIGHT = 960, 540
SPLITS = ("train", "valid", "test")

issues = Counter()
examples = defaultdict(list)
summary = {}
def issue(kind, detail):
    issues[kind] += 1
    if len(examples[kind]) < 10:
        examples[kind].append(detail)

def read_csv(z, split):
    path = f"annotations/annotations_AAU/{split}.csv"
    rows = []
    with z.open(path) as f:
        reader = csv.DictReader(
            (line.decode("utf-8-sig") for line in f),
            delimiter=";"
        )
        for line_no, row in enumerate(reader, 2):
            try:
                rows.append({
                    "filename": row["Filename"].strip(),
                    "object_id": row["Object ID"].strip(),
                    "class": row["Annotation tag"].strip(),
                    "x1": int(row["Upper left corner X"]),
                    "y1": int(row["Upper left corner Y"]),
                    "x2": int(row["Lower right corner X"]),
                    "y2": int(row["Lower right corner Y"]),
                    "line": line_no,
                })
            except (KeyError, ValueError, TypeError) as exc:
                issue("csv_malformed_rows", f"{path}:{line_no}: {exc}")
    return rows

def box_key(row):
    return (
        row["class"],
        row["x1"], row["y1"], row["x2"], row["y2"]
    )

def yolo_key(class_id, x, y, w, h):
    return (class_id, x, y, w, h)

def expected_yolo(row, category_id):
    w = row["x2"] - row["x1"]
    h = row["y2"] - row["y1"]
    return (
        category_id,
        int(row["x1"] + w / 2),
        int(row["y1"] + h / 2),
        int(w),
        int(h),
    )

def video_from_frame(filename):
    match = re.match(r"^(.*)-\d+\.png$", filename)
    return match.group(1) + ".avi" if match else None

if not ARCHIVE.exists():
    raise SystemExit(f"Archive not found: {ARCHIVE}")

with zipfile.ZipFile(ARCHIVE) as z:
    archive_names = z.namelist()
    video_names = {
        Path(n).name for n in archive_names
        if n.lower().endswith(".avi")
    }

    all_csv = {}
    all_coco = {}
    all_frames = set()
    class_names = set()

    # 1. Read and validate AAU CSV annotations.
    for split in SPLITS:
        rows = read_csv(z, split)
        all_csv[split] = rows
        frame_names = {r["filename"] for r in rows}
        all_frames.update(frame_names)
        class_names.update(r["class"] for r in rows)

        exact_rows = Counter()
        object_keys = set()

        for r in rows:
            path = f"{split}.csv:{r['line']}:{r['filename']}"
            exact_rows[(r["filename"], r["object_id"], box_key(r))] += 1

            object_key = (r["filename"], r["object_id"])
            if object_key in object_keys:
                issue("csv_duplicate_image_object_ids", path)
            object_keys.add(object_key)

            if r["class"] not in {
                "fish", "small_fish", "crab",
                "shrimp", "jellyfish", "starfish"
            }:
                issue("csv_unknown_classes", f"{path}: {r['class']}")

            if not (0 <= r["x1"] < r["x2"] <= WIDTH and
                    0 <= r["y1"] < r["y2"] <= HEIGHT):
                issue("csv_invalid_boxes", path)

            video = video_from_frame(r["filename"])
            if not video:
                issue("csv_unrecognized_frame_names", path)
            elif video not in video_names:
                issue("csv_missing_source_videos", f"{path}: {video}")

        for key, count in exact_rows.items():
            if count > 1:
                issue("csv_exact_duplicate_annotations", str(key))

        summary[split] = {
            "csv_rows": len(rows),
            "csv_images": len(frame_names),
            "csv_class_instances": dict(Counter(r["class"] for r in rows)),
        }

    # 2. Validate COCO and compare it against CSV.
    for split in SPLITS:
        path = f"annotations/annotations_COCO/{split}_groundtruth.json"
        data = json.loads(z.read(path))
        images = data.get("images", [])
        annotations = data.get("annotations", [])
        categories = data.get("categories", [])

        category_ids = {c["id"]: c["name"] for c in categories}
        category_names = {c["name"] for c in categories}
        if len(category_ids) != len(categories):
            issue("coco_duplicate_category_ids", split)
        if len(category_names) != len(categories):
            issue("coco_duplicate_category_names", split)
        if category_names != class_names:
            issue("coco_class_mapping_mismatch", split)

        image_ids = set()
        image_names = set()
        image_by_id = {}

        for image in images:
            iid = image.get("id")
            filename = image.get("file_name")
            if iid in image_ids:
                issue("coco_duplicate_image_ids", f"{split}: {iid}")
            image_ids.add(iid)
            if filename in image_names:
                issue("coco_duplicate_image_filenames", f"{split}: {filename}")
            image_names.add(filename)
            image_by_id[iid] = image

            if image.get("width") != WIDTH or image.get("height") != HEIGHT:
                issue("coco_unexpected_image_dimensions",
                      f"{split}: {filename}: {image.get('width')}x{image.get('height')}")

        annotation_ids = set()
        coco_by_frame = defaultdict(list)

        for ann in annotations:
            aid = ann.get("id")
            if aid in annotation_ids:
                issue("coco_duplicate_annotation_ids", f"{split}: {aid}")
            annotation_ids.add(aid)

            image = image_by_id.get(ann.get("image_id"))
            if image is None:
                issue("coco_dangling_image_references", f"{split}: annotation {aid}")
                continue

            category = category_ids.get(ann.get("category_id"))
            if category is None:
                issue("coco_unknown_category_ids",
                      f"{split}: annotation {aid}: {ann.get('category_id')}")
                continue

            bbox = ann.get("bbox", [])
            if len(bbox) != 4:
                issue("coco_malformed_boxes", f"{split}: annotation {aid}")
                continue

            x, y, w, h = bbox
            if not all(isinstance(v, (int, float)) for v in bbox):
                issue("coco_non_numeric_boxes", f"{split}: annotation {aid}")
                continue
            if not (w > 0 and h > 0 and x >= 0 and y >= 0 and
                    x + w <= image["width"] and y + h <= image["height"]):
                issue("coco_invalid_boxes", f"{split}: annotation {aid}: {bbox}")

            if ann.get("area") is not None and abs(ann["area"] - w * h) > 1e-6:
                issue("coco_area_mismatches", f"{split}: annotation {aid}")

            coco_by_frame[image["file_name"]].append(
                (category, x, y, x + w, y + h)
            )

        csv_by_frame = defaultdict(list)
        for r in all_csv[split]:
            csv_by_frame[r["filename"]].append(box_key(r))

        if image_names != set(csv_by_frame):
            issue("coco_csv_image_set_mismatch",
                  f"{split}: COCO-only={len(image_names-set(csv_by_frame))}, "
                  f"CSV-only={len(set(csv_by_frame)-image_names)}")

        for filename in set(coco_by_frame) | set(csv_by_frame):
            coco_boxes = Counter(coco_by_frame[filename])
            csv_boxes = Counter(csv_by_frame[filename])
            if coco_boxes != csv_boxes:
                issue("coco_csv_annotation_mismatches",
                      f"{split}: {filename}: "
                      f"COCO={sum(coco_boxes.values())}, CSV={sum(csv_boxes.values())}")

        summary[split].update({
            "coco_images": len(images),
            "coco_annotations": len(annotations),
            "coco_categories": category_ids,
        })
        all_coco[split] = data

    # 3. Validate legacy YOLO files against CSV.
    yolo_files = [
        n for n in archive_names
        if "/annotations_YOLO/" in n and n.endswith(".txt")
    ]
    yolo_nonempty = 0
    yolo_empty = 0
    yolo_records = 0
    yolo_by_frame = defaultdict(list)

    # The original conversion script uses one-based category IDs.
    category_id_by_name = {
        name: cid
        for cid, name in {
            c["id"]: c["name"]
            for c in all_coco["train"]["categories"]
        }.items()
    }

    for name in yolo_files:
        frame = Path(name).stem + ".png"
        raw = z.read(name).decode("utf-8-sig").strip()
        if not raw:
            yolo_empty += 1
            continue

        yolo_nonempty += 1
        for line_no, line in enumerate(raw.splitlines(), 1):
            parts = line.split()
            if len(parts) != 5:
                issue("yolo_malformed_lines", f"{name}:{line_no}: {line}")
                continue
            try:
                cid, x, y, w, h = map(int, parts)
            except ValueError:
                issue("yolo_non_integer_values", f"{name}:{line_no}: {line}")
                continue

            yolo_records += 1
            if cid not in category_id_by_name.values():
                issue("yolo_unknown_class_ids", f"{name}:{line_no}: {cid}")
            if not (w > 0 and h > 0 and
                    0 <= x - w / 2 and x + w / 2 <= WIDTH and
                    0 <= y - h / 2 and y + h / 2 <= HEIGHT):
                issue("yolo_invalid_pixel_boxes", f"{name}:{line_no}: {line}")

            yolo_by_frame[frame].append(yolo_key(cid, x, y, w, h))

    csv_yolo_by_frame = defaultdict(list)
    for split_rows in all_csv.values():
        for r in split_rows:
            cid = category_id_by_name.get(r["class"])
            if cid is not None:
                csv_yolo_by_frame[r["filename"]].append(
                    expected_yolo(r, cid)
                )

    for frame in set(yolo_by_frame) | set(csv_yolo_by_frame):
        actual = Counter(yolo_by_frame[frame])
        expected = Counter(csv_yolo_by_frame[frame])
        if actual != expected:
            issue("yolo_csv_annotation_mismatches",
                  f"{frame}: YOLO={sum(actual.values())}, CSV={sum(expected.values())}")

    summary["yolo"] = {
        "files": len(yolo_files),
        "nonempty_files": yolo_nonempty,
        "empty_files": yolo_empty,
        "annotation_lines": yolo_records,
        "csv_annotated_images": len(csv_yolo_by_frame),
        "nonempty_yolo_images": len(yolo_by_frame),
    }

    # 4. Cross-split image leakage in the original dataset splits.
    frame_splits = defaultdict(set)
    for split, rows in all_csv.items():
        for r in rows:
            frame_splits[r["filename"]].add(split)
    leaked = [name for name, splits in frame_splits.items() if len(splits) > 1]
    summary["original_split_leakage"] = {
        "duplicate_frame_names_across_splits": len(leaked),
        "examples": leaked[:10],
    }

report = {
    "dataset": "Brackish Underwater",
    "archive": str(ARCHIVE),
    "image_dimensions": {"width": WIDTH, "height": HEIGHT},
    "summary": summary,
    "issue_counts": dict(issues),
    "issue_examples": dict(examples),
    "status": "passed" if not issues else "issues_found",
}

REPORT.parent.mkdir(parents=True, exist_ok=True)
REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")

print("\n=== BRACKISH ANNOTATION VALIDATION ===")
for split in SPLITS:
    s = summary[split]
    print(f"\n{split.upper()}: CSV {s['csv_rows']} annotations / "
          f"{s['csv_images']} images | COCO {s['coco_annotations']} annotations / "
          f"{s['coco_images']} images")

print("\nYOLO:", summary["yolo"])
print("\nOriginal split frame leakage:",
      summary["original_split_leakage"]["duplicate_frame_names_across_splits"])

print("\nISSUES:")
if not issues:
    print("None detected.")
else:
    for kind, count in issues.items():
        print(f"{kind}: {count}")
        for example in examples[kind][:3]:
            print("  -", example)

print("\nStatus:", report["status"])
print("Report:", REPORT.resolve())
