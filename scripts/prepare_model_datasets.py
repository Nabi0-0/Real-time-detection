from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vision_lab.data.brackish import CLASS_TO_ID, SPLITS


CLASS_NAMES = [
    name for name, class_id in sorted(CLASS_TO_ID.items(), key=lambda item: item[1])
]


def yolo_bbox(bbox: list[float], width: int, height: int) -> tuple[float, ...]:
    x1, y1, x2, y2 = map(float, bbox)

    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError(f"Invalid prepared bounding box: {bbox}")

    return (
        ((x1 + x2) / 2) / width,
        ((y1 + y2) / 2) / height,
        (x2 - x1) / width,
        (y2 - y1) / height,
    )


def coco_bbox(bbox: list[float], width: int, height: int) -> list[float]:
    x1, y1, x2, y2 = map(float, bbox)

    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError(f"Invalid prepared bounding box: {bbox}")

    return [x1, y1, x2 - x1, y2 - y1]


def load_prepared_split(prepared_dir: Path, split: str) -> dict:
    path = prepared_dir / "annotations" / f"{split}.json"
    if not path.is_file():
        raise FileNotFoundError(f"Prepared annotation file missing: {path}")

    data = json.loads(path.read_text(encoding="utf-8"))

    expected_categories = [
        {"id": class_id, "name": name}
        for name, class_id in sorted(CLASS_TO_ID.items(), key=lambda item: item[1])
    ]

    actual_categories = sorted(data["categories"], key=lambda item: item["id"])
    if actual_categories != expected_categories:
        raise ValueError(f"{split}: canonical category mapping does not match CLASS_TO_ID")

    image_ids = set()
    for image in data["images"]:
        image_id = image["id"]
        filename = image["file_name"]

        if image_id in image_ids:
            raise ValueError(f"{split}: duplicate image ID {image_id}")
        image_ids.add(image_id)

        if Path(filename).name != filename:
            raise ValueError(f"{split}: unsafe image filename: {filename}")

        image_path = prepared_dir / "images" / split / filename
        if not image_path.is_file():
            raise FileNotFoundError(f"Prepared image missing: {image_path}")

    annotation_ids = set()
    for annotation in data["annotations"]:
        annotation_id = annotation["id"]
        if annotation_id in annotation_ids:
            raise ValueError(f"{split}: duplicate annotation ID {annotation_id}")
        annotation_ids.add(annotation_id)

        if annotation["image_id"] not in image_ids:
            raise ValueError(f"{split}: annotation references unknown image")

        class_name = annotation["class_name"]
        class_id = annotation["class_id"]

        if CLASS_TO_ID.get(class_name) != class_id:
            raise ValueError(
                f"{split}: inconsistent class mapping for {class_name}: {class_id}"
            )

        coco_bbox(
            annotation["bbox_xyxy"],
            data["image_width"],
            data["image_height"],
        )

    return data


def write_yolo_dataset(prepared_dir: Path, splits: dict[str, dict]) -> dict:
    counts = {}

    for split, data in splits.items():
        label_dir = prepared_dir / "labels" / split
        label_dir.mkdir(parents=True, exist_ok=True)

        annotations_by_image = {}
        for annotation in data["annotations"]:
            annotations_by_image.setdefault(annotation["image_id"], []).append(annotation)

        for image in data["images"]:
            lines = []

            for annotation in annotations_by_image.get(image["id"], []):
                values = yolo_bbox(
                    annotation["bbox_xyxy"],
                    image["width"],
                    image["height"],
                )
                class_id = annotation["class_id"]
                lines.append(
                    f"{class_id} " + " ".join(f"{value:.8f}" for value in values)
                )

            label_path = label_dir / f"{Path(image['file_name']).stem}.txt"
            label_path.write_text(
                "\n".join(lines) + ("\n" if lines else ""),
                encoding="utf-8",
            )

        counts[split] = {
            "images": len(data["images"]),
            "annotations": len(data["annotations"]),
            "label_files": len(data["images"]),
        }

    yaml_lines = [
        "path: .",
        "train: images/train",
        "val: images/valid",
        "test: images/test",
        "",
        "names:",
    ]
    yaml_lines.extend(
        f"  {class_id}: {name}"
        for name, class_id in sorted(CLASS_TO_ID.items(), key=lambda item: item[1])
    )

    (prepared_dir / "brackish_yolo26.yaml").write_text(
        "\n".join(yaml_lines) + "\n",
        encoding="utf-8",
    )

    return counts


def write_rfdetr_dataset(prepared_dir: Path, splits: dict[str, dict]) -> dict:
    output_root = prepared_dir / "rfdetr"
    counts = {}

    categories = [
        {
            "id": class_id + 1,
            "name": name,
            "supercategory": "none",
        }
        for name, class_id in sorted(CLASS_TO_ID.items(), key=lambda item: item[1])
    ]

    for split, data in splits.items():
        split_dir = output_root / split
        split_dir.mkdir(parents=True, exist_ok=True)

        images = []
        for image in data["images"]:
            images.append({
                "id": image["id"],
                "file_name": f"../../images/{split}/{image['file_name']}",
                "width": image["width"],
                "height": image["height"],
            })

        annotations = []
        for annotation in data["annotations"]:
            image = next(
                item for item in data["images"]
                if item["id"] == annotation["image_id"]
            )
            bbox = coco_bbox(
                annotation["bbox_xyxy"],
                image["width"],
                image["height"],
            )

            annotations.append({
                "id": annotation["id"],
                "image_id": annotation["image_id"],
                "category_id": annotation["class_id"] + 1,
                "bbox": bbox,
                "area": bbox[2] * bbox[3],
                "iscrowd": 0,
            })

        coco_data = {
            "info": {
                "description": "Brackish dataset prepared for Vision Intelligence Lab",
                "coordinate_format": "COCO xywh",
            },
            "images": images,
            "annotations": annotations,
            "categories": categories,
        }

        annotation_path = split_dir / "_annotations.coco.json"
        annotation_path.write_text(
            json.dumps(coco_data, indent=2),
            encoding="utf-8",
        )

        # Verify that RF-DETR's image-root resolution reaches the shared images.
        for image in images:
            resolved = (split_dir / image["file_name"]).resolve()
            if not resolved.is_file():
                raise FileNotFoundError(
                    f"RF-DETR image path does not resolve: {resolved}"
                )

        counts[split] = {
            "images": len(images),
            "annotations": len(annotations),
            "annotation_file": str(annotation_path),
        }

    return counts


def prepare(prepared_dir: Path) -> dict:
    splits = {
        split: load_prepared_split(prepared_dir, split)
        for split in SPLITS
    }

    yolo_counts = write_yolo_dataset(prepared_dir, splits)
    rfdetr_counts = write_rfdetr_dataset(prepared_dir, splits)

    report = {
        "dataset": "Brackish",
        "class_mapping": CLASS_TO_ID,
        "shared_images": True,
        "yolo26": yolo_counts,
        "rfdetr": rfdetr_counts,
    }

    report_path = prepared_dir / "model_adapter_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--prepared-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "prepared" / "brackish",
    )
    args = parser.parse_args()

    report = prepare(args.prepared_dir.resolve())

    print("Model dataset preparation complete.")
    print(f"Output: {args.prepared_dir.resolve()}")

    for adapter in ("yolo26", "rfdetr"):
        print(f"\n{adapter.upper()}")
        for split, counts in report[adapter].items():
            print(
                f"{split}: {counts['images']} images, "
                f"{counts['annotations']} annotations"
            )


if __name__ == "__main__":
    main()
