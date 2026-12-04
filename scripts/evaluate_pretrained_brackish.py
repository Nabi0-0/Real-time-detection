import argparse
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "prepared" / "brackish"
ANNOTATIONS = DATA_DIR / "annotations" / "valid.json"
YOLO_CHECKPOINT = ROOT / ".venv-vision" / "model-cache" / "yolo26n.pt"
RFDETR_CHECKPOINT = (
    ROOT / ".venv-vision" / "model-cache" / "roboflow" / "rf-detr-nano.pth"
)
OUTPUT = ROOT / "data" / "outputs" / "brackish_pretrained_baseline.json"


def box_iou(box, boxes):
    """IoU between one xyxy box and an array of xyxy boxes."""
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    if len(boxes) == 0:
        return np.zeros(0, dtype=float)

    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])

    intersection = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    area_a = max(0, box[2] - box[0]) * max(0, box[3] - box[1])
    area_b = (
        np.maximum(0, boxes[:, 2] - boxes[:, 0])
        * np.maximum(0, boxes[:, 3] - boxes[:, 1])
    )
    union = area_a + area_b - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def evaluate_at_iou(predictions, ground_truth, iou_threshold, confidence_threshold=None):
    """
    predictions: {image_id: [(xyxy, confidence), ...]}
    ground_truth: {image_id: [xyxy, ...]}
    """
    total_gt = sum(len(boxes) for boxes in ground_truth.values())
    ranked = []

    for image_id, detections in predictions.items():
        for box, score in detections:
            if confidence_threshold is None or score >= confidence_threshold:
                ranked.append((float(score), image_id, np.asarray(box, dtype=float)))

    ranked.sort(key=lambda item: item[0], reverse=True)
    matched = {
        image_id: np.zeros(len(boxes), dtype=bool)
        for image_id, boxes in ground_truth.items()
    }

    tp = np.zeros(len(ranked), dtype=float)
    fp = np.zeros(len(ranked), dtype=float)

    for i, (_, image_id, box) in enumerate(ranked):
        gt_boxes = np.asarray(ground_truth.get(image_id, []), dtype=float).reshape(-1, 4)
        if len(gt_boxes) == 0:
            fp[i] = 1
            continue

        overlaps = box_iou(box, gt_boxes)
        overlaps[matched[image_id]] = -1
        best = int(np.argmax(overlaps))

        if overlaps[best] >= iou_threshold:
            tp[i] = 1
            matched[image_id][best] = True
        else:
            fp[i] = 1

    cumulative_tp = np.cumsum(tp)
    cumulative_fp = np.cumsum(fp)
    recall = cumulative_tp / total_gt if total_gt else np.zeros_like(cumulative_tp)
    precision = cumulative_tp / np.maximum(cumulative_tp + cumulative_fp, 1)

    if confidence_threshold is not None:
        final_tp = int(tp.sum())
        final_fp = int(fp.sum())
        final_fn = total_gt - final_tp
        return {
            "precision": final_tp / (final_tp + final_fp) if final_tp + final_fp else 0.0,
            "recall": final_tp / total_gt if total_gt else 0.0,
            "true_positives": final_tp,
            "false_positives": final_fp,
            "false_negatives": final_fn,
        }

    if total_gt == 0 or len(ranked) == 0:
        return 0.0

    # COCO-style 101-point interpolated average precision.
    sampled_precision = []
    for recall_level in np.linspace(0, 1, 101):
        eligible = precision[recall >= recall_level]
        sampled_precision.append(float(eligible.max()) if len(eligible) else 0.0)
    return float(np.mean(sampled_precision))


def load_data():
    data = json.loads(ANNOTATIONS.read_text(encoding="utf-8"))
    image_root = DATA_DIR / "images" / "valid"

    ground_truth = {image["id"]: [] for image in data["images"]}
    image_paths = {image["id"]: image_root / image["file_name"] for image in data["images"]}

    for annotation in data["annotations"]:
        ground_truth[annotation["image_id"]].append(annotation["bbox_xyxy"])

    return image_paths, ground_truth


def run_yolo(image_paths):
    from ultralytics import YOLO

    model = YOLO(str(YOLO_CHECKPOINT))
    predictions = {image_id: [] for image_id in image_paths}

    for image_id, image_path in image_paths.items():
        result = model.predict(
            source=str(image_path),
            imgsz=640,
            device="cpu",
            conf=0.001,
            verbose=False,
        )[0]

        if result.boxes is None:
            continue

        boxes = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()
        predictions[image_id] = [
            (box.tolist(), float(score)) for box, score in zip(boxes, scores)
        ]

    return predictions


def run_rfdetr(image_paths):
    from rfdetr import RFDETRNano

    model = RFDETRNano.from_checkpoint(str(RFDETR_CHECKPOINT))
    predictions = {image_id: [] for image_id in image_paths}

    for image_id, image_path in image_paths.items():
        detections = model.predict(
            str(image_path),
            threshold=0.001,
            include_source_image=False,
        )

        boxes = np.asarray(detections.xyxy).reshape(-1, 4)
        scores = np.asarray(detections.confidence).reshape(-1)
        predictions[image_id] = [
            (box.tolist(), float(score)) for box, score in zip(boxes, scores)
        ]

    return predictions


def summarize(predictions, ground_truth):
    ap_values = {
        f"AP@{threshold:.2f}": evaluate_at_iou(
            predictions, ground_truth, threshold
        )
        for threshold in np.arange(0.50, 0.951, 0.05)
    }
    ap50 = ap_values["AP@0.50"]
    ap5095 = float(np.mean(list(ap_values.values())))

    operating_point = evaluate_at_iou(
        predictions,
        ground_truth,
        iou_threshold=0.50,
        confidence_threshold=0.25,
    )

    return {
        "class_agnostic": True,
        "AP50": ap50,
        "AP50_95": ap5095,
        "precision_at_conf_025_iou_050": operating_point["precision"],
        "recall_at_conf_025_iou_050": operating_point["recall"],
        "operating_point_counts": operating_point,
        "AP_by_IoU": ap_values,
        "prediction_count_at_conf_001": sum(map(len, predictions.values())),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        choices=("yolo", "rfdetr", "both"),
        default="both",
    )
    args = parser.parse_args()

    for path in (ANNOTATIONS, YOLO_CHECKPOINT, RFDETR_CHECKPOINT):
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    image_paths, ground_truth = load_data()
    results = {
        "dataset": "Brackish",
        "split": "valid",
        "images": len(image_paths),
        "ground_truth_boxes": sum(map(len, ground_truth.values())),
        "protocol": (
            "Class-agnostic localization evaluation; AP uses confidence-ranked "
            "detections, greedy one-to-one matching, and 101-point interpolation. "
            "Precision/recall use confidence >= 0.25 and IoU >= 0.50."
        ),
        "models": {},
    }

    selected = ("yolo", "rfdetr") if args.model == "both" else (args.model,)
    for model_name in selected:
        print(f"Evaluating {model_name} on {len(image_paths)} validation images...")
        predictions = run_yolo(image_paths) if model_name == "yolo" else run_rfdetr(image_paths)
        results["models"][model_name] = summarize(predictions, ground_truth)
        print(json.dumps(results["models"][model_name], indent=2))

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    for model_name, model_results in results["models"].items():
        model_report = {
            key: value for key, value in results.items() if key != "models"
        }
        model_report["model"] = model_name
        model_report["metrics"] = model_results
        output_path = OUTPUT.with_name(
            f"brackish_pretrained_baseline_{model_name}.json"
        )
        output_path.write_text(
            json.dumps(model_report, indent=2), encoding="utf-8"
        )
        print(f"Saved results: {output_path}")


if __name__ == "__main__":
    main()
