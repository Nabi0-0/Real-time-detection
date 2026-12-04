from __future__ import annotations

import hashlib
import json
import re
import shutil
import tempfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2

from vision_lab.data.brackish import (
    CLASS_TO_ID,
    clip_bbox,
    load_csv_annotations,
)

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "archive.zip"
MANIFEST = ROOT / "data" / "manifests" / "brackish_split_manifest.json"
OUTPUT = ROOT / "data" / "prepared" / "brackish"
WIDTH = 960
HEIGHT = 540
SPLITS = ("train", "valid", "test")

FRAME_PATTERN = re.compile(r"^(?P<video>.+)-(?P<frame>\d+)\.png$", re.IGNORECASE)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    if not ARCHIVE.is_file():
        raise FileNotFoundError(ARCHIVE)
    if not MANIFEST.is_file():
        raise FileNotFoundError(MANIFEST)
    if OUTPUT.exists():
        raise FileExistsError(
            f"Prepared dataset already exists: {OUTPUT}. "
            "Move or remove it deliberately before rebuilding."
        )

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8-sig"))
    video_assignments = manifest["video_assignments"]

    if set(video_assignments.values()) - set(SPLITS):
        raise ValueError("Manifest contains an unsupported split.")

    if len(video_assignments) != 89:
        raise ValueError(
            f"Expected 89 video assignments, found {len(video_assignments)}."
        )

    annotations, source_issues = load_csv_annotations(ARCHIVE)

    fatal_issue_types = {
        "unknown_class",
        "invalid_coordinates",
        "missing_filename",
        "duplicate_annotation",
    }
    fatal_issues = [
        issue for issue in source_issues
        if issue.code in fatal_issue_types
    ]
    if fatal_issues:
        raise ValueError(
            f"Canonical annotations contain {len(fatal_issues)} "
            "structural errors. Resolve them before preparation."
        )

    # Map every referenced image to its source video and 1-based frame number.
    frame_requests: dict[str, dict[int, str]] = defaultdict(dict)
    image_splits: dict[str, str] = {}
    image_videos: dict[str, str] = {}

    for annotation in annotations:
        match = FRAME_PATTERN.fullmatch(annotation.image_filename)
        if not match:
            raise ValueError(
                f"Unexpected frame filename: {annotation.image_filename}"
            )

        video_name = match.group("video") + ".avi"
        frame_number = int(match.group("frame"))

        if video_name not in video_assignments:
            raise ValueError(
                f"No manifest assignment for video: {video_name}"
            )

        split = video_assignments[video_name]
        filename = annotation.image_filename

        previous_split = image_splits.setdefault(filename, split)
        if previous_split != split:
            raise ValueError(f"Image assigned to multiple splits: {filename}")

        image_videos[filename] = video_name
        frame_index = frame_number - 1

        previous_filename = frame_requests[video_name].setdefault(
            frame_index, filename
        )
        if previous_filename != filename:
            raise ValueError(
                f"Conflicting filenames for {video_name}, frame {frame_number}"
            )

    # Group canonical records by the new manifest-based split and image.
    records_by_image: dict[tuple[str, str], list] = defaultdict(list)
    for annotation in annotations:
        split = image_splits[annotation.image_filename]
        records_by_image[(split, annotation.image_filename)].append(annotation)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    staging = OUTPUT.parent / ".brackish_staging"
    if staging.exists():
        raise FileExistsError(
            f"Staging directory already exists: {staging}. "
            "Inspect it before removing it."
        )
    staging.mkdir(parents=True)

    clip_events = []
    rejected_boxes = []
    extracted_images = Counter()
    split_annotations = Counter()
    split_clipped = Counter()
    split_rejected = Counter()

    try:
        for split in SPLITS:
            (staging / "images" / split).mkdir(parents=True)
            (staging / "annotations").mkdir(parents=True, exist_ok=True)

        with zipfile.ZipFile(ARCHIVE) as archive:
            video_members = [
                name for name in archive.namelist()
                if name.lower().endswith(".avi")
            ]

            videos_by_name: dict[str, str] = {}
            for member in video_members:
                basename = Path(member).name
                if basename in videos_by_name:
                    raise ValueError(f"Duplicate AVI basename: {basename}")
                videos_by_name[basename] = member

            required_videos = set(frame_requests)
            missing_videos = required_videos - set(videos_by_name)
            if missing_videos:
                raise FileNotFoundError(
                    f"Videos missing from archive: {sorted(missing_videos)}"
                )

            # Extract one AVI at a time, decode sequentially, and save only
            # the annotated frames. Temporary video files stay inside staging.
            video_cache = staging / ".video_cache"
            video_cache.mkdir()

            for video_number, video_name in enumerate(
                sorted(required_videos), start=1
            ):
                member = videos_by_name[video_name]
                temp_video = video_cache / video_name

                with archive.open(member) as source, temp_video.open("wb") as target:
                    shutil.copyfileobj(source, target)

                requested = frame_requests[video_name]
                pending = set(requested)
                max_index = max(pending)
                capture = cv2.VideoCapture(str(temp_video))

                if not capture.isOpened():
                    raise RuntimeError(f"Could not open video: {video_name}")

                frame_index = 0
                try:
                    while frame_index <= max_index and pending:
                        success, frame = capture.read()
                        if not success:
                            break

                        if frame_index in pending:
                            resized = cv2.resize(
                                frame,
                                (WIDTH, HEIGHT),
                                interpolation=cv2.INTER_CUBIC,
                            )
                            filename = requested[frame_index]
                            split = video_assignments[video_name]
                            destination = staging / "images" / split / filename

                            if not cv2.imwrite(str(destination), resized):
                                raise RuntimeError(
                                    f"Could not write image: {destination}"
                                )

                            pending.remove(frame_index)
                            extracted_images[split] += 1

                        frame_index += 1
                finally:
                    capture.release()

                if pending:
                    missing_frames = sorted(index + 1 for index in pending)
                    raise RuntimeError(
                        f"{video_name}: could not decode requested frames "
                        f"{missing_frames[:20]}"
                    )

                temp_video.unlink()

                print(
                    f"[{video_number}/{len(required_videos)}] "
                    f"{video_name}: extracted {len(requested)} frames"
                )

            shutil.rmtree(video_cache)

        # Build model-independent JSON annotations. Raw coordinates are
        # preserved alongside clipped coordinates for every accepted box.
        for split in SPLITS:
            split_images = sorted(
                filename for filename, assigned_split in image_splits.items()
                if assigned_split == split
            )

            image_id_by_name = {
                filename: index
                for index, filename in enumerate(split_images, start=1)
            }

            image_records = []
            annotation_records = []
            annotation_id = 1

            for filename in split_images:
                image_records.append({
                    "id": image_id_by_name[filename],
                    "file_name": filename,
                    "width": WIDTH,
                    "height": HEIGHT,
                    "video": image_videos[filename],
                })

                for annotation in records_by_image[(split, filename)]:
                    raw_box = annotation.bbox_xyxy
                    clipped_box, was_clipped = clip_bbox(
                        raw_box, WIDTH, HEIGHT
                    )

                    if clipped_box is None:
                        rejected_boxes.append({
                            "split": split,
                            "image": filename,
                            "class_name": annotation.class_name,
                            "object_id": annotation.object_id,
                            "raw_bbox_xyxy": list(raw_box),
                            "reason": "no_positive_area_after_clipping",
                            "source_line": annotation.source_line,
                        })
                        split_rejected[split] += 1
                        continue

                    if was_clipped:
                        clip_events.append({
                            "split": split,
                            "image": filename,
                            "class_name": annotation.class_name,
                            "object_id": annotation.object_id,
                            "raw_bbox_xyxy": list(raw_box),
                            "clipped_bbox_xyxy": list(clipped_box),
                            "source_line": annotation.source_line,
                        })
                        split_clipped[split] += 1

                    annotation_records.append({
                        "id": annotation_id,
                        "image_id": image_id_by_name[filename],
                        "class_id": annotation.class_id,
                        "class_name": annotation.class_name,
                        "bbox_xyxy": list(clipped_box),
                        "raw_bbox_xyxy": list(raw_box),
                        "object_id": annotation.object_id,
                        "source_line": annotation.source_line,
                    })
                    annotation_id += 1
                    split_annotations[split] += 1

            payload = {
                "dataset": "Brackish",
                "split": split,
                "image_width": WIDTH,
                "image_height": HEIGHT,
                "coordinate_format": "pixel_xyxy",
                "class_id_base": 0,
                "categories": [
                    {"id": class_id, "name": name}
                    for name, class_id in sorted(
                        CLASS_TO_ID.items(), key=lambda item: item[1]
                    )
                ],
                "images": image_records,
                "annotations": annotation_records,
            }

            annotation_path = (
                staging / "annotations" / f"{split}.json"
            )
            annotation_path.write_text(
                json.dumps(payload, indent=2),
                encoding="utf-8",
            )

        issue_counts = Counter(issue.code for issue in source_issues)

        report = {
            "dataset": "Brackish",
            "archive": ARCHIVE.name,
            "archive_sha256": sha256_file(ARCHIVE),
            "split_manifest": str(MANIFEST.relative_to(ROOT)),
            "split_method": manifest.get("split_configuration"),
            "image_size": [WIDTH, HEIGHT],
            "resize_interpolation": "OpenCV INTER_CUBIC",
            "frame_numbering": "source filenames are 1-based",
            "video_count": len(required_videos),
            "image_count": sum(extracted_images.values()),
            "source_annotation_count": len(annotations),
            "prepared_annotation_count": sum(split_annotations.values()),
            "source_validation_issue_counts": dict(issue_counts),
            "split_summary": {
                split: {
                    "videos": sum(
                        1 for video, assigned in video_assignments.items()
                        if assigned == split
                    ),
                    "images": extracted_images[split],
                    "annotations": split_annotations[split],
                    "clipped_boxes": split_clipped[split],
                    "rejected_boxes": split_rejected[split],
                }
                for split in SPLITS
            },
            "clipping_events": clip_events,
            "rejected_boxes": rejected_boxes,
        }

        (staging / "preparation_report.json").write_text(
            json.dumps(report, indent=2),
            encoding="utf-8",
        )

        expected_images = {
            split: manifest["split_summary"][split]["frames"]
            for split in SPLITS
        }
        actual_images = dict(extracted_images)

        if actual_images != expected_images:
            raise ValueError(
                "Extracted image counts differ from manifest: "
                f"expected={expected_images}, actual={actual_images}"
            )

        staging.rename(OUTPUT)

    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    print("\nPreparation complete.")
    print(f"Output: {OUTPUT}")
    print(f"Images: {sum(extracted_images.values())}")
    print(f"Annotations: {sum(split_annotations.values())}")
    print(f"Clipped boxes: {sum(split_clipped.values())}")
    print(f"Rejected boxes: {sum(split_rejected.values())}")

    for split in SPLITS:
        print(
            f"{split}: {extracted_images[split]} images, "
            f"{split_annotations[split]} annotations"
        )


if __name__ == "__main__":
    main()

