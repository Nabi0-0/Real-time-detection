import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from plan_brackish_video_split import load_data
from plan_brackish_group_split import (
    build_groups,
    aggregate_groups,
    optimize,
    SPLITS,
)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive")
    parser.add_argument("--gap-seconds", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--attempts", type=int, default=3000)
    parser.add_argument(
        "--output",
        default="data/manifests/brackish_split_manifest.json",
    )
    args = parser.parse_args()

    archive_path = Path(args.archive).resolve()
    output_path = Path(args.output)

    stats, frames, classes = load_data(str(archive_path))
    groups = build_groups(stats, args.gap_seconds)
    aggregated = aggregate_groups(groups, stats, frames, classes)

    assignment, score, totals = optimize(
        aggregated, classes, args.attempts, args.seed
    )

    video_assignments = {}
    group_records = []

    for group, split in zip(aggregated, assignment):
        group_records.append({
            "group_id": group["id"] + 1,
            "split": split,
            "video_count": group["video_count"],
            "frame_count": group["frames"],
            "videos": sorted(group["videos"]),
        })

        for video in group["videos"]:
            if video in video_assignments:
                raise RuntimeError(f"Duplicate video assignment: {video}")
            video_assignments[video] = split

    if len(video_assignments) != len(stats):
        raise RuntimeError("Some annotated videos were not assigned.")

    if any(
        not any(video_assignments[v] == split for v in video_assignments)
        for split in SPLITS
    ):
        raise RuntimeError("At least one split is empty.")

    split_summary = {}
    for split in SPLITS:
        current = totals[split]
        split_summary[split] = {
            "videos": current["videos"],
            "frames": current["frames"],
            "classes": {
                name: {
                    "videos": current["class_videos"][name],
                    "instances": current["instances"][name],
                }
                for name in classes
            },
        }

    manifest = {
        "dataset": {
            "name": "Brackish Underwater",
            "archive_name": archive_path.name,
            "archive_sha256": sha256_file(archive_path),
        },
        "split_configuration": {
            "method": "temporal_group_split",
            "temporal_gap_seconds": args.gap_seconds,
            "seed": args.seed,
            "optimization_attempts": args.attempts,
            "planning_score": round(score, 6),
            "target_ratios": {
                "train": 0.70,
                "valid": 0.15,
                "test": 0.15,
            },
        },
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "group_count": len(aggregated),
        "video_count": len(video_assignments),
        "groups": group_records,
        "video_assignments": dict(sorted(video_assignments.items())),
        "split_summary": split_summary,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print("Manifest saved:", output_path.resolve())
    print("Videos assigned:", len(video_assignments))
    print("Temporal groups:", len(aggregated))
    print("Planning score:", round(score, 6))
    print("Archive SHA-256:", manifest["dataset"]["archive_sha256"])
    print("Split counts:")
    for split in SPLITS:
        item = split_summary[split]
        print(f"  {split}: {item['videos']} videos, {item['frames']} frames")


if __name__ == "__main__":
    main()
