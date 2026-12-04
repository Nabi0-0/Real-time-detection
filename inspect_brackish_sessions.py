import argparse
import collections
import datetime as dt
import hashlib
import os
import re
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np

from plan_brackish_video_split import load_data, make_plan

TIMESTAMP_PATTERN = re.compile(
    r"(\d{4}-\d{2}-\d{2})_(\d{2}-\d{2}-\d{2})to"
    r"(\d{4}-\d{2}-\d{2})_(\d{2}-\d{2}-\d{2})"
)


def get_interval(filename):
    match = TIMESTAMP_PATTERN.search(os.path.basename(filename))
    if not match:
        raise ValueError(f"Cannot parse video timestamps: {filename}")

    start = dt.datetime.strptime(
        match.group(1) + "_" + match.group(2), "%Y-%m-%d_%H-%M-%S"
    )
    end = dt.datetime.strptime(
        match.group(3) + "_" + match.group(4), "%Y-%m-%d_%H-%M-%S"
    )

    if end < start:
        raise ValueError(f"Invalid video interval: {filename}")

    return start, end


def perceptual_hash(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (32, 32))
    transformed = cv2.dct(np.float32(resized))
    low = transformed[:8, :8]
    median = np.median(low.flatten()[1:])
    bits = low.flatten() > median

    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def hamming_distance(first, second):
    return (first ^ second).bit_count()


def read_boundary_hashes(archive, video_paths):
    results = {}

    with tempfile.TemporaryDirectory(prefix="brackish_inspect_") as temp:
        temp_path = Path(temp)

        for index, (video_name, archive_name) in enumerate(video_paths.items()):
            local_path = temp_path / f"{index}.avi"
            local_path.write_bytes(archive.read(archive_name))

            capture = cv2.VideoCapture(str(local_path))
            if not capture.isOpened():
                results[video_name] = None
                capture.release()
                continue

            frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

            capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok_first, first = capture.read()

            ok_last = False
            last = None
            if frame_count > 0:
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame_count - 1)
                ok_last, last = capture.read()

            capture.release()

            if ok_first and ok_last:
                results[video_name] = (
                    perceptual_hash(first),
                    perceptual_hash(last),
                )
            else:
                results[video_name] = None

            local_path.unlink(missing_ok=True)

            if (index + 1) % 10 == 0:
                print(f"Inspected video boundaries: {index + 1}/{len(video_paths)}")

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive")
    parser.add_argument("--gap-seconds", type=int, default=60)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--attempts", type=int, default=3000)
    args = parser.parse_args()

    stats, frames, classes = load_data(args.archive)
    plan, score = make_plan(
        stats, frames, classes, args.seed, args.attempts
    )

    split_of = {
        video: split
        for split, videos in plan.items()
        for video in videos
    }

    with zipfile.ZipFile(args.archive) as archive:
        video_paths = {
            os.path.basename(name): name
            for name in archive.namelist()
            if name.lower().endswith(".avi")
        }

        intervals = {
            name: get_interval(name) for name in video_paths
        }

        ordered = sorted(
            intervals,
            key=lambda name: intervals[name][0]
        )

        pairs = []
        groups = []
        current_group = []
        group_end = None

        for video in ordered:
            start, end = intervals[video]

            if current_group:
                gap = (start - group_end).total_seconds()
                if gap <= args.gap_seconds:
                    previous = current_group[-1]
                    pairs.append((previous, video, gap))
                    current_group.append(video)
                    group_end = max(group_end, end)
                    continue

                groups.append(current_group)

            current_group = [video]
            group_end = end

        if current_group:
            groups.append(current_group)

        print("\nReading first and last frames for visual comparison...")
        hashes = read_boundary_hashes(archive, video_paths)

    print("\nTEMPORAL GROUPS")
    print(f"Videos: {len(ordered)} | Gap threshold: {args.gap_seconds}s")
    print(f"Candidate groups: {len(groups)}")
    print(f"Groups containing multiple videos: "
          f"{sum(len(g) > 1 for g in groups)}")

    print("\nCANDIDATE GROUP DETAILS")
    for number, group in enumerate(groups, 1):
        if len(group) < 2:
            continue

        splits = sorted({split_of[v] for v in group})
        group_classes = collections.Counter()
        for video in group:
            group_classes.update(stats[video])

        print(f"\nGroup {number}: {len(group)} videos | "
              f"split assignment: {', '.join(splits)}")
        print("Classes:", ", ".join(sorted(group_classes)))
        for video in group:
            start, end = intervals[video]
            print(f"  [{split_of[video]}] {start} - {end} | {video}")

    print("\nADJACENT VIDEO PAIRS")
    print("Pair | Time gap (seconds) | Boundary pHash distance")
    print("Lower pHash distance means greater visual similarity.")

    for first, second, gap in pairs:
        first_hashes = hashes.get(first)
        second_hashes = hashes.get(second)

        if first_hashes is None or second_hashes is None:
            distance = "unavailable"
        else:
            distance = str(
                hamming_distance(first_hashes[1], second_hashes[0])
            )

        crosses = split_of[first] != split_of[second]
        marker = "CROSSES SPLITS" if crosses else "same split"
        print(f"{first} -> {second}")
        print(f"  {gap:.1f}s | {distance} | {marker}")

    print("\nSUMMARY")
    print(f"Adjacent candidate pairs: {len(pairs)}")
    print(f"Pairs crossing splits: "
          f"{sum(split_of[a] != split_of[b] for a, b, _ in pairs)}")
    print("No archive files or split manifests were modified.")
    print("Temporary extracted video files were cleaned up.")


if __name__ == "__main__":
    main()
