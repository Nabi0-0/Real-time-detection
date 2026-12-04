import argparse
import collections
import datetime as dt
import os
import random
import re

from plan_brackish_video_split import load_data

TIMESTAMP_PATTERN = re.compile(
    r"(\d{4}-\d{2}-\d{2})_(\d{2}-\d{2}-\d{2})to"
    r"(\d{4}-\d{2}-\d{2})_(\d{2}-\d{2}-\d{2})"
)

SPLITS = ("train", "valid", "test")
TARGETS = {"train": 0.70, "valid": 0.15, "test": 0.15}


def get_interval(filename):
    match = TIMESTAMP_PATTERN.search(os.path.basename(filename))
    if not match:
        raise ValueError(f"Cannot parse timestamps: {filename}")

    start = dt.datetime.strptime(
        match.group(1) + "_" + match.group(2), "%Y-%m-%d_%H-%M-%S"
    )
    end = dt.datetime.strptime(
        match.group(3) + "_" + match.group(4), "%Y-%m-%d_%H-%M-%S"
    )

    if end < start:
        raise ValueError(f"Invalid time interval: {filename}")

    return start, end


def build_groups(video_stats, gap_seconds):
    ordered = sorted(video_stats, key=lambda name: get_interval(name)[0])
    groups = []
    current = []
    group_end = None

    for video in ordered:
        start, end = get_interval(video)

        if current:
            gap = (start - group_end).total_seconds()
            if gap <= gap_seconds:
                current.append(video)
                group_end = max(group_end, end)
                continue

            groups.append(current)

        current = [video]
        group_end = end

    if current:
        groups.append(current)

    return groups


def aggregate_groups(groups, stats, frames, classes):
    result = []

    for index, videos in enumerate(groups):
        class_instances = collections.Counter()
        class_videos = collections.Counter()
        frame_count = 0

        for video in videos:
            frame_count += len(frames[video])

            for class_name, count in stats[video].items():
                class_instances[class_name] += count
                if count > 0:
                    class_videos[class_name] += 1

        result.append({
            "id": index,
            "videos": videos,
            "video_count": len(videos),
            "frames": frame_count,
            "instances": class_instances,
            "class_videos": class_videos,
        })

    return result


def calculate_totals(groups, assignment, classes):
    totals = {
        split: {
            "videos": 0,
            "frames": 0,
            "instances": collections.Counter(),
            "class_videos": collections.Counter(),
        }
        for split in SPLITS
    }

    for group, split in zip(groups, assignment):
        target = totals[split]
        target["videos"] += group["video_count"]
        target["frames"] += group["frames"]
        target["instances"].update(group["instances"])
        target["class_videos"].update(group["class_videos"])

    return totals


def score_assignment(groups, assignment, classes, total_videos,
                     total_frames, total_instances, total_class_videos):
    totals = calculate_totals(groups, assignment, classes)
    score = 0.0

    def add_error(actual, total, split):
        nonlocal score
        target = total * TARGETS[split]
        denominator = max(target, 1.0)
        score += ((actual - target) / denominator) ** 2

    for split in SPLITS:
        current = totals[split]

        add_error(current["videos"], total_videos, split)
        add_error(current["frames"], total_frames, split)

        for class_name in classes:
            add_error(
                current["instances"][class_name],
                total_instances[class_name],
                split,
            )
            add_error(
                current["class_videos"][class_name],
                total_class_videos[class_name],
                split,
            )

    return score, totals


def optimize(groups, classes, attempts, seed):
    rng = random.Random(seed)

    total_videos = sum(group["video_count"] for group in groups)
    total_frames = sum(group["frames"] for group in groups)

    total_instances = collections.Counter()
    total_class_videos = collections.Counter()

    for group in groups:
        total_instances.update(group["instances"])
        total_class_videos.update(group["class_videos"])

    best_assignment = None
    best_score = float("inf")
    best_totals = None

    for attempt in range(attempts):
        assignment = [
            rng.choices(
                SPLITS,
                weights=[TARGETS[s] for s in SPLITS],
                k=1,
            )[0]
            for _ in groups
        ]

        current_score, current_totals = score_assignment(
            groups, assignment, classes,
            total_videos, total_frames,
            total_instances, total_class_videos,
        )

        # Improve this candidate by moving whole groups between splits.
        improved = True
        while improved:
            improved = False
            order = list(range(len(groups)))
            rng.shuffle(order)

            for index in order:
                original = assignment[index]
                local_best = current_score
                local_split = original
                local_totals = current_totals

                for candidate_split in SPLITS:
                    if candidate_split == original:
                        continue

                    assignment[index] = candidate_split
                    candidate_score, candidate_totals = score_assignment(
                        groups, assignment, classes,
                        total_videos, total_frames,
                        total_instances, total_class_videos,
                    )

                    if candidate_score < local_best:
                        local_best = candidate_score
                        local_split = candidate_split
                        local_totals = candidate_totals

                assignment[index] = local_split

                if local_split != original:
                    current_score = local_best
                    current_totals = local_totals
                    improved = True

        if current_score < best_score:
            best_score = current_score
            best_assignment = assignment.copy()
            best_totals = current_totals

    return best_assignment, best_score, best_totals


def print_report(groups, assignment, score, totals, classes, gap_seconds):
    print("\nGROUP-AWARE SPLIT PROPOSAL")
    print(f"Temporal gap threshold: {gap_seconds} seconds")
    print(f"Groups: {len(groups)}")
    print(f"Videos: {sum(g['video_count'] for g in groups)}")
    print(f"Planning score (lower is better): {score:.4f}")

    for split in SPLITS:
        current = totals[split]
        print(f"\n{split.upper()}: "
              f"{current['videos']} videos, {current['frames']} frames")
        print("Class             Videos  Instances")

        for class_name in classes:
            print(
                f"{class_name:<18}"
                f"{current['class_videos'][class_name]:>6}"
                f"{current['instances'][class_name]:>11}"
            )

    print("\nGROUP ASSIGNMENTS")
    for group, split in zip(groups, assignment):
        print(
            f"Group {group['id'] + 1:02d}: {split:<5} | "
            f"{group['video_count']} videos | "
            f"{group['frames']} frames"
        )

    print("\nINTEGRITY CHECK")
    print("Every temporal group is assigned to exactly one split.")

    assigned = collections.Counter(assignment)
    print(f"Groups assigned: {sum(assigned.values())}/{len(groups)}")
    print(f"Groups by split: {dict(assigned)}")

    for class_name in classes:
        missing = [
            split for split in SPLITS
            if totals[split]["class_videos"][class_name] == 0
        ]
        if missing:
            print(f"WARNING: {class_name} absent from: {', '.join(missing)}")

    print("\nThis is a proposal only. No files or split manifests were modified.")


def main():
    parser = argparse.ArgumentParser(
        description="Plan leakage-aware Brackish dataset splits by temporal group."
    )
    parser.add_argument("archive")
    parser.add_argument("--gap-seconds", type=int, default=60)
    parser.add_argument("--attempts", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.gap_seconds < 0 or args.attempts < 1:
        parser.error("gap-seconds must be nonnegative and attempts must be positive")

    stats, frames, classes = load_data(args.archive)

    groups = build_groups(stats, args.gap_seconds)
    aggregated = aggregate_groups(groups, stats, frames, classes)

    assignment, score, totals = optimize(
        aggregated, classes, args.attempts, args.seed
    )

    print_report(
        aggregated, assignment, score, totals, classes, args.gap_seconds
    )


if __name__ == "__main__":
    main()

