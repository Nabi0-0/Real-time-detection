import argparse
import collections
import csv
import io
import os
import random
import re
import zipfile

SPLITS = ("train", "valid", "test")
RATIOS = {"train": 0.70, "valid": 0.15, "test": 0.15}


def video_from_frame(filename):
    name = os.path.basename(filename)
    if not re.search(r"-\d+\.png$", name, re.IGNORECASE):
        raise ValueError(f"Unexpected frame filename: {filename}")
    return re.sub(r"-\d+\.png$", ".avi", name, flags=re.IGNORECASE)


def load_data(archive_path):
    stats = collections.defaultdict(collections.Counter)
    frames = collections.defaultdict(set)

    with zipfile.ZipFile(archive_path) as archive:
        members = set(archive.namelist())
        videos = {
            os.path.basename(n)
            for n in members if n.lower().endswith(".avi")
        }

        for split in SPLITS:
            path = f"annotations/annotations_AAU/{split}.csv"
            if path not in members:
                raise FileNotFoundError(f"Missing: {path}")

            content = archive.read(path).decode("utf-8-sig")
            reader = csv.DictReader(io.StringIO(content), delimiter=";")

            for row in reader:
                video = video_from_frame(row["Filename"])
                label = row["Annotation tag"].strip()
                stats[video][label] += 1
                frames[video].add(row["Filename"])

    missing = sorted(set(stats) - videos)
    if missing:
        raise ValueError(f"Unmatched source videos: {missing[:10]}")

    return stats, frames, sorted({c for v in stats.values() for c in v})


def make_plan(stats, frames, classes, seed, attempts):
    total_videos = len(stats)
    targets = {
        "train": round(total_videos * 0.70),
        "valid": round(total_videos * 0.15),
    }
    targets["test"] = total_videos - targets["train"] - targets["valid"]

    video_totals = {
        c: sum(stats[v][c] > 0 for v in stats) for c in classes
    }
    instance_totals = {
        c: sum(stats[v][c] for v in stats) for c in classes
    }
    total_frames = sum(len(frames[v]) for v in stats)

    def build(trial_seed):
        rng = random.Random(trial_seed)
        videos = list(stats)
        rng.shuffle(videos)
        videos.sort(key=lambda v: (
            -sum(1 / video_totals[c] for c in classes if stats[v][c]),
            -sum(stats[v].values()),
            -len(frames[v])
        ))

        assigned = {s: [] for s in SPLITS}
        presence = {s: collections.Counter() for s in SPLITS}
        instances = {s: collections.Counter() for s in SPLITS}
        frame_counts = collections.Counter()

        for video in videos:
            options = list(SPLITS)
            rng.shuffle(options)
            best_split, best_score = None, float("inf")

            for candidate in options:
                if len(assigned[candidate]) >= targets[candidate]:
                    continue

                score = 0.0
                for split in SPLITS:
                    adding = split == candidate

                    for cls in classes:
                        present = presence[split][cls]
                        if adding and stats[video][cls]:
                            present += 1
                        desired = video_totals[cls] * RATIOS[split]
                        score += 2 * ((present - desired) /
                                      max(desired, 1)) ** 2

                        count = instances[split][cls]
                        if adding:
                            count += stats[video][cls]
                        desired = instance_totals[cls] * RATIOS[split]
                        score += 0.5 * ((count - desired) /
                                        max(desired, 1)) ** 2

                    count = frame_counts[split]
                    if adding:
                        count += len(frames[video])
                    desired = total_frames * RATIOS[split]
                    score += 0.3 * ((count - desired) / desired) ** 2

                    count = len(assigned[split]) + int(adding)
                    score += 0.2 * (
                        (count - targets[split]) / targets[split]
                    ) ** 2

                if score < best_score:
                    best_split, best_score = candidate, score

            assigned[best_split].append(video)
            frame_counts[best_split] += len(frames[video])

            for cls in classes:
                if stats[video][cls]:
                    presence[best_split][cls] += 1
                instances[best_split][cls] += stats[video][cls]

        return assigned

    def evaluate(plan):
        score = 0.0
        for split in SPLITS:
            for cls in classes:
                present = sum(stats[v][cls] > 0 for v in plan[split])
                desired = video_totals[cls] * RATIOS[split]
                score += 2 * ((present - desired) / max(desired, 1)) ** 2

                count = sum(stats[v][cls] for v in plan[split])
                desired = instance_totals[cls] * RATIOS[split]
                score += 0.5 * ((count - desired) / max(desired, 1)) ** 2

            count = sum(len(frames[v]) for v in plan[split])
            desired = total_frames * RATIOS[split]
            score += 0.3 * ((count - desired) / desired) ** 2
        return score

    best, best_score = None, float("inf")
    for offset in range(attempts):
        candidate = build(seed + offset)
        score = evaluate(candidate)
        if score < best_score:
            best, best_score = candidate, score

    return best, best_score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--attempts", type=int, default=3000)
    args = parser.parse_args()

    stats, frames, classes = load_data(args.archive)
    plan, score = make_plan(stats, frames, classes, args.seed, args.attempts)

    print(f"Matched source videos: {len(stats)}")
    print(f"Seed: {args.seed} | Candidate plans: {args.attempts}")
    print(f"Planning score (lower is better): {score:.4f}")

    for split in SPLITS:
        selected = plan[split]
        print(f"\n{split.upper()}: {len(selected)} videos, "
              f"{sum(len(frames[v]) for v in selected)} frames")
        print(f"{'Class':<15} {'Videos':>7} {'Instances':>10}")

        for cls in classes:
            count_videos = sum(stats[v][cls] > 0 for v in selected)
            count_instances = sum(stats[v][cls] for v in selected)
            print(f"{cls:<15} {count_videos:>7} {count_instances:>10}")

    print("\nVIDEO ASSIGNMENTS")
    for split in SPLITS:
        print(f"\n[{split}]")
        for video in sorted(plan[split]):
            print(" ", video)

    print("\nRead-only run: no files were extracted or written.")


if __name__ == "__main__":
    main()
