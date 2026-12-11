"""Leakage-aware train/validation/test splitting and manifest utilities."""

from __future__ import annotations

import json
import hashlib
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Mapping, Sequence


SPLIT_NAMES = ("train", "validation", "test")


def _record_group(record: Mapping[str, object], index: int) -> str:
    """Resolve a stable group, hashing accessible audio when no group is given."""
    explicit = record.get("group_id") or record.get("audio_sha256")
    if explicit:
        return str(explicit)
    audio_path = record.get("segment_path") or record.get("audio_path")
    if audio_path:
        path = Path(str(audio_path))
        if path.is_file():
            digest = hashlib.sha256()
            with path.open("rb") as source:
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(chunk)
            return digest.hexdigest()
    return str(record.get("sample_id") or index)


def split_records(
    records: Sequence[Mapping[str, object]],
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
) -> dict[str, list[dict[str, object]]]:
    """Assign entire groups to splits with class-aware target proportions.

    The greedy stratifier preserves all rows sharing ``group_id``. When an
    upstream recording/session identifier is unavailable, callers should use
    an exact audio hash as group_id and report that this only catches byte-
    identical files, not excerpts or near-duplicates.
    """
    if len(ratios) != 3 or any(value <= 0 for value in ratios):
        raise ValueError("ratios must contain three positive values")
    total_ratio = sum(ratios)
    normalized_ratios = tuple(value / total_ratio for value in ratios)
    groups: dict[str, list[dict[str, object]]] = defaultdict(list)
    labels: set[int] = set()
    for index, source in enumerate(records):
        record = dict(source)
        label = int(record["label"])
        labels.add(label)
        group = _record_group(record, index)
        record["group_id"] = group
        groups[group].append(record)
    if len(groups) < 3:
        raise ValueError("At least three independent groups are required for three splits")
    ordered_labels = sorted(labels)
    label_index = {label: index for index, label in enumerate(ordered_labels)}
    group_histograms: dict[str, list[int]] = {}
    for group, members in groups.items():
        counts = [0] * len(ordered_labels)
        for member in members:
            counts[label_index[int(member["label"])]] += 1
        group_histograms[group] = counts

    class_totals = [sum(histogram[i] for histogram in group_histograms.values()) for i in range(len(ordered_labels))]
    targets = [[ratio * total for total in class_totals] for ratio in normalized_ratios]
    rng = random.Random(seed)
    group_order = list(groups)
    rng.shuffle(group_order)
    group_order.sort(key=lambda group: len(groups[group]), reverse=True)

    assigned: list[list[str]] = [[], [], []]
    current = [[0] * len(ordered_labels) for _ in range(3)]
    denominators = [max(1.0, target) ** 2 for split_target in targets for target in split_target]
    for group in group_order:
        histogram = group_histograms[group]
        scores: list[float] = []
        for split_index in range(3):
            score = 0.0
            for other_split in range(3):
                for class_index in range(len(ordered_labels)):
                    count = current[other_split][class_index]
                    if other_split == split_index:
                        count += histogram[class_index]
                    target = targets[other_split][class_index]
                    score += ((count - target) ** 2) / max(target * target, 1.0)
            scores.append(score)
        best_score = min(scores)
        candidates = [index for index, score in enumerate(scores) if abs(score - best_score) < 1e-12]
        chosen = rng.choice(candidates)
        assigned[chosen].append(group)
        current[chosen] = [a + b for a, b in zip(current[chosen], histogram)]

    # Avoid an empty split when the number of groups is just three or the
    # greedy class objective happened to place all small groups together.
    for empty_index in [index for index, group_list in enumerate(assigned) if not group_list]:
        donors = [index for index, group_list in enumerate(assigned) if len(group_list) > 1]
        if not donors:
            raise ValueError("Unable to populate each split with independent groups")
        donor = max(donors, key=lambda index: len(assigned[index]))
        moved = assigned[donor].pop()
        assigned[empty_index].append(moved)

    result = {
        split_name: [row for group in assigned[index] for row in groups[group]]
        for index, split_name in enumerate(SPLIT_NAMES)
    }
    validate_no_group_overlap(result)
    return result


def validate_no_group_overlap(splits: Mapping[str, Iterable[Mapping[str, object]]]) -> None:
    """Raise if group IDs overlap across any supplied split manifests."""
    seen: dict[str, str] = {}
    for split_name, records in splits.items():
        for record in records:
            group = str(record.get("group_id") or record.get("audio_sha256") or record.get("sample_id"))
            previous = seen.setdefault(group, split_name)
            if previous != split_name:
                raise ValueError(f"Group {group!r} occurs in both {previous!r} and {split_name!r}")


def write_jsonl(records: Iterable[Mapping[str, object]], path: str | Path) -> None:
    """Write records as UTF-8 JSON Lines, creating parent directories."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="\n") as output:
        for record in records:
            output.write(json.dumps(dict(record), ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> list[dict[str, object]]:
    """Read a JSON Lines manifest."""
    with Path(path).open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]
