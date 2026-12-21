"""File-level decision for time-ordered segment scores."""


def decide(scores: list[float], threshold: float) -> tuple[str, int, int]:
    if not scores:
        raise ValueError("No segment scores")
    required = min(2, len(scores))
    longest = current = 0
    for score in scores:
        current = current + 1 if score >= threshold else 0
        longest = max(longest, current)
    return ("Drone" if longest >= required else "No Drone", longest, required)
