"""Window grids and CHB-MIT overlap labelling."""

from __future__ import annotations

from collections.abc import Iterable


def grid_starts(n_samples: int, win_samples: int, step_samples: int) -> range:
    """Half-open starts of complete windows."""
    if win_samples <= 0 or step_samples <= 0:
        raise ValueError("window and step must be positive")
    last = n_samples - win_samples
    if last < 0:
        return range(0)
    return range(0, last + 1, step_samples)


def chb_label(
    start: int,
    end: int,
    seizures: Iterable[tuple[int, int]],
    *,
    win_samples: int,
    negative_gap_samples: int,
) -> tuple[int, str] | None:
    """Return (0/1, name) for a candidate, or None when uncertain.

    Positive: >= 50% of the window overlaps a seizure interval.
    Negative: no overlap and the nearest seizure is >= 60 s away.
    """
    seizures = list(seizures)
    if not seizures:
        return 0, "non-seizure"
    best_overlap = 0
    nearest_gap = None
    for s0, s1 in seizures:
        overlap = max(0, min(end, s1) - max(start, s0))
        best_overlap = max(best_overlap, overlap)
        if overlap == 0:
            gap = s0 - end if end <= s0 else start - s1
            gap = max(0, gap)
            nearest_gap = gap if nearest_gap is None else min(nearest_gap, gap)
    if best_overlap >= 0.5 * win_samples:
        return 1, "seizure"
    if best_overlap == 0 and nearest_gap is not None and nearest_gap >= negative_gap_samples:
        return 0, "non-seizure"
    return None
