"""Detect verifiable ADC rail clipping in an original EDF recording.

MNE returns EDF samples in physical units after applying header calibration.
A sample is treated as clipped only when it sits on the header's digital
minimum or maximum rail, not merely when it is large.
"""

from __future__ import annotations

import numpy as np


def edf_rail_mask(raw, picks: list[int]) -> np.ndarray:
    """Return (len(picks), n_samples) bool; True means the ADC hit a rail."""
    extra = raw._raw_extras[0]
    required = ("cal", "offsets", "digital_max", "units")
    if not all(key in extra for key in required):
        return np.zeros((len(picks), raw.n_times), dtype=bool)
    cal = np.asarray(extra["cal"], dtype=np.float64)[picks]
    offsets = np.asarray(extra["offsets"], dtype=np.float64)[picks]
    digital_max = np.asarray(extra["digital_max"], dtype=np.float64)[picks]
    units = np.asarray(extra["units"], dtype=np.float64)[picks]
    if np.any(digital_max <= 0):
        return np.zeros((len(picks), raw.n_times), dtype=bool)
    digital_min = -digital_max - 1.0
    high = (digital_max * cal + offsets) * units
    low = (digital_min * cal + offsets) * units
    tolerance = 0.25 * cal * units
    data = raw.get_data(picks=picks)
    return (data >= high[:, None] - tolerance[:, None]) | (data <= low[:, None] + tolerance[:, None])
