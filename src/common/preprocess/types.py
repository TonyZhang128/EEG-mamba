"""Shared records for the multi-dataset preprocessing pipeline for the multi-dataset benchmark."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class SegmentData:
    """One continuous signal segment at its native sampling rate.

    data: (n_channels, n_samples) float32 in microvolts.
    """

    segment_id: str
    data: np.ndarray
    sfreq: float
    channel_names: tuple[str, ...]
    meta: dict = field(default_factory=dict)
    clipped: np.ndarray | None = None  # (n_channels, n_samples) bool at native rate

    @property
    def n_channels(self) -> int:
        return int(self.data.shape[0])

    @property
    def n_samples(self) -> int:
        return int(self.data.shape[1])


@dataclass(frozen=True)
class RecordingInfo:
    recording_id: str
    unit_id: str
    path: Path
    session: str | None = None
    meta: dict = field(default_factory=dict)


@dataclass(frozen=True)
class UnitInfo:
    unit_id: str
    labels: dict
    n_recordings: int


@dataclass
class Inventory:
    dataset: str
    units: list[UnitInfo]
    recordings: list[RecordingInfo]
    exclusions: list[dict] = field(default_factory=list)
    audit: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Window:
    recording_id: str
    segment_id: str
    subject_id: str
    start: int  # half-open sample index at the target sampling rate
    end: int
    label: int
    label_name: str

    @property
    def window_id(self) -> str:
        return f"{self.recording_id}:{self.segment_id}:{self.start}:{self.end}"

    def as_row(self) -> dict:
        return {
            "window_id": self.window_id,
            "recording_id": self.recording_id,
            "segment_id": self.segment_id,
            "subject_id": self.subject_id,
            "start": self.start,
            "end": self.end,
            "label": self.label,
            "label_name": self.label_name,
        }
