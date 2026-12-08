"""NMT is blocked by Gate G1 until recording-level labels are auditable."""

from __future__ import annotations


def inventory(cfg: dict):
    raise RuntimeError(f"NMT is blocked by {cfg.get('blocker', 'G1')}: {cfg.get('blocker_reason', '')}")


def check_recording(cfg: dict, rec):
    raise RuntimeError("NMT is blocked by G1")


def load_recording(cfg: dict, rec):
    raise RuntimeError("NMT is blocked by G1")


def build_windows(cfg: dict, rec, segments):
    raise RuntimeError("NMT is blocked by G1")
