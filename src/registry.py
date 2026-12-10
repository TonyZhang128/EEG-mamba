"""Dataset adapter registry.

Composition root only: imports the per-task adapters and maps dataset ids to
them. Shared preprocessing code lives under src.common; task code under
src.tasks.
"""

from __future__ import annotations

from src.tasks.clinical_binary.loaders import cucovid, nmt
from src.tasks.motor_imagery.loaders import bci
from src.tasks.seizure.loaders import chbmit
from src.tasks.sleep.loaders import hmc

ADAPTERS = {
    "chbmit": chbmit,
    "hmc": hmc,
    "cucovid": cucovid,
    "bci2a": bci,
    "bci2b": bci,
    "nmt": nmt,
}


def get_adapter(name: str):
    try:
        return ADAPTERS[name]
    except KeyError as exc:
        raise KeyError(f"unknown dataset {name!r}; available: {sorted(ADAPTERS)}") from exc
