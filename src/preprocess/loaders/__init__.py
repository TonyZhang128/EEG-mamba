"""Dataset adapters for EXP-035."""

from __future__ import annotations

from . import bci, chbmit, cucovid, hmc, nmt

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
