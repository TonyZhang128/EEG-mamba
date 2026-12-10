"""Construct Raw EEG and band-feature models with a shared logits interface."""

from braindecode.models import EEGConformer, EEGNet
from torch import nn

from src.common.models.eegmamba import EEGMambaClassifier
from src.common.models.fat import FAT
from src.tasks.emotion.models.deap_features import CDCN, DGCNN
from src.tasks.emotion.models.deap_raw import ACRNN, EEGLSTM, TSception

RAW_MODELS = {
    "eegnet": EEGNet,
    "tsception": TSception,
    "acrnn": ACRNN,
    "lstm": EEGLSTM,
    "eegconformer": EEGConformer,
    "eegmamba": EEGMambaClassifier,
}
FEATURE_MODELS = {"dgcnn": DGCNN, "cdcn": CDCN, "fat": FAT}


def build_baseline(
    name: str, kind: str, shape: tuple[int, int], sfreq: int, channels: list[str], params: dict
) -> nn.Module:
    n_chans, width = shape
    if kind == "raw" and name in RAW_MODELS:
        params = dict(params)
        if name == "tsception":
            params["channel_names"] = channels
        return RAW_MODELS[name](n_chans=n_chans, n_outputs=2, n_times=width, sfreq=sfreq, **params)
    if kind != "raw" and name in FEATURE_MODELS:
        return FEATURE_MODELS[name](n_chans=n_chans, n_outputs=2, n_features=width, **params)
    raise ValueError(f"Model {name!r} does not support input {kind!r}")
