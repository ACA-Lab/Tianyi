"""Load the TensorFlow-compatible Inception weights used by PyTorch FID."""

from pathlib import Path

import torch
from pytorch_fid.inception import FID_WEIGHTS_URL, InceptionV3

INCEPTION_SHA256 = "6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2"


def load_inception(device):
    checkpoint = (
        Path(torch.hub.get_dir()) / "checkpoints" / FID_WEIGHTS_URL.rsplit("/", 1)[-1]
    )
    if not checkpoint.exists():
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(
            FID_WEIGHTS_URL, str(checkpoint), hash_prefix=INCEPTION_SHA256
        )
    return (
        InceptionV3(
            [InceptionV3.BLOCK_INDEX_BY_DIM[2048]],
            resize_input=True,
            normalize_input=True,
            use_fid_inception=True,
        )
        .to(device)
        .eval()
    )
