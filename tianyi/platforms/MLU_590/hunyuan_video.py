"""Verify the published native HunyuanVideo checkpoints before loading them."""

import os
from hashlib import file_digest


def enable_checkpoint_loading(checkpoints):
    for path, expected in checkpoints.items():
        with path.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        if digest != expected:
            raise ValueError(
                f"Unexpected HunyuanVideo checkpoint contents: {path.name}"
            )
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
