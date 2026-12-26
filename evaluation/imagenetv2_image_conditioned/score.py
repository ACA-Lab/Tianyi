"""Score ImageNetV2 variations with the original Lambda image conditioner."""

import json
from pathlib import Path
from unittest.mock import patch

import clip
import numpy as np
import torch
from ldm.modules.encoders.modules import FrozenCLIPImageEmbedder

from evaluation.imagenetv2_image_variations.score import summarize
from tianyi.models.sd_image_conditioned.infer import (
    CONFIG,
    DEVICE,
    build_clip,
    image_tensor,
    read_checkpoint,
)


@torch.no_grad()
def score(output, *, device=DEVICE):
    config = json.loads(CONFIG.read_text())
    with patch.object(
        clip, "load", return_value=(build_clip(read_checkpoint(config)), None)
    ):
        encoder = FrozenCLIPImageEmbedder().to(device).eval()
    requests = [
        json.loads(line)
        for line in (output / "requests.jsonl").read_text().splitlines()
    ]
    reference, generated = (
        np.stack(
            [
                encoder.encode(image_tensor(row[key], device=device))
                .flatten()
                .cpu()
                .double()
                .numpy()
                for row in requests
            ]
        )
        for key in ("image", "output")
    )
    (output / "metrics.json").write_text(
        json.dumps(summarize(reference, generated, bootstrap_seed=1061), indent=2)
        + "\n"
    )


if __name__ == "__main__":
    score(Path("/outputs"))
