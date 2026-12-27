"""Render RealEstate10K views with pixelSplat on Ascend 910B."""

import torch
from src.model.encoder import EncoderEpipolar

from tianyi.models.pixelsplat import infer
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.splat_views import (
    load_checkpoint,
    load_config,
    render_views,
)


@torch.inference_mode()
def render(dataset, output, index=infer.AUTHOR_INDEX):
    use_fp32()
    config, data = load_config(infer.SOURCE, dataset, index, "re10k")
    torch.manual_seed(config.seed)
    encoder = EncoderEpipolar(config.model.encoder)
    checkpoint = load_checkpoint(infer)
    state = {
        key.removeprefix("encoder."): value
        for key, value in checkpoint["state_dict"].items()
        if key.startswith("encoder.")
    }
    encoder.load_state_dict(state)
    return render_views(config, data, encoder, checkpoint["global_step"], output)


if __name__ == "__main__":
    infer.main(render)
