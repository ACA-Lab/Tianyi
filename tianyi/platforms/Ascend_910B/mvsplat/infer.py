"""Render MVSplat views with a 910B encoder and the PyTorch tile rasterizer."""

import torch
from src.model.encoder.encoder_costvolume import EncoderCostVolume

from tianyi.models.mvsplat import infer
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.splat_views import (
    load_checkpoint,
    load_config,
    render_views,
)


@torch.no_grad()
def render(dataset, output, index=infer.AUTHOR_INDEX):
    use_fp32()
    config, data = load_config(
        infer.SOURCE,
        dataset,
        index,
        "dtu",
        "dataset.test_times_per_scene=1",
        "test.compute_scores=false",
        "test.save_image=true",
    )
    torch.manual_seed(config.seed)
    state = load_checkpoint(infer)["state_dict"]
    encoder = EncoderCostVolume(config.model.encoder)
    encoder.load_state_dict({k.removeprefix("encoder."): v for k, v in state.items()})
    return render_views(config, data, encoder, 0, output)


if __name__ == "__main__":
    infer.main(render)
