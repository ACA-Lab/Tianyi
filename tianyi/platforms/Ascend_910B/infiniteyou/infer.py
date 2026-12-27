"""Run InfiniteYou with CPU face detection and BF16 diffusion."""

from unittest.mock import patch

import torch
from diffusers.models.embeddings import FluxPosEmbed

from tianyi.models.infiniteyou.infer import main
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.flux_controlnet import control_noise

if __name__ == "__main__":
    use_fp32()
    embed = FluxPosEmbed.forward

    def positions(self, ids):
        # The rotary frequencies use FP64.
        return tuple(x.to(ids.device) for x in embed(self, ids.cpu()))

    with (
        torch.inference_mode(),
        patch.object(FluxPosEmbed, "forward", positions),
        control_noise(),
    ):
        main()
