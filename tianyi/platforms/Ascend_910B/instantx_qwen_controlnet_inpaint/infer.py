from functools import partial

import torch
from diffusers import QwenImageControlNetInpaintPipeline

from tianyi.models.instantx_qwen_controlnet_inpaint.infer import edit
from tianyi.platforms.Ascend_910B.noise import normal_block
from tianyi.platforms.Ascend_910B.qwen_controlnet import main
from tianyi.platforms.Ascend_910B.qwen_edit import ConditioningReady, StagedConditioning


class Pipeline(StagedConditioning, QwenImageControlNetInpaintPipeline):
    def prepare_image_with_mask(self, *args, **kwargs):
        if self.encoding:
            raise ConditioningReady
        return super().prepare_image_with_mask(*args, **kwargs)

    def prepare_latents(
        self,
        batch_size,
        num_channels_latents,
        height,
        width,
        dtype,
        device,
        generator,
        latents=None,
    ):
        if latents is not None:
            return latents.to(device=device, dtype=dtype)
        height //= self.vae_scale_factor
        width //= self.vae_scale_factor
        shape = (batch_size, 1, num_channels_latents, height, width)
        noise = normal_block(generator.initial_seed(), shape, 0)
        latents = torch.from_numpy(noise).to(dtype).to(device)
        return self._pack_latents(
            latents, batch_size, num_channels_latents, height, width
        )


if __name__ == "__main__":
    main(
        "instantx_qwen_controlnet_inpaint",
        Pipeline,
        partial(edit, generator_device="cpu"),
    )
