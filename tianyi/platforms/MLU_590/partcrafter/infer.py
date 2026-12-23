"""Generate three PartCrafter meshes from a single front view on MLU590."""

import math

import torch

from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def reconstruct(images, output):
    prepare_runtime()
    from src.pipelines.pipeline_partcrafter import PartCrafterPipeline

    from tianyi.models.partcrafter.infer import reconstruct as reconstruct_parts

    class PartCrafterMLU(PartCrafterPipeline):
        def prepare_latents(
            self,
            batch_size,
            num_tokens,
            num_channels_latents,
            dtype,
            device,
            generator,
            latents=None,
        ):
            if latents is not None:
                return latents.to(device=device, dtype=dtype)
            shape = (batch_size, num_tokens, num_channels_latents)
            # PartCrafter draws all three parts in a single CUDA generator call.
            noise, _ = normal_noise(generator.initial_seed(), math.prod(shape))
            return torch.from_numpy(noise).reshape(shape).to(dtype=dtype, device=device)

    torch.set_num_threads(4)
    reconstruct_parts(images, output, device="mlu:0", pipeline=PartCrafterMLU)


if __name__ == "__main__":
    prepare_runtime()
    from tianyi.models.partcrafter.infer import main

    main(reconstruct)
