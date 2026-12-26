"""Render Shap-E turntable views from a reference image on MetaX C500."""

import torch

from tianyi.models.image_to_image import run_cli
from tianyi.models.shap_e_img2img.infer import CONFIG, reconstruct
from tianyi.models.shap_e_img2img.infer import load_pipeline as load_shap_e
from tianyi.platforms.MUXI_C500._philox import a100_fp16_normal4


def load_pipeline(config):
    pipe = load_shap_e(config)
    prepare = pipe.prepare_latents

    def prepare_latents(shape, dtype, device, generator, latents, scheduler):
        if latents is None:
            offset = generator.get_offset()
            # Preserve the generator advance while matching the A100 normal4 layout.
            torch.randn(shape, device=device, dtype=dtype, generator=generator)
            noise = a100_fp16_normal4(generator.initial_seed(), offset, shape)
            latents = torch.from_numpy(noise).to(device)
        return prepare(shape, dtype, device, generator, latents, scheduler)

    pipe.prepare_latents = prepare_latents
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, reconstruct, CONFIG, __doc__, prompt_required=False)
