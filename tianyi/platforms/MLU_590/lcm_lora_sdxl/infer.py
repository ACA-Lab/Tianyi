"""Edit RGB images with SDXL LCM-LoRA on MLU590."""

from unittest.mock import patch

import torch
from diffusers.models.autoencoders import vae
from diffusers.pipelines.stable_diffusion_xl import pipeline_stable_diffusion_xl_img2img
from diffusers.schedulers import scheduling_lcm

from tianyi.models.lcm_lora_sdxl.infer import main
from tianyi.platforms.MLU_590.a100_noise import draw_edit_noise
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    torch.mlu.set_device(0)
    with (
        patch.object(vae, "randn_tensor", draw_edit_noise),
        patch.object(
            pipeline_stable_diffusion_xl_img2img, "randn_tensor", draw_edit_noise
        ),
        patch.object(scheduling_lcm, "randn_tensor", draw_edit_noise),
    ):
        main(device="mlu:0")
