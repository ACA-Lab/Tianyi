"""Generate LVD videos from prompts and GLIGEN layouts on MLU590."""

import sys

from diffusers.models.transformers import transformer_2d
from diffusers.pipelines.deprecated.text_to_video_synthesis import pipeline_output

from tianyi.models.llm_grounded_video_diffusion import infer
from tianyi.platforms.MLU_590.a100_noise import draw_fp16_latents
from tianyi.platforms.MLU_590.precision import set_precision


def load_pipeline():
    set_precision()
    # The checkpoint imports both modules by their old Diffusers paths.
    sys.modules["diffusers.models.transformer_2d"] = transformer_2d
    sys.modules["diffusers.pipelines.text_to_video_synthesis"] = pipeline_output
    pipe = infer.load_pipeline(device="mlu:0")
    sys.modules[type(pipe).__module__].randn_tensor = draw_fp16_latents
    return pipe


if __name__ == "__main__":
    infer.main(load_pipeline)
