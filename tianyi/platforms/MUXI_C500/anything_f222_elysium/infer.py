"""Generate illustrations with Anything F222 Elysium on MetaX C500."""

from functools import partial
from pathlib import Path

import torch
from diffusers import EulerDiscreteScheduler

from tianyi.models.stable_diffusion import load_sd15_single_file
from tianyi.models.text_to_image import generate_image, run_cli


@torch.inference_mode()
def generate(pipe, prompt, *, negative_prompt, clip_skip, **sampling):
    # Diffusers applies CLIP skip only to positive prompts. WebUI uses it for both.
    negative, _ = pipe.encode_prompt(
        negative_prompt,
        device=pipe.device,
        num_images_per_prompt=1,
        do_classifier_free_guidance=False,
        clip_skip=clip_skip,
    )
    return generate_image(
        pipe,
        prompt,
        negative_prompt_embeds=negative,
        clip_skip=clip_skip,
        **sampling,
    )


if __name__ == "__main__":
    run_cli(
        partial(load_sd15_single_file, scheduler_class=EulerDiscreteScheduler),
        Path(__file__).with_name("config.json"),
        __doc__,
        generate=generate,
        allow_negative_prompt=True,
    )
