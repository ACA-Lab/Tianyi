"""Generate an image with KREA's fixed Canny condition on MetaX C500."""

from functools import partial
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch
from diffusers import EulerAncestralDiscreteScheduler, StableDiffusionControlNetPipeline
from diffusers.pipelines.controlnet import pipeline_controlnet
from diffusers.schedulers import scheduling_euler_ancestral_discrete
from diffusers.utils.torch_utils import randn_tensor
from huggingface_hub import snapshot_download
from PIL import Image
from transformers import CLIPTextModel

from tianyi.models.krea_aesthetic_controlnet import infer
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MUXI_C500.pyramid_flow_sd3.noise import normal


def draw_noise(shape, *, generator, device, dtype):
    # Euler ancestral draws from the same stream as the initial latent.
    offset = generator.get_offset()
    noise = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
    values = normal(generator.initial_seed(), noise.numel(), start_offset=offset)
    values = (values + 0.0).astype(np.float16)
    return noise.copy_(torch.from_numpy(values).view_as(noise))


def load_pipeline(config):
    torch.set_num_threads(4)
    snapshot = Path(
        snapshot_download(
            **config["checkpoint"], allow_patterns=config["component_files"]
        )
    )
    with Image.open(snapshot / config["control_image"]) as source:
        # Extract edges at the released image size before the pipeline resizes them.
        edges = cv2.Canny(
            np.asarray(source.convert("RGB")), *config["canny_thresholds"]
        )
    condition = Image.fromarray(edges).convert("RGB")

    text_encoder = CLIPTextModel.from_pretrained(
        snapshot / "text_encoder",
        torch_dtype=torch.float16,
        attn_implementation="eager",
        local_files_only=True,
        use_safetensors=False,
    )
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        snapshot,
        text_encoder=text_encoder,
        torch_dtype=torch.float16,
        local_files_only=True,
        use_safetensors=False,
    ).to("cuda:0")
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    return partial(pipe, image=condition)


if __name__ == "__main__":
    with (
        patch.object(pipeline_controlnet, "randn_tensor", draw_noise),
        patch.object(scheduling_euler_ancestral_discrete, "randn_tensor", draw_noise),
    ):
        run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
