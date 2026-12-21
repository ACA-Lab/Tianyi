"""Generate a four-frame Text2Video-Zero Anime clip on MetaX C500."""

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from diffusers import TextToVideoZeroPipeline
from diffusers.pipelines.text_to_video_synthesis import pipeline_text_to_video_zero
from diffusers.utils.torch_utils import randn_tensor

from tianyi.models.text2video_zero_anime import infer
from tianyi.models.video_diffusion import read_requests, write_video
from tianyi.platforms.MUXI_C500.pyramid_flow_sd3.noise import normal
from tianyi.platforms.MUXI_C500.text2video_zero_anime.clip import layer_norm
from tianyi.platforms.MUXI_C500.text2video_zero_anime.embedding import TimeEmbedding


def draw_noise(shape, *, generator, device, dtype):
    noise = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
    # The first frame consumes one Philox block before the three motion frames.
    values = normal(
        generator.initial_seed(),
        noise.numel(),
        start_offset=0 if shape[0] == 1 else 4,
        positive_zero=True,
    )
    return noise.copy_(torch.from_numpy(values.astype(np.float16)).view_as(noise))


def load_pipeline(config):
    pipe = TextToVideoZeroPipeline.from_pretrained(
        config["repo_id"],
        revision=config["revision"],
        torch_dtype=torch.float16,
        use_safetensors=False,
        safety_checker=None,
        feature_extractor=None,
    ).to("cuda:0")
    for layer in pipe.text_encoder.modules():
        if isinstance(layer, torch.nn.LayerNorm):
            layer.register_forward_hook(layer_norm)
    # Compute the sinusoidal basis and both learned projections together.
    pipe.unet.time_proj = torch.nn.Identity()
    pipe.unet.time_embedding = TimeEmbedding(pipe.unet.time_embedding)
    return pipe


if __name__ == "__main__":
    requests = read_requests(__doc__)
    config = json.loads(Path(infer.__file__).with_name("config.json").read_text())
    pipe = load_pipeline(config)
    with (
        torch.inference_mode(),
        patch.object(pipeline_text_to_video_zero, "randn_tensor", draw_noise),
    ):
        for row in requests:
            generator = torch.Generator("cuda:0").manual_seed(row["seed"])
            frames = pipe(
                prompt=row["prompt"], generator=generator, **config["sampling"]
            ).images
            pixels = (np.clip(frames, 0, 1) * 255).round().astype(np.uint8)
            path = Path(row["output"])
            path.parent.mkdir(parents=True, exist_ok=True)
            write_video(pixels, path, fps=config["fps"])
