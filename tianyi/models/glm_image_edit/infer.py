"""Edit an image with the GLM-Image vision-language pipeline."""

from pathlib import Path

import torch
from diffusers.pipelines.glm_image import GlmImagePipeline
from huggingface_hub import snapshot_download
from PIL import Image

from tianyi.models.image_to_image import run_cli


def align_source_grid(pipe):
    # The vision processor rounds source dimensions while the VAE rounds down.
    prior = pipe.generate_prior_tokens
    preprocess = pipe.image_processor.preprocess
    stride = pipe.vae_scale_factor * pipe.transformer.config.patch_size
    source_size = None

    def generate(**kwargs):
        nonlocal source_size
        result = prior(**kwargs)
        _, _, (grid,) = result
        ((_, rows, cols),) = grid.tolist()
        source_size = (rows * stride, cols * stride)
        return result

    def encode_source(image, *, height, width):
        height, width = source_size
        return preprocess(image, height=height, width=width)

    pipe.generate_prior_tokens = generate
    pipe.image_processor.preprocess = encode_source


def load_pipeline(config, *, device="cuda"):
    checkpoint = snapshot_download(**config["checkpoint"])
    pipe = GlmImagePipeline.from_pretrained(
        checkpoint,
        torch_dtype=torch.bfloat16,
        device_map=device,
        local_files_only=True,
    )
    align_source_grid(pipe)
    return pipe


@torch.inference_mode()
def edit(pipe, request, sampling, *, device="cuda:0"):
    with Image.open(request["image"]) as source:
        reference = source.convert("RGB")
    generator = torch.Generator(device).manual_seed(request["seed"])
    image = pipe(
        prompt=request["prompt"],
        image=[reference],
        generator=generator,
        **sampling,
    ).images[0]
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
