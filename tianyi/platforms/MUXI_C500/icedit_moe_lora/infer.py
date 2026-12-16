"""Edit the right half of an ICEdit MoE diptych on MetaX C500."""

from pathlib import Path

import torch
import torch.nn.functional as F
from diffusers import FluxFillPipeline
from PIL import Image

from tianyi.models.image_to_image import run_cli

CONFIG = Path(__file__).resolve().parents[3] / "models/icedit_moe_lora/config.json"


def patch_encoder(encoder):
    first, last = encoder.conv_in, encoder.conv_out

    def project(image, weight, bias):
        columns = F.unfold(image, 3, padding=1).transpose(1, 2).contiguous()
        pixels = F.linear(columns, weight.flatten(1), bias)
        return pixels.transpose(1, 2).reshape(
            image.shape[0], weight.shape[0], *image.shape[-2:]
        )

    def encode_rgb(image):
        # Preserve the FP32 input projection before the BF16 residual blocks.
        tf32 = torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            with torch.autocast("cuda", enabled=False):
                features = project(
                    image.float(), first.weight.float(), first.bias.float()
                )
                return features.bfloat16().contiguous(memory_format=torch.channels_last)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = tf32

    def encode_latents(features):
        return project(features, last.weight, last.bias).contiguous()

    first.forward = encode_rgb
    last.forward = encode_latents


def load_pipeline(config):
    pipe = FluxFillPipeline.from_pretrained(
        config["repo_id"], revision=config["revision"], torch_dtype=torch.bfloat16
    )
    lora = config["lora"]
    pipe.load_lora_weights(
        lora["repo_id"], revision=lora["revision"], weight_name=lora["weight_name"]
    )
    patch_encoder(pipe.vae.encoder)
    pipe.enable_model_cpu_offload()
    return pipe


@torch.inference_mode()
def edit(pipe, request, sampling):
    with Image.open(request["image"]) as source:
        image = source.convert("RGB")
    width, height = image.size
    if width != 512:
        height = int(height * (512 / width)) // 8 * 8
        width = 512
        image = image.resize((width, height))

    canvas = Image.new("RGB", (width * 2, height))
    canvas.paste(image, (0, 0))
    canvas.paste(image, (width, 0))
    right_half = (width, 0, width * 2, height)
    mask = Image.new("L", canvas.size)
    mask.paste(255, right_half)
    prompt = (
        "A diptych with two side-by-side images of the same scene. On the right, "
        "the scene is exactly the same as on the left but " + request["prompt"]
    )
    result = pipe(
        prompt=prompt,
        image=canvas,
        mask_image=mask,
        height=height,
        width=width * 2,
        generator=torch.Generator("cpu").manual_seed(request["seed"]),
        **sampling,
    )
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    result.images[0].crop(right_half).save(output)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, CONFIG, __doc__)
