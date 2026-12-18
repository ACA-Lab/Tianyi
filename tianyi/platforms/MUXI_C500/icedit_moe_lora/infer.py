"""Edit the right half of an ICEdit MoE diptych on MetaX C500."""

from pathlib import Path

import torch
import torch.nn.functional as F
from diffusers import FluxFillPipeline

from tianyi.models.icedit_moe_lora import infer
from tianyi.models.kontext_dev.model import apply_lora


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
    apply_lora(pipe, config["lora"])
    patch_encoder(pipe.vae.encoder)
    pipe.enable_model_cpu_offload()
    return pipe


if __name__ == "__main__":
    infer.run_cli(
        load_pipeline,
        infer.edit,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
