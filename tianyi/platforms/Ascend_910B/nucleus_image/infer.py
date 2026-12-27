"""Generate images with Nucleus-Image on Ascend 910B."""

import json
from pathlib import Path
from unittest.mock import patch

import torch
from diffusers import NucleusMoEImagePipeline, TextKVCacheConfig

from tianyi.models.nucleus_image.infer import load_checkpoint
from tianyi.models.text_to_image import read_requests
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import normal_block
from tianyi.platforms.Ascend_910B.nucleus_image.ops import npu_ops

DEVICE = "npu:0"
CONFIG = Path(__file__).resolve().parents[3] / "models/nucleus_image/config.json"


def encode(pipe, prompt):
    embeddings, mask = pipe.encode_prompt(
        prompt, device=DEVICE, max_sequence_length=pipe.default_max_sequence_length
    )
    # Diffusers requires both tensors to recognize a precomputed negative prompt.
    if mask is None:
        mask = torch.ones(embeddings.shape[:2], device=DEVICE, dtype=torch.bool)
    return embeddings, mask


def initial_latents(pipe, seed, sampling):
    height = sampling["height"] // pipe.vae_scale_factor
    width = sampling["width"] // pipe.vae_scale_factor
    channels = pipe.transformer.config.in_channels // 4
    shape = (1, 1, channels, height, width)
    noise = torch.from_numpy(normal_block(seed, shape, 0)).bfloat16()
    return pipe._pack_latents(
        noise, 1, channels, height, width, pipe.transformer.config.patch_size
    ).to(DEVICE)


@torch.inference_mode()
def main():
    requests, _ = read_requests(__doc__)
    use_fp32()
    torch.set_num_threads(4)
    config = json.loads(CONFIG.read_text())
    sampling = config["sampling"]
    sampling.pop("generator_device")
    pipe = load_checkpoint(config)
    pipe.text_encoder.to(DEVICE)
    negative, negative_mask = encode(pipe, "")
    prompts = [encode(pipe, request["prompt"]) for request in requests]
    pipe.text_encoder.cpu()
    torch.npu.empty_cache()
    pipe.transformer.to(DEVICE)
    pipe.vae.to(DEVICE)
    pipe.transformer.enable_cache(TextKVCacheConfig())

    with (
        npu_ops(pipe.transformer),
        patch.object(
            NucleusMoEImagePipeline,
            "_execution_device",
            property(lambda self: self.transformer.device),
        ),
    ):
        for request, (embeddings, mask) in zip(requests, prompts, strict=True):
            image = pipe(
                prompt_embeds=embeddings,
                prompt_embeds_mask=mask,
                negative_prompt_embeds=negative,
                negative_prompt_embeds_mask=negative_mask,
                latents=initial_latents(pipe, request["seed"], sampling),
                **sampling,
            ).images[0]
            output = Path(request["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            image.save(output)


if __name__ == "__main__":
    main()
