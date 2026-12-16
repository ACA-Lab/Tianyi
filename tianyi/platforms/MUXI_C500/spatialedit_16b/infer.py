"""Edit an image with SpatialEdit-16B on a single MetaX C500."""

import json
from pathlib import Path

import torch

from tianyi.models.image_to_image import read_requests
from tianyi.models.spatialedit_16b import infer


def cached_prompt(*, prompt_embeds, prompt_embeds_mask, device, **kwargs):
    return prompt_embeds.to(device), prompt_embeds_mask.to(device)


def main():
    requests = read_requests(__doc__)
    config = json.loads(Path(infer.__file__).with_name("config.json").read_text())
    pipeline, denormalize = infer.load(config)
    device = torch.device("cuda:0")
    vae = pipeline.vae.to(device)
    # Wan stores its normalization tensors outside the module buffers.
    vae.scale = [vae.mean.to(device), 1.0 / vae.std.to(device)]
    pipeline.encode_prompt = cached_prompt

    for request in requests:
        # Qwen and the full DiT take turns using the same card.
        pipeline.text_encoder.to(device)
        inputs = infer.encode(pipeline, request, device, config["base_size"])
        pipeline.text_encoder.to("cpu")
        torch.cuda.empty_cache()

        pipeline.transformer.to(device)
        infer.edit(pipeline, device, request, inputs, config["sampling"], denormalize)
        pipeline.transformer.to("cpu")
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
