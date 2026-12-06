"""Edit an image with Klein Base 4B Spritesheet LoRA on MetaX C500."""

from functools import partial
from pathlib import Path
from types import SimpleNamespace

import torch
from diffusers import AutoencoderKLFlux2, Flux2KleinPipeline

from tianyi.models.klein_spritesheet_lora import infer


def use_cpu_image_encoder(pipe, vae):
    # Keep the pipeline's resize, normalization, latent packing and image IDs.
    encoder = SimpleNamespace(
        vae=vae,
        _patchify_latents=Flux2KleinPipeline._patchify_latents,
        _prepare_image_ids=Flux2KleinPipeline._prepare_image_ids,
        _pack_latents=Flux2KleinPipeline._pack_latents,
    )
    encoder._encode_vae_image = partial(Flux2KleinPipeline._encode_vae_image, encoder)

    def prepare_image_latents(images, batch_size, generator, device, dtype):
        latents, ids = Flux2KleinPipeline.prepare_image_latents(
            encoder, images, batch_size, generator, torch.device("cpu"), dtype
        )
        return latents.to(device), ids.to(device)

    pipe.prepare_image_latents = prepare_image_latents


def load_pipeline(config):
    torch.set_num_threads(4)
    pipe, prefix = infer.load_prefixed_lora(config)
    vae = AutoencoderKLFlux2.from_pretrained(
        config["repo_id"],
        revision=config["revision"],
        subfolder="vae",
        torch_dtype=torch.bfloat16,
    ).eval()
    use_cpu_image_encoder(pipe, vae)
    return pipe, prefix


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    infer.run_cli(
        load_pipeline,
        infer.edit,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
