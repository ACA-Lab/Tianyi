"""Generate with a Kandinsky 2.2 prior and Tencent's SD1.5 IP-Adapter."""

from pathlib import Path
from types import SimpleNamespace

import torch
from diffusers import (
    DDIMScheduler,
    KandinskyV22PriorPipeline,
    StableDiffusionPipeline,
)
from huggingface_hub import snapshot_download
from ip_adapter import IPAdapter

from tianyi.models.autoencoder import Float32Decoder
from tianyi.models.text_to_image import run_cli


def load_pipeline(config, *, configure=None):
    vae = Float32Decoder.from_pretrained(
        snapshot_download(**config["vae"]), local_files_only=True
    ).to(dtype=torch.float16)
    pipe = StableDiffusionPipeline.from_pretrained(
        snapshot_download(**config["base"]),
        torch_dtype=torch.float16,
        scheduler=DDIMScheduler(**config["scheduler"]),
        vae=vae,
        feature_extractor=None,
        safety_checker=None,
        local_files_only=True,
    )
    prior = KandinskyV22PriorPipeline.from_pretrained(
        snapshot_download(**config["prior"]),
        torch_dtype=torch.float16,
        local_files_only=True,
    ).to("cuda:0")
    checkpoint = Path(snapshot_download(**config["ip_adapter"]))
    adapter = IPAdapter(
        pipe,
        checkpoint / config["image_encoder"],
        str(checkpoint / config["weight"]),
        "cuda:0",
    )
    pipe.vae.float()
    pipe.vae.register_to_config(force_upcast=False)
    if configure is not None:
        configure(pipe)

    def generate(prompt, *, generator, **sampling):
        seed = generator.initial_seed()
        embeddings = prior([prompt], generator=torch.manual_seed(seed)).image_embeds
        images = adapter.generate(clip_image_embeds=embeddings, seed=seed, **sampling)
        return SimpleNamespace(images=images)

    return generate


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
