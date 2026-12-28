"""Load the native Lumina-Next transformer and run its Euler sampler."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import torch
import yaml
from huggingface_hub import snapshot_download
from lumina_next_t2i import utils
from lumina_next_t2i.utils.cli import inference
from torchvision.transforms.functional import to_pil_image


def download(config):
    return snapshot_download(
        repo_id=config["repo_id"],
        revision=config["revision"],
        allow_patterns=config["files"],
    )


def load_components(checkpoint, encoder, vae_path):
    from lumina_next_t2i.utils.cli import find_free_port, load_model

    with torch.serialization.safe_globals([argparse.Namespace]):
        return load_model(
            checkpoint,
            torch.bfloat16,
            find_free_port(),
            ckpt_lm=encoder,
            ckpt_vae=vae_path,
        )


def load_pipeline(config, *, configure=None, sample=inference, loader=load_components):
    checkpoint = download(config["checkpoint"])
    encoder = download(config["text_encoder"])
    vae_path = download(config["vae"])
    vae, transformer, text_encoder, tokenizer, args = loader(
        checkpoint, encoder, vae_path
    )
    for component in (vae, transformer, text_encoder):
        component.eval()
    if configure is not None:
        configure(vae, transformer)
    settings_path = Path(utils.__file__).parents[1] / "configs/infer/settings.yaml"
    settings = yaml.safe_load(settings_path.read_text())[0]
    settings["models"] = vars(args)
    settings["infer"]["scaling_watershed"] = settings["infer"]["scale_watershed"]

    def generate(
        *, prompt, generator, width, height, num_inference_steps, guidance_scale
    ):
        run = {
            **settings,
            "infer": {
                **settings["infer"],
                "resolution": f"{width}x{height}",
                "num_sampling_steps": num_inference_steps,
                "cfg_scale": guidance_scale,
                "seed": generator.initial_seed(),
            },
        }
        output = sample(
            prompt, torch.bfloat16, run, vae, transformer, text_encoder, tokenizer
        )
        if output is None:
            raise RuntimeError("Lumina-Next could not generate the requested image.")
        return SimpleNamespace(images=[to_pil_image(output.float()).convert("RGB")])

    return generate
