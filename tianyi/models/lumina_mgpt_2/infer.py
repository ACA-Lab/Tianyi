"""Generate images with Lumina-mGPT-2.0's BF16 speculative Jacobi sampler."""

import os
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download, snapshot_download
from inference_solver import FlexARInferenceSolver
from jacobi_utils_static import renew_pipeline_sampler
from xllmx.util.misc import random_seed

from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    checkpoint = snapshot_download(**config["checkpoint"])
    decoder = hf_hub_download(**config["decoder"])
    os.environ["LUMINA_TOKENIZER"] = checkpoint
    os.environ["LUMINA_MOVQ_CHECKPOINT"] = decoder

    device_map = {
        "model.embed_tokens": 0,
        "model.norm": 0,
        "model.vqmodel": 0,
        "lm_head": 0,
    }
    device_map.update({f"model.layers.{layer}": layer // 16 for layer in range(32)})
    solver = FlexARInferenceSolver(
        model_path=checkpoint,
        precision="bf16",
        quant=False,
        sjd=True,
        device_map=device_map,
    )
    return renew_pipeline_sampler(
        solver,
        guidance_scale=config["sampling"]["guidance_scale"],
        image_top_k=config["sampling"]["image_top_k"],
        **config["jacobi"],
    )


@torch.no_grad()
def generate_image(
    solver, prompt, *, seed, width, height, guidance_scale, image_top_k, **sampling
):
    random_seed(seed)
    question = f"Generate an image of {width}x{height} according to the following prompt:\n{prompt}"
    logits = solver.create_logits_processor(cfg=guidance_scale, image_top_k=image_top_k)
    _, images = solver.generate(
        images=[], qas=[[question, None]], logits_processor=logits, **sampling
    )
    return images[0].convert("RGB")


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        __doc__,
        generate=generate_image,
    )
