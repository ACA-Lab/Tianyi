"""Edit an RGB image with DeepGen's published Diffusers checkpoint and SDPA."""

from pathlib import Path

import torch
from deepgen_pipeline import DeepGenPipeline
from huggingface_hub import snapshot_download
from PIL import Image

from tianyi.models.image_to_image import run_cli


def load_pipeline(config, *, device="cuda"):
    weights = snapshot_download(
        config["repo_id"],
        revision=config["revision"],
        allow_patterns=[
            "connector/*",
            "model_index.json",
            "prompt_template.json",
            "scheduler/*",
            "tokenizer/*",
            "transformer/*",
            "vae/*",
            "vlm/*",
        ],
    )
    pipe = DeepGenPipeline.from_pretrained(
        weights,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
        attn_implementation="sdpa",
    )
    pipe.to(device)
    return pipe


@torch.inference_mode()
def edit(pipe, request, sampling):
    with Image.open(request["image"]) as source:
        image = source.convert("RGB")
    result = pipe(
        prompt=request["prompt"], image=image, seed=request["seed"], **sampling
    )
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    result.images[0].save(output)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
