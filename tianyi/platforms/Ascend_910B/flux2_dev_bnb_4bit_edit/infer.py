"""Edit one RGB reference with FLUX.2 dev NF4 on Ascend 910B."""

import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from PIL import Image

from tianyi.models.image_to_image import read_requests
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.flux2_dev_pipeline import Pipeline, stage

from .nf4 import components

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/flux2_dev_bnb_4bit_edit/config.json"
)


def load_pipeline(config, prompts):
    path = Path(
        snapshot_download(
            config["repo_id"],
            revision=config["revision"],
            allow_patterns=[
                "model_index.json",
                "scheduler/*",
                "text_encoder/*",
                "tokenizer/*",
                "transformer/*",
                "vae/*",
            ],
        )
    )
    pipe = Pipeline.from_pretrained(
        path, torch_dtype=torch.bfloat16, **components(path)
    )
    return pipe, stage(pipe, prompts)


@torch.inference_mode()
def main():
    requests = read_requests(__doc__)
    config = json.loads(CONFIG.read_text())
    use_fp32()
    torch.set_num_threads(8)
    pipe, embeddings = load_pipeline(config, [row["prompt"] for row in requests])
    with cpu_generator():
        for row, embedding in zip(requests, embeddings, strict=True):
            with Image.open(row["image"]) as source:
                image = source.convert("RGB")
            result = pipe(
                prompt_embeds=embedding.to(pipe._execution_device),
                image=[image],
                generator=torch.Generator("cpu").manual_seed(row["seed"]),
                **config["sampling"],
            )
            output = Path(row["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            result.images[0].save(output)


if __name__ == "__main__":
    main()
