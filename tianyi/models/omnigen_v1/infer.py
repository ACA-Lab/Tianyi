"""Use OmniGen's native image-reference token for instruction-guided editing."""

from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from OmniGen import OmniGenPipeline

from tianyi.models.image_to_image import run_cli


def load_pipeline(config, *, device="cuda"):
    path = snapshot_download(
        config["repo_id"],
        revision=config["revision"],
        allow_patterns=config["allow_patterns"],
    )
    pipe = OmniGenPipeline.from_pretrained(path)
    pipe.model.to(torch.bfloat16)
    pipe.to(device)
    return pipe


def edit(pipe, request, sampling):
    image = pipe(
        prompt=request["prompt"] + " <img><|image_1|></img>",
        input_images=[str(request["image"])],
        seed=request["seed"],
        dtype=torch.bfloat16,
        **sampling,
    )[0]
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
