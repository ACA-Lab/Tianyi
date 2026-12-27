"""Edit one RGB reference with FLUX.2 dev on Ascend 910B."""

import json
from pathlib import Path
from unittest.mock import patch

import torch
from diffusers.pipelines.flux2 import pipeline_flux2
from PIL import Image

from tianyi.models.flux2_dev.infer import load_pipeline
from tianyi.models.image_to_image import read_requests
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.flux2_dev_pipeline import Pipeline, stage
from tianyi.platforms.Ascend_910B.noise import normal_block


def draw(shape, *, generator, device, dtype, **kwargs):
    noise = normal_block(generator.initial_seed(), shape, 0)
    return torch.from_numpy(noise).to(dtype=dtype, device=device)


@torch.inference_mode()
def main():
    requests = read_requests(__doc__)
    path = Path(__file__).resolve().parents[3] / "models/flux2_dev/config.json"
    config = json.loads(path.read_text())
    use_fp32()
    torch.set_num_threads(8)
    pipe = load_pipeline(config, pipeline=Pipeline, offload=False)
    embeddings = stage(pipe, [row["prompt"] for row in requests])
    device = pipe._execution_device
    with patch.object(pipeline_flux2, "randn_tensor", draw):
        for row, embedding in zip(requests, embeddings, strict=True):
            with Image.open(row["image"]) as source:
                image = source.convert("RGB")
            result = pipe(
                prompt_embeds=embedding.to(device),
                image=image,
                generator=torch.Generator(device).manual_seed(row["seed"]),
                **config["sampling"],
            )
            output = Path(row["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            result.images[0].save(output)


if __name__ == "__main__":
    main()
