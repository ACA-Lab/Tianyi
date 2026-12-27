"""Edit one reference image with the FLUX.2 Multi-Angles LoRA."""

import json
from pathlib import Path

import torch

from tianyi.models.flux2_multi_angles_v2.infer import edit, load_pipeline
from tianyi.models.image_to_image import read_requests
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.flux2_dev_pipeline import Pipeline, stage


@torch.inference_mode()
def main():
    requests = read_requests(__doc__)
    path = (
        Path(__file__).resolve().parents[3] / "models/flux2_multi_angles_v2/config.json"
    )
    config = json.loads(path.read_text())
    use_fp32()
    pipe = load_pipeline(config, pipeline=Pipeline, offload=False)
    embeddings = stage(pipe, [row["prompt"] for row in requests])
    with cpu_generator():
        for row, embedding in zip(requests, embeddings, strict=True):
            sampling = {
                **config["sampling"],
                "prompt_embeds": embedding.to(pipe._execution_device),
            }
            edit(pipe, {**row, "prompt": None}, sampling)


if __name__ == "__main__":
    main()
