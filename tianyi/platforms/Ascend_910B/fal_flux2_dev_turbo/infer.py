"""Generate 768 × 768 images with the FLUX.2-dev Turbo LoRA."""

import json
from pathlib import Path

import torch

from tianyi.models.fal_flux2_dev_turbo.infer import load_pipeline
from tianyi.models.text_to_image import read_requests
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.flux2_dev_pipeline import Pipeline, stage


@torch.inference_mode()
def main():
    requests, _ = read_requests(__doc__)
    path = (
        Path(__file__).resolve().parents[3] / "models/fal_flux2_dev_turbo/config.json"
    )
    config = json.loads(path.read_text())
    use_fp32()
    pipe = load_pipeline(config, pipeline=Pipeline, offload=False)
    embeddings = stage(pipe, [row["prompt"] for row in requests])
    sampling = config["sampling"].copy()
    generator = torch.Generator(sampling.pop("generator_device"))
    with cpu_generator():
        for row, embedding in zip(requests, embeddings, strict=True):
            result = pipe(
                prompt_embeds=embedding.to(pipe._execution_device),
                generator=generator.manual_seed(row["seed"]),
                **sampling,
            )
            output = Path(row["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            result.images[0].save(output)


if __name__ == "__main__":
    main()
