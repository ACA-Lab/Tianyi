"""Run SpatialEdit on one Ascend 910B."""

import json
from pathlib import Path
from unittest.mock import patch

import torch
from src.models.common.diffusion.pipelines import pipeline as spatial

from tianyi.models.image_to_image import read_requests
from tianyi.models.spatialedit_16b.infer import edit, encode, load, place_denoiser
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import normal_block


def latent_noise(shape, *, generator, device, dtype):
    values = normal_block(generator.initial_seed(), shape, 0)
    return torch.from_numpy(values).to(dtype=dtype).to(device)


def main():
    requests = read_requests(__doc__)
    path = Path(__file__).resolve().parents[3] / "models/spatialedit_16b/config.json"
    config = json.loads(path.read_text())
    use_fp32()
    device = torch.device("npu:0")
    pipeline, denormalize = load(config)
    pipeline.text_encoder.to(device)
    prepared = [encode(pipeline, row, device, config["base_size"]) for row in requests]
    pipeline.text_encoder.cpu()
    torch.npu.empty_cache()
    place_denoiser(pipeline, device, second_device=device)
    with patch.object(spatial, "randn_tensor", latent_noise):
        for request, inputs in zip(requests, prepared, strict=True):
            edit(pipeline, "cpu", request, inputs, config["sampling"], denormalize)


if __name__ == "__main__":
    main()
