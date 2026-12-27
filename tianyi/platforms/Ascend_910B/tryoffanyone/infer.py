"""Extract garments with TryOffAnyone on Ascend 910B."""

from itertools import count
from unittest.mock import patch

import torch
import torch_npu  # noqa: F401
from diffusers.models.autoencoders import vae
from diffusers.schedulers import scheduling_ddim
from src.model import pipeline

from tianyi.models.tryoffanyone import infer
from tianyi.platforms.Ascend_910B.noise import normal_block


def noise(seed):
    offsets = count()

    def draw(shape, *, generator, device, dtype):
        values = normal_block(seed, shape, next(offsets))
        return torch.from_numpy(values).to(device=device, dtype=dtype)

    return draw


def main():
    requests = infer.read_requests()
    torch.npu.set_device(0)
    components = infer.load_models(segmenter_device=-1)
    segmenter = components[1]
    segmenter.device = torch.device("npu:0")
    segmenter.model.to(segmenter.device)

    # The VAE draws the masked and original images from one stream across requests.
    with patch.object(vae, "randn_tensor", noise(375074265699367)):
        for request in requests:
            seed = request["seed"]
            draw = noise(seed)
            with (
                patch.object(pipeline, "randn_tensor", draw),
                patch.object(scheduling_ddim, "randn_tensor", draw),
            ):
                infer.edit(components, request, torch.Generator().manual_seed(seed))


if __name__ == "__main__":
    main()
