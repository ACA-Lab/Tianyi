"""Relight a composite image with LBM on Ascend 910B."""

from pathlib import Path
from unittest.mock import patch

from diffusers.models.autoencoders import vae

from tianyi.models.image_to_image import run_cli
from tianyi.models.lbm_relighting.infer import load_pipeline, relight
from tianyi.platforms.Ascend_910B.ddpm_noise import Philox
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.sdxl import use_exact_geglu


def load(config):
    model = load_pipeline(config, device="npu:0")
    use_exact_geglu(model)
    return model


def edit(model, request, sampling):
    noise = Philox(request["seed"], 1)
    with patch.object(vae, "randn_tensor", noise.draw):
        relight(model, request, sampling)


if __name__ == "__main__":
    use_fp32()
    config = Path(__file__).resolve().parents[3] / "models/lbm_relighting/config.json"
    run_cli(load, edit, config, __doc__, prompt_required=False)
