"""Edit images with VINCIE-3B on Ascend 910B."""

from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from common.config import create_object, load_config
from diffusers.models.autoencoders import vae
from omegaconf import OmegaConf

from tianyi.models.image_to_image import run_cli
from tianyi.models.vincie_3b import infer
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.vincie_3b.sampling import noise_tensor


def load_pipeline(config):
    use_fp32()
    weights = infer.load_pipeline(config, encoder_files=("llm14b/*.py",))
    params = load_config(infer.SOURCE / "configs/generate.yaml")
    params.vae.checkpoint = str(weights / "vae.pth")
    params.dit.checkpoint = str(weights / "dit.pth")
    params.text.models[0].path = str(weights / "llm14b")
    model = create_object(params)
    model.configure_persistence()
    model.configure_models()
    return model


@torch.no_grad()
def edit(model, request, sampling):
    seed = request["seed"]
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    params = model.config.copy()
    OmegaConf.set_readonly(params, False)
    params.generation.positive_prompt.image_path = [
        str(Path(request["image"]).resolve())
    ]
    params.generation.positive_prompt.prompts = [request["prompt"]]
    params.generation.seed = seed
    params.generation.resolution = sampling["resolution"]
    params.diffusion.timesteps.sampling.steps = sampling["steps"]
    params.diffusion.cfg.scale = sampling["cfg"]
    with TemporaryDirectory(dir=output.parent) as work:
        params.generation.output.dir = str(Path(work).resolve())
        OmegaConf.set_readonly(params, True)
        model.config = params
        model.configure_diffusion()
        with patch.object(vae, "randn_tensor", partial(noise_tensor, seed)):
            model.inference_loop()
        (Path(work) / f"0_turn0_rep0_seed{seed}.png").replace(output)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(infer.__file__).with_name("config.json"), __doc__)
