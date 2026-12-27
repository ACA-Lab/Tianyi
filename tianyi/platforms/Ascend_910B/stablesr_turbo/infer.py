"""Restore a 512-pixel crop with StableSR Turbo on Ascend 910B."""

import json
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from ldm.util import instantiate_from_config
from omegaconf import OmegaConf
from PIL import Image
from torchvision.transforms import CenterCrop, Compose, Resize

from scripts.sr_val_ddpm_text_T_vqganfin_old import load_img, space_timesteps
from scripts.wavelet_color_fix import wavelet_reconstruction
from tianyi.models.image_to_image import read_requests
from tianyi.models.stablesr_turbo import infer
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.stablesr_turbo.noise import (
    posterior_state,
    sampler_noise,
)

DEVICE = "npu"


def load_model(spec, weights):
    model = instantiate_from_config(spec)
    checkpoint = torch.load(
        hf_hub_download(**weights), map_location="cpu", weights_only=False
    )
    # The CFW checkpoint also includes the training loss.
    missing, _ = model.load_state_dict(checkpoint["state_dict"], strict=False)
    if missing:
        raise ValueError(f"Missing StableSR parameters: {missing}")
    return model.eval().to(DEVICE)


def set_schedule(model, params, steps):
    model.register_schedule(
        timesteps=params.timesteps,
        linear_start=params.linear_start,
        linear_end=params.linear_end,
    )
    selected = sorted(space_timesteps(params.timesteps, [steps]))
    betas = []
    previous = 1.0
    for index in selected:
        alpha = model.alphas_cumprod[index]
        betas.append((1 - alpha / previous).cpu().numpy())
        previous = alpha
    model.register_schedule(given_betas=np.array(betas), timesteps=steps)
    model.num_timesteps = params.timesteps
    model.ori_timesteps = selected


def load_pipeline(config):
    options = config["author_args"]
    args = dict(zip(options[::2], options[1::2]))
    configs = infer.AUTHOR / "configs"
    cfw = OmegaConf.load(configs / "autoencoder/autoencoder_kl_64x64x4_resi.yaml")
    decoder = load_model(cfw.model, config["decoder"])
    decoder.decoder.fusion_w = float(args["--dec_w"])

    spec = OmegaConf.load(configs / "stableSRNew/v2-finetune_text_T_512.yaml").model
    model = load_model(spec, config["checkpoint"])
    model.cond_stage_model.device = DEVICE
    set_schedule(model, spec.params, int(args["--ddpm_steps"]))
    size = spec.params.image_size
    transform = Compose([Resize(size, antialias=True), CenterCrop(size)])
    return model.to(DEVICE), decoder, transform


@torch.no_grad()
def restore(model, decoder, transform, request):
    source = transform(load_img(request["image"])).clamp(-1, 1).to(DEVICE)
    steps = len(model.ori_timesteps)
    with torch.autocast(DEVICE, torch.float16), model.ema_scope():
        posterior, features = decoder.encode(source)
        torch.set_rng_state(posterior_state(request["seed"]))
        latent = model.get_first_stage_encoding(posterior)
        text = model.cond_stage_model([""])
        with sampler_noise(request["seed"]) as draw:
            samples, _ = model.sample(
                cond=text,
                struct_cond=latent,
                batch_size=1,
                timesteps=steps,
                time_replace=steps,
                x_T=draw(latent.shape, DEVICE),
                return_intermediates=True,
            )
        restored = decoder.decode(samples * 1.0 / model.scale_factor, features)
        restored = wavelet_reconstruction(restored, source)
        pixels = ((restored + 1) / 2).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((255 * pixels).astype(np.uint8)).save(output)


if __name__ == "__main__":
    requests = read_requests(__doc__, prompt_required=False)
    use_fp32()
    config = json.loads(Path(infer.__file__).with_name("config.json").read_text())
    pipeline = load_pipeline(config)
    for request in requests:
        restore(*pipeline, request)
