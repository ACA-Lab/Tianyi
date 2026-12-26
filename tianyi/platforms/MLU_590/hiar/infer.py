"""Generate HiAR videos with the timestep-first sampler on MLU590."""

import argparse
import json
import math
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory

import imageio
import torch
import torch_mlu  # noqa: F401
from huggingface_hub import hf_hub_download, snapshot_download
from omegaconf import OmegaConf
from pipeline import CausalInferencePipeline
from utils.memory import DynamicSwapInstaller
from utils.misc import set_seed

from tianyi.models.hiar import infer as hiar
from tianyi.models.video_diffusion import parse_video_requests
from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.precision import set_precision

SOURCE = Path("/opt/tianyi/hiar")
DEVICE = torch.device("mlu:0")


def load_pipeline(recipe):
    sampling = recipe["sampling"]
    if sampling["author_args"] != ["--inference_method", "timestep_first"]:
        raise ValueError("HiAR on MLU590 requires timestep-first sampling")
    config = OmegaConf.merge(
        OmegaConf.load(SOURCE / "configs/default_config.yaml"),
        OmegaConf.load(SOURCE / sampling["author_config"]),
    )
    wan = snapshot_download(**recipe["wan"])
    with TemporaryDirectory() as work, chdir(work):
        Path("wan_models").mkdir()
        Path("wan_models/Wan2.1-T2V-1.3B").symlink_to(wan, target_is_directory=True)
        pipeline = CausalInferencePipeline(config, device=DEVICE)

    checkpoint = hf_hub_download(**recipe["checkpoint"])
    ema = torch.load(checkpoint, map_location="cpu", weights_only=True)["generator_ema"]
    weights = {
        name.replace("_fsdp_wrapped_module.", "")
        .replace("_checkpoint_wrapped_module.", "")
        .replace("_orig_mod.", ""): tensor
        for name, tensor in ema.items()
    }
    pipeline.generator.load_state_dict(weights, strict=True)
    del ema, weights
    pipeline.to(dtype=torch.bfloat16)
    DynamicSwapInstaller.install_model(pipeline.text_encoder, device=DEVICE)
    pipeline.generator.to(DEVICE)
    pipeline.vae.to(DEVICE)
    return pipeline


@torch.inference_mode()
def generate(pipeline, request, latent_frames):
    seed = request["seed"]
    set_seed(seed)
    offset = 0

    # Initial noise and the block updates share one Philox stream.
    def draw(shape):
        nonlocal offset
        values, offset = normal_noise(seed, math.prod(shape), offset)
        values += 0.0  # CUDA adds the zero mean before casting to BF16.
        return torch.from_numpy(values).reshape(shape).bfloat16().to(DEVICE)

    video, _ = pipeline.inference_hybrid(
        noise=draw((1, latent_frames, 16, 60, 104)),
        text_prompts=[request["prompt"]],
        return_latents=True,
        low_memory=True,
        frame_first_steps=0,
        randn_like=lambda tensor: draw(tensor.shape),
    )
    pixels = video[0].permute(0, 2, 3, 1).cpu()
    frames = (255.0 * pixels).clamp(0, 255).to(torch.uint8).numpy()
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(output, frames, fps=16, quality=8)
    pipeline.vae.model.clear_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    _, requests = parse_video_requests(parser)
    torch.mlu.set_device(0)
    set_precision()
    recipe = json.loads(Path(hiar.__file__).with_name("config.json").read_text())
    pipeline = load_pipeline(recipe)
    for request in requests:
        generate(pipeline, request, recipe["sampling"]["latent_frames"])
        torch.mlu.empty_cache()


if __name__ == "__main__":
    main()
