"""Generate a video with the three-step MobileWan checkpoint."""

import json
from pathlib import Path

import sample
import torch
from diffusers import WanTransformer3DModel
from huggingface_hub import snapshot_download

from tianyi.models.modelscope_files import download_files
from tianyi.models.video_diffusion import read_requests

ROOT = Path(__file__).parent


@torch.no_grad()
def load_pipeline(device, prepare_weights=None):
    config = json.loads((ROOT.parent / "mobilewan/config.json").read_text())
    base = download_files(**config["base"])
    weights = snapshot_download(**config["checkpoint"])
    architecture = WanTransformer3DModel.load_config(base / "transformer")
    transformer = WanTransformer3DModel.from_config(architecture).to(
        dtype=torch.bfloat16
    )
    pipe = sample.WanPipeline.from_pretrained(
        base, transformer=transformer, torch_dtype=torch.bfloat16, local_files_only=True
    )
    transformer = pipe.transformer
    with torch.inference_mode():
        sample.surgery(transformer, list(range(sample.REHYAT_NUM_BLOCKS)))
        plan = sample.load_pruning_plan(sample.PRUNING_PLAN_PATH)
        sample.apply_pruning_plan(transformer, plan)
    if prepare_weights:
        prepare_weights(transformer)
    sample.load_transformer(transformer, weights)
    pipe.vae.encoder = torch.nn.Identity()
    sample.set_scheduler(pipe, "flow_euler")
    pipe.to(device)
    transformer.to(torch.bfloat16)
    return pipe


def main(device="cuda:0", load=load_pipeline, initial_noise=None):
    requests = read_requests(__doc__)
    torch.set_num_threads(8)
    config = json.loads((ROOT / "config.json").read_text())
    pipe = load(device)
    for request in requests:
        seed = request["seed"]
        generator = torch.Generator(device=device).manual_seed(seed)
        latents = initial_noise(seed, device) if initial_noise else None
        with torch.inference_mode():
            frames = pipe(
                [request["prompt"]],
                generator=generator,
                latents=latents,
                **config["sampling"],
            ).frames[0]
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        sample.write_video(output, frames, fps=config["fps"], high_quality=False)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
