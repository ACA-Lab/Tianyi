"""Sample a Hotshot-XL clip and encode its eight RGB frames."""

import json
from pathlib import Path

import torch
from diffusers import EulerAncestralDiscreteScheduler
from hotshot_xl.pipelines.hotshot_xl_pipeline import HotshotXLPipeline
from huggingface_hub import snapshot_download

from tianyi.models.video_diffusion import read_requests, write_rounded_video


def generate(config_path, *, device="cuda"):
    requests = read_requests(__doc__)
    config = json.loads(config_path.read_text())
    torch.set_num_threads(8)
    weights = snapshot_download(**config["checkpoint"])
    pipe = HotshotXLPipeline.from_pretrained(
        weights, torch_dtype=torch.float16, use_safetensors=True, local_files_only=True
    )
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    pipe.to(device)
    pipe.enable_vae_slicing()

    sampling = dict(config["sampling"])
    sampling["original_size"] = tuple(sampling["original_size"])
    sampling["target_size"] = tuple(sampling["target_size"])
    for row in requests:
        pipe.vae.to(dtype=torch.float16)
        generator = torch.Generator("cpu").manual_seed(row["seed"])
        with torch.inference_mode():
            video = pipe(row["prompt"], generator=generator, **sampling).videos[0]
        frames = video.detach().float().cpu().permute(1, 2, 3, 0).numpy()
        output = Path(row["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        write_rounded_video(frames, output, config["fps"])
