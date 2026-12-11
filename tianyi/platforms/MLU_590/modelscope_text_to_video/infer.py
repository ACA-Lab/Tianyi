"""Generate ModelScope Text-to-Video 1.7B clips on MLU590."""

import json
from pathlib import Path

import torch

from tianyi.models.video_diffusion import read_requests, write_video
from tianyi.platforms.MLU_590.modelscope_text_to_video.initial_noise import (
    initial_noise,
)
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/modelscope_text_to_video/config.json"
)


def main():
    requests = read_requests(__doc__)
    config = json.loads(CONFIG.read_text())
    set_precision()

    from tianyi.models.modelscope_t2v import load_pipeline

    device = "mlu:0"
    pipe = load_pipeline(config).to(device)
    pipe.enable_model_cpu_offload(device=device)
    with torch.inference_mode():
        for request in requests:
            generator = torch.Generator(device=device).manual_seed(request["seed"])
            latents = initial_noise(generator.initial_seed(), device)
            generator.set_offset(12)
            frames = pipe(
                prompt=request["prompt"],
                generator=generator,
                latents=latents,
                **config["sampling"],
            ).frames[0]
            output = Path(request["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            write_video(frames, output, config["fps"])


if __name__ == "__main__":
    main()
