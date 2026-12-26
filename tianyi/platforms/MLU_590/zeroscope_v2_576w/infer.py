"""Generate Zeroscope v2 576w clips on MLU590."""

import json
from pathlib import Path

import torch

from tianyi.models.video_diffusion import read_requests
from tianyi.platforms.MLU_590.precision import set_precision
from tianyi.platforms.MLU_590.zeroscope_v2_576w.initial_noise import initial_noise

CONFIG = Path(__file__).resolve().parents[3] / "models/zeroscope_v2_576w/config.json"


def main():
    requests = read_requests(__doc__)
    config = json.loads(CONFIG.read_text())
    set_precision()

    from tianyi.models.zeroscope_v2_576w.infer import load_zeroscope, write_frames

    device = "mlu:0"
    pipe = load_zeroscope(config).to(device)
    with torch.inference_mode():
        for request in requests:
            generator = torch.Generator(device=device).manual_seed(request["seed"])
            latents = initial_noise(generator.initial_seed(), device)
            generator.set_offset(4)
            frames = pipe(
                prompt=request["prompt"],
                generator=generator,
                latents=latents,
                **config["sampling"],
            ).frames[0]
            output = Path(request["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            write_frames(frames, output, config["fps"])


if __name__ == "__main__":
    main()
