"""Generate Tune-A-VideKO Disney clips on MetaX C500."""

import json
from inspect import signature
from pathlib import Path

import torch

from tianyi.models.tuneavideko_disney import infer
from tianyi.models.tuneavideo_video import load_pipeline
from tianyi.models.video_diffusion import read_requests, write_rounded_video
from tianyi.platforms.MUXI_C500.pyramid_flow_sd3.noise import normal


def match_initial_noise(pipe):
    prepare = pipe.prepare_latents
    parameters = signature(prepare)

    def prepare_latents(*args, **kwargs):
        generator = parameters.bind(*args, **kwargs).arguments["generator"]
        # Keep the device generator advance and match the A100 draw at sigma 1.
        latents = prepare(*args, **kwargs)
        values = normal(generator.initial_seed(), latents.numel())
        return torch.from_numpy(values).reshape_as(latents).half().to(latents.device)

    pipe.prepare_latents = prepare_latents


@torch.inference_mode()
def main():
    requests = read_requests(__doc__)
    config = json.loads(Path(infer.__file__).with_name("config.json").read_text())
    pipe = load_pipeline(config)
    match_initial_noise(pipe)
    for row in requests:
        generator = torch.Generator(pipe.device).manual_seed(row["seed"])
        video = pipe(row["prompt"], generator=generator, **config["sampling"]).videos[0]
        output = Path(row["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        frames = video.permute(1, 2, 3, 0).float().numpy()
        write_rounded_video(frames, output, config["fps"])


if __name__ == "__main__":
    main()
