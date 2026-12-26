"""Generate AnimeShots videos with native HunyuanVideo on MetaX C500."""

import gc
import json
from functools import partial
from pathlib import Path

import torch

from tianyi.models.hunyuan_video_anime_shots import infer
from tianyi.models.video_diffusion import read_requests


def main():
    requests = read_requests(__doc__)
    config = json.loads(Path(infer.__file__).with_name("config.json").read_text())
    sampler = infer.load_model(config)

    # The native package reads MODEL_BASE when imported.
    from hyvideo.modules import models
    from hyvideo.utils.file_utils import save_videos_grid

    models.attention = partial(models.attention, mode="torch")
    vae = sampler.pipeline.vae
    decode = vae.decode

    def decode_tiles(*args, **kwargs):
        # Release denoising buffers before decoding the 129-frame clip.
        gc.collect()
        torch.cuda.empty_cache()
        return decode(*args, **kwargs)

    vae.decode = decode_tiles
    for row in requests:
        prompt = row["prompt"]
        if not prompt.lstrip().startswith("anime"):
            prompt = "anime " + prompt.lstrip()
        result = sampler.predict(prompt=prompt, seed=row["seed"], **config["sampling"])
        output = Path(row["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        save_videos_grid(
            result["samples"][0].unsqueeze(0), str(output), fps=config["fps"]
        )


if __name__ == "__main__":
    main()
