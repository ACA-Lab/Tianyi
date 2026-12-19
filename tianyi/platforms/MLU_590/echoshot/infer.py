"""Generate a three-shot video with EchoShot on MLU590."""

import json
import shutil
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from generate import generate
from huggingface_hub import hf_hub_download, snapshot_download
from models import model

from tianyi.models.video_diffusion import read_requests
from tianyi.platforms.MLU_590.precision import set_precision
from tianyi.platforms.MLU_590.wan_rotary import phase_rotation, phases


@lru_cache(maxsize=1)
def video_phases(table, lengths, height, width, shift):
    # Each new shot skips four time positions but keeps the spatial coordinates.
    blocks = []
    start = 0
    for length in lengths:
        blocks.append(phases(table, length, height, width, start))
        start += length + shift
    return torch.cat(blocks)


@lru_cache(maxsize=3)
def shot_phases(table, lengths, shift, tokens, spatial):
    indices = []
    for shot, length in enumerate(lengths):
        indices.extend([shot * shift] * length)
    # EchoShot assigns padded text tokens the last shot index plus ten.
    indices.extend([len(lengths) - 1 + 10] * (tokens - len(indices)))
    return table[indices, None].repeat_interleave(spatial, dim=0)


def install_rotary():
    rotate = phase_rotation()

    def video(x, grid_sizes, freqs, inner_t, shift=model.TCROPE_SHIFT):
        _, height, width = grid_sizes[0].tolist()
        phase = video_phases(freqs, tuple(inner_t[0]), height, width, shift)
        return rotate(x.float(), phase)

    def latent(x, grid_sizes, freqs, inner_t, shift=model.TAROPE_SHIFT):
        frames, height, width = grid_sizes[0].tolist()
        phase = shot_phases(freqs, tuple(inner_t[0]), shift, frames, height * width)
        return rotate(x.float(), phase)

    def text(x, freqs, inner_c, shift=model.TAROPE_SHIFT):
        phase = shot_phases(freqs, tuple(inner_c[0]), shift, x.size(1), 1)
        return rotate(x.float(), phase)

    model.rope_apply = video
    model.rope_apply_z = latent
    model.rope_apply_c = text


def main():
    requests = read_requests(__doc__)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    checkpoint = hf_hub_download(**config["checkpoint"])
    wan = snapshot_download(**config["wan"])
    options = [
        arg
        for name, value in config["sampling"].items()
        for arg in (f"--{name}", str(value))
    ]
    set_precision()
    install_rotary()
    for row in requests:
        prompt = "".join(f"[{shot}]{row['prompt']}" for shot in (1, 2, 3))
        with TemporaryDirectory() as work:
            generate(
                [
                    *options,
                    "--prompt",
                    prompt,
                    "--base_seed",
                    str(row["seed"]),
                    "--echoshot_model",
                    checkpoint,
                    "--wan_model",
                    wan,
                    "--out_dir",
                    work,
                ]
            )
            output = Path(row["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            (clip,) = Path(work).glob("output_seed*.mp4")
            shutil.move(clip, output)


if __name__ == "__main__":
    main()
