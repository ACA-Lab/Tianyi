"""Generate video with Zeroscope v2 576w on MetaX C500."""

from pathlib import Path

import torch

from tianyi.models.video_diffusion import run_cli
from tianyi.models.zeroscope_v2_576w import infer


def load_zeroscope(config):
    torch.set_num_threads(4)
    pipe = infer.load_zeroscope(config)
    pipe.text_encoder.set_attn_implementation("eager")
    return pipe


if __name__ == "__main__":
    run_cli(
        load_zeroscope,
        Path(infer.__file__).with_name("config.json"),
        infer.write_frames,
    )
