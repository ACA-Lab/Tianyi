"""Generate images with the Bad Artist textual-inversion embedding."""

import json
from pathlib import Path

from tianyi.models.stable_diffusion import load_pipeline as load_base
from tianyi.models.text_to_image import run_cli
from tianyi.models.textual_inversion import load_embedding

BASE_CONFIG = Path(__file__).parents[1] / "valorant_diffusion" / "config.json"


def load_pipeline(config, *, device="cuda:0"):
    base = json.loads(BASE_CONFIG.read_text())
    base["checkpoint"] = config["base"]
    pipe = load_base(base, device="cpu")
    load_embedding(pipe, config["embedding"], config["token"])
    return pipe.to(device)


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        __doc__,
        allow_negative_prompt=True,
    )
