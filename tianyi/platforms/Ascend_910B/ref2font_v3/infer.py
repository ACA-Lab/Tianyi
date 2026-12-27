"""Generate a Latin font atlas from an Aa style reference."""

import json
from pathlib import Path

from tianyi.models.flux2_klein.model import edit, load_pipeline
from tianyi.models.image_to_image import read_requests
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.flux2 import RotaryEmbedding


def main():
    requests = read_requests(__doc__, prompt_required=False)
    use_fp32()
    config_path = Path(__file__).resolve().parents[3] / "models/ref2font_v3/config.json"
    config = json.loads(config_path.read_text())
    pipe = load_pipeline(
        {"base_checkpoint": config["base"], "lora": config["lora"]},
        cpu_threads=4,
        device="npu:0",
    )
    pipe.transformer.pos_embed = RotaryEmbedding(pipe.transformer.pos_embed)
    with cpu_generator():
        for request in requests:
            if request.get("prompt") is None:
                request["prompt"] = config["prompt"]
            edit(pipe, request, config["sampling"], generator_device="cpu")


if __name__ == "__main__":
    main()
