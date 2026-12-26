"""Generate Wan2.1 I2V 14B 480P videos with LightX2V on MLU590."""

import json
from pathlib import Path

from huggingface_hub import snapshot_download

from tianyi.models.video_diffusion import read_requests
from tianyi.platforms.MLU_590.precision import set_precision


def main():
    requests = read_requests(__doc__, image_conditioned=True)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    set_precision()

    from lightx2v import LightX2VPipeline
    from lightx2v.utils.utils import save_to_video

    checkpoint = snapshot_download(**config["checkpoint"])
    pipeline = LightX2VPipeline(model_path=checkpoint, model_cls="wan2.1", task="i2v")
    pipeline.enable_offload(
        cpu_offload=True,
        offload_granularity="block",
        text_encoder_offload=True,
        image_encoder_offload=True,
        vae_offload=False,
    )
    pipeline.create_generator(**config["sampling"])
    for request in requests:
        result = pipeline.generate(
            seed=request["seed"],
            image_path=str(request["image"]),
            prompt=request["prompt"],
            return_result_tensor=True,
        )
        save_to_video(
            result["video"], str(request["output"]), fps=config["fps"], method="ffmpeg"
        )


if __name__ == "__main__":
    main()
