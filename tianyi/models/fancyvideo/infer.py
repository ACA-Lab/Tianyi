"""Generate video with FancyVideo's 61-frame CV-VAE and motion adapter."""

import json
import tempfile
from pathlib import Path

from tianyi.models.video_diffusion import read_requests


def write_video(path, frames, fps):
    import imageio.v2 as imageio

    imageio.mimsave(str(path), frames, fps=fps)


def main(*, encode=write_video):
    requests = read_requests(__doc__)
    import numpy as np
    import torch
    from fancyvideo.pipelines.fancyvideo_infer_pipeline import InferPipeline
    from huggingface_hub import snapshot_download

    config = json.loads(Path(__file__).with_name("config.json").read_text())
    checkpoint = Path(snapshot_download(**config["checkpoint"]))
    base = Path(snapshot_download(**config["base"]))
    options = config["sampling"]
    with tempfile.TemporaryDirectory() as folder:
        # The author resolves the Diffusers base and adapters under one model_path.
        root = Path(folder)
        (root / "stable-diffusion-v1-5").symlink_to(base, target_is_directory=True)
        for name in ("CV-VAE", "res-adapter", "fancyvideo_ckpts"):
            (root / name).symlink_to(checkpoint / name, target_is_directory=True)
        pipe = InferPipeline(
            model_path=str(root),
            text_to_video_mm_path=str(checkpoint / config["motion_checkpoint"]),
            base_model_path="",
            **config["pipeline"],
        )
        with torch.inference_mode():
            for row in requests:
                video = pipe.t2v_process_one_prompt(
                    prompt=row["prompt"],
                    reference_image_path="",
                    seed=row["seed"],
                    **options,
                )
                frames = [
                    np.clip(
                        frame.float().cpu().permute(1, 2, 0).numpy() * 255, 0, 255
                    ).astype(np.uint8)
                    for frame in video
                ]
                output = Path(row["output"])
                output.parent.mkdir(parents=True, exist_ok=True)
                encode(output, frames, options["fps"])


if __name__ == "__main__":
    main()
