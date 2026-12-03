"""Animate a reference image with FancyVideo's 61-frame motion checkpoint."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from fancyvideo.pipelines.fancyvideo_infer_pipeline import InferPipeline
from skimage import img_as_ubyte

from tianyi.models.fancyvideo_i2v.prepare import prepare_models
from tianyi.models.video_diffusion import read_requests


def main():
    requests = read_requests(__doc__, image_conditioned=True)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    with TemporaryDirectory() as folder:
        root = Path(folder)
        prepare_models(config, root)
        pipeline = InferPipeline(
            model_path=str(root),
            text_to_video_mm_path=str(root / config["motion_checkpoint"]),
            base_model_path=str(root / config["base_checkpoint"]),
            **config["pipeline"],
        )
        for row in requests:
            video = pipeline.t2v_process_one_prompt(
                prompt=row["prompt"],
                reference_image_path=str(row["image"]),
                seed=row["seed"],
                **config["sampling"],
            )
            frames = [
                img_as_ubyte(frame.cpu().permute(1, 2, 0).float().detach().numpy())
                for frame in video
            ]
            output = Path(row["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            pipeline.save_video(
                frame_list=frames, fps=config["sampling"]["fps"], dst_path=str(output)
            )


if __name__ == "__main__":
    main()
