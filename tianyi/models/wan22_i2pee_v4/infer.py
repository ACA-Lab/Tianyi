"""Generate video from a reference image with the Wan 2.2 I2Pee V4 workflow."""

import json
from pathlib import Path

from PIL import Image

from tianyi.models.comfy_video import run_image_workflow
from tianyi.models.video_diffusion import write_video

MODEL_DIR = Path(__file__).resolve().parent


def load_workflow(config):
    for branch in ("high_noise_model", "low_noise_model"):
        for index in range(1, 7):
            config["models"].append(
                {
                    **config["base"],
                    "filename": f"{branch}/diffusion_pytorch_model-{index:05d}-of-00006.safetensors",
                    "folder": branch,
                }
            )
    return config, json.loads((MODEL_DIR / "workflow.json").read_text())


def encode_frames(files, output):
    def frames():
        for file in sorted(files):
            with Image.open(file) as image:
                yield image.convert("RGB")

    write_video(frames(), output, fps=16)


def main(extra_server_args=()):
    run_image_workflow(
        MODEL_DIR,
        __doc__,
        load_workflow=load_workflow,
        image_node="304",
        prompt_node="301",
        seed_nodes=("400",),
        save_node="403",
        encode=encode_frames,
        copy_input=True,
        extra_server_args=extra_server_args,
    )


if __name__ == "__main__":
    main()
