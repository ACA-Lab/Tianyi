from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.kandinsky_2_1_img2img.infer import edit, load_pipeline
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    config = (
        Path(__file__).resolve().parents[3] / "models/kandinsky_2_1_img2img/config.json"
    )
    with cpu_generator():
        run_cli(
            partial(load_pipeline, device="npu:0"),
            edit,
            config,
            "Edit an image with Kandinsky 2.1 image editing.",
        )
