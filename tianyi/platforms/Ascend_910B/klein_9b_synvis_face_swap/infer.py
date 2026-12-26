from functools import partial
from pathlib import Path

from tianyi.models.flux2_klein.model import edit_pair, load_pipeline
from tianyi.models.image_to_image import run_cli
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.klein import load

if __name__ == "__main__":
    use_fp32()
    config = (
        Path(__file__).resolve().parents[3]
        / "models/klein_9b_synvis_face_swap/config.json"
    )
    with cpu_generator():
        run_cli(
            partial(load, loader=load_pipeline),
            partial(edit_pair, size=(512, 512)),
            config,
            "Transfer a face between two synthetic portraits.",
            image_count=2,
        )
