"""Generate images with Kandinsky 2.2 on Ascend 910B."""

from functools import partial
from pathlib import Path

from tianyi.models.kandinsky_2_2 import load_pipeline
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    config = (
        Path(__file__).resolve().parents[3] / "models/kandinsky_2_2_prior/config.json"
    )
    run_cli(partial(load_pipeline, device="npu:0"), config, __doc__)
