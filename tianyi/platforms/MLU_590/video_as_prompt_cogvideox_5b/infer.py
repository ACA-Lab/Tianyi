"""Generate Video-As-Prompt CogVideoX-5B clips on MLU590."""

from pathlib import Path

from tianyi.models.video_as_prompt import run_cli
from tianyi.models.video_as_prompt_cogvideox_5b import infer
from tianyi.platforms.MLU_590.precision import set_precision


def load_pipeline(checkpoint):
    set_precision()
    return infer.load_pipeline(checkpoint, device="mlu:0")


if __name__ == "__main__":
    run_cli(
        Path(infer.__file__).with_name("config.json"), load_pipeline, device_type="mlu"
    )
