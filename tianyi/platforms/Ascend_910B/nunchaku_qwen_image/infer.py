"""Generate images with Nunchaku Qwen-Image INT4 on Ascend 910B."""

from pathlib import Path

from diffusers import QwenImagePipeline
from diffusers.pipelines.qwenimage import pipeline_qwenimage

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.Ascend_910B.nunchaku_qwen_image_edit.infer import (
    nunchaku_pipeline,
)
from tianyi.platforms.Ascend_910B.qwen_edit import qwen_noise

if __name__ == "__main__":
    config = (
        Path(__file__).resolve().parents[3] / "models/nunchaku_qwen_image/config.json"
    )
    with nunchaku_pipeline(QwenImagePipeline) as loader, qwen_noise(pipeline_qwenimage):
        run_cli(loader, config, __doc__)
