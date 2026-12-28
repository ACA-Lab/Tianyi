from pathlib import Path
from unittest.mock import patch

from diffusers.pipelines.sana_video import pipeline_sana_video

from tianyi.models.sana_video_2b_480p import infer
from tianyi.models.video_diffusion import run_cli
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import sfu_noise

if __name__ == "__main__":
    use_fp32()
    config = Path(infer.__file__).with_name("config.json")
    with patch.object(pipeline_sana_video, "randn_tensor", sfu_noise):
        run_cli(infer.load_pipeline, config, device="npu:0", generator_device="npu:0")
