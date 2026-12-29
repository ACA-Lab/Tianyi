from pathlib import Path
from unittest.mock import patch

from diffusers.pipelines.animatediff import pipeline_animatediff
from diffusers.utils import export_to_video

from tianyi.models.animatediff_motion import load_single_file
from tianyi.models.temporal_diff import infer
from tianyi.models.video_diffusion import run_cli
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import sfu_noise

if __name__ == "__main__":
    use_fp32()
    config = Path(infer.__file__).with_name("config.json")
    with patch.object(pipeline_animatediff, "randn_tensor", sfu_noise):
        run_cli(
            load_single_file,
            config,
            save_video=export_to_video,
            device="npu:0",
            generator_device="cpu",
        )
