"""Generate 200-frame DAMO Text-to-Video clips on MLU590."""

from pathlib import Path
from unittest.mock import patch

from tianyi.models.video_diffusion import run_cli, write_rounded_video
from tianyi.platforms.MLU_590.text_to_video_sd import draw_latents, prepare

CONFIG = Path(__file__).resolve().parents[3] / "models/damo_text_to_video/config.json"


def load_pipeline(config):
    from tianyi.models.modelscope_t2v import load_pipeline as load_modelscope

    return load_modelscope(config).to("mlu:0")


if __name__ == "__main__":
    prepare()
    from diffusers.pipelines.text_to_video_synthesis import pipeline_text_to_video_synth

    with patch.object(pipeline_text_to_video_synth, "randn_tensor", draw_latents):
        run_cli(
            load_pipeline,
            CONFIG,
            save_video=write_rounded_video,
            offload_device="mlu:0",
            generator_device="mlu:0",
        )
