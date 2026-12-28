from unittest.mock import patch

from diffusers.pipelines.qwenimage import pipeline_qwenimage

from tianyi.models.qwen_image_lora import create_pipeline
from tianyi.platforms.Ascend_910B.noise import draw_noise
from tianyi.platforms.Ascend_910B.qwen_image import StagedPipeline, main


def load_pipeline(config):
    config["sampling"]["generator_device"] = "cpu"
    return create_pipeline(
        {
            "base": config["base"],
            "adapters": {"indexed": config["adapter"]},
            "weights": [1.0],
        },
        StagedPipeline,
    )


if __name__ == "__main__":
    with patch.object(pipeline_qwenimage, "randn_tensor", draw_noise):
        main("shakker_awportrait_qw", load_pipeline)
