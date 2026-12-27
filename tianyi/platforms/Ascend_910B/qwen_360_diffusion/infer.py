from diffusers.pipelines.qwenimage import pipeline_qwenimage

from tianyi.models.qwen_360_diffusion.infer import create_pipeline
from tianyi.platforms.Ascend_910B.qwen_edit import qwen_noise
from tianyi.platforms.Ascend_910B.qwen_image import StagedPipeline, main


def load_pipeline(config):
    pipe = create_pipeline(config, pipeline_class=StagedPipeline)
    pipe.enable_vae_tiling()
    return pipe


if __name__ == "__main__":
    with qwen_noise(pipeline_qwenimage):
        main("qwen_360_diffusion", load_pipeline)
