from functools import partial

from tianyi.models.qwen_image_2512_lightning_4step.infer import create_pipeline
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.qwen_image import StagedPipeline, main

if __name__ == "__main__":
    with cpu_generator():
        main(
            "qwen_image_2512_lightning_4step",
            partial(create_pipeline, pipeline_class=StagedPipeline),
        )
