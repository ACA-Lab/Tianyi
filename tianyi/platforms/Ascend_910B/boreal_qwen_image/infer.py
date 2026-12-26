from functools import partial

from tianyi.models.qwen_image_lora import create_pipeline
from tianyi.platforms.Ascend_910B.qwen_image import StagedPipeline, main

if __name__ == "__main__":
    main("boreal_qwen_image", partial(create_pipeline, pipeline_class=StagedPipeline))
