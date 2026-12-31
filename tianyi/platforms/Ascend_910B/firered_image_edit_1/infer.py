from functools import partial

from tianyi.models.firered_image_edit_1.infer import create_pipeline
from tianyi.models.qwen_edit_lora import edit_rgb
from tianyi.platforms.Ascend_910B.qwen_edit import (
    StagedEditPipeline,
    edit_noise,
    run_staged,
)

if __name__ == "__main__":
    loader = partial(create_pipeline, pipeline_class=StagedEditPipeline)
    with edit_noise():
        run_staged("firered_image_edit_1", loader, edit_rgb)
