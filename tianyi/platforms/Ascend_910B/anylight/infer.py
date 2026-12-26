from functools import partial

from tianyi.models.anylight.infer import create_pipeline, edit
from tianyi.platforms.Ascend_910B.qwen_edit import (
    StagedEditPipeline,
    edit_noise,
    run_staged,
)

if __name__ == "__main__":
    loader = partial(create_pipeline, pipeline_class=StagedEditPipeline)
    with edit_noise():
        run_staged("anylight", loader, edit, image_count=2)
