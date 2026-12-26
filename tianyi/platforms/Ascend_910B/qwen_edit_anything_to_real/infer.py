from tianyi.models.qwen_edit_anything_to_real.infer import edit, load_adapter
from tianyi.models.qwen_edit_lora import EDIT_2509, _load_base
from tianyi.platforms.Ascend_910B.qwen_edit import (
    StagedEditPipeline,
    edit_noise,
    run_staged,
)


def load_pipeline(config):
    pipe = _load_base(StagedEditPipeline, EDIT_2509)
    load_adapter(pipe, config)
    return pipe


if __name__ == "__main__":
    with edit_noise():
        run_staged("qwen_edit_anything_to_real", load_pipeline, edit)
