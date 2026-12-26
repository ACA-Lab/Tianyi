from functools import partial

from qwen_edit_causal import transformer_qwenimage_edit_causal as causal

from tianyi.models.qwen_image_edit_causal.infer import (
    QwenImageEditPlusCausalPipeline,
    create_pipeline,
    edit,
)
from tianyi.platforms.Ascend_910B.qwen_edit import (
    StagedConditioning,
    edit_noise,
    rotate,
    run_staged,
)


class StagedCausalPipeline(StagedConditioning, QwenImageEditPlusCausalPipeline):
    pass


if __name__ == "__main__":
    causal.apply_rotary_emb_qwen = rotate
    loader = partial(create_pipeline, pipeline_class=StagedCausalPipeline)
    with edit_noise():
        run_staged("qwen_image_edit_causal", loader, edit)
