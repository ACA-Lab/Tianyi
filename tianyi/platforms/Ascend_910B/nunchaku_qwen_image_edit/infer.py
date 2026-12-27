"""Edit an image with Nunchaku Qwen-Image-Edit on Ascend 910B."""

from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
from diffusers import QwenImageEditPipeline
from diffusers.models.normalization import RMSNorm
from nunchaku.models import attention
from nunchaku.models.attention_processors import qwenimage

from tianyi.models.image_to_image import run_cli
from tianyi.models.nunchaku_qwen_edit import (
    QwenTransformerWithTextLengths,
    edit,
    load_pipeline,
)
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.nunchaku_qwen_image_edit.int4 import (
    gelu_mlp,
    prepare_transformer,
)
from tianyi.platforms.Ascend_910B.qwen_edit import (
    edit_noise,
    real_rope,
    rms_norm,
    rotate,
)


@torch.inference_mode()
def main(name, pipeline_class):
    use_fp32()
    torch.set_num_threads(8)
    original = pipeline_class is QwenImageEditPipeline
    loader = partial(
        load_pipeline,
        pipeline_class=pipeline_class,
        prepare_transformer=prepare_transformer,
        device="npu:0",
    )
    if original:
        loader = partial(loader, transformer_class=QwenTransformerWithTextLengths)
    config = Path(__file__).resolve().parents[3] / "models" / name / "config.json"
    with (
        edit_noise(original=original),
        real_rope(),
        patch.object(qwenimage, "apply_rotary_emb_qwen", rotate),
        patch.object(RMSNorm, "forward", rms_norm),
        patch.object(attention, "fused_gelu_mlp", gelu_mlp),
    ):
        run_cli(loader, edit, config, __doc__)


if __name__ == "__main__":
    main("nunchaku_qwen_image_edit", QwenImageEditPipeline)
