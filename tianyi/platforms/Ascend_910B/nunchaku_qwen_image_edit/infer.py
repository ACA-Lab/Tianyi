"""Edit an image with Nunchaku Qwen-Image-Edit on Ascend 910B."""

from contextlib import contextmanager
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


@contextmanager
def nunchaku_pipeline(pipeline_class, *, pass_text_lengths=True):
    use_fp32()
    torch.set_num_threads(8)
    loader = partial(
        load_pipeline,
        pipeline_class=pipeline_class,
        prepare_transformer=prepare_transformer,
        device="npu:0",
    )
    if pass_text_lengths:
        loader = partial(loader, transformer_class=QwenTransformerWithTextLengths)
    with (
        torch.inference_mode(),
        real_rope(),
        patch.object(qwenimage, "apply_rotary_emb_qwen", rotate),
        patch.object(RMSNorm, "forward", rms_norm),
        patch.object(attention, "fused_gelu_mlp", gelu_mlp),
    ):
        yield loader


def main(name, pipeline_class, *, pass_text_lengths=True):
    config = Path(__file__).resolve().parents[3] / "models" / name / "config.json"
    with (
        nunchaku_pipeline(
            pipeline_class, pass_text_lengths=pass_text_lengths
        ) as loader,
        edit_noise(original=pipeline_class is QwenImageEditPipeline),
    ):
        run_cli(loader, edit, config, __doc__)


if __name__ == "__main__":
    main("nunchaku_qwen_image_edit", QwenImageEditPipeline)
