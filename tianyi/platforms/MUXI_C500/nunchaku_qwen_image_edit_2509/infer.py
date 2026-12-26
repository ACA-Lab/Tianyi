"""Run Nunchaku Qwen-Image-Edit-2509 with rank-32 INT4 projections on C500."""

from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
from diffusers import QwenImageEditPlusPipeline

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MUXI_C500.nunchaku_flux_fill.ops import product
from tianyi.platforms.MUXI_C500.nunchaku_qwen_image import ops
from tianyi.platforms.MUXI_C500.nunchaku_qwen_image.infer import install_backend

CONFIG = (
    Path(__file__).resolve().parents[3]
    / "models/nunchaku_qwen_image_edit_2509/config.json"
)


def project(layer, values, unsigned=False, shift=0.0):
    flat = values.reshape(-1, values.shape[-1])
    activation, scale = ops.quantize_activation(flat, layer._smooth, unsigned, shift)
    result = product(
        activation.transpose(0, 1).reshape_as(flat).to(torch.int8).contiguous(),
        layer._qgroups.permute(2, 0, 1).reshape(layer.out_features, -1).contiguous(),
        scale.T.contiguous(),
        layer._scales.contiguous(),
        round_dot=True,
    )
    if layer._bias is not None:
        result = result + layer._bias
    low = torch.mm(flat.float(), layer._down.T).bfloat16()
    result = torch.addmm(result.float(), low.float(), layer._up.T).bfloat16()
    return result.reshape(*values.shape[:-1], layer.out_features)


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    prepare = install_backend()

    from tianyi.models.nunchaku_qwen_edit import edit, load_pipeline

    load = partial(
        load_pipeline,
        pipeline_class=QwenImageEditPlusPipeline,
        prepare_transformer=prepare,
    )
    with patch.object(ops, "svdq_linear_forward", project):
        run_cli(load, edit, CONFIG, __doc__)
