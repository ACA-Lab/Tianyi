"""Generate Wan2.2 T2V A14B videos on MLU590."""

from pathlib import Path

import torch
from diffusers.utils import export_to_video
from torchao.dtypes import AffineQuantizedTensor

from tianyi.models.video_diffusion import run_cli
from tianyi.models.wan22_t2v_a14b.infer import load_pipeline
from tianyi.platforms.MLU_590.precision import set_precision


@AffineQuantizedTensor.implements(
    torch.ops.aten._has_compatible_shallow_copy_type.default
)
def compatible_quantized_copy(func, types, args, kwargs):
    old, new = args
    return type(old) is type(new) and old.shape == new.shape


if __name__ == "__main__":
    set_precision()
    config = Path(__file__).resolve().parents[3] / "models/wan22_t2v_a14b/config.json"
    run_cli(load_pipeline, config, save_video=export_to_video, offload_device="mlu:0")
