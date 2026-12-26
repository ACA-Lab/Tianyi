"""Animate an RGB reference with the INT8 Wan2.1 VACE transformer on C500."""

from pathlib import Path

import torch
from torchao.dtypes.affine_quantized_tensor import AffineQuantizedTensor

from tianyi.models.wan21_vace_14b import infer


@AffineQuantizedTensor.implements_torch_function(
    torch._has_compatible_shallow_copy_type
)
@AffineQuantizedTensor.implements(
    torch.ops.aten._has_compatible_shallow_copy_type.default
)
def compatible_copy(func, types, args, kwargs):
    # Model offload moves TorchAO weights between CPU and MACA.
    source, target = args
    return type(source) is type(target) and source.shape == target.shape


if __name__ == "__main__":
    infer.run_cli(
        infer.load_pipeline,
        Path(infer.__file__).with_name("config.json"),
        save_video=infer.write_truncated_video,
        image_conditioned=True,
        prepare_condition=infer.reference_image,
    )
