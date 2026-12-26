"""Run Wan2.1 VACE 14B with grouped INT8 weights on MLU590."""

from pathlib import Path

import torch_mlu  # noqa: F401
from diffusers import PipelineQuantizationConfig, TorchAoConfig
from diffusers.utils import export_to_video
from torchao.dtypes.affine_quantized_tensor import AffineQuantizedTensor
from torchao.quantization import Int8WeightOnlyConfig

from tianyi.models.video_diffusion import run_cli
from tianyi.models.wan21_vace_14b.infer import reference_image
from tianyi.models.wan_vace import load_pipeline as load_vace


def load_pipeline(config):
    quant = TorchAoConfig(
        Int8WeightOnlyConfig(group_size=config["group_size"], version=1)
    )
    pipe = load_vace(
        config,
        quantization_config=PipelineQuantizationConfig(
            quant_mapping={"transformer": quant}
        ),
    )
    quantized = sum(
        isinstance(weight, AffineQuantizedTensor)
        for weight in pipe.transformer.parameters()
    )
    if quantized != 495:
        raise RuntimeError(f"Expected 495 grouped INT8 weights, found {quantized}")
    return pipe


if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_cli(
        load_pipeline,
        models / "wan21_vace_14b" / "config.json",
        save_video=export_to_video,
        image_conditioned=True,
        prepare_condition=reference_image,
    )
