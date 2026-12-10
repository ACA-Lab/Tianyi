"""Generate videos with the two Wan2.2 A14B denoisers."""

from pathlib import Path

import torch
from diffusers import PipelineQuantizationConfig, TorchAoConfig
from diffusers.utils import export_to_video
from torchao.quantization import Int8WeightOnlyConfig

from tianyi.models.video_diffusion import run_cli
from tianyi.models.wan_text_to_video import load_pipeline as load_wan


def load_pipeline(config):
    quant = TorchAoConfig(Int8WeightOnlyConfig(group_size=config["group_size"]))
    transformers = PipelineQuantizationConfig(
        quant_mapping={"transformer": quant, "transformer_2": quant}
    )
    return load_wan(config, quantization_config=transformers)


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        save_video=export_to_video,
    )
