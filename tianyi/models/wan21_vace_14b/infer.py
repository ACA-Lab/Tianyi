"""Generate video with the Wan2.1 VACE 14B reference-image pipeline."""

from pathlib import Path

from diffusers import PipelineQuantizationConfig, TorchAoConfig
from torchao.quantization import Int8WeightOnlyConfig

from tianyi.models.video_diffusion import run_cli, write_truncated_video
from tianyi.models.wan_vace import load_pipeline as load_vace


def load_pipeline(config):
    quant = TorchAoConfig(Int8WeightOnlyConfig(group_size=config["group_size"]))
    return load_vace(
        config,
        quantization_config=PipelineQuantizationConfig(
            quant_mapping={"transformer": quant}
        ),
    )


def reference_image(image, sampling):
    return {"reference_images": [image]}


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        save_video=write_truncated_video,
        image_conditioned=True,
        prepare_condition=reference_image,
    )
