"""Generate videos with Mochi 1 Transformer 42 on Ascend 910B."""

from pathlib import Path
from types import MethodType

from diffusers.models.normalization import RMSNorm
from diffusers.utils import export_to_video

from tianyi.models.mochi_1_transformer_42 import infer
from tianyi.models.video_diffusion import run_cli
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.normalization import rms_norm


def load_pipeline(config):
    pipe = infer.load_pipeline(config)
    for layer in pipe.transformer.modules():
        if isinstance(layer, RMSNorm) and layer.weight is None:
            layer.forward = MethodType(rms_norm, layer)
    return pipe


if __name__ == "__main__":
    use_fp32()
    with cpu_generator():
        run_cli(
            load_pipeline,
            Path(infer.__file__).with_name("config.json"),
            save_video=export_to_video,
            device="npu:0",
        )
