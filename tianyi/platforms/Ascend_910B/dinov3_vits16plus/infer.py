"""Extract a 384-dimensional DINOv3 ViT-S/16+ CLS embedding on Ascend 910B."""

from functools import partial

from tianyi.models.dinov3_vits16plus import infer
from tianyi.models.image_features import run_cli
from tianyi.platforms.Ascend_910B.device import use_fp32


def load_encoder():
    use_fp32()
    return infer.load_encoder(device="npu:0")


if __name__ == "__main__":
    run_cli(partial(infer.encode_files, encoder_factory=load_encoder), __doc__)
