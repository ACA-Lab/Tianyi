"""Extract the DINOv3 ViT-S/16+ CLS embedding on MLU590."""

from functools import partial

from tianyi.models.dinov3_vits16plus import infer
from tianyi.models.image_features import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def load_encoder():
    set_precision()
    return infer.load_encoder(device="mlu:0")


if __name__ == "__main__":
    run_cli(partial(infer.encode_files, encoder_factory=load_encoder), __doc__)
