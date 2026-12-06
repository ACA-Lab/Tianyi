"""Extract CLIP ViT-H/14 image embeddings on MLU590."""

from tianyi.models.clip_vision_h import infer
from tianyi.models.image_features import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def encode(paths):
    set_precision()
    return infer.encode(paths, device="mlu:0")


if __name__ == "__main__":
    run_cli(encode, __doc__)
