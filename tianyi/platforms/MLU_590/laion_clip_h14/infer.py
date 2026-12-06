"""Score an image against candidate texts with LAION CLIP on MLU590."""

from tianyi.models.image_text_similarity import run_cli
from tianyi.models.laion_clip_h14 import infer
from tianyi.platforms.MLU_590.precision import set_precision


def similarity(paths, texts):
    set_precision()
    return infer.similarity(paths, texts, device="mlu:0")


if __name__ == "__main__":
    run_cli(similarity, __doc__)
