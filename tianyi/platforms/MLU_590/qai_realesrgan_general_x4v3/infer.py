"""Upscale a 128 × 128 RGB patch with the Qualcomm FP32 graph on MLU590."""

from tianyi.models.sr_cli import main
from tianyi.platforms.MLU_590.qai_realesrgan import load_graph
from tianyi.platforms.MLU_590.qai_realesrgan import upscale as upscale


def load_model():
    return load_graph("qai_realesrgan_general_x4v3")


if __name__ == "__main__":
    main(load_model, upscale, __doc__)
