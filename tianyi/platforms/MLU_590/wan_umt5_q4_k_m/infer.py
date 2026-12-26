"""Encode Wan prompts with the UMT5-XXL Q4_K_M encoder on MLU590."""

from tianyi.models.wan_umt5_q4_k_m import infer
from tianyi.platforms.MLU_590.precision import set_precision


def load_encoder():
    set_precision()
    return infer.load_encoder("/opt/tianyi/ltx-distilled-gguf/custom_nodes/GGUF")


if __name__ == "__main__":
    infer.main(load_encoder)
