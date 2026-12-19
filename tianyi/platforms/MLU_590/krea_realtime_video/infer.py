"""Generate nine blocks of Krea Realtime Video on one MLU590."""

import sys

from tianyi.platforms.MLU_590.precision import set_precision

from .offload import pack_groups


def load_model(config):
    from tianyi.models.krea_realtime_video import infer

    pipe = infer.load_model(config, device="mlu:0")
    pack_groups(pipe.transformer)
    return pipe


if __name__ == "__main__":
    for name in (
        "deepspeed",
        "transformer_engine",
        "xformers",
        "sageattention",
        "flash_attn",
        "flash_attn_interface",
        "kernels",
    ):
        sys.modules[name] = None
    set_precision()
    from tianyi.models.krea_realtime_video import infer

    infer.main(load_model)
