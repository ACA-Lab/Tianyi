"""Run the BracingEvoMix v1 EasyNegative preset on MLU590."""

import sys

from tianyi.platforms.MLU_590.precision import set_precision


def main():
    sys.modules.update(deepspeed=None, xformers=None, transformer_engine=None)
    from tianyi.models.bracing_evo_mix_v1_easynegative.infer import main as infer

    set_precision()
    infer(device="mlu:0")


if __name__ == "__main__":
    main()
