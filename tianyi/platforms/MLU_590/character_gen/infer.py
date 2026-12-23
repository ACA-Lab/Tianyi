"""Reconstruct an untextured CharacterGen mesh on MLU590."""

import sys

from tianyi.platforms.MLU_590.precision import set_precision


def character_gen():
    sys.modules.update(deepspeed=None, transformer_engine=None)
    set_precision()
    from tianyi.models.character_gen import infer

    return infer


if __name__ == "__main__":
    character_gen().main(device="mlu")
