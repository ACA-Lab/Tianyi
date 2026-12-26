"""Prepare COCO pose maps and score CLIP retrieval on MLU590."""

import sys

from tianyi.platforms.MLU_590.controlnet import configure


def main():
    configure()
    from ._benchmark import OUTPUT, prepare, score

    (mode,) = sys.argv[1:]
    if mode == "prepare":
        prepare(OUTPUT)
    else:
        score(OUTPUT, device="mlu:0")


if __name__ == "__main__":
    main()
