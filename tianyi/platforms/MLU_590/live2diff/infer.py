"""Translate a video with Live2Diff on one MLU590."""

import sys

from tianyi.platforms.MLU_590.precision import set_precision


def configure():
    sys.modules["transformer_engine"] = None
    set_precision()


if __name__ == "__main__":
    configure()
    from tianyi.models.live2diff.infer import main

    main()
