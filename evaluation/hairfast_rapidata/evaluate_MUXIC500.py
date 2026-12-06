"""Evaluate HairFastGAN on the 50 frozen Rapidata triples on MetaX C500."""

import os

from evaluation.imgedit.evaluate_MUXIC500 import main

if __name__ == "__main__":
    os.environ["TIANYI_MUXI_PYTHONPATH"] = (
        "/opt/tianyi/hairfastgan:/opt/tianyi/hairfastgan/deps:/opt/tianyi/transformers-4.51:/opt/tianyi/benchmark-data"
    )
    main(
        models=("hairfastgan",),
        benchmark="hairfast_rapidata",
        judge_pythonpaths={
            "hairfastgan": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51"
        },
    )
