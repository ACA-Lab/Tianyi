"""Generate and score Lambda PLMS image variations on MetaX C500."""

import argparse
from pathlib import Path

from evaluation.imagenetv2_image_variations.evaluate_MUXIC500 import evaluate
from evaluation.text_benchmark import ROOT

MODEL = ROOT / "tianyi/platforms/MUXI_C500/sd_image_conditioned"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs" / MODEL.name / "imagenetv2_conditioned100",
    )
    evaluate(
        parser.parse_args().output_dir,
        MODEL,
        "evaluation.imagenetv2_image_conditioned",
        "/opt/tianyi/sd-image-conditioned:/opt/tianyi/sd-image-conditioned/deps:"
        "/opt/tianyi/transformers-4.57",
    )


if __name__ == "__main__":
    main()
